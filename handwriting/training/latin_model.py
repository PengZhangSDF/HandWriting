# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the reviewed Latin sheet from learned character/variant IDs only."""
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch
from torch import nn
import torch.nn.functional as F

from handwriting.render import neural as n
from handwriting.capture import sheets
from handwriting import profiles

CHARS = sheets.LATIN_CHARS
FORMAT = 'handwritten-id-v1'


def collect():
    # Only explicitly accepted single-character crops enter the training bank.
    bank = {c: [] for c in CHARS}
    for c, path in sheets.latin_files():
        with Image.open(path) as im:
            bank[c].append(np.array(im.convert('L')))
    from handwriting.capture.ink_recorder import symbol_images
    for c, image in symbol_images(profiles.current):
        bank[c].append(np.array(image))
    missing = ''.join(c for c, data in bank.items() if not data)
    if missing:
        raise ValueError('手写样本缺失，保留原模型。缺少 ' + missing)
    return bank


def geometry(c):
    # Vertical alignment in the editor's 96 px cell. Width comes entirely
    # from the handwriting. Values are (height, bottom), baseline is 76.
    if c.islower():
        if c in 'gjpqy':
            return 49, 91
        if c == 'f':
            return 58, 84
        if c in 'bdhkl':
            return 51, 76
        return (41 if c in 'it' else 32), 76
    if c.isalnum():
        return 50, 76
    for group, height, bottom in [
        ('()[]{}|/\\', 59, 81), ('.', 10, 77), (',', 17, 82), (':;', 33, 80),
        ("'\"`", 16, 41), ('_', 8, 83), ('-=~→∞', 22, 62),
        ('+*×÷<>≤≥^', 34, 68), ('!?#%&$@', 50, 76)
    ]:
        if c in group:
            return height, bottom
    raise ValueError(c)


def place(c, a):
    x, y, w, h = cv2.boundingRect(np.uint8(a > 54))
    if not w or not h:
        raise ValueError('空白手写样本 ' + c)
    height, bottom = geometry(c)
    scale = min(height / h, 76 / w)
    if c in '-_=~→∞.,':
        width = {'-': 29, '_': 38, '=': 31, '~': 36, '→': 53, '∞': 47, '.': 6, ',': 10}[c]
        scale = min(scale, width / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    if c in '-=~→∞+*×÷<>≤≥^':
        bottom = 51 + nh // 2
    tile = np.zeros((96, 96), np.uint8)
    left = (96 - nw) // 2
    ink = cv2.resize(a[y:y+h, x:x+w], (nw, nh),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    tile[bottom-nh:bottom, left:left+nw] = ink
    # A short letter enlarged from a word would otherwise get a much thicker
    # stroke than a large single-cell example made with the very same pen.
    tile = cv2.GaussianBlur(tile, (3, 3), .55)
    # At punctuation sizes a thin tablet line can shrink below the outline
    # threshold. Recover contrast without changing its bounds or aspect.
    peak = int(tile.max())
    if 0 < peak < 128:
        tile = cv2.convertScaleAbs(tile, alpha=255/peak)
    centerline = n._pen_outline(tile, 1., keep_position=True)
    return cv2.addWeighted(centerline, .79, tile, .21, 0)


class Adapter(nn.Module):
    """Each handwritten variant has its own learned code and shares a decoder."""
    def __init__(self, size):
        super().__init__()
        self.codes = nn.Embedding(size, 128)
        self.fc = nn.Sequential(nn.Linear(128, 48*6*6), nn.SiLU())
        layers = []
        for a, b in [(48, 36), (36, 24), (24, 12), (12, 8)]:
            layers.extend([nn.ConvTranspose2d(a, b, 4, 2, 1), nn.SiLU()])
        self.decode = nn.Sequential(*layers, nn.Conv2d(8, 1, 3, 1, 1))

    def forward(self, ids):
        return self.decode(self.fc(self.codes(ids)).view(-1, 48, 6, 6))


def similarity(p, t):
    return (2*(p*t).sum((1, 2, 3))+.1) / ((p*p+t*t).sum((1, 2, 3))+.1)


def train(steps=2400, *, skip_unchanged=False):
    print('训练档案', profiles.current.name, flush=True)
    dev = n.device()
    torch.manual_seed(1407)
    bank = collect()
    labels = ''.join(c * len(data) for c, data in bank.items())
    targets = np.stack([place(c, a) for c, data in bank.items() for a in data])
    fingerprint = sha256(labels.encode() + targets.tobytes()).hexdigest()
    meta = CHECKPOINT.with_suffix('.json')
    if skip_unchanged and CHECKPOINT.exists() and meta.exists():
        previous = json.loads(meta.read_text('utf8'))
        if previous.get('training_sha256') == fingerprint:
            load(CHECKPOINT.stat().st_mtime_ns)
            print('英数样本未变化，沿用现有模型', flush=True)
            return
    print('Samples', len(labels), 'labels', len(set(labels)), torch.cuda.get_device_name(), flush=True)
    net = Adapter(len(labels)).to(dev)
    y = n.as_tensor(targets, dev)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, .003, total_steps=steps, pct_start=.08)
    for step in range(steps):
        ids = torch.randint(len(labels), (48,), device=dev)
        t = y[ids]
        logit = net(ids)
        loss = F.binary_cross_entropy_with_logits(logit, t)
        loss = loss + .15 * (1 - similarity(logit.sigmoid(), t)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 400 == 0:
            print(step, round(loss.item(), 6), flush=True)
    with torch.inference_mode():
        net.eval()
        p = torch.cat([net(ids).sigmoid() for ids in torch.arange(len(labels), device=dev).split(32)])
        dice = similarity(p, y)
        print('In-sample Dice', dice.mean().item(), dice.min().item(), labels[dice.argmin()], flush=True)
        if not (dice.min() > .94 and (p.amax((1, 2, 3)) > .50).all()):
            raise RuntimeError('拟合不足，保留原模型')
    stats = dict(format=FORMAT, steps=steps, samples=len(labels),
                 counts={c: len(data) for c, data in bank.items()},
                 training_sha256=fingerprint,
                 train_dice_mean=dice.mean().item(), train_dice_min=dice.min().item())
    n.OUT.mkdir(exist_ok=True)
    tmp = CHECKPOINT.with_suffix('.tmp')
    torch.save(dict(format=FORMAT, labels=labels, net=net.cpu().state_dict()), tmp)
    tmp.replace(CHECKPOINT)
    load.cache_clear()
    CHECKPOINT.with_suffix('.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), 'utf8')
    preview(labels, targets, p[:, 0].mul(255).round().byte().cpu().numpy())


@lru_cache(1)
def load(stamp):
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if state.get('format') != FORMAT or set(state['labels']) != set(CHARS):
        raise ValueError('英数模型不兼容或字表不完整，请重新训练')
    variants = {c: [] for c in CHARS}
    for i, c in enumerate(state['labels']):
        variants[c].append(i)
    net = Adapter(len(state['labels']))
    net.load_state_dict(state['net'])
    device = n.device() if torch.cuda.is_available() else torch.device('cpu')
    return net.to(device).eval(), variants


@profiles.bind
def _profile(profile):
    global CHECKPOINT
    CHECKPOINT = profile.models / 'latin.pt'
    load.cache_clear()


@torch.inference_mode()
def predict(chars, rng):
    net, variants = load(CHECKPOINT.stat().st_mtime_ns)
    ids = torch.tensor([rng.choice(variants[c]) for c in chars], device=net.codes.weight.device)
    return net(ids).sigmoid()[:, 0].mul(255).round().byte().cpu().numpy()


_preview=ContextVar('latin_preview',default=None)


@contextmanager
def preview_samples():
    # Share the selected exemplars across all lines of one preview only.
    state={'profile':profiles.current,'seen':set(),'inferred':set()}
    token=_preview.set(state)
    try:
        yield state
    finally:
        _preview.reset(token)


def available_samples():
    from handwriting.capture.ink_recorder import manifest
    return next(sheets.latin_files(),None) is not None or manifest(profiles.current,'symbols').is_file()


def partial_samples(rng):
    """One real example per known label, with no inferred data written to disk."""
    from handwriting.capture.ink_recorder import symbol_images
    state=_preview.get()
    profile=profiles.current
    if state is not None:
        if profile!=state['profile']:raise ValueError('笔迹档案已切换，请重新试写')
        if 'samples' in state:return state['samples']
    bank={}
    for c,path in sheets.latin_files():
        bank.setdefault(c,[]).append(path)
    for c,image in symbol_images(profile):
        bank.setdefault(c,[]).append(image)
    result={}
    for c,items in bank.items():
        value=rng.choice(items)
        if isinstance(value,Image.Image):
            mask=np.asarray(value)
        else:
            if not value.resolve().is_relative_to(profile.practice.resolve()):
                raise ValueError('请检查当前档案中的英数样本路径')
            with Image.open(value) as im:
                mask=np.asarray(im.convert('L'))
        result[c]=place(c,mask)
    if profile!=profiles.current:raise ValueError('笔迹档案已切换，请重新试写')
    if state is not None:state['samples']=result
    return result


def note_tiles(chars,rng):
    from handwriting.training.latin_few import Alphabet
    samples=partial_samples(rng)
    state=_preview.get()
    if state is None:state={'seen':set(),'inferred':set()}
    out=[]
    for c in chars:
        if c in samples:
            out.append(samples[c].copy())
            state['seen'].add(c)
            continue
        if not any(k.isalpha() for k in samples):
            raise ValueError('尚未录入「'+c+'」。请先导入清晰的英文字母，或补写此字符。')
        if 'writer' not in state:state['writer']=Alphabet(samples,rng.randrange(2**31))
        writer=state['writer']
        if c.isalnum():
            out.append(writer.tile(c))
        else:
            from handwriting.formula.math_ink import ALIAS
            token=ALIAS.get(c,c)
            if len(token)>1:token='\\'+token
            if token not in writer.pen.bank and token!='.':
                raise ValueError(f'尚未录入符号「{c}」，请在英数表或平板上补写。')
            out.append(place(c,writer.pen.glyph(token).a))
        state['inferred'].add(c)
    return out


def _dot_and_stem(ink):
    _,_,stats,centers=cv2.connectedComponentsWithStats(ink)
    parts=sorted(((v,p) for v,p in zip(stats[1:],centers[1:]) if v[4]>2),key=lambda t:t[0][1])
    if len(parts)==2 and sum(parts[0][0][[1,3]])<parts[1][0][1]:
        return parts


def _small_score(c, tile):
    """Prefer open space inside loops and visible crossbars at small print sizes."""
    x,y,w,h=cv2.boundingRect(np.uint8(tile>72))
    if not h:
        return -1.
    ratio=w/h
    if c=='1':
        return -4*max(0.,ratio-.25)
    ink=np.uint8(tile[y:y+h,x:x+w]>75)
    if c=='*':
        # A large central counter looks like a second horizontal bar (≠).
        _,_,stats,_=cv2.connectedComponentsWithStats(1-np.pad(ink,1))
        return min(ratio,1.)-3*sum(stats[2:,4])/h**2
    if c=='=':
        # Prefer two similarly long, overlapping bars, even if the pen leans.
        split=round(h/2)
        if split==0:
            return 0.
        top,bottom=ink[:split].any(axis=0),ink[split:].any(axis=0)
        return min(ratio,1.)*np.count_nonzero(top&bottom)/w
    if c in 'ij':
        pair=_dot_and_stem(ink)
        if not pair:
            return -1.
        (dot,p),(stem,q)=pair
        return (2.6*stem[3]/h+min(.25,dot[4]/stem[4])-.4*abs(p[0]-q[0])/h
                -1.1*max(0.,dot[3]/h-.17))
    if c=='f' and h>=6:
        return ink[int(h*.18):int(h*.72)].sum(1).max()/h
    if c=='+':
        ys,xs=np.nonzero(ink)
        # A high, upturned bar can resemble the two upper arms of a star.
        sides=ys[(xs<.24*w)|(xs>.74*w)]
        offset=abs(.48-float(np.mean(sides))/h) if len(sides) else .5
        return min(ratio,1.)-max(ratio-1.05,0.)-offset
    if c=='k':
        return min(ratio,.49)-.25*(cv2.connectedComponents(ink)[0]>2)
    if c=='x':
        return min(ratio,.93)
    if c=='r':
        return -abs(ratio-.49)
    if c in '0689Ooae':
        # The padded outside and black foreground are not holes.
        _,_,stats,_=cv2.connectedComponentsWithStats(1-np.pad(ink,1))
        if c=='e':
            # An open lower arc and a small upper loop distinguish e from o.
            return min(.9,ratio)+max((min(.17,row[4]/h**2)*6 for row in stats[2:]
                                     if row[1]+row[3]<.65*h),default=0.)
        if c=='a':
            if len(stats)<3:
                return 0.
            u,v,a,_,area=max(stats[2:],key=lambda z:z[4])
            tail=ink[round(.64*h):,round(.83*w):].any()
            return 2*(w-(u+a-1))/h+min(.15,area/h**2)+.7*max(0.,v/h-.13)+.23*tail
        holes=sum(min(1.,v/max(1.,h*h*.030)) for v in stats[2:,-1])
        return min(.86,ratio)+.75*min(2 if c=='8' else 1,holes)
    bottom=ink[round(.58*h):]
    reach=float(bottom.any(axis=0).mean()) if c in '235' and bottom.size else 0.
    return min(1.,ratio/.70)+.75*reach


def enumeration_mark(tile):
    """Turn the writer's comma stroke down and right for the Chinese list separator."""
    ys,xs=np.nonzero(tile>72)
    if len(ys)<5 or np.ptp(ys)<4:
        return tile
    dy=ys-ys.mean()
    slope=float(dy@(xs-xs.mean())/(dy@dy))
    direction=-1. if slope<0 else 1.
    shear=float(np.clip(.73-abs(slope),-.35,.65))
    origin=xs.mean()*(1.-direction)-shear*ys.mean()
    transform=np.float32([[direction,shear,origin],[0,1,74-ys.max()]])
    return cv2.warpAffine(tile,transform,tile.shape[::-1],flags=cv2.INTER_CUBIC)


def _small_digit(c,tile,*,numeric=True):
    """Allow contracted strokes more room without drawing a new stroke."""
    if c not in '023456789':
        return tile
    x,y,w,h=cv2.boundingRect(np.uint8(tile>72))
    if h<10 or w<2:
        return tile
    if w<.49*h:
        k=min(1.26,.49*h/w)
        center=x+(w-1)*.5
        tile=cv2.warpAffine(tile,np.float32([[k,0,center*(1-k)],[0,1,0]]),
                            tile.shape[::-1],flags=cv2.INTER_CUBIC)
    if numeric and c=='9' and w<.52*h:
        # Give the short upper turn more vertical space. Keep both endpoints
        # and the overall baseline fixed, including in subscripts.
        yy,xx=np.indices(tile.shape,dtype=np.float32)
        t=np.clip((yy-y)/h,0.,1.)
        tile=cv2.remap(tile,xx,yy-.34*h*t*(1-t),cv2.INTER_CUBIC)
    return tile


def _small_letter(c,tile):
    """Adjust crowded small marks by remapping this writer's existing ink."""
    if c not in 'if+':
        return tile
    x,y,w,h=cv2.boundingRect(np.uint8(tile>72))
    if h<12 or w<2:
        return tile
    ink=np.uint8(tile[y:y+h,x:x+w]>75)
    yy,xx=np.indices(tile.shape,dtype=np.float32)
    if c=='i':
        # A large dot-to-stem gap makes the lower part look like a comma.
        pair=_dot_and_stem(ink)
        if not pair:
            return tile
        (dot,_),(stem,_)=pair
        a,b=dot[1]+dot[3],stem[1]
        if b-a<=.24*h or stem[3]<.26*h:
            return tile
        dest=[0,round(.18*h),round(.38*h),h]
        inside=(yy>=y)&(yy<y+h)
        yy[inside]=y+np.interp(yy[inside]-y,dest,[0,a,b,h])
    elif c=='f':
        # Keep the crossbar and baseline fixed. Open the upper turn a little
        # only if the original tip would be indistinguishable from a t.
        top=np.nonzero(ink[:max(2,round(h*.10))])[1]
        neck=np.nonzero(ink[round(h*.21):round(h*.32)])[1]
        room=tile.shape[1]-x-w-2
        if not len(top) or not len(neck) or room<=0:
            return tile
        lift=min(room,.145*h,max(0.,.18*h-(np.median(top)-np.median(neck))))
        xx-=float(lift)*np.clip(1.-(yy-y)/(.25*h),0.,1.)**2
    else:
        # Recenter the crossbar of a high or skewed + without moving its ends
        # off the page or replacing it with a typeset symbol.
        ys,xs=np.nonzero(ink)
        left,right=ys[xs<.24*w],ys[xs>.74*w]
        if w<.65*h or not len(left) or not len(right):
            return tile
        a,b=map(float,(np.median(left),np.median(right)))
        slope=float(np.clip((b-a)/(.72*w),-.45,.45))
        line=.5*(a+b)+slope*(xx-x-.5*w)
        rel=np.clip((yy-y)/h,0.,1.)
        yy+=2*np.minimum(rel,1.-rel)*np.clip(line-.48*h,-.27*h,.24*h)
    return cv2.remap(tile,xx,yy,cv2.INTER_CUBIC)


@torch.inference_mode()
def predict_small(chars,rng):
    """Readability pass for short answers. Use only this profile's trained variants."""
    net,variants=load(CHECKPOINT.stat().st_mtime_ns)
    selected=[rng.choice(variants[c]) for c in chars]
    alternatives={c:variants[c][:16] for c in dict.fromkeys(chars) if c in '0123456789+*×=Ooaeifjxkr'}
    ids=list(dict.fromkeys(selected+[i for group in alternatives.values() for i in group]))
    images={}
    for start in range(0,len(ids),32):
        group=ids[start:start+32]
        batch=torch.tensor(group,device=net.codes.weight.device)
        images.update(zip(group,net(batch).sigmoid()[:,0].mul(255).round().byte().cpu().numpy()))
    picks={}
    for c,group in alternatives.items():
        scores={i:_small_score(c,images[i]) for i in group}
        floor=max(scores.values())-.045
        picks[c]=[i for i,score in scores.items() if score>=floor]
    # Keep the relative height of an algebraic variable and its neighbors.
    numeric=all(c in '0123456789,.;' for c in chars)
    output=[]
    for c,i in zip(chars,selected):
        if c in picks and i not in picks[c]:
            i=rng.choice(picks[c])
        tile=_small_digit(c,images[i],numeric=numeric)
        output.append(_small_letter(c,tile))
    return np.stack(output)


def preview(labels, targets, pred):
    # Printed labels are for visual inspection only, after training.
    out = Image.new('RGB', (1440, 1100), 'white')
    draw = ImageDraw.Draw(out)
    font = ImageFont.truetype('consola.ttf', 19)
    for i, c in enumerate(CHARS):
        x, y = i % 10 * 144, i // 10 * 110
        draw.text((x+15, y+4), f'{c}   x{labels.count(c)}', fill='#087273', font=font)
        for j, images in enumerate((targets, pred)):
            tile = ImageOps.invert(Image.fromarray(images[labels.index(c)]))
            out.paste(tile.resize((72, 72)), (x+72*j, y+26))
    out.save(n.OUT / 'latin-check.png')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=2400)
    train(parser.parse_args().steps)
