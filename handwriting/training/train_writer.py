# SPDX-License-Identifier: AGPL-3.0-only
"""Train and evaluate a writer. The evaluation checkpoint never sees held-out labels."""
import argparse
import json
import random
from collections import defaultdict
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image, ImageFont
import torch
import torch.nn.functional as F

from handwriting.render import neural as n
from handwriting.render import writing
from handwriting import profiles
from handwriting.capture import sheets

SEED=7301


def collect(approved=None, *, include_variants=False):
    if approved is None:
        approved=sheets.HOME/'approved'
    pairs=defaultdict(list)
    seen=set()
    rejected=[]
    def add(c,path):
        with Image.open(path) as im:
            tile=im.convert("L")
        key=sha256(tile.tobytes()).digest()
        if key in seen:
            return
        seen.add(key)
        a=np.asarray(tile)
        if not 12 <= (a>75).sum() <= a.size*.55:
            rejected.append(path.name)
            return
        # Remove phone-camera specks. Keep natural slant but center the ink.
        count,cc,stats,_=cv2.connectedComponentsWithStats((a>36).astype('uint8'))
        ok=stats[:,4]>=6
        ok[0]=False
        a=np.where(ok[cc],a,0).astype('uint8')
        if not (a>65).any():
            rejected.append(path.name)
            return
        tile=Image.fromarray(a)
        if n.han(c):
            tile=n.normalize(tile)
        else:
            # Restrict Latin adaptation to clearly legible letter and digit samples.
            if not (c.isascii() and c.isalnum()):
                return
            tile=n.normalize(tile,60 if c.islower() else 68)
        pairs[c].append(tile)
    # Read approved cells first. A notebook label (even an invalid crop)
    # must never claim a calibration slot or win the duplicate check.
    new=set()
    for path in sorted(approved.glob('*/*.png')):
        c=chr(int(path.stem.split('-')[0],16))
        if not n.han(c):
            continue  # The dedicated adapter preserves symbol scale and descenders.
        add(c,path)
        if pairs.get(c):
            new.add(c)
    index=writing.ROOT/'index.json'
    idx=json.loads(index.read_text('utf8')) if index.is_file() else {}
    for c,files in idx.items():
        if include_variants or c not in new:
            for name in files:
                add(c,writing.ROOT/name)
    print('Samples:',sum(map(len,pairs.values())),'unique:',len(pairs),'skipped:',len(rejected),flush=True)
    return pairs,new,rejected


def split(pairs,new):
    rng=random.Random(SEED)
    old=sorted(c for c in pairs if n.han(c) and c not in new)
    added=sorted(new)
    rng.shuffle(old)
    rng.shuffle(added)
    if len(old)+len(added)<100:
        raise ValueError('有效汉字不足 100 种')
    return (added+old)[:50]


def dice(x,y):
    return (2*(x*y).sum((1,2,3))+.001)/(x.square().sum((1,2,3))+y.square().sum((1,2,3))+.001)


def pen_ratio(pairs,clean):
    """Estimate compression from training pairs only, ignoring unusually wide glyphs."""
    def aspect(tile):
        y,x=np.nonzero(tile>75)
        return (np.ptp(x)+1)/(np.ptp(y)+1)
    ratios=[aspect(pairs[c][0])/aspect(n.glyph(c)) for c in sorted(clean)]
    if len(ratios)<30:
        return None
    return round(float(np.clip(np.median(ratios),.7,1.1)),2)


def train(pairs,hold,steps,batch,new=()):
    dev=n.device()
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    net=n.Writer().to(dev)
    clean=set(new)-set(hold)
    net.pen_ratio=pen_ratio(pairs,clean)
    print('Training-only pen ratio:',net.pen_ratio,flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    # Other writing styles are auxiliary domains, all using the same input glyph.
    pool=sorted(set.intersection(*(set(n.charset(f)) for f in n.FONTS))-set(hold))
    pool=[c for c in pool if n.han(c)]
    rng.shuffle(pool)
    pool=pool[:1000]
    labels=[c for c,tiles in pairs.items() if c not in hold for _ in tiles]
    target=[tile for c,tiles in pairs.items() if c not in hold for tile in tiles]
    inp=n.as_tensor([n.content(c,net.pen_ratio) for c in pool],dev)
    domains=[(inp,inp)]
    for f in n.FONTS[1:]:
        domains.append((inp,n.as_tensor([n.glyph(c,f) for c in pool],dev)))
    personal=n.as_tensor(target,dev)
    personal_gain=personal.new_tensor([1. if n.han(c) else .28 for c in labels]).view(-1,1,1,1)
    domains.append((n.as_tensor([n.content(c,net.pen_ratio) for c in labels],dev),personal))
    # Camera exposure and pen width differ between notebook and template data.
    # Train both as styles, using the clean reference bank during generation.
    clean_ids=torch.tensor([i for i,c in enumerate(labels) if c in clean],device=dev,dtype=torch.long)
    old_ids=torch.tensor([i for i,c in enumerate(labels) if c not in clean],device=dev,dtype=torch.long)
    use_sheets=net.pen_ratio is not None
    all_ids=torch.arange(len(labels),device=dev)
    # Batches use different references from the same writer. No glyph ID input.
    for step in range(steps):
        if step==int(.8*steps):
            opt.param_groups[0]['lr']=.00035
        domain=step%4 if step<steps*.32 else (3 if step%4 else (step//4)%3)
        xs,ys=domains[domain]
        if domain==3:
            ids=all_ids
            if use_sheets:
                ids=old_ids if step%4==1 and len(old_ids) else clean_ids
            idx=ids[torch.randint(len(ids),(batch,),device=dev)]
            refs=ys[ids[torch.randint(len(ids),(batch*2,),device=dev)]]
        else:
            idx=torch.randint(len(xs),(batch,),device=dev)
            refs=ys[torch.randint(len(ys),(batch*2,),device=dev)]
        x,y=xs[idx],ys[idx]
        z=net.style(refs).reshape(batch//4,8,-1).mean(1).repeat_interleave(4,0)
        strength=1. if domain!=3 else personal_gain[idx]
        pred,field=net(x,z,strength)
        # Low resolution overlap tolerates handwriting variation. Retain fine content.
        loss=0
        for window,weight in [(4,.3),(8,.65),(16,.5)]:
            loss=loss+weight*(1-dice(F.avg_pool2d(pred,window),F.avg_pool2d(y,window))).mean()
        mass=lambda t:t.mean((1,2,3))
        loss=loss+2.5*(mass(pred)-mass(y)).abs().mean()
        loss=loss+.08*(1-dice(pred,x)).mean()
        smoothness=field.diff(dim=2).square().mean()+field.diff(dim=3).square().mean()
        loss=loss+.055*field.square().mean()+(.85 if net.pen_ratio else .35)*smoothness
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step%100==0 or step+1==steps:
            print(step+1,round(loss.item(),5),flush=True)
    net.eval()
    with torch.no_grad():
        references=personal[clean_ids] if use_sheets else personal
        vecs=torch.cat([net.style(g) for g in references.split(32)])
        styles=torch.stack([vecs[torch.randint(len(vecs),(8,),device=dev)].mean(0) for _ in range(32)])
        if not torch.isfinite(styles).all():
            raise ValueError('训练结果异常')
    return net,styles,sorted(set(labels))


@torch.inference_mode()
def evaluate(net,styles,pairs,hold):
    dev=styles.device
    ref=n.as_tensor([pairs[c][0] for c in hold],dev)
    inputs=n.as_tensor([n.glyph(c) for c in hold],dev)
    outlines=n.as_tensor([n.content(c,net.pen_ratio) for c in hold],dev)
    preds,fields=net(outlines,styles.mean(0).expand(len(hold),-1))
    no_style,_=net(outlines,torch.zeros(len(hold),24,device=dev))
    if not (preds.amax((1,2,3))>.12).all():
        raise ValueError('有测试字未生成')
    path=writing.ROOT/'model.json'
    old=json.loads(path.read_text('utf8')) if path.is_file() else {'font':'msyh.ttc','chars':{}}
    font=ImageFont.truetype(old['font'],112)
    # Refit the original baseline without personal test examples.
    legacy=[]
    for c,names in old['chars'].items():
        if c not in hold:
            for name in names:
                with Image.open(writing.ROOT/name) as tile:
                    legacy.append((c,tile.copy()))
    for path in (sheets.HOME/'approved').glob('*/*.png'):
        c=chr(int(path.stem.split('-')[0],16))
        if n.han(c) and c not in hold:
            with Image.open(path) as tile:
                legacy.append((c,tile.copy()))
    params=writing.fit(legacy,font)
    baseline=n.as_tensor([n.normalize(writing.estimate(c,font,params)) for c in hold],dev)
    def score(x):
        return round(dice(F.avg_pool2d(x,8),F.avg_pool2d(ref,8)).mean().item(),4)
    stats={'coarse_dice':{'content':score(inputs),'outline':score(outlines),'old':score(baseline),'generated':score(preds)},
           'style_ablation_mae':round((preds-no_style).abs().mean().item(),6)}
    print(stats,flush=True)
    return stats


def fit_paths(state, result, engine, info, pairs, new, hold, incumbent, parts_fit, *, stroke_guard=False):
    """Use the same assembly step for clean training and guarded upgrades."""
    from handwriting.pen import pen_flow
    from handwriting.training import train_parts
    from handwriting.training import train_pen
    previous = state.get('pen',{}).get('parts',{}).get('style',{})
    guarded = stroke_guard or bool(previous.get('guard'))
    result['pen']=info
    policy,report,use_fresh=pen_flow.calibrate(engine,pairs,new,hold,incumbent,
                                               structured=parts_fit is not None)
    parts=None
    if parts_fit is not None:
        models,training=parts_fit
        if training['labels']!=info['labels']:
            raise ValueError('逐笔和部件网络使用了不同的训练字')
        parts,report['parts']=train_parts.package(models,engine,training,pairs,new,hold)
    result['adaptive']=report
    pen_flow.install_policy(state,train_pen.weights(*engine),policy,use_fresh,parts)
    if parts is not None and guarded:
        # Calibrate the exact pair of networks used at inference. A guarded
        # upgrade retains the earlier template engine for protected labels.
        from handwriting.pen import pen_guard
        from handwriting.pen import pen_model
        combined = pen_model.restore(state['pen'],n.device())
        params = pen_guard.fit(pairs,info['labels'],combined)
        parts['style']['guard'] = report['guard'] = params
        print('按训练字学习笔宽、横竖间距和起笔，支持字数',params['support'],flush=True)
    return report


def run(final=False,steps=1000,batch=32,stroke_guard=False):
    from handwriting.training import train_pen
    from handwriting.pen import pen_metrics
    from handwriting.pen import pen_model
    from handwriting.pen import pen_install
    from handwriting.training import train_parts
    n.OUT.mkdir(exist_ok=True)
    target=n.CHECKPOINT if final else n.OUT/'validation.pt'
    original=pen_install.digest(target)
    print('训练档案',profiles.current.name,torch.__version__,torch.cuda.get_device_name(n.device()),flush=True)
    pairs,new,rejected=collect(include_variants=True)
    if not any(n.han(c) for c in pairs):
        raise ValueError('当前档案还没有有效汉字，请先导入汉字表或录入笔记')
    hold=[] if final else split(pairs,new)
    incumbent=None
    if final and original:
        incumbent=n.load_model(target,target.stat().st_mtime_ns)[0].paths
    if incumbent is not None:
        # Preserve the old fallback generator, style bank and unverified labels.
        state=torch.load(target,map_location='cpu',weights_only=True)
        ratio=state.get('pen_ratio')
        labels=sorted(pairs)
    else:
        net,styles,labels=train(pairs,hold,steps,batch,new)
        assert not set(labels).intersection(hold)
        ratio=net.pen_ratio
        state=dict(format=n.FORMAT,pen_ratio=ratio,styles=styles.cpu(),net=net.state_dict())
    result=dict(format=n.FORMAT,pen_ratio=ratio,held_out=''.join(hold),labels=''.join(labels),steps=steps,
                samples=sum(len(ts) for c,ts in pairs.items() if c not in hold),new=len(new),skipped=rejected,device=torch.cuda.get_device_name(0))
    if hold:
        result.update(evaluate(net,styles,pairs,hold))
    print('训练逐笔模型并校准个人笔画',flush=True)
    pen,detail,info=train_pen.build(pairs,new,hold,steps,batch)
    parts_fit=None
    if info['clean']:
        print('按部件、相邻笔画及整字结构训练笔锋网络',flush=True)
        parts_fit=train_parts.build(pairs,new,hold,steps,batch)
    print('拟合连续墨迹、字幅、倾斜与收笔，检查固定笔形及随机变体',flush=True)
    report=fit_paths(state,result,(pen,detail),info,pairs,new,hold,incumbent,parts_fit,
                     stroke_guard=stroke_guard)
    if hold:
        with torch.inference_mode():
            outlines=n.as_tensor([n.content(c,net.pen_ratio) for c in hold],styles.device)
            old=net(outlines,styles.mean(0).expand(len(hold),-1))[0]
            old=old[:,0].mul(255).round().byte().cpu().numpy()
        ref=[pairs[c][0] for c in hold]
        fresh=pen_model.predict(*pen_model.restore(state['pen'],n.device()),hold)
        metrics=pen_metrics.measure(hold,old,fresh,ref)
        result['pen_metrics']=metrics
        result['coarse_dice']['stroke_model']=metrics['new']['dice8']
        pen_metrics.comparison(hold,old,fresh,ref,'50 字验证    /    图中汉字未参与个人训练',
                               n.OUT/'comparison.png',5)
        print('逐笔验证',metrics['new']['dice8'],flush=True)
    if incumbent is not None and not report['accepted'] and parts_fit is None:
        print('没有通过复核的改进，保留原汉字模型',flush=True)
    else:
        pen_install.install(target,state,result,original,incumbent,pairs,new-set(hold))
    if final and not sheets.missing_latin():
        from handwriting.training import latin_model
        latin_model.train(skip_unchanged=True)
    elif final:
        print('英数字表不全，跳过英数训练。',flush=True)
    print(target,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--final',action='store_true',help='Use all approved samples for the editor')
    parser.add_argument('--stroke-guard',action='store_true',help='从训练字学习局部间距与运笔约束')
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--batch',type=int,default=32,choices=[4,8,16,32,64])
    args=parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    try:
        run(**vars(args))
    except torch.cuda.OutOfMemoryError:
        raise SystemExit('显存不足，请降低 --batch 至 8 或 4 后重试')
