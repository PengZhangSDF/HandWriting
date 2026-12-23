# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the reviewed Latin sheet from learned character/variant IDs only."""
from functools import lru_cache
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
    # Read only reviewed handwriting. Never borrow a missing label from a
    # notebook, font, or old model. Word images are retained for inspection.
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
