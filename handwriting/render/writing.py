# SPDX-License-Identifier: AGPL-3.0-only
"""Local labelled glyph samples and paired style regression."""
import json
import random
import uuid
from handwriting import profiles
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter, ImageChops

@profiles.bind
def _profile(profile):
    global ROOT
    ROOT = profile.notes

N = 128


def split_line(image, labels, threshold=45):
    labels = "".join(labels.split())
    if not labels:
        raise ValueError("请输入框选行的对应文字")
    w, h = image.size
    if h < 10 or w < 6*len(labels) or w*h > 16000000:
        raise ValueError("请紧贴字行框选，确保字迹清晰")
    gray = np.asarray(image.convert("L"), dtype=float)
    paper = np.percentile(gray, 90, axis=0)
    delta = np.maximum(np.median(paper)*0.92, paper) - gray
    ink = np.clip((delta-threshold+12)*6, 0, 255).astype("uint8")
    projection = (ink > 80).sum(axis=0)
    step = w / len(labels)
    cuts = [0]
    for i in range(1, len(labels)):
        x = np.arange(round(step*(i-.4)), round(step*(i+.4)))
        cost = projection[x] / h + .24*(x/step-i)**2
        cuts.append(int(x[cost.argmin()]))
    cuts.append(w)
    glyphs = []
    for char, a, b in zip(labels, cuts, cuts[1:]):
        part = Image.fromarray(ink[:, a:b])
        if not part.getbbox():
            raise ValueError(f"“{char}”位置未找到笔画，请调整阈值或缩小选区")
        scale = 112 / max(h, step, b-a)
        part = part.resize((max(1,round((b-a)*scale)),max(1,round(h*scale))), Image.Resampling.LANCZOS)
        tile = Image.new("L", (N,N))
        tile.paste(part, ((N-part.width)//2, (N-part.height)//2))
        glyphs.append((char, tile))
    return glyphs


def reference(char, font):
    im = Image.new("L",(N,N))
    ImageDraw.Draw(im).text((64,64),char,255,font,anchor="mm")
    return im


def features(im):
    y,x = np.nonzero(np.asarray(im)>96)
    if len(x)<8:
        raise ValueError("笔画过少，请重新框选并调整阈值")
    sx,sy = x.std(),y.std()
    shear = np.mean((x-x.mean())*(y-y.mean()))/(sy**2+8)
    return np.array([np.log(sx+1),np.log(sy+1),shear,np.log(len(x))])


def fit(samples, font):
    # Estimate a shared transformation by regularized least squares in feature space.
    diffs = []
    for c, tile in samples:
        f = features(tile)
        if '\u4e00' <= c <= '\u9fff':
            ref = features(reference(c,font))
            if min(ref[:2]) > 2.2:
                diffs.append(f-ref)
    if not diffs:
        return None
    d = np.clip(diffs, [-.45,-.45,-.4,-.9],[.45,.45,.4,.9])
    return (d.sum(axis=0)/(len(d)+1)).tolist()


def learn(samples, font_path):
    font = ImageFont.truetype(font_path,112)
    index = ROOT/'index.json'
    ROOT.mkdir(exist_ok=True)
    data = json.loads(index.read_text('utf8')) if index.exists() else {}
    batch = uuid.uuid4().hex
    for i,(c,tile) in enumerate(samples):
        features(tile)
        name = f"{batch}-{i}.png"
        tile.save(ROOT/name)
        data.setdefault(c,[]).append(name)
    pairs = []
    for c,names in data.items():
        for name in names:
            with Image.open(ROOT/name) as im:
                pairs.append((c,im.copy()))
    model = dict(chars=data, font=font_path, params=fit(pairs,font))
    for path,obj in [(index,data),(ROOT/'model.json',model)]:
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf8')
        temp.replace(path)
    return len(data)


def estimate(c,font,params):
    dx,dy,shear,mass = params
    a,b = np.exp(-dx),np.exp(-dy)
    im = reference(c,font).transform((N,N),Image.Transform.AFFINE,
        (a,-a*shear,64*(1-a+a*shear),0,b,64*(1-b)),Image.Resampling.BICUBIC)
    change = mass-dx-dy
    op = ImageFilter.MaxFilter if change>0 else ImageFilter.MinFilter
    return Image.blend(im,im.filter(op(3)),min(1,abs(change)*2))


def personal(text,seed,allow):
    path = ROOT/'model.json'
    if not path.exists():
        raise ValueError("当前档案没有原字，请先点击「录入笔记」")
    model = json.loads(path.read_text('utf8'))
    chars = model['chars']
    missing = ''.join(dict.fromkeys(c for c in text if not c.isspace() and c not in chars))
    if missing and not allow:
        raise ValueError("请补录缺字："+missing[:30])
    font = None
    if missing:
        if not model['params']:
            raise ValueError("请先录入结构较完整的汉字以估算新字")
        font = ImageFont.truetype(model['font'],112)
    lines = text.expandtabs(4).split('\n')
    dims = (max(map(len,lines))*N+32,len(lines)*160+32)
    if dims[0]*dims[1]>16000000:
        raise ValueError("文字较长，请分段插入")
    out = Image.new('L',dims)
    rng = random.Random(seed)
    for j,line in enumerate(lines):
        x = 16
        for i,c in enumerate(line):
            if c.isspace():
                x += 54
                continue
            if c in chars:
                with Image.open(ROOT/rng.choice(chars[c])) as src:
                    tile = src.copy()
            else:
                tile = estimate(c,font,model['params'])
            box = tile.point(lambda n: 255 if n>40 else 0).getbbox()
            if not box:
                raise ValueError(f'缺少字形 {c}')
            shape = tile.crop(box)
            y = 16+j*160+(N-shape.height)//2 + rng.randint(-4,4)
            if c in '.,，。':
                y += 28
            out.paste(shape, (x,y))
            x += min(N, max(46 if c.isascii() else 70, shape.width+18))
    return ImageOps.expand(out.crop(out.getbbox()),18)

def missing(text):
    data=json.loads((ROOT/'model.json').read_text('utf8'))
    return ''.join(dict.fromkeys(c for c in text if not c.isspace() and c not in data['chars']))
