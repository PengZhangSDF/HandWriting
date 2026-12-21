# SPDX-License-Identifier: AGPL-3.0-only
"""Offline conditional handwriting generator. No personal samples needed at inference."""
import random
from handwriting import profiles
from functools import lru_cache
from pathlib import Path
from handwriting import PROJECT_ROOT

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageFont, ImageDraw, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

BASE = PROJECT_ROOT
FONTS = [BASE / "assets" / (name + ".ttf") for name in
         ("long-cang", "ma-shan-zheng", "zhi-mang-xing")]
LATIN = BASE / "assets" / "patrick-hand.ttf"
NOTO = Path("C:/Windows/Fonts/NotoSansSC-VF.ttf")
N = 96
FORMAT = 1


@lru_cache(None)
def charset(path):
    with TTFont(path, lazy=True) as font:
        return frozenset(chr(k) for k in font.getBestCmap())


@lru_cache(None)
def face(path):
    return ImageFont.truetype(str(path), 88, layout_engine=ImageFont.Layout.BASIC)


def source(c):
    if c.isascii() and c in charset(LATIN):
        return LATIN
    if c in charset(FONTS[0]):
        return FONTS[0]
    if NOTO.is_file() and c in charset(NOTO):
        return NOTO
    raise ValueError(f"内容字体不支持 {c} (U+{ord(c):04X})")


def han(c):
    return '\u3400' <= c <= '\u9fff'


def normalize(im, extent=76):
    box = im.point(lambda n: 255 if n > 65 else 0).getbbox()
    if not box:
        raise ValueError("无有效笔画")
    im = im.crop(box)
    scale = extent / max(im.size)
    im = im.resize(tuple(max(1, round(v*scale)) for v in im.size), Image.Resampling.LANCZOS)
    tile = Image.new('L', (N,N))
    tile.paste(im, ((N-im.width)//2,(N-im.height)//2))
    return np.array(tile)


@lru_cache(10000)
def glyph(c, path=None):
    path = path or source(c)
    if c not in charset(path):
        raise ValueError(f"缺字 {c}")
    im = Image.new("L", (144,144))
    ImageDraw.Draw(im).text((72,72),c,255,face(path),anchor="mm")
    if han(c):
        return normalize(im)
    # Align Latin, numbers and punctuation to a common typographic baseline.
    # Preserve descenders and avoid cropping wide punctuation.
    return np.asarray(im.crop((16,16,128,128)).resize((N,N),Image.Resampling.LANCZOS)).copy()


def _thinning_tables():
    """Two passes of Zhang-Suen thinning, with clockwise neighbours from north."""
    rim=np.arange(256,dtype=np.uint16)
    p=[(rim>>i)&1 for i in range(8)]
    transitions=sum((p[i-1]==0)&(p[i]==1) for i in range(8))
    count=sum(p)
    candidates=(count>=2)&(count<=6)&(transitions==1)
    return [(candidates & (p[2]*p[4]*(p[0]+p[6])==0)).astype('uint8'),
            (candidates & (p[0]*p[6]*(p[2]+p[4])==0)).astype('uint8')]


_THIN=_thinning_tables()
_NEIGHBORS=np.float32([[128,1,2],[64,0,4],[32,16,8]])


def _pen_outline(a,ratio,*,keep_position=False):
    """Replace broad brush strokes with a narrow pen prior for the learned warp."""
    a=cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    mask=(a>96).astype('uint8')
    for _ in range(20):
        count=0
        for lut in _THIN:
            code=cv2.filter2D(mask,-1,_NEIGHBORS)
            delete=cv2.LUT(code,lut)&mask
            count+=cv2.countNonZero(delete)
            mask-=delete
        if not count:
            break
    # An isolated compact dot can disappear during simultaneous thinning.
    _,cc,stats,centers=cv2.connectedComponentsWithStats((a>96).astype('uint8'))
    keep=np.zeros(len(stats),bool)
    keep[cc[mask!=0]]=True
    keep[0]=True
    for k in np.flatnonzero(~keep & (stats[:,4]>=5)):
        x,y=np.rint(centers[k]).astype(int)
        mask[y,x]=1
    if not mask.any():
        return cv2.resize(a,(N,N),interpolation=cv2.INTER_AREA)
    dist=cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    ink=np.clip((3.9 if keep_position else 2.96)-dist,0,1)*255
    blend=cv2.GaussianBlur(.96*ink+.04*a,(5,5),.94)
    x=cv2.resize(np.uint8(blend),(round(N*ratio),N),interpolation=cv2.INTER_AREA)
    return x if keep_position else normalize(Image.fromarray(x))


@lru_cache(10000)
def content(c,pen_ratio=None):
    a=glyph(c)
    return _pen_outline(a,pen_ratio) if pen_ratio and han(c) else a


def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1), nn.GroupNorm(4,b),nn.SiLU())


class Writer(nn.Module):
    """Learn smooth local stroke displacements and spatially varying ink width."""
    def __init__(self):
        super().__init__()
        self.pen_ratio=None
        self.style = nn.Sequential(block(1,16,2),block(16,32,2),block(32,48,2),
                                   block(48,48,2),nn.AdaptiveAvgPool2d(1),nn.Flatten(),
                                   nn.Linear(48,24),nn.Tanh())
        self.content = nn.Sequential(block(3,24,2),block(24,32,2))
        self.deep = nn.Sequential(block(32,48,2),block(48,64,2),block(64,64))
        self.decode = nn.Sequential(block(64+32+24,48),block(48,24),nn.Conv2d(24,3,3,1,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        t = torch.linspace(-1,1,N)
        self.register_buffer("grid",torch.stack(torch.meshgrid(t,t,indexing="xy"),0)[None])

    def forward(self, x, style, strength=1.):
        coords=self.grid.expand(len(x),-1,-1,-1)
        skip=self.content(torch.cat((x,coords),1))
        deep=F.interpolate(self.deep(skip),size=skip.shape[-2:],mode="bilinear",align_corners=False)
        st=style[:,:,None,None].expand(-1,-1,*skip.shape[-2:])
        fields=self.decode(torch.cat((deep,skip,st),1)).tanh()
        mask=F.interpolate(fields, size=(N,N),mode='bilinear',align_corners=False)
        mask=mask*strength
        # With a pen outline the global width is already fitted. Bound the local
        # correction so thin strokes stay connected, including at intersections.
        flow=mask[:,:2]*(.085 if self.pen_ratio else .15)
        ink=mask[:,2:]*(.38 if self.pen_ratio else 1.)
        thick=F.max_pool2d(x,3,1,1)
        thin=-F.max_pool2d(-x,3,1,1)
        # Smooth parametric dilation/erosion; maintain a minimum stroke strength.
        altered=x + ink.clamp_min(0)*(thick-x) + .76*ink.clamp_max(0)*(x-thin)
        warped=F.grid_sample(altered,(coords+flow).permute(0,2,3,1),align_corners=True)
        return warped,fields


def as_tensor(images,device):
    return torch.as_tensor(np.stack(images),device=device).float().unsqueeze(1)/255


def device():
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA 显卡，请检查 PyTorch 和显卡驱动")
    return torch.device('cuda')


@lru_cache(1)
def load_model(path,stamp):
    dev=device()
    try:
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["format"]!=FORMAT:
            raise ValueError("模型版本不兼容")
        net=Writer()
        net.pen_ratio=state.get("pen_ratio")
        net.load_state_dict(state["net"])
        net.paths=None
        if state.get('pen'):
            from handwriting.pen import pen_model
            net.paths=pen_model.restore(state['pen'],dev)
        if 'universal_ink' in state:
            from inkmotion.studio_ink import StudioInk
            net.universal_ink=StudioInk(state['universal_ink'])
        return net.eval().to(dev),state["styles"].to(dev)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        raise RuntimeError(f"模型损坏或版本不兼容，请重新训练。{exc}") from exc


@profiles.bind
def _profile(profile):
    global OUT, CHECKPOINT
    OUT = profile.models
    CHECKPOINT = OUT / "writer.pt"
    load_model.cache_clear()


def line_style(net,ink_mode=None):
    from handwriting.render import ink_modes
    mode=ink_mode or ink_modes.current()
    if mode in ink_modes.R27:
        # Use a shared layout prior. Per-character reference sizes must not
        # reveal the target when a word overlaps with the input alphabet.
        from inkmotion.studio_scale import layout
        return layout(None,{})
    base=None
    if net is not None and net.paths:
        base=getattr(net.paths[0],'adaptive',{}).get('layout')
    if mode in ink_modes.SDT:
        from inkmotion.studio_sdt import decoder
        from inkmotion.studio_scale import layout
        return layout(base,decoder(OUT,mode).scale)
    if mode in ink_modes.STANDARD and hasattr(net,'universal_ink'):
        from inkmotion.studio_scale import layout
        return layout(base,net.universal_ink.sizes(mode))
    return base


def _latin_style(net,ink_mode=None):
    """Merge pen layout and continuous Latin-writing statistics."""
    base=line_style(net,ink_mode)
    try:
        from handwriting.training import latin_word_model
        words=latin_word_model.style()
    except (ImportError, OSError, ValueError):
        words=None
    if not words:
        return base
    result=dict(base or {})
    result.update(words)
    return result


@torch.inference_mode()
def generate(text,seed,path=None,*,use_pen=True,tiles_only=False,ink_mode=None):
    if path is None:
        path=CHECKPOINT
    lines=text.expandtabs(4).split('\n')
    dims=(max(map(len,lines))*140+48,len(lines)*160+48)
    if dims[0]*dims[1]>16000000:
        raise ValueError("文字过长，请分段插入")
    from handwriting.render import hand_layout
    from handwriting.render import ink_modes
    modern=use_pen and path==CHECKPOINT
    mode=ink_mode or (ink_modes.current() if modern else None)
    shared_27=mode in ink_modes.R27
    if shared_27 and (not modern or mode not in ink_modes.choices()):
        raise ValueError("请先安装第 27 代共享模型并训练当前档案")
    labels=[c for c in (text.translate(hand_layout.MAP) if modern else text) if not c.isspace()]
    if not labels:
        raise ValueError("请输入文字")
    try:
        alphabet=''
        if modern:
            from handwriting.training import latin_model
            alphabet=latin_model.CHARS
            if any(c in alphabet for c in labels) and not latin_model.CHECKPOINT.is_file():
                raise FileNotFoundError("当前档案缺少英数模型，请在「模板与训练」导入并训练英数专项表")
        net=None
        han_labels=[c for c in labels if c not in alphabet]
        universal={}
        if use_pen and mode in ink_modes.SDT and han_labels:
            from inkmotion.studio_sdt import decoder as sdt_decoder
            universal=sdt_decoder(path.parent,mode).generate(han_labels)
        if shared_27 and han_labels:
            from handwriting.render.ink_release import generate_tiles
            from inkmotion.preview_ink26 import reference_decoder
            decoder=reference_decoder(path,path.stat().st_mtime_ns)
            universal=generate_tiles(decoder,[c for c in han_labels if han(c)],mode.split('-')[1])
            # No legacy network or per-writer pen adapter for uncovered glyphs.
            for c in dict.fromkeys(han_labels):
                if c not in universal:
                    universal[c]=glyph(c)
        elif any(c not in universal for c in han_labels) or (modern and han_labels and path.is_file()):
            if not path.is_file():
                raise FileNotFoundError("当前档案缺少汉字模型，请在「模板与训练」导入并训练汉字表")
            net,styles=load_model(path,path.stat().st_mtime_ns)
        rng=random.Random(seed)
        # Exact reviewed words are the highest-confidence candidate.  They
        # preserve the writer's true contact topology and are used only when
        # the complete input token was recorded.  Unknown words use the
        # learned joining statistics below.
        if modern and not tiles_only and len(lines)==1:
            try:
                from handwriting.training import latin_word_model
                word=lines[0].strip()
                direct=latin_word_model.render(word,seed) if latin_word_model.known(word) else None
            except (ImportError, OSError, ValueError):
                direct=None
            if direct is not None:
                return ImageOps.expand(Image.fromarray(direct),18)
        batches=[]
        if use_pen and net is not None and net.paths:
            from handwriting.pen import pen_model
            medians=pen_model.medians()
        else:
            medians={}
        # The accepted decoder receives only the current profile's references.
        # Keep the prior renderer for unsupported glyphs and explicit legacy mode.
        decoder=getattr(net,'universal_ink',None) if use_pen else None
        if decoder is not None and mode not in ink_modes.SDT:
            mode=mode or decoder.bundle['default']
            chars=[c for c in labels if c in medians and c not in alphabet]
            universal=decoder.generate(chars,mode)
        elif ink_mode in ink_modes.STANDARD and net is not None:
            raise ValueError("当前档案未安装静态和动态双输入模型")
        for start in range(0,len(labels),32):
            group=labels[start:start+32]
            path_chars=[c for c in group if c in medians and c not in alphabet and c not in universal]
            others=[c for c in group if c not in medians and c not in alphabet and c not in universal]
            symbols=[c for c in group if c in alphabet]
            if symbols:
                letters=iter(latin_model.predict(symbols,rng))
            if path_chars:
                pen=iter(pen_model.predict(*net.paths,path_chars,seed=rng.getrandbits(64)))
            if others:
                inputs=as_tensor([content(c,net.pen_ratio) for c in others],styles.device)
                ids=[rng.randrange(len(styles)) for c in others]
                cond=.6*styles.mean(0)+.4*styles[ids]
                strength=inputs.new_tensor([1. if han(c) else .28 for c in others]).view(-1,1,1,1)
                pred,_=net(inputs,cond,strength)
                raster=iter(pred[:,0].mul(255).round().byte().cpu().numpy())
            batches.extend(next(letters) if c in alphabet else universal[c].copy() if c in universal
                           else next(pen) if c in medians else next(raster) for c in group)
    except torch.cuda.OutOfMemoryError as err:
        raise RuntimeError("显存不足，请关闭其他占用显存的程序再试") from err
    if tiles_only:
        return batches
    if modern:
        return hand_layout.compose(lines,iter(batches),rng,style=_latin_style(net,mode))
    out=Image.new('L',dims)
    tiles=iter(batches)
    for row,line in enumerate(lines):
        x=24
        for c in line:
            if c.isspace():
                x+=54
                continue
            im=Image.fromarray(next(tiles))
            box=im.point(lambda n:255 if n>32 else 0).getbbox()
            if not box:
                raise ValueError(f"模型未能生成“{c}”")
            top=0 if han(c) else box[1]
            piece=im.crop((box[0],top,box[2],N if han(c) else box[3]))
            scale=rng.uniform(1.18,1.28) if han(c) else 1.28
            piece=piece.resize(tuple(max(1,round(m*scale)) for m in piece.size),Image.Resampling.LANCZOS)
            y=24+row*160+round(top*scale)+rng.randint(-3,3)
            out.paste(piece,(x,y))
            x+=piece.width+(rng.randint(11,18) if han(c) else 8)
    return ImageOps.expand(out.crop(out.getbbox()),18)
