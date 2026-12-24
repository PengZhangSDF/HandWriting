# SPDX-License-Identifier: AGPL-3.0-only
"""Image-only inference for glyph extension. No per-character parameters or lookup."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import threading

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from handwriting.model_catalog import EXTENSION
from .anchor import Anchor
from .content import MODEL
from .features import Encoder
from .flow import Flow, sample
from .pen import Pen
from .stylus import Stylus

VERSION = 'ink-extension/1'
_lock = threading.RLock()


@dataclass(frozen=True)
class Config:
    steps: int = 9
    start: float = .335
    noise: float = .79
    amount: float = 1.
    detail: float = .69
    guidance: float = 1.
    style: float = 1.
    sharpness: float = 1.6
    width: float = .96
    variant: int = 0
    order: int = 2
    texture: float = 0.
    slant: float = 0.
    protect: float = 0.
    crowd: float = 0.
    side: int = 48
    adaptive: bool = False
    rewrite: float = 0.
    hybrid: bool = False
    anchor_width: float = 1.
    constraint: float = 0.
    resilience: float = 0.
    fine_grid: bool = False

    def __post_init__(self):
        if (not 1<=self.steps<=64 or not 0<=self.start<=1. or not 0.<=self.noise<=2.
                or not .25<=self.amount<=1.5 or not .0<=self.detail<=1.5
                or not .0<=self.guidance<=3. or not 0.<=self.style<=2.5
                or not .55<=self.sharpness<=3. or not .7<=self.width<=1.1
                or self.order not in (1,2) or not 0.<=self.texture<=1.5
                or not 0.<=self.slant<=1.8 or not 0.<=self.protect<=1. or not 0.<=self.crowd<=1.
                or not 0.<=self.rewrite<=1. or self.side not in (40,48,56,64,72,80,88,96)
                or not 0.<=self.anchor_width<=1.5 or not 0.<=self.constraint<=1.
                or not 0.<=self.resilience<=1. or (self.fine_grid and not self.rewrite)):
            raise ValueError('字扩展参数超出范围')


@dataclass(frozen=True)
class Hand:
    vector: torch.Tensor
    pressure: tuple[float,float]
    count: int
    angles: tuple[float,float] = (0.,0.)


def load_weights(blob,device='cpu'):
    """Only load the tensor dictionary of a checked deployment package."""
    return torch.load(BytesIO(blob),weights_only=True,map_location=device)


@contextmanager
def compute(device):
    """Keep small CPU convolutions efficient and restore the caller's thread setting."""
    with _lock:
        if torch.device(device).type=='cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('当前环境不支持 CUDA 字扩展')
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                yield
            return
        original = torch.get_num_threads()
        try:
            if original>4:
                torch.set_num_threads(3)
            yield
        finally:
            if original>4:
                torch.set_num_threads(original)


def as_tensor(a,device):
    return torch.tensor(a,device=device).float()[:,None]/255.


def noises(content,variant=0,side=48):
    """One repeatable draw per content image. No dependence on label, user or batch."""
    key = b'ink-extension/1:'+str(variant).encode('ascii')
    return np.stack([np.random.default_rng(int.from_bytes(sha256(key+im.tobytes()).digest()[:8],'little'))
                     .standard_normal((1,side,side),dtype=np.float32) for im in content])


def fit_ink(img,extent=75.0,skew=(0.,0.)):
    """Return a 384px positive mask, centered in the same 96-unit em as R4."""
    if img.ndim!=2 or img.dtype!=np.uint8:
        raise ValueError('扩展字图格式错误')
    # Isolated subpixel specks must not determine the character's size.
    a = img.copy()
    count,labels,stats,_ = cv2.connectedComponentsWithStats((a>55).astype('u1'),connectivity=8)
    valid = stats[:,cv2.CC_STAT_AREA]>=max(4,round(img.size*.00016))
    valid[0] = False
    keep = valid[labels].astype('u1')
    x,y,w,h = cv2.boundingRect(keep)
    if not max(w,h) or not np.count_nonzero(keep)>img.size*.002:
        raise ValueError('扩展结果为空，请检查输入的单字图')
    a[cv2.dilate(keep,np.ones((5,5),'u1'))==0] = 0
    shear = np.array([[1.,-skew[1]],[skew[0],1.]])
    hull = cv2.convexHull(cv2.findNonZero(keep))[:,0]
    xy = hull@shear.T
    factor = 4.*extent/(np.ptp(xy,axis=0).max()+1.)
    origin = 191.5-factor*(xy.max(0)+xy.min(0))*.5
    matrix = np.float32(np.column_stack((factor*shear,origin)))
    return cv2.warpAffine(a,matrix,(384,384),flags=cv2.INTER_CUBIC)


class Engine:
    def __init__(self,params,device='cpu'):
        self.device = torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('当前环境不支持 CUDA 字扩展')
        if not isinstance(params,dict) or params.get('schema')!=VERSION:
            raise ValueError('字扩展权重版本不匹配')
        self.config = Config(**params['config'])
        if ((self.config.rewrite and 'stylus' not in params) or
                (self.config.start!=1. and 'flow' not in params)):
            raise ValueError('字扩展缺少重绘或扩散网络')
        with torch.random.fork_rng(devices=[]):
            self.features = Encoder(style_only=params.get('style_only',False))
            self.anchor = Anchor()
            self.flow = Flow(params['flow_width']) if 'flow' in params else None
            self.stylus = Stylus(params['stylus_width']) if 'stylus' in params else None
            self.pen = Pen(params['pen_width'])
        for name in ('features','anchor','flow','stylus','pen'):
            model = getattr(self,name)
            if model is None:
                continue
            model.load_state_dict(params[name],strict=True)
            model.requires_grad_(False).eval()
            model.to(device=self.device,memory_format=torch.channels_last)

    @classmethod
    def open(cls,folder=MODEL,device='cpu'):
        folder = Path(folder)
        raw = (folder/'model.json').read_bytes()
        if sha256(raw).hexdigest()!=EXTENSION['model.json']:
            raise ValueError('字扩展配置校验失败，请恢复模型目录')
        meta = json.loads(raw)
        blob = (folder/'weights.pt').read_bytes()
        if (not isinstance(meta,dict) or meta.get('schema')!=VERSION
                or sha256(blob).hexdigest()!=meta.get('sha256')):
            raise ValueError('字扩展权重校验失败，请恢复模型目录')
        with compute(device):
            model = cls(load_weights(blob),device=device)
            if Config(**meta['config'])!=model.config:
                raise ValueError('字扩展配置和权重不匹配')
            return model

    @torch.inference_mode()
    def describe(self,reference):
        masks = np.asarray(reference.masks)
        if masks.ndim!=3 or masks.shape[1:]!=(48,48) or masks.dtype!=np.uint8 or not len(masks):
            raise ValueError('需要至少一张有效参考字图')
        with compute(self.device):
            z = self.features.summarize(as_tensor(masks,self.device))
        from .reference import angles
        return Hand(z,reference.pressure,len(masks),angles(masks))

    def layout(self,src,z,config,rand=None):
        jitter = None
        if config.texture and rand is not None:
            # Two independent slow variations in stroke placement. These are
            # added before generation so the pen can still predict smooth tips.
            a = F.pixel_unshuffle(rand,2)[:,:2]
            jitter = (F.avg_pool2d(a,4,4)*3.1+F.avg_pool2d(a,2,4)*.45)*config.texture
            jitter = F.interpolate(jitter,size=(96,96),mode='bicubic',align_corners=False)*.025
        return self.anchor(src,z,amount=config.amount,detail=config.detail,jitter=jitter,
                           side=config.side,ink_adjust=config.anchor_width)[0]

    @staticmethod
    def guide(placed,sketch,strength):
        """Follow the fold of an inferred stroke while retaining its fine structure."""
        size = placed.shape[-1]
        yy,xx = torch.meshgrid(*[torch.linspace(-1.,1.,size,device=placed.device)]*2,indexing='ij')
        grid = torch.stack([xx,yy],0)[None]
        shift = torch.zeros_like(grid).expand(len(placed),-1,-1,-1)
        def pool(x,k):
            return F.avg_pool2d(x,k,1,k//2)
        def warp(u):
            return F.grid_sample(placed,(grid+u*2./(size-1)).permute(0,2,3,1),mode='bicubic',align_corners=True)
        for step in range(3):
            ink = placed if step==0 else warp(shift)
            mix = .72*ink+.28*sketch
            edge = torch.cat((mix.roll(-1,-1)-mix.roll(1,-1),mix.roll(-1,-2)-mix.roll(1,-2)),1)*.5
            gain = edge*(sketch-ink)
            weight = edge.square().sum(1,keepdim=True)
            offset = pool(gain,5)/(pool(weight,5)+.01)
            shift = pool(shift+offset*1.1,3).clamp(-1.6,1.6)
        target = warp(shift).clamp(0.,1.)
        # Negative space often carries the distinction between related radicals.
        return torch.lerp(sketch,target,strength)

    def draw(self,src,z,rand,config):
        x = (F.avg_pool2d(src,2) if config.side==48 else
             F.interpolate(src,size=(config.side,config.side),mode='bilinear',antialias=True,align_corners=False))
        z = z*config.style
        warm = self.layout(src,z,config,rand)
        structure = warm
        if config.rewrite:
            sketch = self.stylus(x,warm,z,rand*config.noise).sigmoid()
            if config.constraint:
                sketch = self.guide(warm,sketch,config.constraint)
            warm = torch.lerp(warm,sketch,config.rewrite)
        if config.start==1.:
            return warm
        y = sample(self.flow,x,z,rand*config.noise,steps=config.steps,guidance=config.guidance,
                   start=config.start,warm=warm,order=config.order)
        if config.protect:
            # Keep fine parts that diverged from the personalized starting mask.
            diff = warm-y
            error = F.avg_pool2d(diff,3,1,1)
            weight = (error.abs()*3.6).clamp(0.,1.)*config.protect
            y = y+weight*diff
        if config.resilience:
            # Restore small missing marks, e.g. a dot near a descending stroke.
            coverage = F.avg_pool2d(y,3,1,1)
            keep = ((.31-coverage)*4.).clamp(0.,1.)
            y = y+config.resilience*keep*(structure-y).clamp_min(0.)
        return y

    def impression(self,ink,pressure,config):
        return self.pen.render(ink,pressure,config.sharpness)

    @staticmethod
    def widths(ink,params,cfg):
        if cfg.crowd:
            dense = (ink.mean((1,2,3))-.092).clamp(0.,.13)
            params[:,2] = (cfg.width-dense*1.45*cfg.crowd).clamp(.74,1.075)
        return params

    @staticmethod
    def resolution(length,cfg):
        """Reduce local movement and increase spatial resolution for dense characters."""
        if length>=620:
            return replace(cfg,side=88,start=.53,detail=.23,texture=.24,width=1.065,noise=.72,
                           rewrite=.4,constraint=.86)
        if length>=500:
            return replace(cfg,side=72,detail=.32,texture=.37,width=1.07,noise=.75,
                           rewrite=.615,constraint=.86)
        if length>=395:
            return replace(cfg,side=64,detail=cfg.detail*.77,texture=.395,width=1.055,
                           noise=.73,rewrite=cfg.rewrite*.82)
        if length>=310:
            return replace(cfg,side=56,detail=cfg.detail*.93,texture=.28,width=1.005,
                           noise=.72,rewrite=cfg.rewrite*.95)
        # A sparse glyph can still have a small enclosed part. The 48px grid
        # can drop an entire side of the enclosure, especially on thin scans.
        return replace(cfg,side=56,detail=.615,texture=.25,width=.995,noise=.72,
                       rewrite=cfg.rewrite*.95,constraint=.91,anchor_width=.27,start=.6)

    @staticmethod
    def buckets(masks,cfg):
        if not cfg.adaptive:
            return [(np.arange(len(masks)),cfg)]
        # Measure total edge length from the pixels. Complex layouts receive
        # a finer denoising grid and stronger constraints on narrow gaps.
        result = {}
        for i,a in enumerate(masks):
            contours = cv2.findContours((a>108).astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
            length = sum(cv2.arcLength(c,True) for c in contours)/2.
            if cfg.fine_grid:
                result.setdefault(Engine.resolution(length,cfg),[]).append(i)
                continue
            if length>=620:
                sub = replace(cfg,side=88,start=.54,detail=.23,texture=.24,width=1.065,noise=.72)
            elif length>=510:
                sub = replace(cfg,side=64,start=.49,detail=.36,texture=.43,width=1.045,noise=.81)
            elif length>=380:
                sub = replace(cfg,side=56,start=.456,detail=.455,texture=.58,width=1.015,noise=.82)
            else:
                sub = cfg
            if cfg.rewrite:
                weight = cfg.rewrite*{48:1.,56:.86,64:.62,88:.38}[sub.side]
                sub = replace(sub,rewrite=weight,start=cfg.start if not cfg.hybrid else sub.start)
            result.setdefault(sub,[]).append(i)
        return [(np.array(indices),config) for config,indices in result.items()]

    @torch.inference_mode()
    def predict(self,masks,hand,config=None,batch=None):
        """Receive normalized positive content masks only. No target codepoint."""
        cfg = config or self.config
        masks = np.asarray(masks)
        if (masks.ndim!=3 or masks.shape[1:]!=(96,96) or masks.dtype!=np.uint8 or len(masks)<1
                or not (masks.max((1,2))>64).all()):
            raise ValueError('请提供 96 × 96 的非空单字结构图，黑底白字')
        batch = batch or (32 if self.device.type=='cuda' else 12)
        if not 1<=batch<=128:
            raise ValueError('字扩展批量大小无效')
        tiles = np.empty((len(masks),384,384),'u1')
        with compute(self.device):
            for indices,sub in self.buckets(masks,cfg):
                for i in range(0,len(indices),batch):
                    idx = indices[i:i+batch]
                    a = masks[idx]
                    src = as_tensor(a,self.device)
                    rand = torch.from_numpy(noises(a,sub.variant,sub.side)).to(self.device)
                    z = hand.vector.expand(len(a),-1)
                    ink = self.draw(src,z,rand,sub)
                    p = src.new_tensor([*hand.pressure,sub.width])[None].expand(len(a),-1).clone()
                    output = self.impression(ink,self.widths(ink,p,sub),sub)
                    raw = output[:,0].mul(255.).round().clamp(0.,255.).byte().cpu().numpy()
                    skew = tuple(v*sub.slant for v in hand.angles)
                    tiles[idx] = np.stack([fit_ink(m,skew=skew) for m in raw])
        return tiles
