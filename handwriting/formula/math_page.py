# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate a shared formula style from an unlabelled page, entirely in memory.

No OCR, profile lookup or character copying. The network input is a set of
aggregate ink measurements. A connected component need not be a whole glyph.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image, ImageOps

from handwriting.formula.math_ink import Pen
from handwriting.formula import math_transfer

PAGE_MODEL = math_transfer.WEIGHTS.with_name('page.npz')
MAX_EDGE = 2200
MIN_PIECES = 5


@dataclass(frozen=True)
class PageFeatures:
    components: int
    angle: float
    values: tuple


def decode(path):
    with Image.open(path) as src:
        if src.width*src.height > 48_000_000:
            raise ValueError('参考图片过大，请缩小至 4800 万像素以内')
        # Downsample JPEGs early and honour camera orientation.
        src.draft('RGB', (MAX_EDGE, MAX_EDGE))
        im = ImageOps.exif_transpose(src)
        im.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        if 'A' in im.getbands() or 'transparency' in im.info:
            rgba = im.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, 'white')
            bg.alpha_composite(rgba)
            im = bg
        return np.asarray(im.convert('L'))


def ink_layer(gray):
    """Local contrast normalisation and limited deskew using notebook rules."""
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 32 or gray.size > 48_000_000:
        raise ValueError('请使用清晰的二维灰度手稿图')
    if max(gray.shape) > MAX_EDGE:
        k = MAX_EDGE / max(gray.shape)
        gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    if min(h, w) < 32:
        raise ValueError('图片过窄，请保留几行完整笔迹')
    if np.median(gray[::5, ::5]) < 115:
        gray = 255-gray
    small = cv2.resize(gray, (max(8, w//9), max(8, h//9)), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.7), (w, h))
    diff = cv2.subtract(bg, gray)
    hist = np.bincount(diff.ravel(), minlength=256).cumsum()
    peak = np.searchsorted(hist, .9985*diff.size)
    if peak < 22:
        raise ValueError('手稿墨迹太淡或空白，请换用对比度更高的图片')
    # A long, light rule should not connect an entire row into a single
    # component. Only deskew when several long, parallel segments agree.
    angle = 0.
    if w >= 460:
        low = np.uint8(diff > max(13, peak*.16))
        lines = cv2.HoughLinesP(low, 1, np.pi/360, int(.17*w),
                                minLineLength=.38*w, maxLineGap=max(5, int(.015*w)))
        if lines is not None:
            x, y, u, v = lines[:, 0].T
            slopes = np.degrees(np.arctan2(v-y, u-x))
            keep = (np.abs(slopes) < 9.) & (u-x > .38*w)
            if keep.sum() >= 3 and np.ptp((y+v)[keep]) > .12*h:
                tilt = np.median(slopes[keep])
                if np.median(np.abs(slopes[keep]-tilt)) < 1.8:
                    angle = float(tilt)
    if abs(angle) >= .15:
        rot = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.)
        diff = cv2.warpAffine(diff, rot, (w, h))
    binary = np.uint8(diff > max(16, .37*peak))
    if binary.mean() > .33:
        raise ValueError('图片背景过于复杂，请裁出一块书写区域')
    for dims in ((1, max(120, w//4)), (max(200, h//2), 1)):
        if dims[0] > h or dims[1] > w:
            continue
        bars = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones(dims, np.uint8))
        binary[bars > 0] = 0
    return binary, angle


def component_features(mask):
    """Intensity-independent features in a common coordinate system."""
    h, w = mask.shape
    k = 44/max(h, w)
    pad = np.float32([[k, 0, 25.5-k*(w-1)/2], [0, k, 25.5-k*(h-1)/2]])
    a = cv2.warpAffine(np.float32(mask), pad, (52, 52))
    mom = cv2.moments(a)
    varx, vary = mom['mu20'], mom['mu02']
    if min(varx, vary) < 1:
        return None
    values = [np.log(w/h), np.log(a.sum()+1), .5*np.log(varx/vary),
              mom['mu11']/np.sqrt(varx*vary), mask.mean()]
    # Angle measurements emphasise long edges. Density and perimeter are
    # separate features, since a heavy pen and a complex Han character can
    # have similar total ink.
    for sigma in (.72, 1.8):
        soft = cv2.GaussianBlur(a, (0, 0), sigma)
        dx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=.125)
        dy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=.125)
        energy = dx*dx+dy*dy
        values.append(float(2*a.sum()/max(.01, np.sqrt(energy).sum())/44))
        for u, v in ((dx, dy), (dy, -dx)):
            u2 = u*u
            direction = u2/(energy+1e-7)
            weights = direction**5
            denom = np.sum(weights*u2)+1e-5
            values.extend((float(np.sum(weights*u*v)/denom), float(denom/(energy.sum()+1e-5))))
    return values


def measure(gray):
    mask, angle = ink_layer(gray)
    h, w = mask.shape
    num, regions, boxes, _ = cv2.connectedComponentsWithStats(mask)
    if num > min(65000, 300+mask.size//36):
        raise ValueError('图片噪点过多，请裁出一块清晰的书写区域')
    x, y, bw, bh, area = boxes.T
    size = np.maximum(bw, bh)
    density = area/np.maximum(1, bw*bh)
    valid = ((x > 0) & (y > 0) & (x+bw < w) & (y+bh < h) &
             (bh >= 9) & (bw >= 3) & (area >= 20) & (bw < 2.45*bh) &
             (bw > .095*bh) & (density >= .038) & (density <= .83) &
             (size < .53*max(w, h)))
    idx = np.flatnonzero(valid)
    if len(idx):
        order = idx[np.argsort(bh[idx])]
        cumulative = np.cumsum(np.sqrt(area[order]))
        typical = bh[order[np.searchsorted(cumulative, cumulative[-1]*.6)]]
        idx = idx[(bh[idx] >= .46*typical) & (bh[idx] < 1.85*typical)]
        if len(idx) > 176:
            idx = idx[np.linspace(0, len(idx)-1, 176).round().astype(int)]
    measurements = []
    for i in idx:
        left, top, width, height, _ = boxes[i]
        part = regions[top:top+height, left:left+width] == i
        d = component_features(part)
        if d is not None:
            measurements.append(d)
    n = len(measurements)
    if n < MIN_PIECES:
        raise ValueError('没有足够的清晰笔迹，请选含多处独立笔画的文字或手稿')
    rows = np.array(measurements)
    q = np.quantile(rows, (.15, .35, .50, .65, .85), axis=0)
    # Winsorise before estimating the mean so ruled paper, dots and small
    # detached radicals cannot dominate the statistics of a page.
    central = np.clip(rows, q[0], q[-1])
    summary = np.r_[central.mean(0), central.std(0), q.ravel(), np.log(n)]
    if not np.isfinite(summary).all():
        raise ValueError('参考笔迹数据异常')
    return PageFeatures(n, angle, tuple(map(float, summary)))


@lru_cache(2)
def parameters(stamp, transfer_stamp):
    with np.load(PAGE_MODEL, allow_pickle=False) as data:
        if int(data['version']) != 1:
            raise ValueError('整页参考模型版本不兼容')
        if str(data['transfer']) != sha256(math_transfer.WEIGHTS.read_bytes()).hexdigest():
            raise ValueError('整页参考模型与共享字形模型不匹配')
        weights = dict(data)
    shapes = dict(mean=(106,), scale=(106,), coef=(106, 12), bias=(12,))
    if 'blend' in weights or 'mlp0' in weights:
        shapes.update(mlp0=(4, 64, 106), mlp1=(4, 64), mlp2=(4, 12, 64), mlp3=(4, 12))
        if 'blend' not in weights or not 0 <= float(weights['blend']) <= 1:
            raise ValueError('整页参考模型的混合参数无效')
    if (any(k not in weights or weights[k].shape != shape or not np.isfinite(weights[k]).all()
            for k, shape in shapes.items()) or not np.all(weights['scale'] > 0)):
        raise ValueError('整页参考模型参数不完整')
    return weights


def project(z, weights):
    guess = z@weights['coef']+weights['bias']
    if 'blend' in weights:
        # Match the trained SiLU layers without importing torch at inference.
        h = np.einsum('rki,i->rk', weights['mlp0'], z) + weights['mlp1']
        h = h/(1+np.exp(np.clip(-h, -60, 60)))
        net = np.einsum('rck,rk->rc', weights['mlp2'], h)+weights['mlp3']
        guess = guess + float(weights['blend'])*(net.mean(0)-guess)
    return guess


def estimate(ref, weights):
    x = np.asarray(ref.values)
    if ref.components < MIN_PIECES or x.shape != weights['mean'].shape or not np.isfinite(x).all():
        raise ValueError('整页参考特征无效')
    z = np.clip((x-weights['mean'])/weights['scale'], -3, 3)
    guess = project(z, weights)
    if not np.isfinite(guess).all():
        raise ValueError('无法估计手稿风格')
    # An unlabelled line has less evidence than a page. Revert gently to
    # the training population when the measured components are very few.
    return np.clip(guess, -2.35, 2.35)*min(1., (ref.components/18)**.5)


def writer(ref, seed=42, *, page_model=None, model=None):
    if model is None and not math_transfer.WEIGHTS.is_file():
        raise ValueError('未安装 MathWriting 公式迁移模型')
    if page_model is None:
        if not PAGE_MODEL.is_file():
            raise ValueError('未安装整页公式参考模型')
        page_model = parameters(PAGE_MODEL.stat().st_mtime_ns, math_transfer.WEIGHTS.stat().st_mtime_ns)
    if model is None:
        model = math_transfer.parameters(math_transfer.WEIGHTS.stat().st_mtime_ns)
    vec = estimate(ref, page_model)
    # The estimator predicts normalised style coordinates, not fabricated
    # reference letters. Set only the two modality indicators to "present".
    mean, scale = np.asarray(model['mean']), np.asarray(model['scale'])
    x = np.zeros(15)
    x[[0, 7]] = (1-mean[[0, 7]])/scale[[0, 7]]
    x[1:7], x[8:14] = vec[:6], vec[6:]
    return math_transfer.apply_vector(Pen(seed), x, model)
