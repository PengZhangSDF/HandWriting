# SPDX-License-Identifier: AGPL-3.0-only
"""Optional CUDA rasterizer for the studio's final-size pen paths and page masks."""
from functools import lru_cache
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image

from handwriting.assistant import ink_tools


@lru_cache(maxsize=1)
def _kernels(device):
    # The model environment pins PyTorch 2.9.1 with NVRTC. No build toolchain
    # or additional CUDA packages are needed on the user's machine.
    from torch.cuda._utils import _cuda_load_module, _nvrtc_compile
    source = Path(__file__).with_suffix('.cu').read_text(encoding='utf8')
    ptx = _nvrtc_compile(source, 'ink_preview', nvcc_options=['--fmad=false'])
    return _cuda_load_module(ptx, ['strokes', 'blur', 'reduce_ink', 'thickness'])


def _launch(kernel, size, *args):
    kernel(grid=((size+255)//256, 1, 1), block=(256, 1, 1), args=args)


def _draw(path, key, kernels):
    points, widths = path.scaled(*key)
    radius = max(float(np.abs(p).max()) + .5*float(w.max())
                 for p, w in zip(points, widths))
    if not math.isfinite(radius) or radius > 2048:
        raise ValueError("字幅过大，请检查字号")
    half = math.ceil(radius) + 5
    if half > 128:
        return path.print_mask(*key)
    return _raster(points, widths, 2*half, 6, kernels)


def _raster(points, widths, side, scale, kernels):
    import torch
    samples = np.empty((sum(map(len, points)), 4), dtype=np.float32)
    samples[:, :2] = np.concatenate(points)
    samples[:, 2] = np.concatenate(widths)
    samples[:, 3] = 1
    samples[np.cumsum(list(map(len, points)))-1, 3] = 0
    if not np.isfinite(samples).all() or np.min(samples[:, 2]) < 0:
        raise ValueError("无效的笔画坐标或宽度")

    n = side*scale
    data = torch.from_numpy(samples).cuda()
    canvas = torch.zeros(n*n, device='cuda', dtype=torch.int32)
    temp = torch.empty_like(canvas)
    result = torch.empty((side, side), device='cuda', dtype=torch.uint8)
    _launch(kernels['strokes'], len(data), data, len(data), canvas, n, scale)
    _launch(kernels['blur'], n*n, canvas, temp, n, scale)
    _launch(kernels['reduce_ink'], side*side, temp, result, side, scale)
    return result.cpu().numpy()


def _weight(mask, weight, kernels):
    import torch
    values = torch.from_numpy(np.array(mask)).cuda()
    result = torch.empty_like(values)
    _launch(kernels['thickness'], values.numel(), values, result,
            mask.width, mask.height, int(abs(weight)), abs(weight)%1, int(weight>0))
    return Image.fromarray(result.cpu().numpy())


_disabled = False


def kernels():
    if _disabled:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return _kernels(torch.cuda.current_device())
    except (RuntimeError, ImportError, OSError, AttributeError) as exc:
        disable(exc)
        return None


def disable(exc):
    global _disabled
    _disabled = True
    logging.getLogger(__name__).warning('GPU 笔画绘制不可用，改用原绘制方式。%s', exc)


class PrintPath:
    """Preserve the original path and its per-size mask cache."""
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def print_mask(self, scale, slant, zoom):
        key = scale, slant, zoom
        path = self.original
        if path.last is not None and path.last[0] == key:
            return path.last[1]
        ops = kernels()
        if ops is not None:
            try:
                out = _draw(path, key, ops)
                if out.shape[0] <= 256:
                    path.last = (key, out)
                return out
            except RuntimeError as exc:
                disable(exc)
        return path.print_mask(*key)


def model_mask(rows, render):
    points = [r[:,:2] for r in rows]
    widths = [r[:,2] for r in rows]
    # A clipped template needs the original reflected border. Keep doubles
    # on the original path too, to avoid changing any rounding decisions.
    if all(r.dtype == np.float32 and np.abs(r[:,:2]).max()+.5*r[:,2].max() < 47
           for r in rows):
        ops = kernels()
        if ops is not None:
            try:
                return _raster(points, widths, 96, 8, ops)
            except RuntimeError as exc:
                disable(exc)
    return render(points, widths, scale=8, softness=.16)


_original_weight = ink_tools.apply_weight


def apply_weight(mask, weight):
    if mask.mode == 'L' and 0 < abs(weight) <= 4 and 65536 <= mask.width*mask.height <= 32000000:
        ops = kernels()
        if ops is not None:
            try:
                return _weight(mask, weight, ops)
            except RuntimeError as exc:
                disable(exc)
    return _original_weight(mask, weight)
