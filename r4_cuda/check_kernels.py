# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check the R4 CUDA operators against the packaged CPU DLLs.

Run from the project root with the isolated R4 interpreter (see README.md).
The cases are generated numerically. No handwriting files or profiles are read.
"""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.executable).resolve().parents[1]
if (not sys.flags.isolated or not sys.flags.dont_write_bytecode
        or ROOT.parent != HERE.parent / 'shared_models'
        or ROOT.name not in ('IM-S1-R4', 'IM-S1-R4-Mini')):
    raise SystemExit(r'请使用 .\shared_models\IM-S1-R4\runtime\python.exe -B -I r4_cuda\check_kernels.py')

import numpy as np
from lab import maps, utility


def load():
    worker = (HERE.parent / 'handwriting/render/ink_r4_worker.py').read_text('utf8')
    code = (HERE / 'backend.py').read_bytes().replace(b'\r\n', b'\n')
    binary = (HERE / 'kernels.ptx.zlib').read_bytes()
    for source in (code, binary):
        if sha256(source).hexdigest() not in worker:
            raise ValueError('GPU 组件校验失败')
    namespace = dict(__name__='r4_cuda_check')
    exec(compile(code, '<R4 CUDA>', 'exec'), namespace)
    return namespace['Operators'](binary)


def patterns(rng, n, width):
    """Include empty/padded candidates, points, exact straight lines and repeats."""
    p = np.zeros((n, width, 3), 'f')
    for path in p:
        length = max(1, int(rng.integers(width//2, width+1)))
        xy = rng.standard_normal((length, 2)).cumsum(0)
        xy -= np.mean(xy, axis=0)
        path[:length, :2] = xy * (35/max(1, np.abs(xy).max()))
        path[:length, 2] = np.where(rng.random(length) < .11, -1, 1)
        path[length-1, 2] = -1
    p[0] = 0
    p[1, :, 2] = -1
    p[2, :, 2] = 1
    p[2, -1, 2] = -1
    p[2, :, :2] = np.linspace([-30, -28], [30, 32], width)
    if width > 4 and n >= 4:
        p[3, 1:4] = p[3, 0]
    return p


def compare(a, b, label, atol=0., rtol=0.):
    # The sealed runtime omits NumPy's development-only test modules.
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(f'{label} type or shape differs')
    if not np.allclose(a, b, rtol=rtol, atol=atol):
        delta = np.abs(a.astype(np.float64) - b)
        raise AssertionError(f'{label} max error {delta.max()}')


def check(ops, seed, batches):
    rng = np.random.default_rng(seed)
    for turn in range(batches):
        width = int(rng.choice([1, 2, 12, 56, 99, 100, 101, 180, 233]))
        strokes = int(rng.integers(1, 24))
        q = rng.normal(size=(strokes, 12, 4)).astype('f')
        q[:, :, :2] *= 13.
        q[:, :, 2:] /= np.maximum(.01, np.linalg.norm(q[:, :, 2:], axis=2, keepdims=True))
        p = patterns(rng, 128, width)
        cuts, x = ops.cpu_segment(p, q)
        other, y = ops.segment(p, q)
        compare(other, cuts, 'partition')
        compare(y, x, 'features', atol=.001)
        sites = q[:, 2:-2]
        compare(ops.joins(p, sites), ops.cpu_joins(p, sites), 'joins', atol=2.e-5)
        if turn % 4 == 0 and strokes > 2:
            rows = min(8, strokes)
            examples = patterns(rng, rows, 20)
            spans = np.int32([(i, i+2) for i in range(strokes-1)])
            ids = rng.integers(len(spans), size=rows, dtype=np.int32)
            ref = spans, ids, examples, None
            compare(ops.costs(p, cuts, ref), ops.cpu_costs(p, cuts, ref), 'echo', atol=3.e-5)
        if turn % 20 == 0:
            # The original module globals are still bound to CPU operators.
            fields = maps.fields(p)
            cpu = utility.readouts(p, sites, fields)
            gpu = ops.readouts(p, sites, fields)
            for name in cpu:
                compare(gpu[name], cpu[name], name, rtol=1.e-5, atol=.001)
    for turn in range(140):
        paths = []
        for n in (1, 2, 3, 12, 45, 95):
            xy = rng.normal(size=(n, 2)).cumsum(0)
            xy -= xy.mean(0)
            xy *= 35/max(1, abs(xy).max())
            path = np.c_[xy, rng.uniform(0, 1, n), rng.uniform(1., 5., n)].astype('f')
            if turn % 2 == 0:
                path[-1, :2] = path[0, :2]
            if turn % 3 == 0:
                path[:, 3] = 3.
            paths.append(path)
        compare(ops.raster(paths, 384), ops.cpu_raster(paths, 384), 'raster')
    print('Passed', seed, batches * 128, 'candidate paths and 140 glyph rasters')


if __name__ == '__main__':
    operations = load()
    operations.gpu.set_current(operations.gpu.context)
    print(operations.gpu.name)
    check(operations, 20261222, 80)
    check(operations, 2755070, 480)
    print('CUDA kernels', operations.gpu.calls)
