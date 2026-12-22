# SPDX-License-Identifier: AGPL-3.0-only
"""Optional R4 operators in the isolated model process.

Loaded from a checked source buffer by ink_r4_worker. No compiler, model file
access, Python package search path changes, or CUDA runtime DLLs are required.
"""
import ctypes as ct
import zlib

import numpy as np
from lab import actions, echo, links, maps, nib_render3, utility


class DeviceError(RuntimeError):
    """A driver or acceleration failure. The host can replay on a fresh CPU."""


P, I, U, Z = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t
DevicePtr = ct.c_uint64


class Device:
    """Own the CUDA primary context for the lifetime of this private worker."""
    def __init__(self, compressed_ptx):
        # LOAD_LIBRARY_SEARCH_SYSTEM32. Never load a DLL from the working dir.
        self.lib = ct.WinDLL('nvcuda.dll', winmode=0x800)
        self.calls = {}
        self.buffers = {}
        self.functions = {}
        self.bytes = 0
        self.bind('cuGetErrorName', I, P)
        self.bind('cuInit', U)(0)
        gpu, major, minor = I(), I(), I()
        self.bind('cuDeviceGet', P, I)(ct.byref(gpu), 0)
        name = ct.create_string_buffer(256)
        self.bind('cuDeviceGetName', P, I, I)(name, len(name), gpu)
        self.name = name.value.decode('utf8', 'replace')
        self.bind('cuDeviceComputeCapability', P, P, I)(ct.byref(major), ct.byref(minor), gpu)
        if (major.value, minor.value) < (7, 5):
            raise DeviceError('CUDA 设备需要计算能力 7.5 或更高')
        self.context, self.module = P(), P()
        self.bind('cuDevicePrimaryCtxRetain', P, I)(ct.byref(self.context), gpu)
        self.set_current = self.bind('cuCtxSetCurrent', P)
        self.set_current(self.context)
        self.bind('cuModuleLoadData', P, P)(ct.byref(self.module), zlib.decompress(compressed_ptx))
        self.function = self.bind('cuModuleGetFunction', P, P, ct.c_char_p)
        self.allocate = self.bind('cuMemAlloc_v2', P, Z)
        self.free = self.bind('cuMemFree_v2', DevicePtr)
        self.fill = self.bind('cuMemsetD32_v2', DevicePtr, U, Z)
        self.upload = self.bind('cuMemcpyHtoD_v2', DevicePtr, P, Z)
        self.download = self.bind('cuMemcpyDtoH_v2', P, DevicePtr, Z)
        self.launch = self.bind('cuLaunchKernel', P, U, U, U, U, U, U, U, P, P, P)
        self.set_current(None)

    def bind(self, name, *types):
        func = getattr(self.lib, name)
        func.argtypes = types
        func.restype = I
        if name != 'cuGetErrorName':
            func.errcheck = self.check
        return func

    def check(self, status, func, args):
        if status:
            reason = ct.c_char_p()
            self.lib.cuGetErrorName(status, ct.byref(reason))
            code = reason.value.decode('ascii') if reason.value else str(status)
            raise DeviceError(f'{func.__name__} {code}')
        return status

    def buffer(self, slot, size):
        ptr, capacity = self.buffers.get(slot, (DevicePtr(), 0))
        if size <= 0:
            raise DeviceError('CUDA 缓冲区大小无效')
        if capacity < size:
            n = (size + 65535) & ~65535
            if self.bytes - capacity + n > 256 * 1024 * 1024:
                raise DeviceError('CUDA 工作区超过 256 MiB')
            if capacity:
                self.free(ptr)
            self.allocate(ct.byref(ptr), n)
            self.buffers[slot] = ptr, n
            self.bytes += n - capacity
        return ptr

    def put(self, slot, data):
        if not data.flags.c_contiguous:
            raise DeviceError('CUDA 输入必须连续')
        ptr = self.buffer(slot, data.nbytes)
        self.upload(ptr, data.ctypes.data, data.nbytes)
        return ptr

    def read(self, data, ptr):
        # Synchronous DtoH also propagates errors from preceding kernels.
        self.download(data.ctypes.data, ptr, data.nbytes)
        if data.dtype == np.float32 and not np.isfinite(data).all():
            raise DeviceError('CUDA 输出含有非有限数值')
        return data

    def run(self, name, grid, block, *values, shared=0):
        if name not in self.functions:
            f = P()
            self.function(ct.byref(f), self.module, name.encode('ascii'))
            self.functions[name] = f
        args = [v if isinstance(v, DevicePtr) else I(v) for v in values]
        params = (P * len(args))(*(ct.addressof(a) for a in args))
        self.launch(self.functions[name], grid, 1, 1, block, 1, 1, shared, None, params, None)
        self.calls[name] = self.calls.get(name, 0) + 1


def points(value):
    p = np.ascontiguousarray(value, dtype=np.float32)
    if p.ndim != 3 or p.shape[2] != 3 or not np.isfinite(p).all():
        raise ValueError('无效的轨迹')
    return p


class Operators:
    def __init__(self, ptx):
        self.gpu = Device(ptx)
        self.cpu_joins = maps.joins
        self.cpu_extra = utility.extra
        self.cpu_costs = echo.costs
        self.cpu_raster = nib_render3.raster
        self.cpu_readouts = utility.readouts
        self.cpu_segment = actions.segment
        self.filters = None

    def install(self):
        # Startup may have run on a loader thread. Contexts are thread local.
        self.gpu.set_current(self.gpu.context)
        maps.joins = utility.joins = links.joins = self.joins
        utility.extra = self.extra
        echo.costs = self.costs
        nib_render3.raster = self.raster
        utility.readouts = self.readouts
        actions.segment = self.segment

    def joins(self, a, q):
        p = points(a)
        sites = np.ascontiguousarray(q, dtype=np.float32)
        n, width = p.shape[:2]
        strokes, k, d = sites.shape
        if d != 4 or min(strokes, k) < 1:
            raise ValueError('无效的笔画探针')
        shared = strokes * k * 12
        if n < 8 or not width or shared > 48000:
            return self.cpu_joins(a, q)
        out = np.empty((n, strokes * 2 + max(0, strokes - 2)), np.float32)
        gpu = self.gpu
        result = gpu.buffer('out', out.nbytes)
        gpu.run('joins', n, 128, gpu.put('p', p), width, gpu.put('q', sites), strokes,
                k, result, shared=shared)
        gpu.read(out, result)
        uncertain = np.flatnonzero(out[:, -1])
        answer = out[:, :-1].copy()
        if len(uncertain):
            answer[uncertain] = self.cpu_joins(p[uncertain], sites)
        return answer

    def extra(self, a):
        p = points(a)
        n, width = p.shape[:2]
        if n < 8 or not 0 < width <= 3000:
            return self.cpu_extra(a)
        out = np.empty((n, 2313), np.float32)
        gpu = self.gpu
        result = gpu.buffer('out', out.nbytes)
        gpu.run('observations', n, 256, gpu.put('p', p), width, result, shared=width * 16)
        gpu.read(out, result)
        return out[:, :1152], out[:, 1152:2304], out[:, 2304:]

    def costs(self, paths, cuts, reference):
        intervals, index, examples, _ = reference
        p, refs = points(paths), points(examples)
        ranges = np.ascontiguousarray(cuts[:, intervals], dtype=np.int32)
        index = np.ascontiguousarray(index, dtype=np.int32)
        n, width = p.shape[:2]
        rows, columns = refs.shape[:2]
        spans = len(intervals)
        if (ranges.shape != (n, spans, 2) or index.shape != (rows,)
                or (index < 0).any() or (index >= spans).any()):
            raise ValueError('无效的参考区间')
        shared = (width + columns + 84) * 20
        count = n * spans + rows
        size = (n * spans * (width + 42) + rows * (columns + 42)) * 36
        if (min(n, width, columns, spans, rows) < 1 or n * rows < 48
                or shared > 48000 or size > (96 << 20)):
            return self.cpu_costs(paths, cuts, reference)
        gpu = self.gpu
        info = gpu.buffer('metadata', count * 24)
        entries = gpu.buffer('entries', size)
        out = np.empty((n, rows, 8), np.float32)
        result = gpu.buffer('out', out.nbytes)
        gpu.run('sections', (count + 63) // 64, 64, gpu.put('p', p), n, width,
                gpu.put('ranges', ranges), spans, gpu.put('refs', refs), rows, columns, info, entries)
        gpu.run('compare_sections', n * rows, 128, info, entries, gpu.put('index', index),
                n, spans, rows, width, columns, result, shared=shared)
        gpu.read(out, result)
        # Tiny rounding differences can select a different nearest direction.
        # Replay only ambiguous pairs with the package's own scalar operator.
        cost = out[:, :, :7].copy()
        ambiguous = out[:, :, 7]
        for r in np.flatnonzero(ambiguous.any(axis=0)):
            ids = np.flatnonzero(ambiguous[:, r])
            j = index[r]
            one = intervals[j:j+1], np.zeros(1, 'i'), refs[r:r+1], None
            cost[ids, r] = self.cpu_costs(p[ids], cuts[ids], one)[:, 0]
        return cost

    def raster(self, paths, size=192):
        if type(size) is not int or size != 384 or any(
                v.dtype != np.float32 or len(v) > 2048 for v in paths):
            return self.cpu_raster(paths, size)
        nib_render3._check(paths)
        offsets = np.cumsum([0] + [len(v) for v in paths], dtype=np.int32)
        data = np.ascontiguousarray(np.concatenate(paths))
        gpu = self.gpu
        source = gpu.put('p', data)
        indices = gpu.buffer('path_indices', len(data) * 4)
        count = size * size
        mask = gpu.buffer('mask', count * 4)
        gray = gpu.buffer('out', count)
        gpu.fill(mask, 0, count)
        gpu.run('simplify', len(paths), 64, source, gpu.put('q', offsets), indices)
        gpu.run('raster', len(data), 128, source, indices, mask, size)
        gpu.run('coverage', (count + 255) // 256, 256, mask, count, gray)
        return gpu.read(np.empty((size, size), np.uint8), gray)

    def readouts(self, p, canonical, ink=None):
        if len(p) < 8:
            return self.cpu_readouts(p, canonical, ink)
        gpu = self.gpu
        if self.filters is None:
            kernels = [maps.K(s) for s in (.49, 1.16, 1.09, .78, .85, .61, 1.12)]
            self.filters = gpu.put('filters', np.stack(kernels))
        if ink is None:
            ink = maps.fields(p)
        if ink.shape != (len(p), 16, 24, 24) or ink.dtype != np.float32:
            return self.cpu_readouts(p, canonical, ink)
        values = np.empty((len(p), 2448), np.float32)
        response = gpu.buffer('spatial', values.nbytes)
        gpu.run('readout_blur', len(p) * 17, 192, gpu.put('ink', np.ascontiguousarray(ink)),
                self.filters, response)
        gpu.read(values, response)
        contact = self.joins(p, canonical)
        mass, dist, feat = self.extra(p)
        k = len(canonical)

        def unit(a, b):
            return utility.normalized(values[:, a:b])

        return dict(
            detail=unit(0,576), form=unit(576,1152), motion=unit(1152,1440),
            tips=mass, nearby=dist, count=utility.cdf(feat[:,0],.5,30.5,1.),
            size=utility.cdf(feat[:,1:3],0,72,2.), angle=utility.cdf(feat[:,3:5],-25,25,2.),
            join=utility.cdf(contact[:,k:2*k-1],0.,1.,.05), overview=contact, body=feat,
            timing=unit(1440,1728), corner=unit(1728,1872), pencil=unit(1872,2160),
            text=unit(2160,2448))

    def segment(self, paths, guides, phase=None):
        p = points(paths)
        q = np.ascontiguousarray(guides, dtype=np.float32)
        m, width = p.shape[:2]
        strokes, k, d = q.shape
        shared = (width + 1) * (16 + strokes * 2)
        if m < 16 or shared > 48000 or not 1 <= strokes <= 64 or not width or not k:
            return self.cpu_segment(paths, guides, phase)
        ph = np.ascontiguousarray(actions.layout(guides) if phase is None else phase, dtype=np.float32)
        if d != 4 or ph.shape != (strokes+1,) or not np.isfinite(q).all() or not np.isfinite(ph).all():
            raise ValueError('分笔参数无效')
        cuts = np.empty((m, strokes+1), np.int32)
        result = np.empty((m, strokes, 40), np.float32)
        gpu = self.gpu
        where = gpu.buffer('cuts', cuts.nbytes)
        out = gpu.buffer('out', result.nbytes)
        gpu.run('segment', m, 128, gpu.put('p', p), width, gpu.put('q', q), strokes, k,
                gpu.put('phase', ph), where, out, shared=shared)
        gpu.read(cuts, where)
        gpu.read(result, out)
        uncertain = np.flatnonzero(cuts[:, 0] < 0)
        if len(uncertain):
            cuts[uncertain], result[uncertain] = self.cpu_segment(p[uncertain], q, ph)
        if np.any(cuts < 0) or np.any(cuts > width) or np.any(np.diff(cuts) < 0):
            raise DeviceError('CUDA 分笔位置异常')
        return cuts, result
