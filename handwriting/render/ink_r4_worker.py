# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only IM-S1-R4 worker. The host passes glyph content over anonymous pipes."""
from collections import OrderedDict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import io
import json
import os
import struct
import sys

ROOT = Path(sys.executable).resolve().parents[1]
VERSION = 'fa0731626eae22aaf335e55b35b76e8b7d480be3012a23d87167f3e11df4246f'
MINI = ROOT.name == 'IM-S1-R4-Mini'
PACKAGES = {'IM-S1-R4': (VERSION, 14060),
            'IM-S1-R4-Mini': ('34b5672fefa8675e8fad80cf3e8c7d17f3d0eaffcb6d1d2463c19551613841b1', 437)}
if (not sys.flags.isolated or not sys.flags.dont_write_bytecode or ROOT.name not in PACKAGES
        or ROOT != Path.cwd() or any(not Path(p).resolve().is_relative_to(ROOT) for p in sys.path)):
    raise RuntimeError('请使用墨忆 R4 独立运行环境')
manifest = (ROOT/'files.json').read_bytes()
signature, file_count = PACKAGES[ROOT.name]
if sha256(manifest).hexdigest() != signature:
    raise ValueError('墨忆 R4 文件清单不匹配')
release = json.loads(manifest)
FILES = release['files']
if release['version'] != ROOT.name or len(FILES) != file_count:
    raise ValueError('墨忆 R4 文件数或版本不匹配')
ALLOWED = {os.path.normcase(str(ROOT / n)):n for n in FILES
           if n.startswith(('lab/', 'runtime/', 'models/'))}
OPENED = set()

# Read just the two pinned application resources before closing the worker's
# file boundary. Neither a package search path nor a caller path is accepted.
CUDA = sys.argv[1:] == ['--cuda']
GPU_CODE = 'e76c56898922f163125167275df8d77cf05b7cdcb025df48e594c4402fb62a1a'
GPU_PTX = '685d74170bed4b73cf8e3daabcf3c68115b97c6d40b842008b0bb2f4b4020cbd'


def resource(name, digest):
    path = ROOT.parents[1] / 'r4_cuda' / name
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError('GPU 组件缺失或路径无效 ' + name)
    data = path.read_bytes()
    if name.endswith('.py'):
        data = data.replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != digest:
        raise ValueError('GPU 组件校验失败 ' + name)
    return data


if CUDA:
    try:
        gpu_source = resource('backend.py', GPU_CODE)
        gpu_binary = resource('kernels.ptx.zlib', GPU_PTX)
        gpu_issue = ''
    except (OSError, ValueError) as exc:
        gpu_issue = str(exc)[:200]


def check_file(filename):
    path = os.path.normcase(os.path.abspath(os.fsdecode(filename)))
    name = ALLOWED.get(path)
    if name is None or Path(path).resolve() != Path(path):
        raise PermissionError('拒绝读取墨忆 R4 清单外的文件')
    OPENED.add(name)


def guard(event, args):
    if event in ('subprocess.Popen','os.system','os.exec','os.spawn','os.startfile',
                 'os.remove','os.rename','os.mkdir','os.rmdir') or event.startswith('socket.'):
        raise PermissionError('墨忆 R4 禁止外部操作')
    if event == 'open':
        filename, _, flags = args
        if isinstance(filename, int):
            return
        if flags & (os.O_RDWR | os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            raise PermissionError('墨忆 R4 仅可读取模型参数')
        check_file(filename)
    if event == 'ctypes.dlopen' and args[0] and os.path.isabs(args[0]):
        check_file(args[0])


sys.addaudithook(guard)
import cv2
import numpy as np
from lab.engine import Engine
from lab import chorus, echo, kinship, r4_pen, r4_temporal
from lab.penweight3 import sample_profile

cv2.setNumThreads(1)
MAX_FRAME = 64 * 1024 * 1024


def receive():
    head = sys.stdin.buffer.read(4)
    if not head:
        return None
    size, = struct.unpack('<I', head)
    if not 0 < size <= MAX_FRAME:
        raise ValueError('参考数据量超限')
    packet = sys.stdin.buffer.read(size)
    if len(packet) != size:
        raise EOFError
    with np.load(io.BytesIO(packet), allow_pickle=False) as archive:
        mode = archive['mode'].item()
        text = archive['text'].item()
        if (type(text) is not str or len(text) > 32 or len(set(text)) != len(text)
                or len(set(archive.files)) != len(archive.files)):
            raise ValueError('生成字列表无效')
        refs = {k:archive[k] for k in archive.files if k not in ('mode','text')}
    if MINI and mode in ('prepared-ipad','prepared-photo'):
        if set(refs) != {'key'} or refs['key'].dtype != np.uint8 or refs['key'].shape != (32,):
            raise ValueError('已准备参考标识无效')
        return mode, text, refs['key'].tobytes()
    if mode not in ('ipad','photo') or not 1 <= len(refs) <= 512:
        raise ValueError('无效的参考组')
    if not set(text).isdisjoint(refs):
        raise ValueError('参考组和生成字必须分开')
    for c,a in refs.items():
        if len(c) != 1 or not np.isfinite(a).all():
            raise ValueError('参考字数据无效')
        if mode == 'photo' and (a.shape != (96,96) or a.dtype != np.uint8):
            raise ValueError('静态输入仅允许单字掩码')
        if mode == 'ipad' and (a.ndim != 2 or a.shape[1] != 4 or a.dtype != np.float32):
            raise ValueError('动态点数据无效')
    return mode, text, refs


def send(**data):
    stream = io.BytesIO()
    np.savez(stream, **data)
    payload = stream.getvalue()
    sys.stdout.buffer.write(struct.pack('<I', len(payload)) + payload)
    sys.stdout.buffer.flush()


def key_for(mode, refs):
    h = sha256(mode.encode())
    for c in sorted(refs):
        a = np.ascontiguousarray(refs[c])
        h.update(struct.pack('<II', ord(c), a.nbytes))
        h.update(a)
    return h.digest()


class ReferenceProjection:
    """Cache only the two constant reference projections of this exact context."""
    def __init__(self, context):
        self.frames = context.response.frames.reg
        self.prior = context.response.view.prior
        self.frames.setflags(write=False)
        self.prior.setflags(write=False)
        self.values = {}

    def __call__(self, z, matrix):
        if matrix is not self.frames and matrix is not self.prior:
            return project(z, matrix)
        key = (matrix is self.frames, z.shape, z.dtype.str, z.tobytes())
        if key not in self.values:
            self.values[key] = project(z, matrix)
        # R4 adjusts selected columns of the result in place.
        return self.values[key].copy()


project = chorus.project


def share_population(model, contexts):
    """The immutable population arrays depend only on the code and modality.

    Some reference sets exceed the book's per-mode LRU. When one group is
    being excluded, reuse population parameters already held by the other
    groups. Personal observations and projections are never shared here.
    """
    archive = model.database
    read = archive.profile

    def profile(c, mode):
        for previous, _, _ in reversed(contexts.values()):
            if previous.mode == mode and c in previous.models:
                return previous.models[c]
        return read(c, mode)

    archive.profile = profile


def run(startup=None):
    # A 512-character reference set needs up to 6 and 8 canonical span
    # lengths per character respectively. Keep room for the current targets.
    # Only population guides feed these two caches. Both backends use them.
    kinship._fixed = lru_cache(4096)(kinship._fixed.__wrapped__)
    echo._blocks = lru_cache(5120)(echo._blocks.__wrapped__)
    model = None
    reader = r4_temporal.load(ROOT/'models'/'temporal.npz')
    pen_reader = None
    if MINI and 'lab/imprint.py' in FILES:
        from lab import imprint
        pen_reader = imprint.Reader(reader.d)
    contexts = OrderedDict()
    ops = None
    unavailable = ''
    while True:
        request = receive()
        if request is None:
            return
        mode, text, refs = request
        projection = project
        if mode.startswith('prepared-'):
            key = refs
            if key not in contexts:
                send(expired=np.uint8(1))
                continue
            context, pressure, projection = contexts[key]
            if context.mode != mode[9:] or not set(text).isdisjoint(context.labels):
                raise ValueError('已准备参考的类型或生成字不匹配')
            contexts.move_to_end(key)
        else:
            if model is None:
                model = Engine(ROOT/'models', cache=96)
                if MINI:
                    share_population(model, contexts)
            key = key_for(mode, refs)
            if key not in contexts:
                if len(contexts) >= (5 if MINI else 3):
                    contexts.popitem(last=False)
                pressure = sample_profile([a[:,3] for a in refs.values()]) if mode == 'ipad' else None
                examples = {c:a[:,:3] for c,a in refs.items()} if mode == 'ipad' else refs
                personal = model.context(examples, mode)
                contexts[key] = personal, pressure, ReferenceProjection(personal)
            contexts.move_to_end(key)
            context, pressure, projection = contexts[key]
        if startup is not None:
            # Installation binds the device before replacing any CPU operators.
            try:
                ready = startup.result()
                ready.install()
                ops = ready
            except Exception as exc:
                unavailable = f'{type(exc).__name__} {str(exc)[:200]}'
            startup = None
        images = {}
        chorus.project = projection
        try:
            for c in text:
                prediction = model.predict(c, context)
                if pen_reader is not None and 'lab/sampler.py' in FILES:
                    # The studio uses the fixed R4 pen geometry. For general
                    # requests only its contact sampling is accelerated. Use
                    # the standard renderer's exact tie handling or GPU path.
                    paths = imprint.render(pen_reader, prediction.ink(), pressure)
                else:
                    paths = r4_pen.render(reader, prediction.ink(), pressure)
                images[c] = 255 - r4_pen.image(paths, 384)
        finally:
            chorus.project = project
        if 'lmdb' in sys.modules or 'torch' in sys.modules:
            raise RuntimeError('推理进程意外加载了训练依赖')
        counts = [sum(n.startswith(prefix) for n in OPENED)
                  for prefix in ('lab/', 'runtime/', 'models/')]
        if ops is not None:
            images['cuda'] = json.dumps(dict(name=ops.gpu.name, calls=ops.gpu.calls,
                                             workspace=ops.gpu.bytes))
        elif unavailable:
            # Nothing has executed on CUDA. Keep the already prepared CPU
            # context, notify the host once, then use standard CPU packets.
            images['cuda'] = json.dumps(dict(unavailable=unavailable))
            unavailable = ''
        send(counts=counts, **images)


def run_cuda():
    from concurrent.futures import ThreadPoolExecutor
    namespace = dict(__name__='r4_cuda_backend')
    def initialize():
        if gpu_issue:
            raise ValueError(gpu_issue)
        exec(compile(gpu_source, '<R4 CUDA>', 'exec'), namespace)
        return namespace['Operators'](gpu_binary)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='R4-CUDA') as pool:
        try:
            run(pool.submit(initialize))
        except namespace.get('DeviceError', ()) as exc:
            send(gpu_error=str(exc)[:200])


if __name__ == '__main__':
    try:
        if CUDA:
            run_cuda()
        else:
            run()
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        send(error=f'{type(exc).__name__} {str(exc)[:260]}')
        raise
