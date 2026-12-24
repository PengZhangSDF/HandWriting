# SPDX-License-Identifier: AGPL-3.0-only
"""Per-process R4 connection shared by background warm-up and real previews."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from threading import RLock, Thread, Timer, current_thread, main_thread
from pathlib import Path
import atexit
import io
import json
import logging
import os
import struct
import subprocess
import sys

from handwriting import profiles
from handwriting.render import ink_release

LOG = logging.getLogger(__name__)
_LOCK = RLock()
_process = _pool = _pending = _selected = None
_errors = deque(maxlen=6)
_cache = OrderedDict()
_prepared = OrderedDict()
_EXPIRED = object()
_counts = ()
_MAX = 64 * 1024 * 1024
_requested = 'cpu'
_fallback = ''
_device = {}


class _CudaFailure(RuntimeError):
    pass


def configure(backend):
    """Choose a worker for this studio process. CPU is always the default."""
    global _requested, _fallback, _device, _selected, _counts
    if backend not in ('cpu', 'cuda'):
        raise ValueError('R4 仅支持 cpu 或 cuda')
    with _LOCK:
        if backend == _requested and not _fallback:
            return
        _stop()
        _cache.clear()
        _selected = None
        _counts = ()
        _requested, _fallback, _device = backend, '', {}


def switch_variant(variant):
    """Switch R4 editions between studio jobs and keep the CPU/CUDA preference."""
    global _selected, _pending, _fallback, _counts
    if variant == ink_release.VARIANT:
        return
    if variant not in ink_release.variants():
        raise ValueError('请使用工作室的常规入口切换模型')
    with _LOCK:
        if _pending is not None:
            _pending.cancel()
            _pending = None
        _selected = None
        _stop()
        _cache.clear()
        _fallback, _counts = '', ()
        from handwriting.render import ink_r4_refs
        ink_r4_refs.alphabet.cache_clear()
        ink_r4_refs.load.cache_clear()
        extension = sys.modules.get('handwriting.ink_extension.runtime')
        if extension is not None:
            extension.clear()
        ink_release._activate(variant)


def backend_status():
    """Nonblocking snapshot for the UI, even while inference holds _LOCK."""
    info = _device
    active = 'cpu' if _requested == 'cpu' or _fallback else 'pending'
    return dict(requested=_requested, release=ink_release.RELEASE, active='cuda' if info else active,
                name=info.get('name', ''), calls=dict(info.get('calls', {})),
                workspace=info.get('workspace', 0), reason=_fallback)


def _drain(stream, messages):
    with stream:
        for line in stream:
            messages.append(line.decode('utf8', 'replace').strip()[:260])


def _start(cuda=False):
    global _process, _errors
    _prepared.clear()
    root = ink_release.checked_renderer()
    script = Path(__file__).with_name('ink_r4_worker.py').resolve()
    env = {k:v for k,v in os.environ.items() if k.upper() in
           ('SYSTEMROOT','WINDIR','TEMP','TMP','SYSTEMDRIVE','NUMBER_OF_PROCESSORS','PROCESSOR_ARCHITECTURE')}
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PATH=os.pathsep.join((str(root/'runtime'), str(Path(env['SYSTEMROOT'])/'System32'))))
    _process = subprocess.Popen(
        [str(root/'runtime/python.exe'), '-B', '-I', '-u', '-X', 'utf8', str(script)]
        + (['--cuda'] if cuda else []),
        cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    _errors = deque(maxlen=6)
    Thread(target=_drain, args=(_process.stderr, _errors), daemon=True, name='R4 diagnostics').start()


def _stop():
    global _process, _device
    _device = {}
    _prepared.clear()
    child, _process = _process, None
    if child is None:
        return
    if child.poll() is None:
        child.terminate()
    try:
        child.wait(timeout=4)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    for stream in (child.stdin, child.stdout):
        try:
            stream.close()
        except OSError:
            pass


def _packet(mode, text, refs):
    import numpy as np
    payload = io.BytesIO()
    np.savez(payload, mode=mode, text=text, **refs)
    raw = payload.getvalue()
    if len(raw) > _MAX:
        raise ValueError('个人参考组过大，请减少异常密集的笔迹点')
    return raw


def _projection_key(mode, refs):
    """Match the worker's validated numeric reference key, including pressure."""
    if not ink_release.MINI or mode not in ('ipad','photo') or not 1 <= len(refs) <= 512:
        return None
    from hashlib import sha256
    import numpy as np
    h = sha256(mode.encode())
    for c in sorted(refs):
        a = refs[c]
        if (len(c)!=1 or not isinstance(a,np.ndarray) or
                (mode=='photo' and (a.dtype!=np.uint8 or a.shape!=(96,96))) or
                (mode=='ipad' and (a.dtype!=np.float32 or a.ndim!=2 or a.shape[1]!=4))):
            return None
        h.update(struct.pack('<II',ord(c),a.nbytes))
        h.update(np.ascontiguousarray(a))
    return h.digest()


def _request(mode, text, refs):
    import numpy as np
    global _fallback
    key = _projection_key(mode, refs)
    cuda = _requested == 'cuda' and not _fallback
    raw = None
    try:
        result = _EXPIRED
        if key is not None and key in _prepared:
            # Cache hints contain only the hash. The worker checks its own
            # current projection and the same-character exclusion again.
            packet = _packet('prepared-'+mode, text, {'key':np.frombuffer(key,'u1')})
            result = _exchange(packet, text, cuda)
        if result is _EXPIRED:
            raw = _packet(mode, text, refs)
            result = _exchange(raw, text, cuda)
    except _CudaFailure as exc:
        # Discard the failed process, all partially evaluated contexts and
        # completed GPU tiles. The new CPU worker needs the full references.
        _stop()
        _cache.clear()
        _fallback = str(exc)[:240] or 'CUDA 进程异常退出'
        LOG.warning('墨忆 R4 已回退到 CPU 推理。%s', _fallback)
        result = _exchange(raw or _packet(mode, text, refs), text, False)
    if result is _EXPIRED:
        raise ValueError('墨忆 R4 推理进程未接受完整参考')
    if key is not None:
        _prepared[key] = None
        _prepared.move_to_end(key)
        # A mixed page may use each of the four same-character exclusions
        # and the complete reference group for unseen characters.
        if len(_prepared)>5:
            _prepared.popitem(last=False)
    return result


def _exchange(raw, text, cuda):
    import numpy as np
    global _counts, _device, _fallback
    if _process is None or _process.poll() is not None:
        _stop()
        _start(cuda)
    child = _process
    clock = Timer(240, child.kill)
    clock.daemon = True
    clock.start()
    try:
        child.stdin.write(struct.pack('<I', len(raw)) + raw)
        child.stdin.flush()
        head = child.stdout.read(4)
        if len(head) != 4:
            raise EOFError('推理进程提前关闭')
        size, = struct.unpack('<I', head)
        if not 0 < size <= _MAX:
            raise ValueError('推理返回长度无效')
        packet = child.stdout.read(size)
        if len(packet) != size:
            raise EOFError('推理数据不完整')
        with np.load(io.BytesIO(packet), allow_pickle=False) as z:
            if ink_release.MINI and z.files == ['expired'] and z['expired'].item() == 1:
                return _EXPIRED
            if cuda and 'gpu_error' in z.files:
                raise _CudaFailure(str(z['gpu_error'].item()))
            if 'error' in z.files:
                raise ValueError(str(z['error'].item()))
            meta = {'counts', 'cuda'} if cuda else {'counts'}
            if set(z.files) != set(text) | meta:
                raise ValueError('返回字表不匹配')
            _counts = tuple(int(x) for x in z['counts'])
            images = {c:z[c] for c in text}
            if any(im.shape != (384,384) or im.dtype != np.uint8 or not im.any() for im in images.values()):
                if cuda:
                    raise _CudaFailure('CUDA 返回字图异常')
                raise ValueError('返回字图异常')
            if cuda:
                status = json.loads(str(z['cuda'].item()))
                if 'unavailable' in status:
                    _cache.clear()
                    _fallback = status['unavailable']
                    _device = {}
                    LOG.warning('墨忆 R4 已回退到 CPU 推理。%s', _fallback)
                else:
                    _device = status
            return images
    except (OSError, EOFError, ValueError, KeyError) as exc:
        _stop()
        reason = _errors[-1] if _errors and isinstance(exc, (EOFError, OSError)) else str(exc)
        if cuda and isinstance(exc, (EOFError, OSError)):
            raise _CudaFailure(reason) from exc
        raise ValueError('墨忆 R4 推理未完成，请检查独立包和当前个人参考。' + reason) from exc
    finally:
        clock.cancel()


def images(path, mode, chars):
    """Cache by content, never by profile name or label alone."""
    from handwriting.render import ink_r4_refs as refs
    with _LOCK:
        ink_release.manifest()
        stamp = refs.stamp(path)
        digest, data = refs.load(path, mode, stamp)
        out = {}
        pending = []
        trying_cuda = _requested == 'cuda' and not _fallback
        chars = tuple(dict.fromkeys(chars))
        for c in chars:
            key = (mode, digest, c)
            if key in _cache:
                _cache.move_to_end(key)
                out[c] = _cache[key]
            elif c in refs.alphabet():
                pending.append(c)
        if pending or not chars:
            for targets, examples in refs.groups(data, pending):
                for i in range(0, max(1,len(targets)), 32):
                    chunk = _request(mode.split('-')[-1], targets[i:i+32], examples)
                    replay = trying_cuda and bool(_fallback) and bool(out)
                    trying_cuda = trying_cuda and not _fallback
                    for c, image in chunk.items():
                        image.setflags(write=False)
                        out[c] = _cache[mode, digest, c] = image
                        if len(_cache) > 384:
                            _cache.popitem(last=False)
                    if replay:
                        # GPU failed after a cache hit or an earlier batch.
                        # Rebuild on CPU, reusing only the completed CPU chunk.
                        return images(path, mode, chars)
        if stamp != refs.stamp(path):
            raise ValueError('生成期间个人参考发生变化，请重新预览')
        return out


def _warm(source):
    # A queued job for the previous model must not warm the new worker.
    with _LOCK:
        if source is not _selected:
            return
        path, mode, _ = source
        try:
            images(path, mode, '')
        except Exception:
            LOG.warning('墨忆 R4 预加载未完成，预览时重试', exc_info=True)


def selection(profile, mode):
    global _selected, _pending, _pool
    qt = sys.modules.get('PySide6.QtWidgets')
    if qt is None or current_thread() is not main_thread() or profile != profiles.current:
        return
    app = qt.QApplication.instance()
    if app is None:
        return
    source = None
    try:
        path = ink_release.personal_file(profile, mode)
        if path is not None:
            source = (path, mode, (path.stat().st_mtime_ns, path.with_suffix('.json').stat().st_mtime_ns))
    except OSError:
        pass
    if source == _selected:
        return
    _selected = source
    if _pending is not None:
        _pending.cancel()
        _pending = None
    if source is None:
        return
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ink-r4')
        app.aboutToQuit.connect(_shutdown)
    _pending = _pool.submit(_warm, source)


def _shutdown():
    global _selected, _pool, _pending
    _selected = _pending = None
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None
    with _LOCK:
        _cache.clear()
        _stop()


atexit.register(_shutdown)
