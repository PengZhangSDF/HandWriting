# SPDX-License-Identifier: AGPL-3.0-only
"""Background warm-up for the installed R27 studio. Keep Qt and torch on separate paths."""
from collections import OrderedDict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from functools import wraps
import logging
from pathlib import Path
import sys
from threading import current_thread, main_thread

from handwriting.render import ink_modes
from handwriting.render import ink_release
from handwriting import profiles

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Source:
    path: Path
    mode: str
    stamp: int
    metadata: int | None

    @classmethod
    def selected(cls, profile, mode):
        if mode not in ink_release.OFFICIAL:
            return None
        path = ink_release.personal_file(profile, mode)
        metadata = None
        if path is not None:
            metadata = path.with_suffix('.json').stat().st_mtime_ns
        else:
            path = profile.models / 'writer.pt'
            if not ink_modes.local_file(path):
                return None
        return cls(path, mode, path.stat().st_mtime_ns, metadata)

    def decoder(self):
        # Use exactly the same cached instances and revision keys as both hosts.
        if self.metadata is None:
            from inkmotion.preview_ink26 import reference_decoder
            return reference_decoder(self.path, self.stamp)
        from handwriting.render import ink_personal
        return ink_personal.load(self.path, self.mode, (self.stamp, self.metadata))


_pool = None
_selected = None
_pending = None


def after_preload(inputs):
    """Let an immediate studio preview reuse the same decoder, even on a cold miss."""
    @wraps(inputs)
    def ready(text, *args, **kwargs):
        future = _pending
        if (future is not None and not future.done() and current_thread() is not main_thread()
                and any('\u3400' <= c <= '\u9fff' for c in text)):
            try:
                future.result()
            except CancelledError:
                pass
        return inputs(text, *args, **kwargs)
    return ready


def _shutdown():
    global _selected, _pool, _pending
    _selected = _pending = None
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


def selection(profile, mode):
    """The studio reads the active mode on startup, switch and training completion."""
    global _selected, _pending, _pool
    qt = sys.modules.get('PySide6.QtWidgets')
    if qt is None or current_thread() is not main_thread() or profile is not profiles.current:
        return
    app = qt.QApplication.instance()
    if app is None:
        return
    try:
        source = Source.selected(profile, mode)
    except OSError:
        source = None  # A replacement may be in progress. Retry on the next refresh.
    if source == _selected:
        return
    _selected = source
    if _pending is not None:
        _pending.cancel()
        _pending = None
    if source is None:
        return
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ink27-preload')
        app.aboutToQuit.connect(_shutdown)
    _pending = _pool.submit(_warm, source)


def _warm(source):
    try:
        from inkmotion.studio_ink import LOCK
        with LOCK:
            if source is not _selected:
                return
            ink_release.checked_renderer()
            if source is not _selected:
                return
            decoder = source.decoder()
            _prepare(source, decoder, source.mode.split('-')[1], None)
    except Exception:
        LOG.warning('后台预加载未完成，预览时重试', exc_info=True)


def prepare_render(decoder, chars, mode):
    """Called under the host lock. Unrelated decoders keep their original behavior."""
    source = _selected
    if source is None or source.mode != 'ink27-' + mode:
        return
    try:
        if source.decoder() is decoder:
            _prepare(source, decoder, mode, chars)
    except Exception:
        LOG.warning('参考缓存不可用，继续使用原有逐字推理', exc_info=True)


def _prepare(source, decoder, mode, chars):
    import torch
    from handwriting.render import ink_features
    from inkmotion import preview_ink27 as renderer

    # The background worker and on-demand renderer share a reentrant lock.
    with renderer.LOCK, torch.inference_mode():
        version = (renderer.DEST / 'release.json').stat().st_mtime_ns
        if getattr(decoder, 'version27', None) != version:
            decoder.samples27 = {}
            decoder.cache27 = OrderedDict()
            decoder.version27 = version
        data = decoder.bundle
        held = data['streams'][mode]['held']
        markers = {}
        for char in (None,) if chars is None else chars:
            fold = held.get(char, 0)
            if (mode, fold) not in decoder.samples27:
                markers.setdefault(fold, char)
        if not markers:
            return
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(3)
            reader, _ = renderer.engine(data['sha'], data['split_sha'], version)
            if source is not _selected:
                return
            if not hasattr(decoder, 'reference_directory27'):
                directory = ink_features.ROOT / ink_features.identity(source.path)
                if source != Source.selected(profiles.current, source.mode):
                    return
                decoder.reference_directory27 = directory
            with renderer.Copybook(folder=renderer.RELEASE / 'casia') as book:
                for fold, char in markers.items():
                    if source is not _selected:
                        return
                    episode = decoder.style(mode, char)
                    group, result = ink_features.load_or_build(
                        reader, episode, book, decoder.reference_directory27, mode, fold)
                    decoder.samples27[mode, fold] = group
                    LOG.debug('R27 %s group %s: %s', mode, fold, result)
        finally:
            torch.set_num_threads(threads)
