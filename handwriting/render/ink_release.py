# SPDX-License-Identifier: AGPL-3.0-only
"""Register the public 24/27 renderers and independent per-profile references."""
from __future__ import annotations

from functools import lru_cache
import json

from handwriting.render import ink_modes
from handwriting import profiles

VERSION = '705da48341720ecdc718d8a05a5f362f005b31a0dcb2f3bbc75285c879168c71'
PARENT = '99f1f28584559e0d4f562f8efe6b9f8aa90455a8573a8d195003746d8841ef64'
BASE = profiles.BASE
STORE = BASE / 'shared_models' / 'ink27'
ACTIVE = STORE.parent / 'active-ink.json'
OFFICIAL = {'ink27-ipad': '27 · 动态', 'ink27-photo': '27 · 静态'}
PREVIOUS = {'photo': '24 · 静态', 'ipad': '24 · 动态'}
STEMS = {'photo': 'ink24-photo', 'ipad': 'ink24-ipad', **{m:m for m in OFFICIAL}}
PERSONAL = 'studio/personal-reference/1'
CONFIG = dict(schema='studio/shared-release/1', revision=27, version=VERSION,
              parent=PARENT, private_parameters=0, root='shared_models/ink27')
_original_choices = ink_modes.choices
_original_current = ink_modes.current
_registered = False


def require_casia():
    folder = BASE / 'shared_models' / 'ink24' / 'casia'
    if not all((folder / name).is_file() for name in ('train/data.mdb', 'record-index.npz')):
        raise ValueError('墨忆 24、27 需要单独导入已获授权的 CASIA 轨迹库，请按「模型说明」操作。'
                         '只有共享模型包时可选择 SDT。')


def enabled():
    if not ACTIVE.exists():
        return False
    if not ink_modes.local_file(ACTIVE):
        raise ValueError('正式模型的版本记录无效')
    cfg = json.loads(ACTIVE.read_bytes())
    if cfg.get('revision') == 24 and cfg.get('schema') == CONFIG['schema']:
        return False
    if cfg != CONFIG:
        raise ValueError('正式模型的版本记录不匹配，请核对 shared_models/active-ink.json')
    return True


def personal_file(profile, mode):
    if mode in STEMS:
        path = profile.models / (STEMS[mode]+'.pt')
        if ink_modes.local_file(path) and ink_modes.local_file(path.with_suffix('.json')):
            return path
    return None


def choices(profile=None):
    p = profile or profiles.current
    modes = _original_choices(p)
    if _registered and 'ipad' in modes:
        modes = {**OFFICIAL, **modes}
    for mode, name in {**OFFICIAL, **PREVIOUS}.items():
        if mode in OFFICIAL and not _registered:
            continue
        if mode not in modes and personal_file(p, mode):
            if not modes and ink_modes.local_file(p.models/'writer.pt'):
                modes['legacy'] = ink_modes.NAMES['legacy']
            modes[mode] = name
    return modes


def current(profile=None):
    p = profile or profiles.current
    mode = _selected_mode(p)
    if _registered:
        from handwriting.render import ink_preload
        ink_preload.selection(p, mode)
    return mode


def _selected_mode(p):
    data = ink_modes.installed(p)
    if not data or not _registered:
        return _original_current(p)
    fallback = 'ink27-' + data['default_mode']
    mode = ink_modes.read_mode(p.models, fallback)
    return mode if mode in choices(p) else fallback


def register():
    """Install the selector before either UI is built. No torch on UI startup."""
    global _registered
    if not _registered:
        from handwriting.render import ink_personal
        _registered = enabled()
        if _registered:
            ink_modes.R27.update(OFFICIAL)
            ink_modes.NAMES.update(OFFICIAL)
        ink_modes.STANDARD.update(PREVIOUS)
        ink_modes.NAMES.update(PREVIOUS)
        ink_modes.choices = choices
        ink_modes.current = current
        ink_personal.register()
        if _registered:
            from handwriting.render import ink_preload
            from handwriting.assistant import ink_tools
            ink_tools.handwriting_inputs = ink_preload.after_preload(ink_tools.handwriting_inputs)
    return _registered


@lru_cache(1)
def checked_renderer():
    require_casia()
    from inkmotion import preview_ink27, release27
    if release27.DEST != STORE / 'stroke27':
        raise RuntimeError('第 27 轮安装目录不正确')
    version, record = release27.sign()
    if (version != VERSION or record['parent'] != PARENT or
            record['private_parameters'] or record['shared_parameters'] != 8651995):
        raise ValueError('第 27 轮模型不符合正式版记录')
    return preview_ink27.generate_tiles


def render(decoder, chars, mode, observe=None):
    # The other renderers use the same on-disk read-only LMDB and torch settings.
    from inkmotion.studio_ink import LOCK
    with LOCK:
        try:
            generate = checked_renderer()
        except (OSError, AssertionError, ValueError, KeyError) as exc:
            raise RuntimeError('第 27 轮正式模型校验失败，请检查共享文件或切换至第 24 轮') from exc
        if observe is None and mode in ('ipad', 'photo'):
            from handwriting.render import ink_preload
            chars = tuple(chars)
            ink_preload.prepare_render(decoder, chars, mode)
        return generate(decoder, chars, mode, observe)


# The optional GPU entry point overrides this callable for its own process.
generate_tiles = render
