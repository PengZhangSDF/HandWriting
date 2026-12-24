# SPDX-License-Identifier: AGPL-3.0-only
"""Choose a local input type for the current profile without importing torch."""
import json
from uuid import uuid4

from handwriting import profiles
from handwriting.render import ink_release
from handwriting.render.ink_release import local_file

STANDARD = ink_release.OFFICIAL
NAMES = {**STANDARD, "legacy": "原汉字模型"}
SCHEMA = "studio/anonymous-ink/1"  # Only used to identify retired dual checkpoints.
ALIASES = {prefix + kind: 'inkr4-' + kind
           for prefix in ('', 'ink24-', 'ink25-', 'ink26-', 'ink27-', 'ink28-')
           for kind in ('ipad', 'photo')}


def normalize(mode):
    mode = ALIASES.get(mode, mode)
    if mode is not None and mode not in NAMES:
        raise ValueError("不支持的汉字模型")
    return mode


def retired(folder):
    path = folder / 'writer.json'
    if local_file(path):
        try:
            return json.loads(path.read_bytes()).get('engine') == SCHEMA
        except (OSError, ValueError, AttributeError):
            return True
    return False


def label(mode, variant=None):
    version = ink_release.VARIANT if variant is None else variant
    if mode not in STANDARD:
        return NAMES[mode]
    return STANDARD[mode].replace('R4',ink_release.PACKAGES[version][3],1)


def choices(profile=None, *, variant=None):
    p = profile or profiles.current
    return {k:label(k,variant) for k in STANDARD
            if ink_release.personal_file(p,k,variant=variant)}


def _preference(folder):
    path = folder / 'ink-mode.json'
    if local_file(path):
        try:
            data = json.loads(path.read_bytes())
            if isinstance(data,dict):
                return data
        except (OSError,ValueError):
            pass
    return {}


def restore():
    """Apply the saved edition on the UI thread. Never switch a pinned launcher."""
    if ink_release.PINNED is None:
        from handwriting.render import ink_preload
        variant = _preference(profiles.current.models).get('variant')
        ink_preload.switch_variant(variant if variant in ink_release.variants() else ink_release.DEFAULT)


def available():
    """Keep missing editions visible, with a reason, instead of substituting another one."""
    result = {}
    for variant in ink_release.variants():
        try:
            ink_release.check_variant(variant)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            result[variant] = str(exc) or '安装文件校验失败'
        else:
            result[variant] = ''
    return result


def read_mode(folder, default):
    pref = _preference(folder)
    try:
        value = normalize(pref.get('mode'))
        if value in NAMES:
            if (ink_release.PINNED=='original' and pref.get('variant')=='mini'
                    and value in STANDARD and not (folder/(value+'.npz')).is_file()):
                return default
            return value
    except (ValueError,TypeError):
        pass
    return default


def current(profile=None):
    p = profile or profiles.current
    modes = choices(p)
    default = next(iter(modes), None)
    value = read_mode(p.models, default)
    # A broken/missing selected R4 pair must never silently select another model.
    mode = value if value in modes or value in STANDARD else default
    from handwriting.render import ink_preload
    ink_preload.selection(p, mode)
    return mode


def select(mode, *, variant=None):
    p = profiles.current
    mode = normalize(mode)
    variant = ink_release.VARIANT if variant is None else variant
    ink_release.check_variant(variant)
    reference = ink_release.personal_file(p,mode,variant=variant)
    if reference is None:
        raise ValueError("当前档案没有安装这套笔迹模型")
    from handwriting.render import ink_r4_refs as refs
    refs.load(reference,mode,refs.stamp(reference),variant=variant)
    path = p.models / "ink-mode.json"
    if path.resolve()!=path:
        raise ValueError('汉字模型配置位置发生重定向')
    config = {"mode":mode}
    if variant in ('original','mini'):
        config['variant'] = variant
    tmp = path.with_suffix("."+uuid4().hex+".tmp")
    try:
        tmp.write_text(json.dumps(config), encoding="utf8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return label(mode,variant)
