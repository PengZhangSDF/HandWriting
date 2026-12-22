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


def choices(profile=None):
    p = profile or profiles.current
    return {k:v for k,v in STANDARD.items() if ink_release.personal_file(p,k)}


def read_mode(folder, default):
    path = folder / 'ink-mode.json'
    if local_file(path):
        try:
            value = normalize(json.loads(path.read_bytes()).get('mode'))
            if value in NAMES:
                return value
        except (OSError, ValueError, TypeError, AttributeError):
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


def select(mode):
    p = profiles.current
    mode = normalize(mode)
    if mode not in choices(p):
        raise ValueError("当前档案没有安装这套笔迹模型")
    path = p.models / "ink-mode.json"
    tmp = path.with_suffix("."+uuid4().hex+".tmp")
    try:
        tmp.write_text(json.dumps({"mode": mode}), encoding="utf8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return NAMES[mode]
