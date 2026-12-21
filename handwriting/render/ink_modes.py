# SPDX-License-Identifier: AGPL-3.0-only
"""Per-profile local studio controls, without loading torch on UI startup."""
import json
from uuid import uuid4

from handwriting import profiles

STANDARD = {"photo": "通用 · 静态", "ipad": "通用 · 动态"}
SDT = {"sdt-photo": "SDT · 静态", "sdt-ipad": "SDT · 动态"}
NAMES = {**STANDARD, **SDT, "legacy": "原汉字模型"}
R27 = {}
SCHEMA = "studio/anonymous-ink/1"


def local_file(path):
    return path.resolve() == path and path.is_file()


def installed(profile=None):
    folder = (profile or profiles.current).models
    meta = folder / "writer.json"
    if not local_file(meta) or not local_file(folder / "writer.pt"):
        return None
    try:
        data = json.loads(meta.read_bytes())
    except (OSError, ValueError):
        return None
    if (isinstance(data, dict) and data.get("engine") == SCHEMA
            and data.get("default_mode") in STANDARD
            and set(data.get("references", {})) == set(STANDARD)):
        return data
    return None


def choices(profile=None):
    profile = profile or profiles.current
    folder = profile.models
    items = dict(STANDARD) if installed(profile) else {}
    sdt = {k:v for k,v in SDT.items()
           if local_file(folder/(k+".pt")) and local_file(folder/(k+".json"))}
    if sdt and not items and local_file(folder/"writer.pt"):
        items["legacy"] = NAMES["legacy"]
    items.update(sdt)
    return items


def read_mode(folder, default):
    path = folder / "ink-mode.json"
    if local_file(path):
        try:
            mode = json.loads(path.read_bytes()).get("mode")
            if mode in NAMES:
                return mode
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    return default


def current(profile=None):
    p = profile or profiles.current
    modes = choices(p)
    if not modes:
        return None
    data = installed(p)
    default = data["default_mode"] if data else next(iter(modes))
    value = read_mode(p.models, default)
    return value if value in modes else default


def select(mode):
    p = profiles.current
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
