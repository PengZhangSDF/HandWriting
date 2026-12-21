# SPDX-License-Identifier: AGPL-3.0-only
"""Check the original model manifests and the public renderer sources separately."""
import hashlib
import json
from .features26 import BASE, SPLIT
from .maps27 import DEST
from .preview_ink26 import fingerprint
from handwriting.render.ink_release import PARENT, VERSION


def manifest(path, version, schema):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != version:
        raise ValueError("共享模型版本不匹配，请重新校验模型包")
    data = json.loads(raw)
    if data["schema"] != schema or data["private_parameters"] != 0:
        raise ValueError("共享模型记录无效")
    return data


def sign():
    # The original manifests also list research-only scripts. The distributed
    # renderer has its own source list, independent of the frozen weight IDs.
    for line in (BASE / "tools/renderer.sha256").read_text("utf8").splitlines():
        expected, name = line.split("  ")
        data = (BASE / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("渲染代码与本版清单不一致 " + name)
    previous = manifest(DEST.parent / "stroke26/release.json", PARENT, "preview26/1")
    current = manifest(DEST / "release.json", VERSION, "preview27/1")
    if (previous["files"] != fingerprint() or current["parent"] != PARENT
            or current["brush"] != previous["files"]["universal.pt"]
            or current["split"] != previous["files"][SPLIT.name]):
        raise ValueError("共享模型、字库或参考分组版本不一致")
    for name, expected in current["files"].items():
        with (DEST / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("共享模型校验失败 " + name)
    return VERSION, current
