# SPDX-License-Identifier: AGPL-3.0-only
"""Install or verify a pinned R4, Mini + MathWriting, or formula-only package."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from handwriting.model_catalog import RELEASES, EXTENSION, MATH, OCR, SCALE, detect

STORE = ROOT / "shared_models"


def local(folder, name):
    path = folder / name
    if not path.is_relative_to(folder) or path.resolve() != path or not path.is_file():
        raise ValueError(f"缺少文件或路径发生重定向。{name}")
    return path


def entries(folder, variant=None):
    variant = variant or detect(folder)
    if variant == "ocr":
        for name, digest in OCR.items():
            yield "note-ocr/" + name, digest
        return
    if variant in RELEASES:
        release = RELEASES[variant]
        manifest = release.name + "/files.json"
        raw = local(folder, manifest).read_bytes()
        if hashlib.sha256(raw).hexdigest() != release.digest:
            raise ValueError(f"{release.label} 文件清单不匹配，请核对模型版本。")
        info = json.loads(raw)
        if info["version"] != release.name or len(info["files"]) != release.count:
            raise ValueError("文件清单版本或数量不符。")
        yield manifest, release.digest
        yield release.active, release.active_digest
        yield "layout/native-scale.json", SCALE
        for name, digest in info["files"].items():
            yield release.name + "/" + name, digest
    elif variant not in ("math", "extension"):
        raise ValueError("未知模型类型")
    # Old Mini downloads contain only the base and formula models. A present
    # extension must always pass the same checks as a standalone upgrade.
    if variant == "extension" or (variant == "mini" and os.path.lexists(folder / "ink-extension")):
        for name, digest in EXTENSION.items():
            yield "ink-extension/" + name, digest
    if variant in ("mini", "math"):
        for name, digest in MATH.items():
            yield "mathwriting/" + name, digest


def check(source, dest=None, variant=None):
    source = Path(os.path.abspath(source))
    count = 0
    for name, expected in entries(source, variant):
        path = local(source, name)
        with path.open("rb") as src:
            if dest is None:
                digest = hashlib.file_digest(src, "sha256")
            else:
                target = dest / name
                target.parent.mkdir(exist_ok=True, parents=True)
                digest = hashlib.sha256()
                with target.open("xb") as out:
                    while block := src.read(4 * 1024 * 1024):
                        digest.update(block)
                        out.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 校验失败。{name}")
        count += 1
        if count % 3000 == 0:
            print(f"已校验 {count} 个文件", flush=True)
    return count


def install(source, folder=STORE, variant=None):
    """Stage only verified files. Existing installations may share layout and math."""
    source = Path(os.path.abspath(source))
    folder = Path(os.path.abspath(folder))
    variant = variant or detect(source)
    if folder.resolve() != folder or (folder.exists() and not folder.is_dir()):
        raise ValueError("模型目标目录无效。")
    release = RELEASES.get(variant)
    if release and any(os.path.lexists(folder / name) for name in (release.active, release.name)):
        raise ValueError(f"{release.label} 已存在。请先校验本机安装，或备份并移走相应版本。")
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        staging = Path(temp) / "shared_models"
        count = check(source, staging, variant)
        if not folder.exists():
            staging.rename(folder)
            return count

        # Reuse shared components only after validation.
        pending = []
        for part in sorted(staging.iterdir(), key=lambda p: p.name.startswith("active-")):
            target = folder / part.name
            if not os.path.lexists(target):
                pending.append((part, target))
                continue
            if part.name == "ink-extension":
                check(folder, variant="extension")
            elif part.name == "note-ocr":
                check(folder, variant="ocr")
            elif part.name == "mathwriting":
                check(folder, variant="math")
            elif part.name == "layout":
                if hashlib.sha256(local(folder, "layout/native-scale.json").read_bytes()).hexdigest() != SCALE:
                    raise ValueError("原有布局文件不匹配，请先备份并移走 layout。")
            else:
                raise ValueError(f"{part.name} 已存在，安装已取消。")
        moved = []
        try:
            for part, target in pending:
                part.rename(target)
                moved.append((part, target))
        except OSError:
            for part, target in reversed(moved):
                target.rename(part)
            raise
        return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本地安装或校验墨忆和数学公式模型，不下载或上传文件。")
    parser.add_argument("--install", type=Path, metavar="DIR", help="已获授权的 shared_models 文件夹")
    parser.add_argument("--variant", choices=(*RELEASES, "math", "extension", "ocr"),
                        help="mini 包含公式和包内的字扩展，original 为标准版，math 仅处理公式，extension 仅处理字扩展，ocr 仅处理笔记识别。")
    args = parser.parse_args()
    variant = args.variant or detect(args.install or STORE)
    try:
        count = install(args.install, variant=variant) if args.install else check(STORE, variant=variant)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{variant} 校验通过，共 {count} 个文件。")
    if variant == "mini":
        if (STORE / "ink-extension").is_dir():
            print("本机已有 Mini 字扩展。")
        else:
            print("基础包不含字扩展。需要缺字推理时请用 --variant extension 单独补装。")
