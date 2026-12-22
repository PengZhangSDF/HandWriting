# SPDX-License-Identifier: AGPL-3.0-only
"""Verify or install the pinned, separate IM-S1-R4 folder using only the standard library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "shared_models"
RELEASE = "IM-S1-R4"
FILE_COUNT = 14060
MANIFEST = RELEASE + "/files.json"
PINNED = {
    MANIFEST: "fa0731626eae22aaf335e55b35b76e8b7d480be3012a23d87167f3e11df4246f",
    "active-ink.json": "16656168f1d305b7f466f540503ae19c478b17f48abe9b37775bfc7d456ec0b9",
    "layout/native-scale.json": "f06e6f18a99ea9e54ef2486815ae3094e6c98ee06c4ef1c25ed66207462690b3",
}


def local(folder, name):
    path = folder / name
    if not path.is_relative_to(folder) or path.resolve() != path or not path.is_file():
        raise ValueError(f"缺少文件或路径发生重定向。{name}")
    return path


def entries(folder):
    # Authenticate the complete manifest before using its paths. Never walk
    # an installation, profiles or an adjacent database to decide what to copy.
    raw = local(folder, MANIFEST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINNED[MANIFEST]:
        raise ValueError("R4 文件清单不匹配，请核对模型版本。")
    info = json.loads(raw)
    if info["version"] != RELEASE or len(info["files"]) != FILE_COUNT:
        raise ValueError("R4 文件清单版本或数量不符。")
    yield from PINNED.items()
    for name, digest in info["files"].items():
        yield RELEASE + "/" + name, digest


def check(source, dest=None):
    source = Path(os.path.abspath(source))
    count = 0
    for name, expected in entries(source):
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


def install(source, folder=STORE):
    if folder.exists() or folder.is_symlink():
        raise ValueError("目标已存在。请先关闭工作室，备份并移走旧的 shared_models 文件夹。")
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        staging = Path(temp) / "shared_models"
        count = check(source, staging)
        staging.rename(folder)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本地校验或安装 IM-S1-R4，不下载或上传任何文件。")
    parser.add_argument("--install", type=Path, metavar="DIR", help="已获授权的 R4 shared_models 文件夹")
    args = parser.parse_args()
    try:
        count = install(args.install) if args.install else check(STORE)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{RELEASE} 校验通过，共 {count} 个文件。")
