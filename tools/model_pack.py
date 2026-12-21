# SPDX-License-Identifier: AGPL-3.0-only
"""Check, install or package only the shared runtime files for this release."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("shared_models.sha256")
STORE = ROOT / "shared_models"


def entries():
    for line in MANIFEST.read_text("utf8").splitlines():
        digest, name = line.split("  ")
        yield name, digest


def transfer(source, dest, expected, name):
    digest = hashlib.sha256()
    while block := source.read(4 * 1024 * 1024):
        digest.update(block)
        if dest is not None:
            dest.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 校验失败，文件可能损坏或版本不符。{name}")


def verify(folder):
    for name, digest in entries():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"缺少 {path}，请安装配套模型包。")
        with path.open("rb") as src:
            transfer(src, None, digest, name)


def package(folder, archive):
    # Never enumerate a workspace or follow a link to a personal file.
    if archive.resolve().is_relative_to(ROOT):
        raise ValueError("请将网盘包保存在 Git 仓库外。")
    folder = folder.resolve()
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        target = Path(tmp) / "models.zip"
        with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=1) as z:
            for name, digest in entries():
                path = folder / name
                if path != path.resolve() or not path.is_file():
                    raise ValueError(f"文件缺失或为链接。{name}")
                with path.open("rb") as src, z.open("shared_models/" + name, "w", force_zip64=True) as dest:
                    transfer(src, dest, digest, name)
        if archive.exists():
            raise FileExistsError(archive)
        target.rename(archive)


def install(archive, folder=STORE):
    if folder.exists():
        raise ValueError(f"请先移走已有目录，避免覆盖。{folder}")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "shared_models"
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted("shared_models/" + name for name, _ in entries()):
                raise ValueError("模型包的文件列表与本版不一致。")
            for name, digest in entries():
                path = staging / name
                path.parent.mkdir(exist_ok=True, parents=True)
                with z.open("shared_models/" + name) as src, path.open("xb") as dest:
                    transfer(src, dest, digest, name)
        staging.rename(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="安装或校验共享模型。无参数时检查已安装的文件。")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--install", type=Path, metavar="ZIP", help="校验后安装到 shared_models/")
    action.add_argument("--pack", type=Path, metavar="ZIP", help="仅将清单内的文件打包到仓库外")
    parser.add_argument("--source", type=Path, default=STORE, help="校验或打包的 shared_models 目录")
    args = parser.parse_args()
    try:
        if args.install:
            install(args.install)
        elif args.pack:
            package(args.source, args.pack)
        else:
            verify(args.source)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"共享模型校验通过，共 {len(dict(entries()))} 个文件。")
