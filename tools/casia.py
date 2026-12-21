# SPDX-License-Identifier: AGPL-3.0-only
"""Import an authorized SDT-format training database locally, outside the model package."""
import argparse
from pathlib import Path
import tempfile
from zipfile import BadZipFile, ZipFile

import lmdb
import numpy as np

from inkmotion.online import unpack
from tools.model_pack import CASIA, STORE, transfer

TARGET = STORE / "ink24/casia"
DATABASE = "train/data.mdb"
INDEX = "record-index.npz"
DB_BYTES = 7_742_046_208


def copy_database(source, dest):
    """Copy only the pinned training split. Never extract arbitrary ZIP paths."""
    def copy(stream, size):
        if size != DB_BYTES:
            raise ValueError("数据库大小与本版不符，请检查是否为 SDT 的中文训练集。")
        with dest.open("xb") as out:
            transfer(stream, out, CASIA[DATABASE], DATABASE)

    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            matches = [item for item in archive.infolist()
                       if item.filename == DATABASE or item.filename.endswith("/" + DATABASE)]
            if len(matches) != 1:
                raise ValueError("需要恰好一个 train/data.mdb。官方原始 POT 或特征包不能直接导入。")
            with archive.open(matches[0]) as stream:
                copy(stream, matches[0].file_size)
    else:
        with source.open("rb") as stream:
            copy(stream, source.stat().st_size)


def build_index(folder):
    # Parse only after verifying the database. Stable within-character order
    # preserves the original candidate selection and the renderer fingerprint.
    with lmdb.open(str(folder / "train"), readonly=True, lock=False) as env, env.begin() as txn:
        count = int(txn.get(b"num_sample"))
        codes = np.empty(count, dtype=np.int32)
        writers = np.empty(count, dtype=np.int32)
        for i in range(count):
            record = unpack(txn.get(str(i).encode()))
            char = record["tag_char"]
            codes[i] = ord(char) if len(char) == 1 else -1
            writers[i] = int(record["fname"].split(".")[0])
            if (i + 1) % 500_000 == 0:
                print(f"建立本机索引 {i + 1}/{count}", flush=True)
    order = np.argsort(codes, kind="stable")
    keys, offsets = np.unique(codes[order], return_index=True)
    np.savez(folder / INDEX, keys=keys, offsets=np.r_[offsets, count].astype("i8"),
             ids=order.astype("i4"), writers=writers[order])
    with (folder / INDEX).open("rb") as stream:
        transfer(stream, None, CASIA[INDEX], INDEX)


def install(source, folder=TARGET):
    if folder.exists():
        raise ValueError(f"本机目录已存在，请先校验或备份后移走。{folder}")
    if not (folder.parent / "universal.pt").is_file():
        raise ValueError("请先安装共享模型包。")
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        staging = Path(temp) / "casia"
        (staging / "train").mkdir(parents=True)
        print("正在校验和复制本机训练库…", flush=True)
        copy_database(source, staging / DATABASE)
        build_index(staging)
        staging.rename(folder)


def verify(folder=TARGET):
    for name, digest in CASIA.items():
        if not (folder / name).is_file():
            raise ValueError("请按照「模型说明」使用 --install 导入已获授权的 SDT 中文训练库。")
        with (folder / name).open("rb") as stream:
            transfer(stream, None, digest, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线导入或校验仅限本机使用的 CASIA 轨迹数据。")
    parser.add_argument("--install", type=Path, help="有权使用的 CASIA_CHINESE.zip 或 train/data.mdb")
    args = parser.parse_args()
    try:
        if args.install:
            install(args.install)
        else:
            verify()
    except (OSError, ValueError, BadZipFile, lmdb.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print("CASIA 训练库和本机索引校验通过。请勿分享数据库、索引或样本缓存。")
