# SPDX-License-Identifier: AGPL-3.0-only
"""Public samples and model distribution must work without anyone's profile."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from examples import samples
from tools import model_pack, renderer_manifest


class ReleaseTests(unittest.TestCase):
    def test_examples_are_synthetic(self):
        root = Path(samples.__file__).parent
        with TemporaryDirectory() as tmp:
            output = samples.generate(Path(tmp))
            manifest = output["ipad"]
            rows = json.loads(manifest.read_bytes())
            self.assertEqual(rows, json.loads((root / "ipad/manifest.json").read_bytes()))
            for row in rows:
                target = root / "ipad" / row["path"]
                self.assertEqual(json.loads(target.read_bytes()),
                                 json.loads((manifest.parent / row["path"]).read_bytes()))
                picture = row["text"] + ".png"
                with Image.open(root / "photo" / picture) as public, Image.open(output["photo"] / picture) as clean:
                    self.assertEqual(public.size, clean.size)
                    self.assertEqual(public.tobytes(), clean.tobytes())
                    self.assertFalse(public.info)

    def test_renderer_manifest(self):
        actual = (model_pack.ROOT / "tools/renderer.sha256").read_text("utf8")
        self.assertEqual(actual, "".join(renderer_manifest.generate()))

    def test_pack_only_includes_pinned_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "files.sha256"
            manifest.write_text(sha256(b"shared").hexdigest() + "  model/weight.pt\n", "utf8")
            (root / "model").mkdir()
            (root / "model/weight.pt").write_bytes(b"shared")
            (root / "model/user.pt").write_bytes(b"private")
            archive = root / "bundle.zip"
            installed = root / "installed"
            with (patch.object(model_pack, "MANIFEST", manifest),
                  patch.object(model_pack, "RUNTIME_FILES", {"model/weight.pt"})):
                model_pack.package(root, archive)
                with ZipFile(archive) as z:
                    self.assertEqual(z.namelist(), ["shared_models/model/weight.pt"])
                model_pack.install(archive, installed)
                model_pack.verify(installed)
                with self.assertRaises(ValueError):
                    model_pack.install(archive, installed)
                (root / "model/weight.pt").write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    model_pack.package(root, root / "bad.zip")
                self.assertFalse((root / "bad.zip").exists())

    def test_incomplete_or_extra_archive_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bundle.zip"
            with patch.object(model_pack, "entries", return_value=[("a", sha256(b"x").hexdigest())]):
                for names in ([], ["a"], ["a", "b"], ["../other"]):
                    with ZipFile(archive, "w") as z:
                        for name in names:
                            z.writestr("shared_models/" + name, b"wrong")
                    with self.assertRaises(ValueError):
                        model_pack.install(archive, root / "installed")
                    self.assertFalse((root / "installed").exists())


    def test_distribution_never_accepts_local_data(self):
        approved = dict(model_pack.entries())
        self.assertEqual(len(approved), 32)
        self.assertTrue(all("casia" not in name.lower() for name in approved))
        self.assertFalse(set(approved.values()) & set(model_pack.CASIA.values()))
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "bad.sha256"
            for name, digest in [
                ("ink24/casia/train/data.mdb", "a" * 64),
                ("ink24/casia/record-index.npz", "b" * 64),
                ("ink24/universal.pt", model_pack.CASIA["train/data.mdb"]),
                ("tmp/penlab/online-v1/00000.npz", "c" * 64),
            ]:
                with self.subTest(name=name), patch.object(model_pack, "MANIFEST", manifest):
                    manifest.write_text(f"{digest}  {name}\\n", "utf8")
                    with self.assertRaisesRegex(ValueError, "拒绝"):
                        list(model_pack.entries())

    def test_local_import_checks_database_before_indexing(self):
        from tools import casia
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "casia"
            (root / "universal.pt").touch()
            zfile = root / "input.zip"
            with ZipFile(zfile, "w") as z:
                z.writestr("CASIA_CHINESE/train/data.mdb", b"wrong")
                z.writestr("CASIA_CHINESE/test/data.mdb", b"unused")
            with (patch.object(casia, "DB_BYTES", 5), patch.object(casia, "build_index") as build,
                  self.assertRaisesRegex(ValueError, "SHA-256")):
                casia.install(zfile, folder)
            build.assert_not_called()
            self.assertFalse(folder.exists())
            folder.mkdir()
            with self.assertRaisesRegex(ValueError, "已存在"):
                casia.install(zfile, folder)
            self.assertFalse(list(folder.iterdir()))

    def test_local_index_rebuild_and_raw_or_zip_import(self):
        import lmdb
        import numpy as np
        import pickle
        from tools import casia
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "universal.pt").touch()
            db = root / "db"
            with lmdb.open(str(db)) as env, env.begin(write=True) as txn:
                txn.put(b"num_sample", b"3")
                for i, char in enumerate("木山木"):
                    row = dict(fname=f"{i + 1}.pot", tag_char=char)
                    txn.put(str(i).encode(), pickle.dumps(row))
            source = db / "data.mdb"
            archive = root / "data.zip"
            with ZipFile(archive, "w") as z:
                z.write(source, "example/train/data.mdb")
                z.writestr("test/data.mdb", b"unrelated")
            expected = root / "example.npz"
            np.savez(expected, keys=np.array([ord(c) for c in "山木"], "i4"),
                     offsets=np.array([0, 1, 3], "i8"), ids=np.array([1, 0, 2], "i4"),
                     writers=np.array([2, 1, 3], "i4"))
            digests = {casia.DATABASE: sha256(source.read_bytes()).hexdigest(),
                       casia.INDEX: sha256(expected.read_bytes()).hexdigest()}
            with patch.object(casia, "DB_BYTES", source.stat().st_size), patch.dict(casia.CASIA, digests):
                for name, path in [("raw", source), ("zipped", archive)]:
                    target = root / name
                    casia.install(path, target)
                    casia.verify(target)
                    self.assertEqual({p.relative_to(target).as_posix() for p in target.rglob("*")
                                      if p.is_file()}, set(digests))
