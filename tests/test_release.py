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
            with patch.object(model_pack, "MANIFEST", manifest):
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
