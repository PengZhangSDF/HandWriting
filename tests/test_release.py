# SPDX-License-Identifier: AGPL-3.0-only
"""Public samples and model distribution must work without anyone's profile."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from examples import samples
from handwriting.render import ink_release
from tools import model_pack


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

    def test_runtime_and_installer_agree(self):
        self.assertEqual(model_pack.RELEASE, ink_release.RELEASE)
        self.assertEqual(model_pack.PINNED[model_pack.MANIFEST], ink_release.VERSION)
        self.assertEqual(model_pack.STORE / model_pack.RELEASE, ink_release.STORE)

    def pack(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "source"
        folder = source / model_pack.RELEASE
        folder.mkdir(parents=True)
        weight = folder / "weight.bin"
        weight.write_bytes(b"shared")
        manifest = source / model_pack.MANIFEST
        manifest.write_text(json.dumps(dict(version=model_pack.RELEASE, files={
            weight.name: sha256(weight.read_bytes()).hexdigest()
        })), "utf8")
        self.enterContext(patch.object(model_pack, "FILE_COUNT", 1))
        self.enterContext(patch.object(model_pack, "PINNED", {
            model_pack.MANIFEST: sha256(manifest.read_bytes()).hexdigest()
        }))
        return source, weight, root / "installed"

    def test_only_pinned_files_installed(self):
        source, weight, dest = self.pack()
        (weight.parent / "data.mdb").write_bytes(b"database")
        (source / "user.npz").write_bytes(b"private")
        self.assertEqual(model_pack.install(source / ".." / source.name, dest), 2)
        self.assertEqual(model_pack.check(dest), 2)
        self.assertEqual({f.relative_to(dest) for f in dest.rglob("*") if f.is_file()},
                         {Path(model_pack.MANIFEST), weight.relative_to(source)})
        with self.assertRaisesRegex(ValueError, "已存在"):
            model_pack.install(source, dest)

    def test_invalid_pack_leaves_no_installation(self):
        source, weight, dest = self.pack()
        for file, contents in [(weight, b"bad"), (weight, None), (source / model_pack.MANIFEST, b"{}")]:
            with self.subTest(file=file, contents=contents):
                if contents is None:
                    file.unlink()
                else:
                    file.write_bytes(contents)
                with self.assertRaises(ValueError):
                    model_pack.install(source, dest)
                self.assertFalse(dest.exists())
                self.assertEqual(list(source.parent.iterdir()), [source])
