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
from handwriting import model_catalog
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
        worker = (model_pack.ROOT / "handwriting/render/ink_r4_worker.py").read_text("utf8")
        for release in model_catalog.RELEASES.values():
            self.assertIn(release.digest, worker)
            self.assertIn(release.name, worker)
        self.assertEqual(ink_release.PACKAGE.digest, ink_release.PACKAGE_VERSION)
        self.assertEqual(ink_release.VERSION, model_catalog.ORIGINAL.digest)
        self.assertEqual(model_pack.STORE / ink_release.RELEASE, ink_release.STORE)

    def pack(self, variant="original"):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "source"
        release = model_catalog.RELEASES[variant]
        folder = source / release.name
        folder.mkdir(parents=True)
        weight = folder / "weight.bin"
        weight.write_bytes(b"shared")
        manifest = folder / "files.json"
        manifest.write_text(json.dumps(dict(version=release.name, files={
            weight.name: sha256(weight.read_bytes()).hexdigest()
        })), "utf8")
        (source / release.active).write_bytes(b"active")
        (source / "layout").mkdir()
        (source / "layout/native-scale.json").write_bytes(b"scale")
        self.enterContext(patch.object(model_pack, "SCALE", sha256(b"scale").hexdigest()))
        test_release = release._replace(count=1, digest=sha256(manifest.read_bytes()).hexdigest(),
                                        active_digest=sha256(b"active").hexdigest())
        self.enterContext(patch.dict(model_pack.RELEASES, {variant: test_release}))
        if variant == "mini":
            (source / "mathwriting").mkdir()
            (source / "mathwriting/page.npz").write_bytes(b"page")
            self.enterContext(patch.object(model_pack, "MATH", {"page.npz": sha256(b"page").hexdigest()}))
        return source, weight, root / "installed"

    def test_only_pinned_files_installed(self):
        source, weight, dest = self.pack()
        (weight.parent / "data.mdb").write_bytes(b"database")
        (source / "user.npz").write_bytes(b"private")
        self.assertEqual(model_pack.install(source / ".." / source.name, dest), 4)
        self.assertEqual(model_pack.check(dest), 4)
        self.assertEqual({f.relative_to(dest).as_posix() for f in dest.rglob("*") if f.is_file()},
                         {n for n, _ in model_pack.entries(source)})
        with self.assertRaisesRegex(ValueError, "已存在"):
            model_pack.install(source, dest)

    def test_mini_has_no_other_engines_and_can_coexist(self):
        source, weight, dest = self.pack("mini")
        for name in ("IM-S1-R4", "IM-S1-R4-Compact", "private"):
            (source / name).mkdir()
            (source / name / "extra").touch()
        (weight.parent / "frozen.py").touch()
        (source / "mathwriting/user.json").touch()
        self.assertEqual(model_pack.install(source, dest), 5)
        self.assertEqual(model_pack.detect(dest), "mini")
        self.assertEqual({f.relative_to(dest).as_posix() for f in dest.rglob("*") if f.is_file()},
                         {n for n, _ in model_pack.entries(source)})
        original, _, _ = self.pack()
        self.assertEqual(model_pack.install(original, dest), 4)
        self.assertEqual(model_pack.check(dest, variant="original"), 4)
        self.assertEqual(model_pack.check(dest), 5)
        self.assertEqual(model_pack.check(dest, variant="math"), 1)

    def test_existing_shared_data_never_overwritten(self):
        source, _, dest = self.pack("mini")
        dest.mkdir()
        (dest / "layout").mkdir()
        scale = dest / "layout/native-scale.json"
        scale.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            model_pack.install(source, dest)
        self.assertEqual(scale.read_bytes(), b"existing")
        self.assertEqual(list(dest.iterdir()), [scale.parent])

    def test_ocr_installs_independently_and_rejects_tampering(self):
        source, _, dest = self.pack("mini")
        folder = source / "note-ocr"
        folder.mkdir()
        (folder / "user.jpg").touch()
        (folder / "recognizer.onnx").write_bytes(b"test")
        with patch.object(model_pack, "OCR", {"recognizer.onnx": sha256(b"test").hexdigest()}):
            self.assertEqual(model_pack.install(source, dest, "mini"), 5)
            self.assertFalse((dest / "note-ocr").exists())
            self.assertEqual(model_pack.install(source, dest, "ocr"), 1)
            self.assertFalse((dest / "note-ocr/user.jpg").exists())
            self.assertEqual(model_pack.install(source, dest, "ocr"), 1)
            (dest / "note-ocr/recognizer.onnx").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model_pack.install(source, dest, "ocr")
            self.assertEqual(model_pack.check(dest, variant="mini"), 5)

    def test_mini_requires_intact_math(self):
        source, _, dest = self.pack("mini")
        (source / "mathwriting/page.npz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_pack.install(source, dest)
        self.assertFalse(dest.exists())

    def test_invalid_pack_leaves_no_installation(self):
        source, weight, dest = self.pack()
        for file, contents in [(weight, b"bad"), (weight, None), (weight.parent / "files.json", b"{}")]:
            with self.subTest(file=file, contents=contents):
                if contents is None:
                    file.unlink()
                else:
                    file.write_bytes(contents)
                with self.assertRaises(ValueError):
                    model_pack.install(source, dest)
                self.assertFalse(dest.exists())
                self.assertEqual(list(source.parent.iterdir()), [source])

    def add_extension(self, source):
        folder = source / "ink-extension"
        folder.mkdir()
        expected = {}
        for name in ("model.json", "weights.pt", "NOTICE.md"):
            data = name.encode()
            (folder / name).write_bytes(data)
            expected[name] = sha256(data).hexdigest()
        self.enterContext(patch.object(model_pack, "EXTENSION", expected))
        (folder / "private.npz").touch()
        return folder

    def test_mini_extension_is_optional_and_upgradable(self):
        source, weight, dest = self.pack("mini")
        self.assertEqual(model_pack.install(source, dest, "mini"), 5)
        self.assertEqual(model_pack.check(dest, variant="mini"), 5)
        folder = self.add_extension(source)
        self.assertEqual(model_pack.install(source, dest, "extension"), 3)
        self.assertEqual(model_pack.check(dest, variant="extension"), 3)
        self.assertEqual(model_pack.check(dest, variant="mini"), 8)
        self.assertFalse((dest / folder.name / "private.npz").exists())
        self.assertEqual((dest / weight.relative_to(source)).read_bytes(), b"shared")
        (dest / folder.name / "weights.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_pack.install(source, dest, "extension")
        self.assertEqual((dest / folder.name / "weights.pt").read_bytes(), b"changed")

    def test_combined_mini_rejects_incomplete_extension(self):
        source, _, dest = self.pack("mini")
        folder = self.add_extension(source)
        (folder / "weights.pt").unlink()
        with self.assertRaisesRegex(ValueError, "weights.pt"):
            model_pack.install(source, dest, "mini")
        self.assertFalse(dest.exists())
        (folder / "weights.pt").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_pack.install(source, dest, "mini")
        self.assertFalse(dest.exists())
        (folder / "weights.pt").write_bytes(b"weights.pt")
        self.assertEqual(model_pack.install(source, dest, "mini"), 8)
        self.assertFalse((dest / folder.name / "private.npz").exists())
