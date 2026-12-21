# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    from .sentence_alignment import (
        character_point_groups,
        create_alignment,
        load_alignment,
        load_source,
        records,
        save_alignment,
        validate_alignment,
    )
except ImportError:
    from sentence_alignment import (
        character_point_groups,
        create_alignment,
        load_alignment,
        load_source,
        records,
        save_alignment,
        validate_alignment,
    )


def write_record(root: Path, name: str = "line-0001.json", text: str = "甲乙丙") -> Path:
    directory = root / "pencil" / "recordings" / "sentences"
    directory.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": "paperink/1",
        "label": text,
        "sentence": {"text": text, "split": "sentence", "index": 0, "total": 1},
        "strokes": [
            {"tool": "pen", "points": [
                {"x": 0, "y": 0, "t": 0, "phase": "down"},
                {"x": 1, "y": 0, "t": 1, "phase": "move"},
                {"x": 2, "y": 0, "t": 2, "phase": "move"},
                {"x": 3, "y": 0, "t": 3, "phase": "up"},
            ]},
            {"tool": "pen", "points": [
                {"x": 4, "y": 0, "t": 4, "phase": "down"},
                {"x": 5, "y": 0, "t": 5, "phase": "up"},
            ]},
        ],
        "hover": [{"x": 6, "y": 0, "t": 6, "phase": "hover"}],
    }
    path = directory / name
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    (directory / "manifest.json").write_text(json.dumps([
        {"path": name, "text": text, "writer": "ipad", "sha256": hashlib.sha256(raw).hexdigest()}
    ]), encoding="utf-8")
    return path


class SentenceAlignmentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = write_record(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_raw_point_locators_split_inside_and_between_strokes(self):
        boundaries = [
            {"stroke_index": 0, "point_index": 2},
            {"stroke_index": 1, "point_index": 0},
        ]
        alignment = create_alignment(self.source, boundaries, root=self.root, reviewed=True)
        groups = character_point_groups(alignment, root=self.root, require_reviewed=True)
        self.assertEqual([len(group) for group in groups], [2, 2, 2])
        self.assertEqual(
            [[(s, p) for s, p, _ in group] for group in groups],
            [[(0, 0), (0, 1)], [(0, 2), (0, 3)], [(1, 0), (1, 1)]],
        )
        self.assertEqual(sum(map(len, groups)), load_source(self.source, root=self.root)["point_count"])

    def test_bad_boundary_count_order_and_locator_are_rejected(self):
        for boundaries in (
            [{"stroke_index": 0, "point_index": 2}],
            [{"stroke_index": 0, "point_index": 2}, {"stroke_index": 0, "point_index": 2}],
            [{"stroke_index": 0, "point_index": 2}, {"stroke_index": 8, "point_index": 0}],
        ):
            with self.subTest(boundaries=boundaries), self.assertRaises(ValueError):
                create_alignment(self.source, boundaries, root=self.root)

    def test_time_order_is_stable_and_keeps_original_point_indexes(self):
        doc = json.loads(self.source.read_text(encoding="utf-8"))
        raw_times = [0, 20, 10, 30]
        for point, raw_time in zip(doc["strokes"][0]["points"], raw_times, strict=True):
            point["rawTime"] = raw_time
        raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.source.write_bytes(raw)
        manifest_path = self.source.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest[0]["sha256"] = hashlib.sha256(raw).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        alignment = create_alignment(
            self.source,
            [{"stroke_index": 0, "point_index": 1}, {"stroke_index": 1, "point_index": 0}],
            root=self.root,
        )
        groups = character_point_groups(alignment, root=self.root)
        self.assertEqual(
            [[(stroke, point) for stroke, point, _ in group] for group in groups],
            [[(0, 0), (0, 2)], [(0, 1), (0, 3)], [(1, 0), (1, 1)]],
        )

    def test_duplicate_interior_samples_match_training_cleanup(self):
        doc = json.loads(self.source.read_text(encoding="utf-8"))
        points = doc["strokes"][0]["points"]
        points[1].update(rawTime=20, pressure=0.5, x=1, y=0)
        points[2].update(rawTime=10, pressure=0.4, x=2, y=0)
        duplicate = dict(points[1], width=9)
        points.insert(2, duplicate)
        raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.source.write_bytes(raw)
        manifest_path = self.source.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest[0]["sha256"] = hashlib.sha256(raw).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        record = load_source(self.source, root=self.root)
        first_stroke = [(s, p) for s, p, _ in record["points"] if s == 0]
        self.assertEqual(first_stroke, [(0, 0), (0, 3), (0, 1), (0, 4)])

    def test_manifest_writer_and_text_must_match(self):
        manifest_path = self.source.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest[0]["writer"] = "other"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            load_source(self.source, root=self.root)

    def test_sidecar_write_keeps_source_and_manifest_unchanged(self):
        folder = self.source.parent
        source_before = self.source.read_bytes()
        manifest_path = folder / "manifest.json"
        manifest_before = manifest_path.read_bytes()
        saved = save_alignment(
            self.source,
            [{"stroke_index": 0, "point_index": 2}, {"stroke_index": 1, "point_index": 0}],
            root=self.root,
            reviewed=True,
        )
        self.assertEqual(saved, self.root / "pencil" / "annotations" / "sentences" / "line-0001.align.json")
        self.assertEqual(self.source.read_bytes(), source_before)
        self.assertEqual(manifest_path.read_bytes(), manifest_before)
        self.assertTrue(load_alignment(self.source, root=self.root, require_reviewed=True)["status"] == "reviewed")
        with self.assertRaises(FileExistsError):
            save_alignment(
                self.source,
                [{"stroke_index": 0, "point_index": 1}, {"stroke_index": 1, "point_index": 0}],
                root=self.root,
            )

    def test_changed_source_hash_or_text_is_rejected(self):
        alignment = create_alignment(
            self.source,
            [{"stroke_index": 0, "point_index": 2}, {"stroke_index": 1, "point_index": 0}],
            root=self.root,
        )
        alignment["text"] = "甲乙丁"
        with self.assertRaisesRegex(ValueError, "text"):
            validate_alignment(alignment, root=self.root)
        alignment["text"] = "甲乙丙"
        raw = self.source.read_bytes().replace("甲乙丙".encode(), "甲乙丁".encode())
        self.source.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "hash"):
            validate_alignment(alignment, root=self.root)

    def test_blind_data_is_not_listed_or_accepted(self):
        blind_dir = self.root / "pencil" / "recordings" / "blind"
        blind_dir.mkdir(parents=True)
        blind = blind_dir / "line-0001.json"
        blind.write_text("{}", encoding="utf-8")
        self.assertEqual([row["path"] for row in records(root=self.root)], ["line-0001.json"])
        with self.assertRaises(ValueError):
            create_alignment(blind, [], root=self.root)


if __name__ == "__main__":
    unittest.main()
