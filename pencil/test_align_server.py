# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pencil.align_server import _boundaries_for_cuts, _suggestions, _unique_object
from pencil.sentence_alignment import load_source
from pencil.test_sentence_alignment import write_record


class AlignmentSuggestionTest(unittest.TestCase):
    def test_cut_ends_map_to_the_next_stroke_start(self):
        record = {
            "path": "line-0001.json",
            "text": "甲乙丙",
            "doc": {"strokes": [{}, {}, {}, {}]},
            "points": [(0, 0, {}), (1, 0, {}), (2, 0, {}), (3, 0, {})],
        }
        self.assertEqual(
            _boundaries_for_cuts(record, [1, 2, 4]),
            [{"stroke_index": 1, "point_index": 0}, {"stroke_index": 2, "point_index": 0}],
        )

    def test_invalid_or_duplicate_cut_data_is_rejected(self):
        record = {
            "path": "line-0001.json",
            "text": "甲乙丙",
            "doc": {"strokes": [{}, {}, {}]},
            "points": [(i, 0, {}) for i in range(3)],
        }
        for ends in ([1, 1, 3], [1, 2], [1, 2, 2]):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                _boundaries_for_cuts(record, ends)
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            json.loads('{"sample": [], "sample": []}', object_pairs_hook=_unique_object)

    def test_too_few_strokes_keeps_automatic_suggestion_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_record(root)
            doc = json.loads(source.read_text(encoding="utf-8"))
            doc["source"] = "webkit-pointer"
            doc["canvas"] = {"width": 100, "height": 100, "unit": "css-px"}
            for stroke in doc["strokes"]:
                for point in stroke["points"]:
                    point["rawTime"] = point["t"]
                    point["pressure"] = 0.4
                    point["width"] = 2
            raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            source.write_bytes(raw)
            manifest = source.parent / "manifest.json"
            rows = json.loads(manifest.read_text(encoding="utf-8"))
            rows[0]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest.write_text(json.dumps(rows), encoding="utf-8")

            record = load_source(source, root=root)
            result = _suggestions(record, root=root)
            self.assertNotIn("legacy", result)
            self.assertIsNone(result["automatic"])
            self.assertIn("笔内跨字", result["automatic_note"])


if __name__ == "__main__":
    unittest.main()
