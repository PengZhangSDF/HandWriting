# SPDX-License-Identifier: AGPL-3.0-only
"""Immutable-source character alignment sidecars for sentence recordings."""

from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable


SCHEMA = "paperink-char-align/1"
FLATTEN = "stroke-dedup-first-xy-pressure-rawtime-stable-v2"
_SOURCE_NAME = re.compile(r"line-\d{4}\.json\Z")


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def sentence_directory(root: Path | None = None) -> Path:
    return (root or project_root()) / "pencil" / "recordings" / "sentences"


def annotation_directory(root: Path | None = None) -> Path:
    return (root or project_root()) / "pencil" / "annotations" / "sentences"


def _source_path(source: str | os.PathLike[str], root: Path | None = None) -> Path:
    base = sentence_directory(root).resolve()
    given = Path(source)
    if given.is_absolute():
        candidate = given
    elif len(given.parts) == 1:
        candidate = base / given
    else:
        candidate = (root or project_root()) / given
    candidate = candidate.resolve(strict=True)
    if candidate.parent != base or not _SOURCE_NAME.fullmatch(candidate.name):
        raise ValueError("source must be a line recording inside recordings/sentences")
    if not candidate.is_file():
        raise ValueError("sentence source is not a file")
    return candidate


def _read_source(path: Path) -> tuple[dict[str, Any], bytes, str]:
    raw = path.read_bytes()
    try:
        doc = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("sentence source is not valid JSON") from exc
    if not isinstance(doc, dict):
        raise ValueError("sentence source must be an object")
    text = doc.get("label")
    sentence = doc.get("sentence")
    if (
        not isinstance(text, str)
        or not text
        or not isinstance(sentence, dict)
        or sentence.get("split") != "sentence"
        or sentence.get("text") != text
    ):
        raise ValueError("source is not a sentence recording or text metadata disagrees")
    if not isinstance(doc.get("strokes"), list):
        raise ValueError("sentence source has no stroke list")
    return doc, raw, text


def ordered_stroke_points(stroke: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """Match training cleanup while retaining each surviving source point index."""
    points = stroke.get("points")
    if not isinstance(points, list):
        raise ValueError("malformed stroke")
    if any(not isinstance(point, dict) for point in points):
        raise ValueError("malformed stroke point")
    if len(points) <= 2:
        return list(enumerate(points))
    middle = list(enumerate(points[1:-1], start=1))

    # WebKit may repeat coalesced samples. Training deduplicates these four
    # channels, keeping the first occurrence before sorting by device time.
    unique_middle = []
    seen = set()
    for item in middle:
        _, point = item
        key = tuple(point.get(name) for name in ("x", "y", "pressure", "rawTime"))
        if key not in seen:
            seen.add(key)
            unique_middle.append(item)

    def timestamp(item):
        index, point = item
        value = point.get("rawTime", point.get("t"))
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("stroke point is missing a finite time")
        return value

    unique_middle.sort(key=timestamp)
    return [(0, points[0]), *unique_middle, (len(points) - 1, points[-1])]


def flatten_points(doc: dict[str, Any]) -> list[tuple[int, int, dict[str, Any]]]:
    """Return stroke-major points with stable rawTime order and raw source indices."""
    flattened: list[tuple[int, int, dict[str, Any]]] = []
    for stroke_index, stroke in enumerate(doc.get("strokes", [])):
        if not isinstance(stroke, dict):
            raise ValueError("malformed stroke")
        for point_index, point in ordered_stroke_points(stroke):
            if not isinstance(point, dict) or point.get("phase") == "hover":
                raise ValueError("stroke points must be contact samples")
            flattened.append((stroke_index, point_index, point))
    if not flattened:
        raise ValueError("sentence contains no contact samples")
    return flattened


def load_source(
    source: str | os.PathLike[str], *, root: Path | None = None
) -> dict[str, Any]:
    """Load one sentence with verified provenance and raw point-index mappings."""
    path = _source_path(source, root)
    doc, raw, text = _read_source(path)
    digest = sha256(raw).hexdigest()
    _verify_manifest(path, digest, text)
    points = flatten_points(doc)
    return {
        "path": path.name,
        "text": text,
        "sha256": digest,
        "doc": doc,
        "points": points,
        "point_count": len(points),
    }


def _validate_boundaries(
    text: str,
    boundaries: Iterable[dict[str, int]],
    points: list[tuple[int, int, dict[str, Any]]],
) -> list[dict[str, int]]:
    if not isinstance(text, str) or not text:
        raise ValueError("text must contain at least one character")
    values = list(boundaries)
    if len(values) != len(text) - 1:
        raise ValueError("boundary count must equal character count minus one")
    point_positions = {(stroke, point): i for i, (stroke, point, _) in enumerate(points)}
    positions = []
    for value in values:
        if (
            not isinstance(value, dict)
            or set(value) != {"stroke_index", "point_index"}
            or type(value["stroke_index"]) is not int
            or type(value["point_index"]) is not int
        ):
            raise ValueError("boundaries must identify an original stroke and point")
        locator = (value["stroke_index"], value["point_index"])
        if locator not in point_positions:
            raise ValueError("boundary does not identify a source point")
        positions.append(point_positions[locator])
    if any(position <= 0 or position >= len(points) for position in positions):
        raise ValueError("boundaries must leave at least one point for every character")
    if any(left >= right for left, right in zip(positions, positions[1:])):
        raise ValueError("boundaries must be strictly increasing")
    return values


def _verify_manifest(path: Path, digest: str, text: str) -> None:
    manifest_path = path.parent / "manifest.json"
    if not manifest_path.exists():
        raise ValueError("sentence manifest is missing")
    try:
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("sentence manifest is unreadable") from exc
    if not isinstance(rows, list):
        raise ValueError("sentence manifest must be a list")
    matches = [row for row in rows if isinstance(row, dict) and row.get("path") == path.name]
    if (
        len(matches) != 1
        or matches[0].get("sha256") != digest
        or matches[0].get("text") != text
        or matches[0].get("writer") != "ipad"
    ):
        raise ValueError("sentence source does not match its manifest hash")


def create_alignment(
    source: str | os.PathLike[str],
    boundaries: Iterable[dict[str, int]],
    *,
    root: Path | None = None,
    reviewed: bool = False,
) -> dict[str, Any]:
    record = load_source(source, root=root)
    values = _validate_boundaries(record["text"], boundaries, record["points"])
    return {
        "schema": SCHEMA,
        "source": {"dataset": "sentences", "path": record["path"], "sha256": record["sha256"]},
        "text": record["text"],
        "flatten": FLATTEN,
        "boundaries": values,
        "status": "reviewed" if reviewed else "draft",
    }


def validate_alignment(
    alignment: dict[str, Any],
    source: str | os.PathLike[str] | None = None,
    *,
    root: Path | None = None,
    require_reviewed: bool = False,
) -> dict[str, Any]:
    if not isinstance(alignment, dict) or alignment.get("schema") != SCHEMA:
        raise ValueError("unsupported alignment schema")
    if alignment.get("flatten") != FLATTEN:
        raise ValueError("unsupported point flattening order")
    if alignment.get("status") not in {"draft", "reviewed"}:
        raise ValueError("invalid alignment status")
    if require_reviewed and alignment.get("status") != "reviewed":
        raise ValueError("alignment has not been reviewed")
    ref = alignment.get("source")
    if not isinstance(ref, dict) or ref.get("dataset") != "sentences":
        raise ValueError("only sentence sources can be aligned")
    source_name = source if source is not None else ref.get("path")
    if not isinstance(source_name, (str, os.PathLike)):
        raise ValueError("missing sentence source path")
    path = _source_path(source_name, root)
    if ref.get("path") != path.name:
        raise ValueError("alignment source path does not match")
    doc, raw, text = _read_source(path)
    digest = sha256(raw).hexdigest()
    if ref.get("sha256") != digest:
        raise ValueError("sentence source hash changed since annotation")
    if alignment.get("text") != text:
        raise ValueError("alignment text does not match source")
    _verify_manifest(path, digest, text)
    points = flatten_points(doc)
    boundaries = _validate_boundaries(text, alignment.get("boundaries", []), points)
    return {"doc": doc, "points": points, "boundaries": boundaries, "text": text}


def character_point_groups(
    alignment: dict[str, Any],
    source: str | os.PathLike[str] | None = None,
    *,
    root: Path | None = None,
    require_reviewed: bool = False,
) -> list[list[tuple[int, int, dict[str, Any]]]]:
    """Partition every pen-down sample by character, including mid-stroke cuts."""
    checked = validate_alignment(alignment, source, root=root, require_reviewed=require_reviewed)
    point_positions = {
        (stroke, point): i
        for i, (stroke, point, _) in enumerate(checked["points"])
    }
    cuts = [point_positions[(item["stroke_index"], item["point_index"])] for item in checked["boundaries"]]
    edges = [0, *cuts, len(checked["points"])]
    return [checked["points"][start:end] for start, end in zip(edges, edges[1:])]


def save_alignment(
    source: str | os.PathLike[str],
    boundaries: Iterable[dict[str, int]],
    *,
    root: Path | None = None,
    reviewed: bool = False,
    overwrite: bool = False,
) -> Path:
    alignment = create_alignment(source, boundaries, root=root, reviewed=reviewed)
    validate_alignment(alignment, root=root)
    output_dir = annotation_directory(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{alignment['source']['path'][:-5]}.align.json"
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    raw = json.dumps(alignment, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".part", dir=output_dir)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        Path(tmp_name).replace(output)
    finally:
        Path(tmp_name).unlink(missing_ok=True)
    return output


def load_alignment(
    source: str | os.PathLike[str],
    *,
    root: Path | None = None,
    require_reviewed: bool = False,
) -> dict[str, Any]:
    path = _source_path(source, root)
    sidecar = annotation_directory(root) / f"{path.stem}.align.json"
    try:
        alignment = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("alignment sidecar is missing or unreadable") from exc
    validate_alignment(alignment, path, root=root, require_reviewed=require_reviewed)
    return alignment


def records(*, root: Path | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    """List valid sentence sources for a review UI without exposing blind data."""
    directory = sentence_directory(root).resolve()
    if not directory.is_dir():
        return []
    result = []
    for path in sorted(directory.glob("line-*.json")):
        if limit is not None and (not _SOURCE_NAME.fullmatch(path.name) or not 1 <= int(path.stem[5:]) <= limit):
            continue
        record = load_source(path, root=root)
        sidecar = annotation_directory(root) / f"{path.stem}.align.json"
        status = None
        if sidecar.is_file():
            try:
                status = load_alignment(path, root=root)["status"]
            except ValueError:
                status = "invalid"
        result.append({
            "path": record["path"],
            "text": record["text"],
            "sha256": record["sha256"],
            "point_count": record["point_count"],
            "annotated": status in {"draft", "reviewed"},
            "status": status,
        })
    return result
