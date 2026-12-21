# SPDX-License-Identifier: AGPL-3.0-only
"""Loopback-only review UI for sentence character boundaries."""

from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inkmotion.line_data import clean as clean_strokes, segment as suggest_stroke_cuts
from inkmotion.paperink import read as read_page
if __package__:
    from .collection import LINES
    from .sentence_alignment import annotation_directory, load_alignment, load_source, ordered_stroke_points, records, save_alignment
else:
    from collection import LINES
    from sentence_alignment import annotation_directory, load_alignment, load_source, ordered_stroke_points, records, save_alignment


HOST = "127.0.0.1"
PORT = 8766
ROOT = Path(__file__).resolve().parent
MAX_BODY = 1024 * 1024
LINE_NAME = re.compile(r"line-\d{4}\.json\Z")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key in suggestion data: {key}")
        result[key] = value
    return result


def _boundaries_for_cuts(record: dict, ends) -> list[dict[str, int]]:
    stroke_count = len(record["doc"]["strokes"])
    if (
        not isinstance(ends, list)
        or len(ends) != len(record["text"])
        or any(type(end) is not int for end in ends)
        or any(start >= end for start, end in zip([0, *ends], ends))
        or ends[-1] != stroke_count
    ):
        raise ValueError(f"{record['path']}: invalid cumulative stroke ends")
    first_points = {}
    for stroke_index, point_index, _ in record["points"]:
        first_points.setdefault(stroke_index, point_index)
    if list(first_points) != list(range(stroke_count)) or any(first_points.values()):
        raise ValueError(f"{record['path']}: missing first stroke points")
    return [
        {"stroke_index": end, "point_index": first_points[end]}
        for end in ends[:-1]
    ]


def _suggestions(record: dict, root: Path | None = None) -> dict:
    root = root or PROJECT_ROOT
    automatic = None
    automatic_note = None
    page_path = root / "pencil" / "recordings" / "sentences" / record["path"]
    page = read_page(page_path)
    if page.sha != record["sha256"]:
        raise ValueError("sentence source changed while preparing suggestions")
    # A whole-stroke proposal is impossible in this case, regardless of
    # pressure quality. Keep the page available for point-level inspection.
    if len(page.complete) < len(record["text"]):
        automatic_note = "笔数少于字数，需检查笔内跨字边界"
    elif not page.complete.all() or not (page.measured == (page.phase < 2)).all():
        automatic_note = "笔画不完整或接触压力无效，无法用于训练"
    else:
        automatic_ends = suggest_stroke_cuts(clean_strokes(page), len(record["text"]))
        automatic = _boundaries_for_cuts(record, automatic_ends)

    return {
        "automatic": automatic,
        "automatic_note": automatic_note,
    }


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def _reply(self, status: int, body: bytes = b"", mime: str = "application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value):
        return self._reply(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def _local_request(self, *, require_origin: bool = False) -> bool:
        if self.client_address[0] not in {"127.0.0.1", "::1"}:
            return False
        host = f"{HOST}:{self.server.server_port}"
        if self.headers.get("Host") != host:
            return False
        return not require_origin or self.headers.get("Origin") == f"http://{host}"

    def _line_name(self, path: str) -> str | None:
        name = unquote(path.rsplit("/", 1)[-1])
        if not LINE_NAME.fullmatch(name):
            return None
        if self.server.profile and not 1 <= int(name[5:9]) <= len(LINES):
            return None
        return name

    def do_GET(self):
        if not self._local_request():
            return self._json(403, {"error": "local access only"})
        path = urlsplit(self.path).path
        root = self.server.root
        if path == "/":
            try:
                page = (ROOT / "align.html").read_text("utf8")
                name = self.server.profile.name if self.server.profile else "默认档案"
                page = page.replace("{{profile}}", html.escape(name))
                return self._reply(200, page.encode(), "text/html; charset=utf-8")
            except OSError:
                return self._json(500, {"error": "review UI unavailable"})
        if path == "/align.js":
            try:
                with (ROOT / "align.js").open("rb") as f:
                    return self._reply(200, f.read(), "text/javascript; charset=utf-8")
            except OSError:
                return self._json(500, {"error": "review UI unavailable"})
        if path == "/align.css":
            try:
                with (ROOT / "align.css").open("rb") as f:
                    return self._reply(200, f.read(), "text/css; charset=utf-8")
            except OSError:
                return self._json(500, {"error": "review UI unavailable"})
        if path == "/api/lines":
            try:
                return self._json(200, records(root=root, limit=len(LINES) if self.server.profile else None))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                return self._json(400, {"error": str(exc)})
        if path.startswith("/api/line/"):
            name = self._line_name(path)
            if not name:
                return self._json(404, {"error": "unknown sentence"})
            try:
                item = load_source(name, root=root)
                sidecar_path = annotation_directory(root) / f"{name[:-5]}.align.json"
                sidecar = load_alignment(name, root=root) if sidecar_path.exists() else None
                doc = item["doc"]
                payload = {
                    "path": item["path"],
                    "text": item["text"],
                    "sha256": item["sha256"],
                    "canvas": doc["canvas"],
                    "strokes": [
                        {"points": [
                            {"point_index": point_index, "x": p["x"], "y": p["y"],
                             "t": p.get("rawTime", p["t"]),
                             "width": p["width"], "pressure": p.get("pressure"),
                             "phase": p.get("phase", "move")}
                            for point_index, p in ordered_stroke_points(stroke)
                        ]}
                        for stroke in doc["strokes"]
                    ],
                    "alignment": sidecar,
                    "suggestions": _suggestions(item, root),
                }
                return self._json(200, payload)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                return self._json(400, {"error": str(exc)})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._local_request(require_origin=True):
            return self._json(403, {"error": "local same-origin access only"})
        path = urlsplit(self.path).path
        name = self._line_name(path) if path.startswith("/api/line/") else None
        if not name:
            return self._json(404, {"error": "unknown sentence"})
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "application/json required"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self._json(413, {"error": "invalid request size"})
            data = json.loads(self.rfile.read(length), object_pairs_hook=_unique_object)
            if not isinstance(data, dict) or type(data.get("reviewed")) is not bool:
                return self._json(400, {"error": "invalid review payload"})
            root = self.server.root
            if self.server.profile and data.get("sha256") != load_source(name, root=root)["sha256"]:
                return self._json(409, {"error": "录入档案或原稿已变化，请重新打开复核页"})
            result = save_alignment(name, data.get("boundaries", []), root=root,
                                    reviewed=data["reviewed"], overwrite=True)
            sidecar = load_alignment(name, root=root)
            return self._json(200, {"path": result.name, "status": sidecar["status"]})
        except FileExistsError:
            return self._json(409, {"error": "alignment already exists"})
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            return self._json(400, {"error": str(exc)})


def review_server(profile=None):
    server = ThreadingHTTPServer((HOST, 0 if profile else PORT), ReviewHandler)
    server.profile = profile
    server.root = profile.root if profile else PROJECT_ROOT
    return server


def main():
    server = review_server()
    print(f"Sentence alignment review: http://{HOST}:{PORT}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
