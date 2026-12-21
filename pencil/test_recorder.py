# SPDX-License-Identifier: AGPL-3.0-only
import gzip
import json
import socket
from http.client import HTTPConnection
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path
from pencil.inspect_ink import summary, rows
from pencil.server import save, validate, server as create_server
from pencil.collection import commit, progress, destination


def example():
    p = dict(x=0, y=0, t=0, phase="down", width=1, pressure=0.1,
             initial={"force": 1, "pending": 1}, corrections=[{"force": 2, "pending": 0}])
    q = dict(x=3, y=4, t=10, phase="move", width=3, pressure=0.8)
    r = dict(q, t=20, phase="up", pressure=0)
    return dict(schema="paperink/1", source="uikit", canvas=dict(width=500, height=200, unit="pt"),
                strokes=[dict(tool="pen", points=[p, q, r]),
                         dict(tool="pen", points=[dict(p, t=35), dict(r, t=35)])])


class RecorderTest(unittest.TestCase):
    def test_web_pen_requires_measured_contacts_before_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            task = dict(progress(folder, sentences="han"), profile="demo")
            doc = dict(example(), source="web-pointer", task=task, label=task["text"])
            doc["canvas"]["unit"] = "css-px"
            doc["strokes"] = doc["strokes"][:1]
            pts = doc["strokes"][0]["points"]
            for p in pts:
                p["rawTime"] = p["t"]

            def submit():
                return commit(folder, validate(doc), sentences="han", profile="demo")

            for record, key, value in [(doc["canvas"], "unit", "pt"), (pts[1], "pressure", None),
                                       (pts[1], "pressure", .1), (pts[1], "pressure", .100001),
                                       (pts[0], "rawTime", None), (pts[2], "t", 0),
                                       (doc["strokes"][0], "tool", "mouse")]:
                with self.subTest(key=key, value=value), patch.dict(record, {key:value}):
                    with self.assertRaises(ValueError):
                        submit()
                    self.assertEqual(progress(folder, sentences="han")["index"], 0)
            self.assertEqual(submit()["index"], 1)

    def test_long_upload_retry_and_compression(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            srv = create_server("127.0.0.1", 0, folder)
            thread = Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            task = progress(folder, sentences="batch3")
            doc = dict(example(), sentence=task, label=task["text"],
                       hover=[dict(x=1.5, y=2, t=i) for i in range(100000)])
            raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
            packed = gzip.compress(raw, compresslevel=1)
            self.assertGreater(len(raw), 2_500_000)

            def post(body, encoding="gzip", truncate=False):
                headers = {"Origin": "http://" + srv.host, "Content-Type": "application/json",
                           "Content-Encoding": encoding, "Content-Length": str(len(body))}
                conn = HTTPConnection(*srv.server_address, timeout=8)
                try:
                    conn.request("POST", srv.prefix + "sentence3", body[:-100] if truncate else body, headers)
                    if truncate:
                        conn.sock.shutdown(socket.SHUT_WR)
                    reply = conn.getresponse()
                    return reply.status, reply.read()
                finally:
                    conn.close()

            self.assertEqual(post(raw, "identity", truncate=True)[0], 408)
            self.assertEqual(post(packed, truncate=True)[0], 408)
            self.assertEqual(post(packed[:-1])[0], 422)
            self.assertEqual(post(packed + b"extra")[0], 422)
            self.assertEqual(post(packed, "unknown")[0], 415)
            with patch("pencil.server.MAX_BYTES", len(raw)-1):
                self.assertEqual(post(packed)[0], 413)
            self.assertEqual(progress(folder, sentences="batch3")["index"], 0)
            with patch("pencil.server.commit", side_effect=OSError(28, "disk full")):
                self.assertEqual(post(packed)[0], 507)
            status, reply = post(packed)
            self.assertEqual(status, 201)
            self.assertEqual(json.loads(reply)["index"], 1)
            self.assertEqual(post(raw, "identity"), (status, reply))
            path = destination(folder, 0, sentences="batch3")
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(len(json.loads((path.parent / "manifest.json").read_bytes())), 1)

    def test_sentences(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            task = progress(folder, sentences=True)
            doc = dict(example(), sentence=task, label=task["text"])
            self.assertEqual(task["text"], "今天的风很轻")
            self.assertEqual(commit(folder, doc, sentences=True)["index"], 1)
            self.assertEqual(commit(folder, doc, sentences=True)["index"], 1)
            self.assertEqual(progress(folder)["index"], 0)
            record = destination(folder, 0, sentences=True)
            self.assertEqual(json.loads(record.read_bytes()), doc)
            self.assertEqual(len(json.loads((record.parent/"manifest.json").read_bytes())), 1)
            with self.assertRaises(ValueError):
                commit(folder, dict(doc, label="错句"), sentences=True)
            with self.assertRaises(FileExistsError):
                commit(folder, dict(doc, edited=True), sentences=True)

    def test_sentence_profile_only_accepts_its_own_lines(self):
        with tempfile.TemporaryDirectory() as temp:
            profile = SimpleNamespace(id="demo", name="示例", root=Path(temp))
            with create_server("127.0.0.1", 0, profile=profile, sentence_only=True) as srv:
                thread = Thread(target=srv.serve_forever, daemon=True)
                thread.start()

                def request(route, doc=None):
                    conn = HTTPConnection(*srv.server_address, timeout=3)
                    try:
                        body = json.dumps(doc).encode() if doc else None
                        conn.request("POST" if doc else "GET", srv.prefix + route, body,
                                     {"Origin": "http://" + srv.host, "Content-Type": "application/json"})
                        response = conn.getresponse()
                        return response.status, response.read()
                    finally:
                        conn.close()

                try:
                    status, raw = request("progress")
                    self.assertEqual(status, 200)
                    info = json.loads(raw)
                    self.assertEqual((info["profile"], info["mode"], info["total"]), ("demo", "sentence", 40))
                    self.assertEqual(info["prompts"][0], ["sentence", "今天的风很轻"])
                    self.assertEqual(request("glyphs-progress")[0], 404)
                    task = {k: info[k] for k in ("index", "split", "text", "total")}
                    doc = dict(example(), sentence=task, label=task["text"])
                    self.assertEqual(request("sentence", doc)[0], 400)
                    task["profile"] = "other"
                    self.assertEqual(request("sentence", doc)[0], 400)
                    task["profile"] = profile.id
                    for route in ("collect", "save", "latin", "glyphs", "sentence2", "sentence3", "blind"):
                        self.assertEqual(request(route, doc)[0], 403)
                    self.assertEqual(request("sentence", doc)[0], 201)
                    self.assertEqual(json.loads(request("progress")[1])["index"], 1)
                    target = profile.root / "pencil" / "recordings" / "sentences" / "line-0001.json"
                    self.assertEqual(json.loads(target.read_bytes()), doc)
                finally:
                    srv.shutdown()
                    thread.join(timeout=3)

    def test_targeted_sentences_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            old_first = destination(folder, 0, sentences=True)
            old_first.parent.mkdir(parents=True)
            old_first.write_text("{}", encoding="utf8")

            task = progress(folder, sentences="targeted")
            self.assertEqual(task["index"], 0)
            self.assertEqual(task["total"], 20)
            self.assertEqual(progress(folder, sentences=True)["index"], 1)
            doc = dict(example(), sentence=task, label=task["text"])
            next_task = commit(folder, doc, sentences="targeted")

            self.assertEqual(next_task["index"], 1)
            self.assertEqual(destination(folder, 0, sentences="targeted").name, "line-0041.json")
            self.assertEqual(progress(folder, sentences=True)["index"], 1)
            self.assertEqual(json.loads(destination(folder, 0, sentences="targeted").read_bytes()), doc)

    def test_batch3_sentences_are_isolated_and_writer_unverified(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            task = progress(folder, sentences="batch3")
            self.assertEqual(task["index"], 0)
            self.assertEqual(task["total"], 60)
            self.assertEqual(progress(folder, sentences=True)["index"], 0)
            doc = dict(example(), sentence=task, label=task["text"])
            self.assertEqual(commit(folder, doc, sentences="batch3")["index"], 1)
            path = destination(folder, 0, sentences="batch3")
            self.assertTrue(path.is_file())
            self.assertFalse(destination(folder, 0, sentences=True).exists())
            rows = json.loads((path.parent / "manifest.json").read_text("utf8"))
            self.assertEqual(rows[0]["writer"], "unverified-batch3")

    def test_targeted_sentence_http_route(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            srv = create_server("127.0.0.1", 0, folder)
            thread = Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            conn = HTTPConnection(*srv.server_address, timeout=3)
            try:
                conn.request("GET", srv.prefix + "sentence2-progress")
                response = conn.getresponse()
                task = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertEqual(task["total"], 20)

                doc = dict(example(), sentence=task, label=task["text"])
                body = json.dumps(doc).encode()
                conn.request("POST", srv.prefix + "sentence2", body=body,
                             headers={"Origin": "http://" + srv.host,
                                      "Content-Type": "application/json"})
                response = conn.getresponse()
                next_task = json.loads(response.read())
                self.assertEqual(response.status, 201)
                self.assertEqual(next_task["index"], 1)
                self.assertTrue(destination(folder, 0, sentences="targeted").is_file())
            finally:
                conn.close()
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=3)

    def test_batch3_sentence_http_route(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            srv = create_server("127.0.0.1", 0, folder)
            thread = Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            conn = HTTPConnection(*srv.server_address, timeout=3)
            try:
                conn.request("GET", srv.prefix + "sentence3-progress")
                response = conn.getresponse()
                task = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertEqual(task["total"], 60)

                doc = dict(example(), sentence=task, label=task["text"])
                conn.request("POST", srv.prefix + "sentence3", body=json.dumps(doc).encode(),
                             headers={"Origin": "http://" + srv.host,
                                      "Content-Type": "application/json"})
                response = conn.getresponse()
                next_task = json.loads(response.read())
                self.assertEqual(response.status, 201)
                self.assertEqual(next_task["index"], 1)
                self.assertTrue(destination(folder, 0, sentences="batch3").is_file())
                self.assertFalse(destination(folder, 0, sentences=True).exists())
            finally:
                conn.close()
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=3)

    def test_guided(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            task = progress(folder)
            doc = dict(example(), task=task, label=task["text"])
            self.assertEqual(task["text"], "永")
            next_task = commit(folder, doc)
            self.assertEqual(next_task["index"], 1)
            self.assertEqual(commit(folder, doc), next_task)
            file = destination(folder, 0)
            rows = json.loads((file.parent / "manifest.json").read_text("utf8"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["text"], "永")
            self.assertEqual(json.loads(file.read_bytes()), doc)
            with self.assertRaises(FileExistsError):
                commit(folder, dict(doc, comment="different"))
            doc["strokes"][0]["interrupted"] = True
            with self.assertRaises(ValueError):
                commit(folder, doc)

    def test_motion(self):
        points = list(rows(example()))
        self.assertEqual(points[0]["force"], 2)
        self.assertEqual(points[1]["speed"], 500)
        self.assertEqual(points[2]["acceleration"], -50000)
        self.assertEqual(points[3]["pause_ms"], 15)
        self.assertIsNone(points[4]["speed"])
        self.assertIn("0.1 – 0.8", summary(example()))

    def test_storage(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            doc = example()
            doc["label"] = "试写"
            a, b = save(doc, folder), save(doc, folder)
            self.assertNotEqual(a, b)
            self.assertEqual(json.loads((folder / a).read_text(encoding="utf-8")), doc)

    def test_bad_input(self):
        for key, val in [("pressure", -1), ("width", 0), ("t", float("nan")), ("x", "x")]:
            doc = example()
            doc["strokes"][0]["points"][0][key] = val
            with self.assertRaises(ValueError):
                validate(doc)


if __name__ == "__main__":
    unittest.main()
