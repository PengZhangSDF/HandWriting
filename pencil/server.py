# SPDX-License-Identifier: AGPL-3.0-only
"""Serve only the recorder, with a new private entry URL on every start."""
import argparse
from datetime import datetime
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import time
from urllib.parse import urlsplit
import webbrowser
import zlib
from zipfile import ZipFile, ZIP_DEFLATED
if __package__:
    from .collection import commit, progress, LINES, PLANS, STUDIO
else:
    from collection import commit, progress, LINES, PLANS, STUDIO

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
RECORDINGS = ROOT / "recordings"
MAX_BYTES = 32 * 1024**2
UPLOAD_TIMEOUT = 120
COLLECTIONS = {"collect": False, "sentence": True, "sentence2": "targeted",
               "sentence3": "batch3", "blind": "blind"}
RECORDER_ASSETS = {
    "": ("index.html", "text/html; charset=utf-8"),
    "style.css": ("style.css", "text/css"),
    "devices.html": ("devices.html", "text/html; charset=utf-8"),
    "devices.css": ("devices.css", "text/css"),
    "devices.js": ("devices.js", "text/javascript"),
    "pen.js": ("pen.js", "text/javascript"),
    "app.js": ("app.js", "text/javascript"),
    "flow.js": ("flow.js", "text/javascript"),
}
ASSETS = {**RECORDER_ASSETS,
          "plan.json": ("plan.json", "application/json"),
          "sentences.json": ("sentences.json", "application/json"),
          "sentence-batch2.json": ("sentence_batch2.json", "application/json"),
          "sentence-batch3.json": ("sentence_batch3.json", "application/json"),
          "blind.json": ("blind.json", "application/json"),
          "InkPad.swiftpm.zip": ("run/InkPad.swiftpm.zip", "application/zip")}


def validate(doc):
    def check(condition):
        if not condition:
            raise ValueError("Invalid recording")

    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    check(isinstance(doc, dict) and doc.get("schema") == "paperink/1")
    check(doc.get("source") in ("web-pointer", "webkit-pointer", "uikit"))
    if doc["source"] == "web-pointer":
        check(doc["canvas"].get("unit") == "css-px")
    for k in ("width", "height"):
        check(number(doc["canvas"][k]) and 0 < doc["canvas"][k] <= 32768)
    strokes = doc["strokes"]
    check(isinstance(strokes, list) and len(strokes) > 0)
    for s in strokes:
        pts = s["points"]
        check(s["tool"] in ("pen", "mouse") and isinstance(pts, list) and len(pts) > 0)
        for p in pts:
            check(all(number(p[k]) for k in ("x", "y", "t", "width")))
            check(0 < p["width"] <= 100 and p["phase"] in ("down", "move", "up", "cancel"))
            check(p.get("pressure") is None or
                  (number(p["pressure"]) and 0 <= p["pressure"] <= 1))
    check(isinstance(doc.get("hover", []), list))
    return doc


def save(doc, folder):
    validate(doc)
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4) + ".json"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as f:
        tmp = Path(f.name)
        try:
            f.write(json.dumps(doc, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")).encode())
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(folder / name)
    return name


class Recorder(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Keep the entry URL out of request logs.

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def reply(self, status, body=b"", mime="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        try:
            self.end_headers()
            if body:
                self.wfile.write(body)
        except OSError:
            # The file may already be committed. Never turn a lost acknowledgement
            # into a second response or a false storage error.
            self.close_connection = True
            if self.command == "POST":
                print(datetime.now().isoformat(timespec="seconds"),
                      "response disconnected", status, flush=True)

    def route(self):
        if self.headers.get("Host") not in self.server.hosts or not self.path.startswith(self.server.prefix):
            return None
        return self.path[len(self.server.prefix):]

    def do_GET(self):
        if self.path == "/" and self.headers.get("Host") in self.server.hosts:
            body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
            <meta name="viewport" content="width=device-width,initial-scale=1">
            <title>纸上 · 笔迹采集</title>
            <h1>笔迹采集服务已连接</h1>
            <p>请扫描电脑上的采集二维码，或在平板浏览器中打开包含完整路径的专属链接。</p>
            <p>连接编号 {self.server.session_id}</p></html>"""
            return self.reply(200, body.encode(), "text/html; charset=utf-8")
        profile = self.server.profile
        if profile and self.route() in self.server.progress_routes:
            mode = self.server.progress_routes[self.route()]
            result = progress(self.server.folder, sentences=mode)
            result.update(profile=profile.id, name=profile.name, mode=mode, prompts=self.server.plans[mode])
            if self.server.studio:
                result["studio"] = True
            return self.reply(200, json.dumps(result).encode(), "application/json")
        if profile and self.route() not in RECORDER_ASSETS:
            return self.reply(404)
        if self.route() in ("sentence-progress", "sentence2-progress", "sentence3-progress", "blind-progress"):
            mode = {"blind-progress": "blind", "sentence2-progress": "targeted",
                    "sentence3-progress": "batch3"}.get(self.route(), True)
            result = progress(self.server.folder, sentences=mode)
            return self.reply(200, json.dumps(result).encode(), "application/json")
        if self.route() == "progress":
            return self.reply(200, json.dumps(progress(self.server.folder)).encode(), "application/json")
        asset = ASSETS.get(self.route())
        if not asset or not (ROOT / asset[0]).is_file():
            return self.reply(404)
        return self.reply(200, (ROOT / asset[0]).read_bytes(), asset[1])

    def reject_upload(self, status):
        # Windows can reset a connection with unread request bytes and discard
        # the error response. Drain small in-flight uploads without parsing them.
        self.reply(status)
        try:
            remaining = min(int(self.headers.get("Content-Length", 0)), 512 * 1024)
            deadline = time.monotonic() + .25
            while remaining > 0 and (timeout := deadline - time.monotonic()) > 0:
                self.connection.settimeout(timeout)
                chunk = self.rfile.read1(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (OSError, ValueError):
            pass

    def do_POST(self):
        route = self.route()
        profile = self.server.profile
        allowed = route in self.server.plans if profile else (route == "save" or route in COLLECTIONS)
        if not allowed or self.headers.get("Origin") not in self.server.origins:
            return self.reject_upload(403)
        encoding = self.headers.get("Content-Encoding", "identity").lower().strip()
        if self.headers.get_content_type() != "application/json" or encoding not in ("identity", "gzip"):
            return self.reject_upload(415)
        try:
            size = int(self.headers["Content-Length"])
        except (ValueError, TypeError):
            return self.reply(411)
        if not 0 < size <= MAX_BYTES:
            return self.reject_upload(413)
        started = time.monotonic()
        wire = bytearray()

        def finish(status, reason, body=b"", mime="text/plain"):
            if status != 201 or route.startswith("sentence") or size >= 65536:
                print(datetime.now().isoformat(timespec="seconds"), route, status, reason,
                      encoding, f"{len(wire)}/{size}B", f"{time.monotonic()-started:.2f}s", flush=True)
            return self.reply(status, body, mime)

        try:
            while len(wire) < size:
                remaining = UPLOAD_TIMEOUT - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(remaining)
                chunk = self.rfile.read1(min(65536, size - len(wire)))
                if not chunk:
                    return finish(408, "incomplete")
                wire.extend(chunk)
            self.connection.settimeout(20)
        except TimeoutError:
            return finish(408, "timeout")
        except OSError:
            return finish(408, "disconnected")

        raw = wire
        if encoding == "gzip":
            # Bound expanded data too. Only accept one complete gzip member with a valid CRC.
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            try:
                raw = decoder.decompress(wire, MAX_BYTES + 1)
            except zlib.error:
                return finish(422, "bad-gzip")
            if len(raw) > MAX_BYTES:
                return finish(413, "expanded-too-large")
            if not decoder.eof or decoder.unused_data:
                return finish(422, "bad-gzip")
        try:
            doc = json.loads(raw)
            if profile:
                result = commit(self.server.folder, validate(doc), sentences=route, profile=profile.id)
            elif route == "save":
                name = save(doc, self.server.folder)
            else:
                result = commit(self.server.folder, validate(doc), sentences=COLLECTIONS[route])
        except FileExistsError:
            return finish(409, "conflict")
        except (AttributeError, ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError):
            return finish(400, "invalid-recording")
        except OSError as exc:
            return finish(507, f"storage-{exc.errno}")
        if route == "save":
            return finish(201, "saved", name.encode())
        return finish(201, f"confirmed-{result['index']}", json.dumps(result).encode(), "application/json")


class StudioServer(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR can route a second window's requests to the
    # first recorder. Signal an occupied port so the caller can pick another.
    allow_reuse_address = False
    allow_reuse_port = False


def server(ip, port, folder=RECORDINGS, public_origin=None, *, profile=None, sentence_only=False, studio=False):
    if (sentence_only or studio) and (not profile or (sentence_only and studio)):
        raise ValueError("Choose one recording session and a profile")
    srv = (StudioServer if studio else ThreadingHTTPServer)((ip, port), Recorder)
    srv.host = "%s:%d" % srv.server_address
    srv.session_id = secrets.token_hex(10)
    srv.hosts = {srv.host}
    srv.origins = {"http://" + srv.host}
    if public_origin:
        srv.hosts.add(urlsplit(public_origin).netloc)
        srv.origins.add(public_origin)
    srv.prefix = "/" + secrets.token_urlsafe(18) + "/"
    srv.profile = profile
    srv.studio = studio
    srv.plans = {"sentence": LINES} if sentence_only else PLANS
    srv.progress_routes = ({"progress": "sentence", "sentence-progress": "sentence"} if sentence_only
                           else {"progress": "latin", "glyphs-progress": "glyphs"})
    if studio:
        srv.plans = {"sentence": LINES, **STUDIO}
        srv.progress_routes = {"progress": "sentence", **{f"{mode}-progress": mode for mode in srv.plans}}
    srv.folder = profile.root / "pencil" / "recordings" if profile else folder
    return srv


def prepare(url, profile=None, *, run=RUN, sentence_only=False):
    run.mkdir(parents=True, exist_ok=True)
    if not profile:
        with ZipFile(run / "InkPad.swiftpm.zip", "w", ZIP_DEFLATED) as z:
            for f in sorted((ROOT / "InkPad.swiftpm").glob("*.swift")):
                z.write(f, f.relative_to(ROOT).as_posix())
    if urlsplit(url).hostname == "127.0.0.1":
        (run / "ipad.png").unlink(missing_ok=True)
        instructions = "下方链接仅限本机访问。请将穿透目标设为 " + html.escape(urlsplit(url).netloc) + "，并配置穿透域名后再用平板打开。"
    else:
        import cv2
        qr = cv2.QRCodeEncoder_create().encode(url)
        qr = cv2.copyMakeBorder(qr, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
        qr = cv2.resize(qr, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
        (run / "ipad.png").write_bytes(cv2.imencode(".png", qr)[1].tobytes())
        instructions = '用平板扫码，在系统浏览器中打开，先点「试笔与支持列表」。<p><img src="ipad.png" alt="连接二维码"></p>'
    title = "纸上 · 笔迹采集"
    records = "../recordings/"
    stop_hint = "双击 stop_pencil.bat 停止服务。"
    if profile:
        title = html.escape(profile.name) + (" · 中文整句连写" if sentence_only else " · 英数连写")
        records = (profile.root / "pencil" / "recordings" / ("sentences" if sentence_only else "latin-v1")).as_uri()
    if sentence_only:
        (run / "stop.bat").write_text('@echo off\nif exist "%~dp0pid" type nul > "%~dp0stop"\n', encoding="ascii")
        stop_hint = "双击此连接页同目录的 stop.bat 停止本档案的中文录入。"
    (run / "connect.html").write_text(f"""<!doctype html><meta charset="utf-8">
    <title>纸上 · 连接平板</title>
    <style>body{{text-align:center;padding:5vh 12px;background:#f5f4ed;color:#183b37;
    font:16px/1.8 "Microsoft YaHei",sans-serif}}img{{width:min(72vw,340px)}}
    a{{color:#196e5c}}h1{{font-size:26px;margin-bottom:4px}}</style>
    <h1>{title}</h1><p>{instructions}</p>
    <a href="{html.escape(url)}">{html.escape(url)}</a>
    <p>请勿分享采集地址。重启后请使用最新链接。<br>
    保存到电脑后，可在 <a href="{records}">recordings</a> 查看文件。
    {stop_hint}</p>""", encoding="utf-8")


def parse_origin(value):
    origin = urlsplit(value)
    if (origin.scheme not in ("http", "https") or not origin.hostname or
            origin.username is not None or origin.path not in ("", "/") or
            origin.query or origin.fragment):
        raise argparse.ArgumentTypeError("Expected a tunnel origin without a path, e.g. https://ink.example.com")
    return f"{origin.scheme}://{origin.netloc.lower()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--lan", action="store_true", help="Use the local IPv4 address on the default route")
    parser.add_argument("--public-origin", type=parse_origin, default=os.getenv("PENCIL_PUBLIC_ORIGIN") or None,
                        help="Exact tunnel origin, e.g. https://ink.example.com")
    parser.add_argument("--alternate-origin", type=parse_origin, action="append", default=[],
                        help="Additional exact origin for the same tunnel")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    writers = parser.add_mutually_exclusive_group()
    writers.add_argument("--latin-profile", help="Bind an English-only session to a profile name or ID")
    writers.add_argument("--sentence-profile", help="Bind Chinese sentences to a profile name or ID")
    parser.add_argument("--resume-url", action="store_true", help="Reuse this session's QR code during a local update")
    args = parser.parse_args()
    if args.lan:
        import ipaddress
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            args.ip = sock.getsockname()[0]
        if not ipaddress.ip_address(args.ip).is_private or args.public_origin:
            parser.error("Use --ip with a trusted LAN address or configure a local tunnel")
    profile = None
    selected = args.latin_profile if args.latin_profile is not None else args.sentence_profile
    sentence_only = args.sentence_profile is not None
    if selected is not None:
        import sys
        sys.path.insert(0, str(ROOT.parent))
        from handwriting import profiles
        matches = [k for k, name in profiles.registry.read()["names"].items()
                   if selected in (k, name)]
        if len(matches) != 1 or args.resume_url:
            parser.error("Choose one existing profile and use a fresh connection URL")
        profile = profiles.registry.get(matches[0])
    public = args.public_origin
    # Keep a concurrent recorder's QR code, process ID and stop signal intact.
    run = RUN / ("sentences-" + profile.id) if sentence_only else RUN
    stop = run / "stop"
    page = run / "connect.html"
    try:
        srv = server(args.ip, args.port, public_origin=public, profile=profile, sentence_only=sentence_only)
    except OSError:
        if not profile and args.open and page.exists() and (run / "pid").exists():
            webbrowser.open(page.as_uri())
            return
        raise
    with srv:
        for alias in args.alternate_origin:
            srv.hosts.add(urlsplit(alias).netloc)
            srv.origins.add(alias)
        if args.resume_url:
            import re
            match = re.search(r'<a href="(https?://[^"]+)"', page.read_text(encoding="utf8"))
            old = urlsplit(match.group(1))
            if (old.netloc != srv.host and args.ip != "127.0.0.1") or not re.fullmatch(r"/[a-zA-Z0-9_-]{24}/", old.path):
                raise ValueError("Cannot resume previous address")
            srv.prefix = old.path
        url = (public or "http://" + srv.host) + srv.prefix
        srv.folder.mkdir(parents=True, exist_ok=True)
        prepare(url, profile, run=run, sentence_only=sentence_only)
        stop.unlink(missing_ok=True)
        (run / "pid").write_text(str(os.getpid()))
        print("Recorder listening on", srv.host, flush=True)
        if args.open:
            webbrowser.open(page.as_uri())
        srv.timeout = 0.5
        try:
            while not stop.exists():
                srv.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            (run / "pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
