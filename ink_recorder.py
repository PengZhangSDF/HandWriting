# SPDX-License-Identifier: AGPL-3.0-only
"""Profile-scoped studio recorder for LAN, loopback and HTTPS tunnels."""
from argparse import ArgumentTypeError
from ipaddress import IPv4Address, IPv4Network
import json
import re
import socket
import threading
from urllib.parse import urlsplit

from pencil.collection import STUDIO, progress
from pencil.server import parse_origin, server

LAN = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
LOCAL = "127.0.0.1"
LOCAL_PORT = 8765
DEFAULT_ORIGIN = ""


def addresses():
    from PySide6.QtNetwork import QNetworkInterface as Net
    default = None
    try:
        # UDP route lookup only, no packets are sent.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            default = sock.getsockname()[0]
    except OSError:
        pass
    result = []
    for adapter in Net.allInterfaces():
        if not adapter.flags() & Net.IsRunning or adapter.flags() & Net.IsLoopBack:
            continue
        for entry in adapter.addressEntries():
            ip = IPv4Address(entry.ip().toIPv4Address())
            if not any(ip in block for block in LAN):
                continue
            priority = (adapter.type() != Net.InterfaceType.Wifi, str(ip) != default)
            result.append((priority, str(ip), adapter.humanReadableName()))
    return [(ip, name) for _, ip, name in sorted(result)]


def https_origin(value):
    """Canonical HTTPS origin as sent by Safari, without a path or default port."""
    try:
        value = value.strip()
        if any(c.isspace() or ord(c) < 32 for c in value) or "?" in value or "#" in value:
            raise ValueError
        url = urlsplit(parse_origin(value))
        host = url.hostname.encode("idna").decode("ascii")
        if url.scheme != "https" or url.netloc.endswith(":") or url.port == 0:
            raise ValueError
        if ":" in host:
            host = f"[{host}]"
        elif not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
                     for label in host.split(".")):
            raise ValueError
        return "https://" + host + (f":{url.port}" if url.port not in (None,443) else "")
    except (ArgumentTypeError, ValueError):
        raise ValueError("请输入 HTTPS 域名和可选端口，例如 https://ink.example.com") from None


class Listener:
    def __init__(self, httpd):
        self.server = httpd
        self.thread = threading.Thread(target=httpd.serve_forever, args=(.1,), daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class Review(Listener):
    """Keep local review separate from every tablet and tunnel route."""
    def __init__(self, profile):
        from pencil.align_server import review_server
        super().__init__(review_server(profile))
        self.url = f"http://{LOCAL}:{self.server.server_port}/"


class Session(Listener):
    def __init__(self, profile, ip, *, public_origin=None, port=None):
        if public_origin is not None:
            if ip != LOCAL:
                raise ValueError("穿透服务只能监听 127.0.0.1")
            public_origin = https_origin(public_origin)
            if port == 0:
                raise ValueError("请指定穿透客户端的本地端口")
        preferred = port if port is not None else (LOCAL_PORT if ip == LOCAL else 8768)
        try:
            httpd = server(ip, preferred, profile=profile, studio=True, public_origin=public_origin)
        except OSError:
            if public_origin or port is not None:
                raise
            httpd = server(ip, 0, profile=profile, studio=True)
        super().__init__(httpd)
        self.local_url = "http://" + self.server.host + self.server.prefix
        self.url = public_origin + self.server.prefix if public_origin else self.local_url


def manifest(profile, kind):
    folder = profile.root / "pencil" / "recordings"
    if kind == "sentence":
        return folder / "sentences" / "manifest.json"
    return folder / "studio" / kind / "manifest.json"


def sentence_progress(profile):
    # Legacy profiles can have an additional 20 rows in the same manifest.
    return progress(profile.root / "pencil" / "recordings", sentences="sentence")


def records(profile, kind):
    """Read only fixed studio paths from the current writer's committed manifest."""
    path = manifest(profile, kind)
    if not path.exists():
        return []
    entries = json.loads(path.read_bytes())
    if not isinstance(entries, list) or len(entries) > len(STUDIO[kind]):
        raise ValueError("iPad 单字清单异常")
    for i, row in enumerate(entries):
        if (not isinstance(row,dict) or row.get("writer") != profile.id
                or row.get("text") != STUDIO[kind][i][1] or not isinstance(row.get("sha256"),str)
                or row.get("path") != f"{i+1:04d}.json"):
            raise ValueError("iPad 记录与当前档案或字表不一致")
    return entries


def symbol_images(profile):
    """Rasterize recorded letters into static samples, preserving aspect and dots."""
    from hashlib import sha256
    from PIL import Image, ImageDraw
    folder = manifest(profile, "symbols").parent
    for row in records(profile, "symbols"):
        data = (folder / row["path"]).read_bytes()
        doc = json.loads(data)
        if sha256(data).hexdigest() != row["sha256"] or doc["label"] != row["text"]:
            raise ValueError("iPad 英数笔迹与清单不一致")
        ink = Image.new("L", (256, 256))
        draw = ImageDraw.Draw(ink)
        scale = 256 / max(doc["canvas"]["width"], doc["canvas"]["height"])
        for stroke in doc["strokes"]:
            points = [(p["x"]*scale, p["y"]*scale) for p in stroke["points"]]
            draw.line(points, fill=255, width=5, joint="curve")
            for x, y in (points[0], points[-1]):
                draw.ellipse((x-2,y-2,x+2,y+2), fill=255)
        yield row["text"], ink.resize((128, 128), Image.Resampling.LANCZOS)
