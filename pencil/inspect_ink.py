# SPDX-License-Identifier: AGPL-3.0-only
"""Summarize a recording without altering raw samples, optionally export per-point CSV."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .server import RECORDINGS, validate
else:
    from server import RECORDINGS, validate


def rows(record):
    last_up = None
    for i, stroke in enumerate(record["strokes"], 1):
        prev = speed = None
        for j, p in enumerate(stroke["points"], 1):
            dt = p["t"] - prev["t"] if prev else None
            dist = math.hypot(p["x"] - prev["x"], p["y"] - prev["y"]) if prev else None
            v = dist * 1000 / dt if dt and dt > 0 else None
            a = (v - speed) * 1000 / dt if v is not None and speed is not None else None
            raw = (p.get("corrections") or [p.get("initial", {})])[-1]
            yield dict(stroke=i, point=j, tool=stroke["tool"], phase=p["phase"],
                       interrupted=bool(stroke.get("interrupted")), t_ms=p["t"],
                       dt_ms=dt, pause_ms=p["t"]-last_up if not prev and last_up is not None else None,
                       x=p["x"], y=p["y"], pressure=p.get("pressure"), width=p["width"],
                       force=raw.get("force"), maxForce=raw.get("maxForce"),
                       altitude_rad=p.get("altitude"), azimuth_rad=p.get("azimuth"),
                       tiltX_deg=p.get("tiltX"), tiltY_deg=p.get("tiltY"),
                       speed=v, acceleration=a, pending=raw.get("pending"),
                       corrections=len(p.get("corrections", [])))
            prev, speed = p, v
        last_up = prev["t"] if prev["phase"] == "up" else None


def summary(record):
    points = list(rows(record))
    def span(key):
        values = [p[key] for p in points if p[key] is not None and p["phase"] in ("down", "move")]
        return f"{min(values):.4g} – {max(values):.4g}" if values else "无数据"

    steps = [p["dt_ms"] for p in points if p["dt_ms"] is not None]
    valid = [dt for dt in steps if dt > 0]
    pen = [p["pressure"] for p in points if p["tool"] == "pen" and p["phase"] in ("down","move")
           and p["pressure"] is not None]
    lines = [
        f'{record["source"]} · {len(record["strokes"])} 笔 · {len(points)} 点 · 悬停 {len(record.get("hover", []))} 点',
        f'中断 {sum(bool(s.get("interrupted")) for s in record["strokes"])} 笔 · 待修正 {sum(bool(p["pending"]) for p in points)} 点',
        f'压力 {span("pressure")} · 笔宽 {span("width")} {record["canvas"].get("unit", "")}',
        f'仰角 {span("altitude_rad")} rad · 方位角 {span("azimuth_rad")} rad',
        f'笔内重复或逆序时间戳 {len(steps)-len(valid)} 对',
    ]
    if valid:
        lines.append(f"正采样间隔中位数 {median(valid):.3f} ms · 最大 {max(valid):.3f} ms")
    if len(set(pen)) < 2:
        lines.append("未检测到笔压力变化，请用 Pencil 从轻到重连续画线后复核。")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    path = args.path or max((p for p in RECORDINGS.rglob("*.json") if p.name != "manifest.json"),
                            key=lambda x: x.stat().st_mtime, default=None)
    if not path:
        parser.error("尚无记录，请先在采集页保存到电脑，或指定 JSON 文件。")
    record = validate(json.loads(path.read_text(encoding="utf-8-sig")))
    print(path.name)
    print(summary(record))
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=next(rows(record)).keys())
            writer.writeheader()
            writer.writerows(rows(record))
        print(args.csv)


if __name__ == "__main__":
    main()
