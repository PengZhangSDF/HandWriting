# SPDX-License-Identifier: AGPL-3.0-only
"""Create matching photo and tablet inputs from synthetic strokes, without a profile."""
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw

# Original polylines in a 100 x 100 writing cell. No captured handwriting.
GLYPHS = {
    "山": [[(51, 12), (49, 78)], [(17, 37), (16, 81), (83, 77)], [(85, 32), (83, 84)]],
    "木": [[(15, 36), (84, 30)], [(51, 10), (49, 89)],
          [(48, 35), (33, 58), (9, 76)], [(53, 35), (70, 58), (90, 71)]],
    "日": [[(26, 17), (25, 86)], [(27, 18), (77, 14), (75, 85)],
          [(28, 49), (74, 46)], [(26, 82), (74, 79)]],
    "大": [[(14, 39), (85, 33)], [(52, 11), (48, 44), (36, 69), (11, 87)],
          [(50, 39), (67, 66), (88, 81)]],
    "人": [[(54, 13), (49, 37), (37, 61), (13, 83)], [(51, 31), (64, 58), (86, 80)]],
    "十": [[(11, 44), (89, 39)], [(52, 12), (48, 87)]],
    "田": [[(16, 19), (16, 84)], [(18, 20), (82, 15), (80, 82)],
          [(20, 50), (79, 46)], [(51, 19), (49, 80)], [(18, 81), (79, 77)]],
    "土": [[(23, 40), (78, 35)], [(52, 12), (50, 78)], [(9, 82), (91, 75)]],
}


def recording(char, paths):
    strokes = []
    clock = 0
    for path in paths:
        coords = []
        for (x, y), (u, v) in zip(path, path[1:]):
            steps = math.ceil(math.hypot(u - x, v - y) / 3)
            coords.extend((x + (u - x) * i / steps, y + (v - y) * i / steps) for i in range(steps))
        coords.append(path[-1])
        points = []
        for i, (x, y) in enumerate(coords):
            phase = "down" if not i else "up" if i == len(coords) - 1 else "move"
            pressure = 0 if phase == "up" else .3 + .4 * math.sin(math.pi * i / len(coords))
            points.append(dict(x=x, y=y, t=clock, rawTime=clock, width=3, pressure=pressure, phase=phase))
            clock += 9
        strokes.append(dict(tool="pen", points=points))
        clock += 60
    return dict(schema="paperink/1", source="webkit-pointer", label=char, strokes=strokes,
                canvas=dict(width=100, height=100, unit="css-px"), synthetic=True)


def generate(root):
    photo, ipad = root / "photo", root / "ipad"
    for folder in (photo, ipad):
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (char, paths) in enumerate(GLYPHS.items(), 1):
        image = Image.new("L", (400, 400), 255)
        draw = ImageDraw.Draw(image)
        for path in paths:
            draw.line([(4*x, 4*y) for x, y in path], fill=20, width=13, joint="curve")
        image.resize((200, 200), Image.Resampling.LANCZOS).save(photo / f"{char}.png")
        name = f"{i:02}.json"
        rows.append(dict(text=char, path=name))
        (ipad / name).write_text(json.dumps(recording(char, paths), ensure_ascii=False), "utf8")
    manifest = ipad / "manifest.json"
    manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf8")
    return {"photo": photo, "ipad": manifest}


if __name__ == "__main__":
    for item in generate(Path(__file__).resolve().parents[1] / "output" / "examples").values():
        print(item)
