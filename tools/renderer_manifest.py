# SPDX-License-Identifier: AGPL-3.0-only
"""Update the public renderer's code checksums after reviewing changes."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = (
    "handwriting/assistant/ink_tools.py",
    "handwriting/pen/pen_model.py",
    "handwriting/pen/pen_structure.py",
    "handwriting/pen/pencil_dynamics.py",
    "handwriting/render/ink_features.py",
    "handwriting/render/ink_gpu_inference.py",
    "handwriting/render/ink_modes.py",
    "handwriting/render/ink_personal.py",
    "handwriting/render/ink_preload.py",
    "handwriting/render/ink_preview.cu",
    "handwriting/render/ink_preview.py",
    "handwriting/render/ink_release.py",
    "handwriting/render/neural.py",
)


def generate():
    files = [ROOT / name for name in HOST]
    files.extend((ROOT / "inkmotion").glob("*.py"))
    for path in sorted(files):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        yield f"{sha256(data).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n"


if __name__ == "__main__":
    Path(__file__).with_name("renderer.sha256").write_text(
        "".join(generate()), encoding="utf8", newline="\n")
