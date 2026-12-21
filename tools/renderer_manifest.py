# SPDX-License-Identifier: AGPL-3.0-only
"""Update the public renderer's code checksums after reviewing changes."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = ("ink_modes.py", "ink_tools.py", "neural.py", "pen_model.py", "pen_structure.py",
        "pencil_dynamics.py", "ink_release.py", "ink_personal.py", "ink_features.py",
        "ink_preload.py", "ink_gpu_inference.py", "ink_preview.py", "ink_preview.cu")


def generate():
    files = [ROOT / name for name in HOST]
    files.extend((ROOT / "inkmotion").glob("*.py"))
    for path in sorted(files):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        yield f"{sha256(data).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n"


if __name__ == "__main__":
    Path(__file__).with_name("renderer.sha256").write_text(
        "".join(generate()), encoding="utf8", newline="\n")
