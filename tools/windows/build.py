# SPDX-License-Identifier: AGPL-3.0-only
"""Build the Windows CPU portable archive from a clean checkout and installed wheels."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(sys.base_prefix)
SITE = Path(sys.prefix) / "Lib/site-packages"
NAME = "InkMemory-1.4-Windows-x64"
PACKAGES = set("""
chardet coloredlogs cv2 filelock flatbuffers fontTools fsspec google handright
humanfriendly jinja2 markupsafe mpmath networkx numpy numpy.libs onnxruntime
packaging PIL pypdf pypdfium2 pypdfium2_raw pypdfium2_cfg PySide6 reportlab scipy
scipy.libs shiboken6 sympy typing_extensions.py pyreadline3
""".split())
CPU = {"torch", "functorch", "torchgen"}
QT = {"Core", "Gui", "Network", "Widgets", "Svg", "PrintSupport", "OpenGL", "DBus"}
BLOCKED = {".pt", ".pth", ".bin", ".onnx", ".gguf", ".safetensors", ".npz", ".npy",
           ".pkl", ".pickle", ".ckpt", ".r4", ".gnt", ".pot", ".mdb", ".pem", ".key",
           ".pfx", ".p12", ".apk", ".pyc", ".whl", ".zip", ".pdb", ".lib", ".exp", ".ini"}
EXCLUDE = {"__pycache__", "test", "tests", "testing_data", "datasets", "benchmarks", "demos",
           ".git", ".venv", "site-packages", "ensurepip", "idlelib", "turtledemo"}


def qt_file(rel):
    if rel.parts[0] == "plugins":
        return rel.parts[1] in {"imageformats", "iconengines", "platforms", "styles", "tls"}
    if len(rel.parts) != 1:
        return False
    if rel.name.startswith("Qt6"):
        return rel.stem[3:] in QT and rel.suffix == ".dll"
    if rel.name.startswith("Qt"):
        return rel.stem[2:] in QT and rel.suffix == ".pyd"
    return rel.suffix in {".py", ".dll"} and "qml" not in rel.name


def tree(path):
    if path.is_file():
        yield path
        return
    for parent, dirs, names in path.walk():
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE)
        for name in sorted(names):
            file = parent / name
            if file.suffix.lower() not in BLOCKED | {".exe", ".bat", ".cmd", ".ps1", ".pyi"}:
                yield file


def runtime(archive, cpu):
    if sys.version_info[:2] != (3, 13) or sys.prefix == sys.base_prefix:
        raise RuntimeError("Build inside a Python 3.13 virtual environment")
    if not (cpu / "torch-2.9.1+cpu.dist-info").is_dir():
        raise RuntimeError("Install the PyTorch 2.9.1 CPU wheel into --cpu first")
    prefix = NAME + "/runtime/"
    archive.writestr(prefix + "python313._pth", ".\nDLLs\nLib\nLib/site-packages\n..\n")
    for name in ("python.exe", "pythonw.exe", "python3.dll", "python313.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        archive.write(BASE / name, prefix + name)
    for directory in ("Lib", "DLLs", "tcl"):
        for path in tree(BASE / directory):
            archive.write(path, prefix + path.relative_to(BASE).as_posix())
    # numpy.testing imports pd_NA from this helper even outside NumPy's test suite.
    helper = "numpy/_core/tests/_natype.py"
    archive.write(SITE / helper, prefix + "Lib/site-packages/" + helper)
    for source, names in [(SITE, PACKAGES), (cpu, CPU)]:
        packages = {n.lower().split(".")[0] for n in names}
        if source == SITE:
            packages.update({"protobuf", "pillow", "pyside6_essentials", "opencv_python_headless"})
        for package in sorted(source.iterdir()):
            info = package.name.endswith(".dist-info")
            if info:
                if package.name.split("-")[0].lower() not in packages:
                    continue
            elif package.name not in names:
                continue
            print(package.name, flush=True)
            for path in tree(package):
                rel = path.relative_to(package)
                if info and rel.name in {"RECORD", "direct_url.json", "REQUESTED", "INSTALLER", "entry_points.txt"}:
                    continue
                if package.name == "PySide6" and not qt_file(rel):
                    continue
                if package.name == "onnxruntime" and len(rel.parts) > 1 and rel.parts[0] != "capi":
                    continue
                if package.name == "cv2" and rel.parts[0] == "data":
                    continue
                if package.name == "torch" and rel.parts[0] in {"include", "share"}:
                    continue
                archive.write(path, prefix + "Lib/site-packages/" + path.relative_to(source).as_posix())


def application(archive):
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for name in paths:
        if not name or Path(name).name.startswith(("test_", "verify")):
            continue
        if name in {"main.py", "LICENSE", "README.md", "MATHWRITING.md", "模型说明.md",
                    "practice/labels.txt", "tools/__init__.py", "tools/model_pack.py", "tools/write_math.py",
                    "tools/windows/check.py", "tools/windows/InkMemory.cs"} or name.startswith(
                    ("assets/", "handwriting/", "inkmotion/", "pencil/", "examples/")):
            if Path(name).suffix.lower() in BLOCKED:
                raise ValueError(name)
            archive.write(ROOT / name, NAME + "/" + name)
    archive.write(ROOT / "tools/windows/使用说明.txt", NAME + "/使用说明.txt")
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "InkMemory.exe"
        csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        subprocess.run([csc, "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
                        "/optimize+", "/out:" + str(exe), ROOT / "tools/windows/InkMemory.cs"], check=True)
        archive.write(exe, NAME + "/InkMemory.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / (NAME + ".zip")
    with TemporaryDirectory(dir=args.out) as tmp:
        stage = Path(tmp) / dest.name
        with ZipFile(stage, "x", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
            runtime(bundle, args.cpu)
            application(bundle)
        if stage.stat().st_size >= 2**31:
            raise ValueError("GitHub asset is too large")
        if dest.exists():
            raise FileExistsError(dest)
        shutil.move(stage, dest)
    print(dest, dest.stat().st_size)
