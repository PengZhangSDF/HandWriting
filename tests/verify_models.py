# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the studio training pipeline on synthetic samples in an isolated profile."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from examples.samples import generate
from handwriting.render import ink_modes
from handwriting.render import ink_release
from handwriting.assistant import ink_tools
from handwriting.training import ink_training
from handwriting import profiles


def verify_latin(profile):
    """Rasterize disposable inputs for all 100 labels, without a personal alphabet."""
    from PIL import Image, ImageDraw, ImageFont
    from handwriting.training import latin_model
    import random
    folder = profile.practice / "code" / "synthetic"
    folder.mkdir(parents=True)
    font = ImageFont.truetype("consola.ttf", 90)
    for char in latin_model.CHARS:
        image = Image.new("L", (144, 144))
        ImageDraw.Draw(image).text((72, 72), char, font=font, anchor="mm", fill=255)
        image.save(folder / f"{ord(char):04x}-sample.png")
    latin_model.train()
    tiles = latin_model.predict(latin_model.CHARS, random.Random(42))
    if not (np.isfinite(tiles).all() and (tiles.max(axis=(1, 2)) > 127).all()):
        raise RuntimeError("英数符号输出无效")


def verify(modes, gpu=False):
    if not torch.cuda.is_available():
        raise RuntimeError("需要可用的 PyTorch CUDA 环境")
    if not ink_release.register() and any(m != "latin" for m in modes):
        raise RuntimeError("请先安装共享模型包并运行 python tools/model_pack.py")
    if gpu:
        from handwriting.ui import studio_gpu
        studio_gpu.activate()
    original = profiles.current
    try:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sources = generate(root / "examples")
            # Use the default ID so training subprocesses can also resolve the
            # profile. Explicit --source and --dest keep their reads/writes isolated.
            with patch.object(profiles, "registry", profiles.Registry(root)):
                profile = profiles.registry.get()
                profiles.activate(profile)
                for mode in modes:
                    print(f"Testing {mode}", flush=True)
                    if mode == "latin":
                        verify_latin(profile)
                        print("PASS latin", flush=True)
                        continue
                    source = sources[mode.split("-")[-1]]
                    ink_training.train_reference(profile, mode, print, lambda: None, source)
                    if ink_modes.current() != mode or not ink_tools.info()["汉字"]["ready"]:
                        raise RuntimeError(f"{mode} 未启用")
                    tiles, _ = ink_tools.handwriting_inputs("山水", 42)
                    for char, tile in zip("山水", tiles, strict=True):
                        if gpu and mode in ink_release.OFFICIAL:
                            from handwriting.render.ink_preview import PrintPath
                            if not isinstance(tile.path, PrintPath):
                                raise RuntimeError("GPU 加速路径未启用")
                        pixels = np.asarray(tile)
                        if not (getattr(tile, "path", None) is not None and pixels.any() and np.isfinite(pixels).all()):
                            raise RuntimeError(f"{mode} 未生成有效笔画 {char}")
                    if not ink_tools.handwriting("山水", 42).getbbox():
                        raise RuntimeError(f"{mode} 排版为空")
                    print(f"PASS {mode}", flush=True)
    finally:
        profiles.activate(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="启用第 27 代加速预览")
    parser.add_argument("--mode", choices=[*ink_release.STEMS, *ink_modes.SDT, "latin"], action="append")
    args = parser.parse_args()
    verify(args.mode or [*ink_release.STEMS, *ink_modes.SDT], args.gpu)
