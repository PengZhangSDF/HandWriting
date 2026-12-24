# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the studio training pipeline on synthetic samples in an isolated profile."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from examples.samples import generate
from handwriting.render import ink_modes, ink_preload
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
    if "latin" in modes and not torch.cuda.is_available():
        raise RuntimeError("需要可用的 PyTorch CUDA 环境")
    if any(m != "latin" for m in modes):
        ink_release.checked_renderer()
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
                        pixels = np.asarray(tile)
                        if not (getattr(tile, "path", None) is not None and pixels.any() and np.isfinite(pixels).all()):
                            raise RuntimeError(f"{mode} 未生成有效笔画 {char}")
                    if gpu:
                        status = ink_preload.backend_status()
                        if status["active"] != "cuda" or not status["calls"].get("joins"):
                            raise RuntimeError("GPU 混合推理未启用。"+status["reason"])
                        print("CUDA", status["name"], flush=True)
                    if not ink_tools.handwriting("山水", 42).getbbox():
                        raise RuntimeError(f"{mode} 排版为空")
                    if ink_release.MINI:
                        if (ink_release.STORE.parent/'ink-extension').is_dir():
                            from handwriting.render import ink_personal
                            with ink_personal.preview_sources() as sources_used:
                                result = ink_tools.handwriting("山瞭喆$x^2$水", 42)
                            if sources_used != {"瞭":True, "喆":True} or not result.getbbox():
                                raise RuntimeError(f"缺字推理与公式混排异常 {sources_used}")
                            print("PASS Mini 缺字推理 + 公式", flush=True)
                        mixed = r"山$x^2+\frac{1}{2}$水"
                        tiles, style = ink_tools.handwriting_inputs(mixed, 42)
                        if len(list(tiles)) != 2 or set(style["formulas"]) != {1}:
                            raise RuntimeError("公式与汉字分段异常")
                        if not ink_tools.handwriting(mixed, 42).getbbox():
                            raise RuntimeError("公式混排为空")
                    print(f"PASS {mode}", flush=True)
    finally:
        ink_preload._shutdown()
        profiles.activate(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="启用墨忆 R4 混合推理")
    parser.add_argument("--mode", choices=[*ink_release.STEMS, "latin"], action="append")
    args = parser.parse_args()
    verify(args.mode or [*ink_release.STEMS], args.gpu)
