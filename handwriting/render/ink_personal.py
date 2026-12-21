# SPDX-License-Identifier: AGPL-3.0-only
"""Studio host for individually updated modes. Keep the sealed engines intact."""
from functools import lru_cache
from hashlib import sha256
import json
import random

from handwriting.render import ink_modes
from handwriting.render import ink_release
from handwriting.assistant import ink_tools
from handwriting import profiles
from handwriting.assistant.ink_access import Access

_original_info = ink_tools.info
_original_inputs = ink_tools.handwriting_inputs


def register():
    # The original host reads both reference counts from writer.json and cannot
    # represent an independent mode or a writer with just one input type.
    ink_tools.info = info
    ink_tools.handwriting_inputs = inputs


def info(access=None):
    scope = access or Access()
    mode = ink_modes.current(scope.profile)
    path = ink_release.personal_file(scope.profile,mode)
    if not path:
        return _original_info(access)
    result = {}
    for key, stem in (("汉字",path.stem),("英数","latin")):
        result[key] = dict(ready=False,samples=0)
        try:
            weights = scope.model_file(stem+".pt")
            meta = scope.model_file(stem+".json")
            data = {}
            if meta.is_file():
                with scope.reader(meta) as stream:
                    data = json.load(stream)
            if key == "汉字":
                if data.get("schema") != ink_release.PERSONAL or data.get("mode") != mode:
                    raise ValueError("个人笔迹配置与选项不匹配")
                result[key]["mode"] = ink_modes.NAMES[mode]
            result[key].update(ready=weights.is_file(),samples=data.get("samples",0))
        except (ValueError,OSError):
            if access is not None:
                raise
    return result


@lru_cache(1)
def load(path,mode,stamp):
    import torch
    from inkmotion.train_studio_ink import decoder
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if (meta["mode"] != mode or meta["schema"] != ink_release.PERSONAL
            or sha256(path.read_bytes()).hexdigest() != meta["sha256"]):
        raise ValueError("个人笔迹配置校验失败，请恢复对应版本的两个文件")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["mode"] != mode or state["schema"] != ink_release.PERSONAL
            or mode in ink_release.OFFICIAL and state["release"] != ink_release.VERSION):
        raise ValueError("个人笔迹与共享模型版本不一致")
    return decoder(state)


def inputs(text,seed):
    mode = ink_modes.current()
    path = ink_release.personal_file(profiles.current,mode)
    if not path:
        return _original_inputs(text,seed)
    if not text.strip() or len(text)>10000:
        raise ValueError("每段请输入 1 至 10,000 个字符")
    from handwriting.render import hand_layout
    from handwriting.training import latin_model
    from handwriting.render import neural
    from inkmotion.studio_scale import layout
    kind = mode.split("-")[-1]
    labels = [c for c in text.translate(hand_layout.MAP) if not c.isspace()]
    symbols = [c for c in labels if c in latin_model.CHARS]
    if symbols and not latin_model.CHECKPOINT.is_file():
        raise ValueError("当前档案缺少英文、数字与符号模型，请先训练英文静态")
    rng = random.Random(seed)
    letters = iter([tile for i in range(0,len(symbols),32)
                    for tile in latin_model.predict(symbols[i:i+32],rng)])
    chars = list(dict.fromkeys(c for c in labels if neural.han(c)))
    generated = {}
    style = None
    if chars:
        ink_release.require_casia()
        reader = load(path,mode,(path.stat().st_mtime_ns,path.with_suffix(".json").stat().st_mtime_ns))
        if mode in ink_release.OFFICIAL:
            generated = ink_release.generate_tiles(reader,chars,kind)
            style = layout(None,{})
        else:
            generated = reader.generate(chars,kind)
            style = layout(None,reader.sizes(kind))
    tiles = [next(letters) if c in latin_model.CHARS else
             generated[c].copy() if c in generated else neural.glyph(c) for c in labels]
    return iter(tiles),style


def generate(text,seed):
    from handwriting.render import hand_layout
    text = text.expandtabs(4)
    lines = text.split("\n")
    if (max(map(len,lines))*140+48)*(len(lines)*160+48)>16000000:
        raise ValueError("文字过长，请分段插入")
    tiles,style = inputs(text,seed)
    return hand_layout.compose(lines,tiles,random.Random(seed),style=style)
