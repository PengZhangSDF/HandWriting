# SPDX-License-Identifier: AGPL-3.0-only
"""Display names shared by the studio and the classic editor."""

MODEL_NAME = "纸上 · 墨忆"
MODEL_NAME_EN = "Ink Memory"

_VARIANTS = {
    f"{generation} · {kind}": (generation, kind)
    for generation in ("R4", "R4 Mini")
    for kind in ("动态", "静态")
}


def model_label(name, *, compact=False):
    """Keep the generation and input type visible even in narrow controls."""
    if name not in _VARIANTS:
        return name
    generation, kind = _VARIANTS[name]
    if compact:
        return f"{MODEL_NAME} {generation}（{kind}）"
    return f"{MODEL_NAME} {MODEL_NAME_EN} IM-S1-{generation.replace(' ', '-')}（{kind}）"


def training_message(text):
    """Expand the short names embedded in progress and result messages."""
    for short in _VARIANTS:
        text = text.replace(short, model_label(short))
    return text
