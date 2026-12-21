# SPDX-License-Identifier: AGPL-3.0-only
"""Display names shared by the studio and the classic editor."""

_MODEL_LABELS = {
    f"{generation} · {kind}": f"第{generation}代自研模型（{kind}）"
    for generation in (24, 27)
    for kind in ("动态", "静态")
}


def model_label(name):
    return _MODEL_LABELS.get(name, name)


def training_message(text):
    """Expand the short names embedded in progress and result messages."""
    for short, label in _MODEL_LABELS.items():
        text = text.replace(short, label)
    return text
