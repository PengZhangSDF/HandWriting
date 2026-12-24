# SPDX-License-Identifier: AGPL-3.0-only
"""Fixed public runtime manifests. Personal R4 references use a common schema."""
from typing import NamedTuple


class Release(NamedTuple):
    name: str
    digest: str
    count: int
    active: str
    active_digest: str
    label: str


ORIGINAL = Release(
    "IM-S1-R4", "fa0731626eae22aaf335e55b35b76e8b7d480be3012a23d87167f3e11df4246f", 14060,
    "active-ink.json", "16656168f1d305b7f466f540503ae19c478b17f48abe9b37775bfc7d456ec0b9", "R4",
)
MINI = Release(
    "IM-S1-R4-Mini", "34b5672fefa8675e8fad80cf3e8c7d17f3d0eaffcb6d1d2463c19551613841b1", 437,
    "active-ink-mini.json", "ab635aee80ce1d02ba4357e27f96f05f6a955ae3abc90133df9f2385058d1a54", "R4 Mini",
)
RELEASES = {"original": ORIGINAL, "mini": MINI}
SCALE = "f06e6f18a99ea9e54ef2486815ae3094e6c98ee06c4ef1c25ed66207462690b3"
EXTENSION = {
    "model.json": "934ee25bdc6518f8c40b78f1f913e755bf5a5cb297e3095b5ebd433d6ad0b108",
    "weights.pt": "d605c7f7ac9f5a9b01dd78b3fec0d7a0bd2553cd56667d1a2c0856c1d17bd264",
    "NOTICE.md": "f2cfb7de02af33a400773020e05840a42d79672af6af19a1884b4af31ef49973"
}
MATH = {
    "layout.json": "7187d994b389aefe668095b65e6d20a0e6bd961132d0ac82a93fc7df4208ae7a",
    "NOTICE.md": "a351aba6f9aa615f2d8b4b306425fe258f7ddcb8a6601484ab5fe993132f6a7e",
    "page.npz": "8c57f49b87725d769e87efa1980896fcbf4aa8e0ded6cb532c9c16703bd50152",
    "rhythm.json": "2c1e4ebc0ffb21a9ead9dbb57ce61f8bc95e9766d54599e318351a38eb93ba94",
    "structure.json": "14241a7218658bfddcd47ec9331edcd1c25baadb2e3a6e860b3c4537a1e720ff",
    "trajectory.npz": "084c6b8a6e757b580a7e0cbf4102cbfb4a0cc84f3cdc4fddba5468a5a62480a6",
    "transfer.json": "30cbabb6e56b43db1a9ae400fe446eec0f457e9b1d4b6b96b63430d3f21e9505"
}


def detect(folder):
    if (folder / MINI.active).exists() or (folder / MINI.name).exists():
        return "mini"
    if (folder / ORIGINAL.active).exists() or (folder / ORIGINAL.name).exists():
        return "original"
    return "mini"
