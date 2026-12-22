# SPDX-License-Identifier: AGPL-3.0-only
"""Isolate unit tests from any locally installed R4 alphabet or private profile."""
from unittest.mock import patch
from handwriting.render import ink_r4_refs

CJK = frozenset(map(chr, range(0x4e00, 0xa000)))


def synthetic_alphabet(test):
    test.enterContext(patch.object(ink_r4_refs, "alphabet", return_value=CJK))
