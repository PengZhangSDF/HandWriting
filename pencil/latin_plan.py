# SPDX-License-Identifier: AGPL-3.0-only
"""Latin v1. Keep prompt indices stable once recording begins."""

CHARS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz' + (
    r"""()[]{}<>+-*/=_%&|!?:;,.#'"\^~$@`""" + '×÷≤≥→∞')

REFERENCE = (
    'th', 'he', 'in', 'ing', 'er', 're',
    'an', 'on', 'st', 'll', 'oo', 'tt',
    'ri', 'un', 'ch', 'tion', 'all', 'ed',
    'fast', 'book', 'light', 'work', 'play', 'time',
    'Hello world', 'little river', 'jump quickly',
    'We love jazz', 'Box of 5', 'ID: O0Il1',
    '01234', '56789', '3.14 + 2.5',
    'a[i] = x*y;', 'n<=10 && ok', '50% → 1/2',
)
HOLDOUT = (
    'running', 'letter', 'school', 'starting', 'player', 'action',
    'daylight', 'notebook', 'Time for tea', 'ID: 795032',
    '18.6% + 4.2', 'b[j] = y/3;',
)
LINES = [('reference', t) for t in REFERENCE] + [('holdout', t) for t in HOLDOUT]
PLANS = {'latin': LINES, 'glyphs': [('glyphs', c) for c in CHARS]}
assert len(set(CHARS)) == len(CHARS) == 100
assert len(set(REFERENCE + HOLDOUT)) == 48
assert not set(''.join(REFERENCE + HOLDOUT)) - set(CHARS + ' ')
assert not any(h.casefold() in r.casefold() for h in HOLDOUT for r in REFERENCE)
