# SPDX-License-Identifier: AGPL-3.0-only
"""Paths for the installed runtime."""
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'shared_models' / 'ink27'
