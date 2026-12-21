# SPDX-License-Identifier: AGPL-3.0-only
"""Generic local pressure and velocity prior. Do not interpret the third
differentiated channel of UCI 175 as an absolute pressure measurement."""
from __future__ import annotations
import numpy as np
from torch import nn
from . import geometry as geo


def features(lines):
    out=[]
    for p,x in geo.directed_features(lines,.9):
        # Omit absolute coordinates and neighbour ordering for cross-script use.
        out.append((p,np.column_stack([x[:,2:10],x[:,12:14],x[:,16:18],x[:,20:22]]).astype('f')))
    return out


def network():
    return nn.Sequential(nn.Linear(14,80),nn.SiLU(),nn.Linear(80,64),nn.SiLU(),nn.Linear(64,2))
