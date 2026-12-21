# SPDX-License-Identifier: AGPL-3.0-only
"""Detect an unusually long final climb, keeping all existing contact geometry.

The end of a pen stroke sometimes travels back across the entire glyph.
A long hook alone is insufficient evidence against a candidate. Check both
the anonymous examples and the dispersion of the same movement in the public
bank. Downward dots and lateral terminals must be unaffected.
"""
from __future__ import annotations
import numpy as np
import torch


def rise(points):
    # Do not measure the white gap between the penultimate and final contacts.
    state=points[:,:,2]
    index=np.arange(state.shape[1])
    end=np.where(state<0,index,-1).max(axis=1)
    previous=np.where((state<0)&(index<end[:,None]),index,-1).max(axis=1)
    final=(index>previous[:,None])&(index<=end[:,None])
    y=points[:,:,1]
    height=np.where(final,y,-np.inf).max(axis=1)-y[np.arange(len(end)),end]
    return np.where(end>=0,height,0.)


def excursion(style):
    if not style.online:
        raise ValueError('Physical stroke endings require pen input')
    hikes=[e.lines[-1][:,1].max()-e.lines[-1][-1,1] for e in style.examples]
    return np.quantile(hikes,.95)


def penalty(styles,pool):
    # Limit the disincentive to excursions above half the normalized frame.
    # Very small banks cannot establish a reliable tail distribution.
    x=rise(pool.bank['points'])
    if len(x)<48:
        return pool.keys.new_zeros(len(styles),len(x))
    public=np.quantile(x,.96)
    sample=np.asarray([excursion(s) for s in styles])
    boundary=np.maximum(36.,.45*public+.55*sample)
    risk=np.clip((x[None]-boundary[:,None])/19.,0.,1.)**2
    return torch.as_tensor(risk,dtype=pool.keys.dtype,device=pool.keys.device)
