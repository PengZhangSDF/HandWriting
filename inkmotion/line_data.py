# SPDX-License-Identifier: AGPL-3.0-only
"""Verified Pencil streams in [x, y, milliseconds, pressure, width] units."""
import numpy as np
from .paperink import Page


def clean(page):
    """Keep complete contacts only. A stroke's last row is a release, not a pressure target.

    Validate before deduplication so a repeated event cannot hide an estimate.
    Sorting whole rows then preserves the pressure/time pairing automatically.
    """
    if isinstance(page,Page):
        if not page.complete.all() or not np.array_equal(page.measured,page.phase<2):
            raise ValueError('Unmeasured, estimated or pending contact pressure')
        # Use the same final readings (including hardware corrections) as Page.measured.
        blocks=(page.points[lo:hi][:,[0,1,2,3,4,11]]
                for lo,hi in zip(page.offsets,page.offsets[1:]))
    else:
        # The geometry-only locator adapter also accepts unlabelled point arrays.
        # A recording must always come through paperink.parse and its validity mask.
        if 'schema' in page.data or any('phase' in p for s in page.data['strokes'] for p in s['points']):
            raise ValueError('A parsed recording with point-aligned pressure is required')
        blocks=(np.array([[p[k] for k in ('x','y','t','pressure','width','rawTime')]
                          for p in s['points']],float) for s in page.data['strokes'])
    out=[]
    for a in blocks:
        if len(a)<2: raise ValueError('Incomplete stroke')
        if np.isnan(a[-1,3]): a[-1,3]=0.  # Display placeholder for a missing release channel.
        if not np.isfinite(a).all(): raise ValueError('Missing instrumentation')
        m=a[1:-1]
        _,k=np.unique(m[:,[0,1,3,5]],axis=0,return_index=True)
        m=m[np.sort(k)]
        m=m[np.argsort(m[:,5],kind='stable')]
        b=np.vstack([a[0],m,a[-1]])
        b[:,2]=np.clip(b[:,5]-b[0,5]+a[0,2],a[0,2],a[-1,2])
        if b[-1,2]<=b[0,2] or (np.diff(b[:,2])<0).any(): raise ValueError('Invalid timing')
        out.append(b[:,:5])
    return out


def segment(strokes,n):
    # Propose only full-contact cuts. Visual review is required before scoring.
    m=len(strokes)
    if m<n: raise ValueError('Review cross-character contacts')
    pos=np.vstack(strokes)[:,:2]
    em=np.ptp(pos[:,0])/n
    lo=np.array([s[:,0].min() for s in strokes])
    hi=np.array([s[:,0].max() for s in strokes])
    dt=np.array([b[0,2]-a[-1,2] for a,b in zip(strokes,strokes[1:])])
    jump=np.array([b[0,:2]-a[-1,:2] for a,b in zip(strokes,strokes[1:])])/em
    gap=(np.minimum.accumulate(lo[::-1])[::-1][1:]-np.maximum.accumulate(hi)[:-1])/em
    score=np.r_[0,1.6*np.log(np.clip(dt/90,.2,5))+3*jump[:,0]-jump[:,1]+6*gap]
    cost=np.full((n+1,m+1),-np.inf)
    back=np.zeros_like(cost,int)
    cost[0,0]=0
    for i in range(1,n+1):
        for j in range(i,m+1):
            k=np.arange(max(i-1,j-32),j)
            wide=np.maximum.accumulate(hi[k][::-1])[::-1]-np.minimum.accumulate(lo[k][::-1])[::-1]
            fit=cost[i-1,k]+score[k]-3*(wide/em-.76)**2
            best=np.argmax(fit)
            cost[i,j]=fit[best]
            back[i,j]=k[best]
    cuts=[]
    for i in range(n,0,-1):
        cuts.append(int(m))
        m=back[i,m]
    return cuts[::-1]
