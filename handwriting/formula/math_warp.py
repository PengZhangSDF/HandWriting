# SPDX-License-Identifier: AGPL-3.0-only
"""Small conditional stroke model, inference in NumPy. Coordinates use one glyph extent."""
import numpy as np


def basis(xy):
    pos=xy+.5
    def cubic(x):
        return np.stack([(1-x)**3,3*x*(1-x)**2,3*x*x*(1-x),x**3],-1)
    x,y=[cubic(pos[...,j]) for j in (0,1)]
    return (x[...,None]*y[...,None,:]).reshape(*xy.shape[:-1],16)


def base_points(xy):
    lo=xy.min((0,1))
    span=xy.max((0,1))-lo
    extent=max(.01,float(span.max()))
    return (xy-lo-span*.5)/extent,extent


def controls(model,vector):
    net=model['warp']
    a=np.float32(vector)
    hidden=np.tanh(a@np.float32(net['encoder']))
    affine=hidden@np.float32(net['shape'])
    grids=np.float32(net['grids'])
    local=(hidden@np.float32(net['local'])).reshape(len(grids),16,2)
    logweight=np.float32(net['width'])+hidden@np.float32(net['weight'])+hidden@np.float32(net['shared'])
    width=.073*np.exp(np.clip(logweight,-.95,.66))
    # Reduce high-variance, label-specific distortions. Keep the shared
    # transformation intact. Training approximates ink by discs, whereas
    # the editor uses anti-aliased polylines with an additional outer edge.
    sparse=vector[-1]>.01
    grid=grids+local*(1. if sparse else .5)
    if not sparse:width*=.9
    response=model.get('geometry')
    adjust={} if response is None or sparse else response['coef']
    if adjust:features=np.r_[1.,vector]
    out={}
    for c,g,w in zip(net['labels'],grid,width):
        matrix=affine.reshape(2,2)
        if c in adjust:
            shape,ink=features@adjust[c]
            ratio=np.clip(shape*response['shape_gain'],-.26,.26)
            multiplier=np.exp(np.array([ratio,-ratio])*.5)
            matrix=(matrix+np.eye(2))*multiplier-np.eye(2)
            w*=np.exp(np.clip(ink*response['ink_gain'],-.16,.16))
        out[c]=g,matrix,float(w)
    return out


def deform(xy,control):
    grid,matrix,weight=control
    q,k=base_points(xy)
    start=q+basis(q)@grid
    q=start+start@matrix
    return q*k,max(1.7,k*weight)
