# SPDX-License-Identifier: AGPL-3.0-only
"""Infer a word locally, then align confirmed letters to real ink, preserving repeats."""
import numpy as np
from . import ai_scan, note_work


def read(gray,net):
    if gray.ndim!=2 or min(gray.shape)<16:
        raise ValueError('请框住一行完整英文，字母上下略留白边')
    if gray.shape[1]>gray.shape[0]*32:
        raise ValueError('选框过长，请分成较短的单词')
    try:
        raw=net.recognize(gray)
    finally:
        net.close()
    return [t for t in raw if ai_scan.is_alnum(t[0])][:40]


def split(gray,raw,text):
    """CTC peaks help estimate cuts. A corrected spelling always wins."""
    text=text.strip()
    if not 1<=len(text)<=40 or not all(ai_scan.is_alnum(c) for c in text):
        raise ValueError('请输入 1 至 40 个英文字母或数字，不含空格和标点')
    if gray.shape[1]<4*len(text):raise ValueError('字太小，请靠近拍摄')
    h,w=gray.shape
    pitch=min(h,max(10,1.45*w/len(text)))
    ink=note_work.enhanced(gray,ai_scan.isolate(gray,pitch),pitch)
    y,x=np.nonzero(ink>76)
    if len(x)<4*len(text):
        raise ValueError('框选区域笔迹不足，请重新框选')
    left,right=int(x.min()),int(x.max())+1
    expected=np.array([.30 if c in 'ilI1j' else .42 if c in 'frt' else
                       .90 if c in 'mwMW' else .68 if c.isupper() else .57 for c in text])
    centers=left+(np.cumsum(expected)-expected*.5)*(right-left)/expected.sum()
    if len(raw)==len(text):
        centers=.8*np.array([t[2] for t in raw])+.2*centers
    tokens=[(c,1.,p,c) for c,p in zip(text,centers)]
    cuts=ai_scan.boundaries(ink,tokens,expected)
    pieces=note_work.partition(ink,cuts,pitch)
    result=[]
    for i,(x,part,seam) in enumerate(pieces):
        if part.shape[1]<2 or np.count_nonzero(part>76)<3:
            raise ValueError(f'第 {i+1} 个字符没有足够墨迹，请核对拼写或重新框选')
        result.append((text[i],x,part,seam))
    return result
