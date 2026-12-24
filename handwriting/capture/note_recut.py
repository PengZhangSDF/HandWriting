# SPDX-License-Identifier: AGPL-3.0-only
"""Adjust a note boundary from the local, pre-normalization ink in a review batch."""
from dataclasses import replace

import numpy as np
from PIL import Image

from handwriting.capture.note_align import _tile
from handwriting.capture.note_extract import supported


def adjacent(a,b):
    """A shared row and source coordinates are required. Never bridge a missing character."""
    return (a.ink is not None and b.ink is not None and a.writer==b.writer
            and a.line==b.line and a.position+1==b.position
            and a.ink.height==b.ink.height and a.source.size==a.ink.size
            and b.source.size==b.ink.size and a.origin<b.origin<=a.origin+a.ink.width
            and b.origin+b.ink.width>a.origin+a.ink.width)


def merge_start(notes,index):
    """Either half of the same suggestion opens the same pair for inspection."""
    if notes[index].merge_hint:
        for first in (index,index-1):
            if 0<=first<len(notes)-1:
                a,b=notes[first:first+2]
                if a.merge_hint==b.merge_hint and adjacent(a,b):
                    return first
    return None


def window(group):
    """Return the actual pixels, with curve-cut overlap resolved at its original location."""
    if not 1<=len(group)<=2 or (len(group)==2 and not adjacent(*group)):
        raise ValueError('仅可调整同一行、同组且连续的两个字')
    first=group[0]
    if first.ink is None or first.ink.size!=first.source.size:
        raise ValueError('此字没有未缩放的笔迹，请重新导入原图')
    if len(group)==1:
        return first.source.copy(),first.ink.copy()
    second=group[1]
    dx=second.origin-first.origin
    height,width=first.ink.height,dx+second.ink.width
    paper=Image.new('L',(width,height))
    ink=np.zeros((height,width),'uint8')
    for image,x in ((first,0),(second,dx)):
        paper.paste(image.source,(x,0))
        dst=ink[:,x:x+image.ink.width]
        np.maximum(dst,np.asarray(image.ink),out=dst)
    return paper,Image.fromarray(ink)


def correct(group,labels,cut=None):
    """One label merges the region. Two labels cut once, retaining every original pixel."""
    if len(labels) not in (1,2) or not all(map(supported,labels)):
        raise ValueError('请输入一个或两个汉字、英文字母或数字')
    source,ink=window(group)
    if len(labels)==2 and (type(cut) is not int or not 1<=cut<source.width):
        raise ValueError('请把切线移到两字之间')
    edges=[0,source.width] if len(labels)==1 else [0,cut,source.width]
    result=[]
    for index,(char,x,r) in enumerate(zip(labels,edges,edges[1:])):
        box=x,0,r,ink.height
        patch=ink.crop(box)
        tile=_tile(np.asarray(patch))
        if tile is None or np.count_nonzero(np.asarray(patch)>76)<3:
            raise ValueError('切线一侧没有足够笔迹，请调整位置')
        g=group[0]
        result.append(replace(g,label=char,source=source.crop(box),ink=patch,tile=tile,
                              origin=g.origin+x,position=g.position+index,
                              reason='人工调整字界',verified=False,retried=True,
                              alternatives='',merge_hint='',split_hint=''))
    return result


def apply(batch,start,count,labels,cut,selected):
    """Keep the selection and row positions of all unaffected tiles, even when filtered."""
    notes=batch.notes
    if not notes or start<0 or count not in (1,2) or start+count>len(notes):
        raise ValueError('请重新选择要调整的字样')
    group=notes[start:start+count]
    changed=correct(group,labels,cut)
    delta=len(changed)-count
    for g in notes[start+count:]:
        if g.line==group[0].line:
            g.position+=delta
    notes[start:start+count]=changed
    batch.tiles[start:start+count]=[(g.label,g.tile,'') for g in changed]
    updated={i if i<start else i+delta for i in selected if i<start or i>=start+count}
    updated.update(range(start,start+len(changed)))
    batch.suspect=set(range(len(notes)))-updated
    return updated
