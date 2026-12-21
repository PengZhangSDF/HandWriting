# SPDX-License-Identifier: AGPL-3.0-only
"""Select additional style examples by recursive component and slot.

The IDS descriptions supply component identity and a loose role. No coordinates,
font metrics, target handwriting or canonical outlines are read here.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from .online import ROOT

OPS='⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'
SIDE={'⿰':'lr','⿱':'tb','⿲':'lcr','⿳':'tcb','⿻':'xx'}
SIMILAR=('氵水','亻人','扌手','忄心','讠言','饣食','礻示','犭犬','钅金','衤衣','罒网','灬火',
         '⺮竹','纟糸','辶辵','刂刀','爫爪','牜牛','王玉','攵攴','月肉','冫冰','艹艸')


@lru_cache(1)
def dictionary():
    with gzip.open(ROOT/'assets'/'decomposition.json.gz','rt',encoding='utf8') as f:
        return json.load(f)['parts']


def parse(ids):
    seq=iter(ids)
    def one():
        t=next(seq,'？')
        if t in OPS:
            return (t,*(one() for _ in range(3 if t in '⿲⿳' else 2)))
        return t
    return one()


def description(c):
    return dictionary().get(c,('？',[None]))


@lru_cache(16384)
def parts(c):
    result=[]
    def visit(tree,role,seen):
        if len(role)>4:
            return
        if isinstance(tree,str):
            if tree in '？?' or tree in seen:
                return
            ids,order=description(tree)
            result.append((tree,role,len(order)))
            if ids and ids[0] in OPS:
                visit(parse(ids),role,seen+(tree,))
        else:
            slots=SIDE.get(tree[0],'oi')
            for sub,slot in zip(tree[1:],slots,strict=True):
                visit(sub,role+slot,seen)
    visit(c,'',())
    return tuple(result)


@lru_cache(16384)
def inventory(c):
    records=defaultdict(list)
    for name,role,n in parts(c):
        records[name].append((role,n,1.))
        for pair in SIMILAR:
            if name in pair:
                records['#'+pair].append((role,n,.43))
    return dict(records)


def correspondence(c,r):
    if c==r:
        raise ValueError('a style example must be a distinct character')
    groups={}
    target=inventory(c)
    ref=inventory(r)
    for k,options in target.items():
        if k not in ref:
            continue
        for side,n,discount in options:
            for slot,m,_ in ref[k]:
                same=(side==slot)
                sameouter=bool(side and slot and slot[0]==side[0])
                sameinner=bool(side and slot and slot[-1]==side[-1])
                shape=1.05*same+.78*sameouter+.35*sameinner
                strength=(1.+shape)*discount*(max(1,min(n,m,9))**.62)
                strength*=.72**max(0,len(side)+len(slot)-2)
                code=side[:1] or '*'
                record=(strength,side,slot,k)
                if code not in groups or record>groups[code]:
                    groups[code]=record
    return groups


def layout(c):
    ids,labels=description(c)
    op=ids[0] if ids and ids[0] in OPS else ''
    return op,len(labels)


class Neighbours:
    def __init__(self,chars):
        self.chars=chars
        self.inv=defaultdict(set)
        self.layout=defaultdict(set)
        for i,c in enumerate(chars):
            for k in inventory(c):
                self.inv[k].add(i)
            self.layout[layout(c)[0]].add(i)

    def find(self,c,limit=16):
        similar=set()
        for k in inventory(c):
            similar.update(self.inv[k])
        op,n=layout(c)
        groups=defaultdict(list)
        for j in sorted(similar):
            r=self.chars[j]
            if r==c:
                continue
            same=correspondence(c,r)
            t,m=layout(r)
            factor=(1.13 if t==op else 1.)/(1+abs(m-n)*.052)
            score=sum(g[0] for g in same.values())
            for code,g in same.items():
                groups[code].append(((.83*g[0]+.17*score)*factor,j,g))
        order=sorted(groups,key=lambda k:-max(groups[k])[0])
        todo={k:sorted(v,reverse=True) for k,v in groups.items()}
        keep=[]
        chosen=set()
        while any(todo.values()) and len(keep)<limit:
            for k in order:
                if todo[k]:
                    score,j,rec=todo[k].pop(0)
                    if j not in chosen:
                        keep.append((j,score,*rec[1:]))
                        chosen.add(j)
        if len(keep)<limit:
            options=self.layout[op] if len(self.layout[op])>limit else range(len(self.chars))
            for j in sorted(options,key=lambda j:(abs(layout(self.chars[j])[1]-n),j)):
                if self.chars[j]!=c and j not in chosen:
                    keep.append((j,0,'','',''))
                    chosen.add(j)
                if len(keep)>=limit:
                    break
        return keep[:limit]


def code(role):
    return 'lrtbcoix'.find(role[:1])+1 if role else 0
