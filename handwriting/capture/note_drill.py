# SPDX-License-Identifier: AGPL-3.0-only
"""Independent word boundaries for regularly sized, unpunctuated Chinese drills.

The line reader sometimes emits two perfectly legible radicals for one word.
Use the physical ink and the isolated reader to estimate an alternative path
without requiring a particular number of characters. The paths are reconciled
between shared boundaries, so a local ambiguity cannot shift the rest of a row.
"""
from functools import lru_cache
import gzip
import json
from handwriting import PROJECT_ROOT

import cv2
import numpy as np

from handwriting.capture.note_align import Piece
from handwriting.capture import note_extract as ne


@lru_cache(maxsize=1)
def _structures():
    try:
        with gzip.open((PROJECT_ROOT/'assets')/'decomposition.json.gz','rt',encoding='utf8') as f:
            return {c:parts[0] for c,parts in json.load(f)['parts'].items()}
    except (OSError,EOFError,ValueError,TypeError,KeyError,IndexError,AttributeError):
        return {}


_ALIASES={'扌':'才','氵':'水','讠':'言','亻':'人','纟':'丝','忄':'心','钅':'金','礻':'示'}


def _parts(label,a,b):
    """Count matching halves of a left-right compound in the local IDS table."""
    ids=_structures().get(label,'')
    if len(ids)!=3 or ids[0]!='⿰':
        return 0
    # Standalone shapes commonly assigned to compressed left radicals.
    left=ids[1] in (a.label,a.best) or _ALIASES.get(ids[1]) in (a.label,a.best)
    return int(left)+int(ids[2] in (b.label,b.best))


def compound_reading(piece):
    """An exact, unambiguous left-right compound among the isolated reader's choices."""
    parts=piece.merged_from
    if len(parts)!=2 or not all(map(ne.han,parts)):
        return ''
    ids=_structures()
    choices=[c for c in list(piece.probabilities)[:3] if ids.get(c)=='⿰'+parts]
    return choices[0] if len(choices)==1 and choices[0]!=piece.label else ''


def _inner_gap(graph,i,j,label,prob,width,unit,pair):
    """Balance evidence for a compound against two full-height narrow words."""
    usable=[t for t in range(i+1,j) if graph.cost[graph.cuts[t]]<.025]
    if not usable:
        return 0.
    t=min(usable,key=lambda t:graph.gap_cost[graph.cuts[t]])
    space=(.63-graph.gap_cost[graph.cuts[t]])*graph.pitch/(8.6*unit)
    penalty=2.6*max(0.,space-.08)
    left,right=graph.probs.get((i,t),{}),graph.probs.get((t,j),{})
    ids=_structures().get(label,'')
    # Isolated radicals often score higher than the whole. Reward the
    # compound only if its actual decomposition supports the shared gap.
    if (width<1.16*unit and len(ids)==3 and ids.startswith('⿰') and prob>.45
            and (ids[1]==next(iter(left),None) or ids[-1]==next(iter(right),None))):
        return penalty-(1.6 if prob>.85 else 1.0)
    if (pair and space>.125 and min(p.height for p in pair)*graph.pitch>.84*unit
            and min(p.width for p in pair)*graph.pitch>.30*unit
            and max(p.width for p in pair)*graph.pitch<.62*unit
            and not _parts(label,*pair) and prob<.86
            and sum(q.probabilities.get(q.best,0.) for q in pair)>.67):
        return penalty+1.25
    return penalty


def _path(graph,pieces,height,scale,*,cursive=False):
    """Score real gaps, whole character size, and recognition on the same scale."""
    cuts=graph.cuts
    best=[float('inf')]*len(cuts)
    best[0]=0.
    parent={}
    prior={(k.left,k.right):k for k in pieces if ne.han(k.label) and not k.inferred}
    edges={k.right for k in pieces}
    pairs={(a.left,b.right):(a,b) for a,b in zip(pieces,pieces[1:])}
    starts={p.left:p for p in pieces}
    ends={p.right:p for p in pieces}
    unit=height*scale
    for i,j,_,w,h,mass in graph.edges:
        if i and i not in parent:
            continue
        l,r=cuts[i],cuts[j]
        a,b=w*graph.pitch/height,h*graph.pitch/height
        t=(r-l)/height
        if a<.10 or t<.20:
            continue
        probs=graph.probs.get((i,j),{})
        label=next(iter(probs),'')
        prob=probs.get(label,0.)
        old=prior.get((l,r))
        if cursive:
            # In a very uncertain exercise the letter count and individual
            # labels can both be wrong. A tall narrow shape is still a word
            # candidate. Compare the larger of the two body dimensions to
            # the writer's typical size instead of preferring square bodies.
            extent=max(a,b)/scale
            price=.9+7.*graph.cost[r]+.68*graph.gap_cost[r]-1.18*prob
            price+=1.45*(t/scale-.99)**2+2.1*max(0.,.46-a/scale)
            price+=20.*max(0.,extent-1.11)+17.*max(0.,.87-extent)
            price+=8.*max(0.,.56-b/scale)
            price+=_inner_gap(graph,i,j,label,prob,w*graph.pitch,unit,pairs.get((l,r)))
            if old:
                price-=.30*probs.get(old.label,0.)
            if best[i]+price<best[j]:
                best[j]=best[i]+price
                parent[j]=(i,w,h,mass,probs)
            continue
        price=3.6+6.7*(t-1.07*scale)**2+7*graph.cost[r]+.95*graph.gap_cost[r]-3.3*prob
        price+=3.5*max(0,.55*scale-a)+4*max(0,.46-max(a,b))
        price+=10*max(0,abs(max(a,b)-scale)-.065)
        if (j==len(cuts)-1 and b>.85*scale and .24*scale<a<.50*scale
                and prob>.36 and graph.cost[l]<.07):
            # A tall, narrow character at the end has no trailing gap.
            price-=1.25
        if old:
            price-=.10+.56*probs.get(old.label,0.)
            if old.label==label and prob>.85:
                price-=.36
        if r in edges:
            price-=.20
        if label:
            price-=.03*sum(label in text for text in graph.texts)
        pair=pairs.get((l,r))
        if pair and prob>.55 and w*graph.pitch<1.2*unit:
            parts=_parts(label,*pair)
            price-=.75*parts
            if (parts and prob>.65 and all(p.possible_pair==label for p in pair)
                    and len(graph.texts)>1 and any(''.join(p.label for p in pair) not in t
                                                   for t in graph.texts)
                    and min(p.width for p in pair)*graph.pitch<.40*unit
                    and max(p.width for p in pair)*graph.pitch<.66*unit
                    and any(p.probabilities.get(p.label,0.)<.05 for p in pair)):
                # A narrow component can be very legible on its own even
                # though neither line reading supports that isolated label.
                price-=.33
        if prob<.35:
            price+=2*(.35-prob)
        structure=_structures().get(label,'')
        if (prob>.82 and l in starts and starts[l].right<r and starts[l].best
                and structure.startswith('⿰'+starts[l].best)
                and .77*unit<w*graph.pitch<1.20*unit):
            # A narrow last word can be mistaken for a right radical and
            # attached to the right half of the preceding compound.
            if any(label in text for text in graph.texts):
                price-=1.7
            elif (j==len(cuts)-2 and starts[l].width*graph.pitch<.56*unit
                  and cuts[-1]-r<.55*unit and graph.probs.get((j,j+1))):
                price-=1.55
            elif r not in edges and starts[l].width*graph.pitch<.55*unit:
                price-=1.05
        if (prob>.86 and r in ends and ends[r].left>l and ends[r].best
                and l not in starts and len(structure)==3 and structure[0]=='⿰'
                and structure[-1]==ends[r].best and .77*unit<w*graph.pitch<1.20*unit):
            # Two adjacent left-right compounds can be read as three words
            # when the inner radicals resemble a single standalone character.
            price-=1.15
        if best[i]+price<best[j]:
            best[j]=best[i]+price
            parent[j]=(i,w,h,mass,probs)
    path=[]
    j=len(cuts)-1
    if j not in parent:
        return []
    confidence=min(p.confidence for p in pieces)
    while j:
        i,w,h,mass,probs=parent[j]
        l,r=cuts[i],cuts[j]
        edge=float(max(graph.cost[l],graph.cost[r]))
        label=next(iter(probs),'□')
        path.append(Piece(l,r,label,confidence,probs,edge,w,h,mass,True))
        j=i
    return path[::-1]


def _position_marks(graph,path,unit):
    """Resolve a floating lower dot or a short top stroke between two plausible cuts."""
    lookup={x:i for i,x in enumerate(graph.cuts)}
    info={(i,j):(w,h,m) for i,j,_,w,h,m in graph.edges}
    ids=_structures()
    for pos in range(len(path)-1):
        a,b=path[pos:pos+2]
        left=ids.get(a.best,'')
        right=ids.get(b.best,'')
        if not (left.endswith(('心','灬')) or right.endswith('灬') or right.startswith('⿱宀')):
            continue
        i,j,k=map(lookup.get,(a.left,a.right,b.right))
        for t in (j+1,j-1):
            if not i<t<k:
                continue
            x,y=graph.cuts[j],graph.cuts[t]
            if max(graph.cost[x],graph.cost[y])>.08 or abs(x-y)>.36*unit:
                continue
            mark=graph.ink[:,min(x,y):max(x,y)]
            _,v,w,h=cv2.boundingRect(np.uint8(mark>76))
            center=(v+h/2)/len(mark)
            low=w>0 and w<=.14*unit and h<=.23*unit and center>.54
            high=0<w<.16*unit and .18*unit<h<.4*unit and center<.46
            roof=(t<j and right.startswith('⿱宀') and b.width*graph.pitch<.46*unit
                  and 0<w<.22*unit and 0<h<.46*unit and center<.52)
            if t>j:
                take=low and left.endswith(('心','灬')) and not right.endswith('灬')
            else:
                take=(roof or low and right.endswith('灬') and not left.endswith(('心','灬'))
                      or high and right.startswith('⿰刂') and left.endswith('心'))
            if not take:
                continue
            pair=[]
            for p,start,end in ((a,i,t),(b,t,k)):
                probs=graph.probs.get((start,end),{})
                if (not p.best or next(iter(probs),'')!=p.best or probs.get(p.best,0.)<(.29 if roof else .38) or
                        probs[p.best]<p.probabilities[p.best]-(.47 if roof else .24)):
                    break
                l,r=graph.cuts[start],graph.cuts[end]
                edge=float(max(graph.cost[l],graph.cost[r]))
                pair.append(Piece(l,r,p.label,p.confidence,probs,edge,*info[start,end],True))
            if len(pair)==2:
                path[pos:pos+2]=pair
                break


def _side_radicals(graph,path,unit):
    """Check a movable side component against both complete neighbouring bodies."""
    cuts={x:i for i,x in enumerate(graph.cuts)}
    info={(i,j):(w,h,m) for i,j,_,w,h,m in graph.edges}
    ids=_structures()
    for n in range(len(path)-1):
        a,b=path[n:n+2]
        if not ne.han(a.best) or not ne.han(b.best):
            continue
        i,j,k=map(cuts.get,(a.left,a.right,b.right))
        for t in (j-1,j+1):
            if not i<t<k:
                continue
            x,y=graph.cuts[j],graph.cuts[t]
            if max(graph.cost[x],graph.cost[y])>.08 or abs(y-x)>.58*unit:
                continue
            l=graph.probs.get((i,t),{})
            r=graph.probs.get((t,k),{})
            left,right=next(iter(l),''),next(iter(r),'')
            if not ne.han(left) or not ne.han(right):
                continue
            component=np.uint8(graph.ink[:,min(x,y):max(x,y)]>76)
            _,_,w,h=cv2.boundingRect(component)
            structure=ids.get(left if t>j else right,'')
            if t<j:
                # An isolated dot over a hook, followed by the exact right
                # half of a recognised compound. The previous body must still
                # read as the same complete word without the detached radical.
                if (left!=a.best or l[left]<.30 or r[right]<.84 or
                        structure!='⿰讠'+b.best or not .09*unit<w<.34*unit or h<.48*unit):
                    continue
                parts=cv2.connectedComponentsWithStats(component)[2][1:]
                parts=sorted((p for p in parts if p[4]>.004*unit**2),key=lambda p:p[1])
                if (len(parts)!=2 or parts[0][4]>.77*parts[1][4]
                        or parts[0][1]+parts[0][3]>=parts[1][1]):
                    continue
            else:
                # Both halves are independently legible, but the latter half
                # was mistaken for part of a weak following character.
                middle=graph.probs.get((j,t),{})
                reading=next(iter(middle),'')
                if (not reading or middle[reading]<.65 or b.probabilities[b.best]>.42
                        or l[left]<.60 or r[right]<.35 or not .17*unit<w<.48*unit or h<.5*unit
                        or len(structure)!=3 or structure[0]!='⿰' or structure[-1]!=reading
                        or a.best not in (structure[1],_ALIASES.get(structure[1]))):
                    continue
            pair=[]
            for p,start,end,c,probs in ((a,i,t,left,l),(b,t,k,right,r)):
                edge=float(max(graph.cost[graph.cuts[start]],graph.cost[graph.cuts[end]]))
                pair.append(Piece(graph.cuts[start],graph.cuts[end],c,p.confidence,
                                  probs,edge,*info[start,end],True))
            path[n:n+2]=pair
            break


def _terminal_stroke(graph,body,mark,whole,unit):
    """Distinguish a trailing brush tip from a comma in a character exercise."""
    if (mark.label not in ('，',',') or mark.left!=body.right
            or body.best!=whole.best or whole.probabilities[whole.best]<.80
            or whole.probabilities[whole.best]-body.probabilities[body.best]<.38):
        return False
    # A real comma normally sits outside the writing body. Require a close,
    # narrow stroke *within* its height and a larger true gap on the other side.
    l,v,w,h=cv2.boundingRect(np.uint8(graph.ink[:,body.left:body.right]>76))
    x,y,a,b=cv2.boundingRect(np.uint8(graph.ink[:,mark.left:mark.right]>76))
    gap=mark.left+x-(body.left+l+w)
    following=np.nonzero((graph.ink[:,mark.right:]>76).any(0))[0]
    if not len(following):
        return False
    space=mark.right+following[0]-(mark.left+x+a)
    return (0<a<.16*unit and .075*unit<b<.33*unit and h>.55*unit
            and y>v+.52*h and y+b<=v+h+.02*unit
            and gap<.09*unit and space>max(.10*unit,1.6*gap))


def _better_join(graph,a,b,shared,prob):
    """Compare [AB][C] with [A][BC], including the word left on its own."""
    start=graph.cuts.index(shared.left)
    end=graph.cuts.index(shared.right)
    rival=free=0.
    other=a if shared is b else b
    for (i,j),scores in graph.probs.items():
        if shared is b and i==start and j>end:
            remaining=end,j
        elif shared is a and i<start and j==end:
            remaining=i,start
        else:
            continue
        strength=scores.get(shared.possible_pair,0.)
        if strength>rival:
            rival=strength
            free=next(iter(graph.probs.get(remaining,{}).values()),0.)
    if prob-rival>=.20:
        return True
    competing=rival*other.probabilities.get(other.best,0.)
    return prob>rival and free>.70 and prob*free-competing>.15


def _two_compounds(graph,old,new,unit):
    """Test whether the middle 'word' is made from two neighboring side strokes."""
    if len(old)!=3 or len(new)!=2 or any(not ne.han(p.label) for p in old):
        return False
    a,mid,b=old
    first,second=new
    if not (first.right==second.left
            and all(p.edge<.08 and p.probabilities.get(p.best,0.)>.84
                    and .66*unit<p.width*graph.pitch<1.22*unit
                    and p.height*graph.pitch>.68*unit for p in new)):
        return False
    ids=_structures()
    left,right=ids.get(first.best,''),ids.get(second.best,'')
    # Exact outer components support both joins even when the accidental
    # shape in the middle looks like an isolated, high-confidence character.
    if (mid.left<first.right<mid.right and len(left)==len(right)==3 and left[0]==right[0]=='⿰'
            and left[1]==a.best and right[-1]==b.best):
        return True
    # A tentative pair may have swallowed the edge of a repeated radical.
    # Require that the stronger path independently recovers the missing body,
    # and that a second reading actually disputes the three-word sequence.
    return (bool(mid.possible_pair) and mid.best!=mid.label
            and mid.probabilities.get(mid.label,0.)<.10 and len(graph.texts)>1
            and any(a.label+mid.label+b.label not in t for t in graph.texts)
            and ((0<mid.left-first.right<.35*unit and first.best==mid.label and
                  len(right)==3 and right[0]=='⿰' and right[-1]==b.best)
                 or (0<first.right-mid.right<.35*unit and second.best==mid.label and
                     len(left)==3 and left[0]=='⿰' and left[1]==a.best)))


def _match(graph,old,new,unit):
    """Keep credible narrow pairs, punctuation and readings already checked in isolation."""
    text=''.join(p.label for p in old)
    if any(p.merged_from or p.moved_mark for p in old):
        return old
    supported=_two_compounds(graph,old,new,unit)
    if (not supported and len(old)>=3 and len(new)<len(old) and len(graph.texts)>1
            and all(text in s for s in graph.texts)
            and all(p.best==p.label and p.probabilities.get(p.label,0.)>.10 and
                    p.height*graph.pitch>.73*unit and p.edge<.08 for p in old)):
        # A run of narrow yet full-height bodies may all be legitimate.
        # Uniform spacing alone cannot overrule two reads and isolated ink.
        return old
    if any(p.label.isascii() and p.label.isalnum() and
           all(p.label in s for s in graph.texts) for p in old):
        if (len(old)==2 and len(new)==1 and old[1].label in ('1','I','l')
                and old[1].width*graph.pitch<.18*unit and old[0].width*graph.pitch<.56*unit
                and _structures().get(new[0].best,'').endswith('丨')
                and new[0].probabilities.get(new[0].best,0.)>.80
                and len(graph.texts)>1 and any(text not in s for s in graph.texts)):
            old[0].possible_pair=old[1].possible_pair=new[0].best
        if (len(old)==2 and len(new)==1 and old[0].label.isascii() and old[0].label.isalpha()
                and old[0].width*graph.pitch<.33*unit and old[1].width*graph.pitch<.63*unit
                and old[1].best and _structures().get(new[0].best,'')=='⿰阝'+old[1].best
                and new[0].probabilities.get(new[0].best,0.)>.88
                and new[0].width*graph.pitch<1.17*unit and len(graph.texts)>1):
            # Keep a true letter separate unless a close-up confirms one word.
            old[0].possible_pair=old[1].possible_pair=new[0].best
            old[0].check_pair=old[1].check_pair=True
        return old
    if any(not p.best or not ne.han(p.best) or p.edge>.23 for p in new):
        return old
    if len(new)==1 and len(old)==2:
        a,b=old
        p=new[0]
        prob=p.probabilities[p.best]
        if p.width*graph.pitch>1.25*unit:
            return old
        marks=[k for k in old if not (ne.supported(k.label) or k.label=='□')]
        if marks:
            # Recover a skipped radical or a detached dot, never a real stop.
            if len(marks)>1:
                return old
            mark=marks[0]
            if prob<.62:
                structure=_structures().get(p.best,'')
                radical=(mark is a and not a.label and a.height*graph.pitch>.47*unit
                         and a.width*graph.pitch<.37*unit and len(structure)==3
                         and structure.startswith('⿰') and structure[-1]==b.best
                         and prob>.40 and b.probabilities.get(b.best,0.)>.65)
                dot=(mark is b and b.label in ('','.','·','、') and prob>.32
                     and max(b.width,b.height)*graph.pitch<.24*unit and b.mass<.03
                     and ((p.best==a.best and structure.endswith(('心','灬')))
                          or (p.best==a.label and prob>a.probabilities.get(a.label,0.)+.34)))
                if not (radical or dot):
                    return old
            if mark is b and _terminal_stroke(graph,a,b,p,unit):
                # Keep the raw transcript and require explicit review.
                p.regrouped=text
                return [p]
            if mark.label not in ('','、','.','·'):
                # A large closed 口 at midline may have been transcribed as
                # punctuation. A genuine small baseline stop stays separate.
                _,y,_,h=cv2.boundingRect(np.uint8(graph.ink[:,mark.left:mark.right]>76))
                if (mark.label not in ('。','，') or mark.best!='口' or
                        mark.probabilities['口']<.68 or h<.25*unit or
                        y+h/2>.68*len(graph.ink) or prob<.87 or '口' not in _structures().get(p.best,'')):
                    return old
        else:
            weak,strong=sorted(k.probabilities.get(k.label,0.) for k in old)
            parts=_parts(p.best,a,b)
            ids=_structures()
            structure=ids.get(p.best,'')
            same_left=sum(v for c,v in p.probabilities.items() if ids.get(c,'')[:2]==structure[:2])
            whole=(structure.startswith('⿰') and same_left>.58 and prob>.31 and weak<.14
                   and strong<.73 and max(a.width,b.width)*graph.pitch<.56*unit
                   and .8*unit<p.width*graph.pitch<1.18*unit)
            # Two unnaturally short and narrow bodies with a crossing stroke
            # are unlikely to be separate when the whole reads as stacked.
            stacked=(structure.startswith('⿱') and .24<prob and weak<.20 and graph.cost[a.right]>.10
                     and max(a.height,b.height)*graph.pitch<.78*unit and a.height>.31 and b.height>.31
                     and max(a.width,b.width)*graph.pitch<.71*unit and p.width*graph.pitch<1.15*unit)
            if whole or stacked:
                candidate=next((c for c,v in p.probabilities.items()
                                if v>.6*prob and any(c in t for t in graph.texts)
                                and ids.get(c,'')[:2]==structure[:2]),p.best)
                return [graph.join(a,b,candidate,p.probabilities)]
            if (.095<prob<.5 and weak<.22 and max(a.width,b.width)*graph.pitch<.75*unit
                    and .80*unit<p.width*graph.pitch<1.16*unit and len(graph.texts)>1
                    and not any(k.inferred or k.possible_pair for k in old)
                    and ((parts and prob<.35) or any(text not in t for t in graph.texts)
                         or max(a.height,b.height)*graph.pitch<.80*unit)):
                # A poor reading of the complete compound is not enough for
                # a merge. Leave the original samples for an independent read.
                a.possible_pair=b.possible_pair=p.best
                a.check_pair=b.check_pair=True
                return old
            if not parts or (parts==1 and prob<.9):
                if weak>.32 or (strong>.86 and weak>.12) or prob<.50:
                    return old
            if prob<.35 or min(a.width,b.width)*graph.pitch>.62*unit:
                return old
            # A narrow middle piece may have been tentatively offered to
            # its other neighbour. Only override a distinctly weaker pair.
            for k in old:
                if not k.possible_pair or k.possible_pair==p.best:
                    continue
                if not parts or prob<.89 or weak>.25:
                    return old
                if not _better_join(graph,a,b,k,prob):
                    return old
            return [graph.join(a,b,p.best,p.probabilities)]
    elif (len(new)>4 or len(old)>5 or min(p.probabilities[p.best] for p in new)<.30
          or any(k.label and not ne.supported(k.label) and k.label!='□' for k in old)
          or (not supported and any(p.possible_pair for p in old))):
        return old
    for p in new:
        # Shifting one boundary may leave the original word intact.
        same=max(old,key=lambda q:min(p.right,q.right)-max(p.left,q.left))
        if p.probabilities.get(same.label,0.)>.60*p.probabilities[p.best]:
            p.label=same.label
        p.regrouped=text or '□'
    return new


def cursive_bodies(graph,pieces):
    """Keep independent strokes in a low-confidence, regularly spaced drill."""
    if (not graph.local or len(pieces)<4 or
            any(p.label.isascii() and p.label.isalnum() for p in pieces)):
        return pieces
    _,_,_,height=cv2.boundingRect(np.uint8(graph.ink>76))
    if height<16:
        return pieces
    # Leave real punctuation to the ordinary alignment. A large character
    # incorrectly transcribed as punctuation should still be considered.
    for p in pieces:
        if p.label not in ('','□') and not ne.han(p.label):
            _,y,w,h=cv2.boundingRect(np.uint8(graph.ink[:,p.left:p.right]>76))
            if (max(w,h)<.34*height and y+h/2>.61*len(graph.ink)) or w<.12*height:
                return pieces
    sizes=[max(p.width,p.height)*graph.pitch/height for p in pieces
           if p.best and p.probabilities[p.best]>.5]
    scale=.82
    if len(sizes)>=4:
        lo,scale,hi=np.quantile(sizes,[.25,.5,.75])
        if hi-lo>.25*scale or not .62<scale<1.03:
            return pieces
        scale=float(np.clip(scale,.72,.90))
    path=_path(graph,pieces,height,scale,cursive=True)
    if (not path or abs(len(path)-len(pieces))>max(3,.32*len(pieces))
            or sum(graph.cost[p.right]>.065 or graph.gap_cost[p.right]>.14
                   for p in path[:-1])>.20*len(path)):
        return pieces
    _position_marks(graph,path,height*scale)
    _side_radicals(graph,path,height*scale)
    # Respect an existing whole body when splitting it only produces two
    # weak guesses. Conversely, keep distinct full-height strokes when a
    # shorter reading needs to break one to make an uncertain new word.
    cuts={p.right:i for i,p in enumerate(path,1)}
    reconciled=[]
    start=cursor=0
    for end,p in enumerate(pieces,1):
        stop=cuts.get(p.right)
        if stop is None:
            continue
        old,new=pieces[start:end],path[cursor:stop]
        unit=height*scale
        if (len(old)==1 and len(new)>1 and old[0].width*graph.pitch<1.15*unit
                and old[0].height*graph.pitch<1.25*unit
                and (old[0].label=='□' or old[0].probabilities.get(old[0].label,0.)>.6)
                and min(q.probabilities.get(q.best,0.) for q in new)<.25):
            new=old
        elif (len(old)>len(new)>=2 and all(q.height*graph.pitch>.76*unit for q in old)
              and all(q.width*graph.pitch>.27*unit for q in old)
              and min(q.probabilities.get(q.best,0.) for q in new)<.42):
            new=old
        reconciled.extend(new)
        start,cursor=end,stop
    if start!=len(pieces) or cursor!=len(path):
        return pieces
    path=reconciled
    exact={(p.left,p.right):p for p in pieces}
    for i,p in enumerate(path):
        existing=exact.get((p.left,p.right))
        if existing and (ne.han(existing.label) or existing.label=='□'):
            path[i]=existing
            continue
        old=[q for q in pieces if min(q.right,p.right)>max(q.left,p.left)]
        if not old or p.edge>.16:
            return pieces
        p.regrouped=''.join(q.merged_from or q.label for q in old) or '□'
        # Never propagate one guessed label to both sides of a new cut.
        anchor=next((q for q in old if ne.han(q.label) and
                    min(p.right,q.right)-max(p.left,q.left)>
                    .58*max(p.right-p.left,q.right-q.left)),None)
        if anchor and (p.probabilities.get(anchor.label,0.)>.1
                       or p.probabilities.get(p.best,0.)<.45):
            p.label=anchor.label
        elif not ne.han(p.best) or p.probabilities.get(p.best,0.)<.24:
            p.label='□'
    return _clear_unpaired(path)


def regroup(graph,pieces,scales=None):
    """Limit the second pass to rows with enough reliable, similarly sized bodies."""
    if not graph.local or len(pieces)<5 or sum(ne.han(k.label) for k in pieces)<5:
        return pieces
    if sum(k.label.isascii() and k.label.isalnum() for k in pieces)>1:
        return pieces
    _,_,_,height=cv2.boundingRect(np.uint8(graph.ink>76))
    if height<12:
        return pieces
    sizes=[max(p.width,p.height)*graph.pitch/height for p in pieces
           if p.best and p.probabilities[p.best]>.6 and max(p.width,p.height)*graph.pitch>.4*height]
    if len(sizes)<3:
        return pieces
    lo,median,hi=np.quantile(sizes,[.25,.5,.75])
    if len(sizes)<max(4,.30*len(pieces)) or hi-lo>.19*median or not .60<median<.99:
        # A short last row may have too few whole bodies. On a longer row,
        # several split compounds inflate the spread of the size estimate.
        # In either case corroborate with stable rows from the same writer.
        if not scales:
            return pieces
        typical=float(np.median(scales))
        if len(pieces)>10:
            reliable=(len(scales)>=2 and len(sizes)>=7 and np.ptp(scales)<.09
                      and abs(median-typical)<.08 and hi-lo<.25*median
                      and sum(bool(p.possible_pair or p.merged_from) for p in pieces)>=3)
            if not reliable:
                return pieces
        elif len(scales)<4 or abs(median-typical)>.13 or np.ptp(scales)>.20:
            return pieces
        median=typical
    elif scales is not None and len(sizes)>=6 and len(pieces)>=8:
        scales.append(float(median))
    scale=float(np.clip(median,.65,.92))
    path=_path(graph,pieces,height,scale)
    if not path:
        return pieces
    _position_marks(graph,path,height*scale)
    _side_radicals(graph,path,height*scale)
    edges={p.right:i for i,p in enumerate(path,1)}
    result=[]
    i=j=0
    for k,p in enumerate(pieces,1):
        end=edges.get(p.right)
        if end is None:
            continue
        if k-i==end-j==1:
            result.append(p)
        else:
            result.extend(_match(graph,pieces[i:k],path[j:end],height*scale))
        i,j=k,end
    if i!=len(pieces):
        return pieces
    return _clear_unpaired(result)


def _clear_unpaired(result):
    for n,p in enumerate(result):
        if p.possible_pair and not any(0<=k<len(result) and result[k].possible_pair==p.possible_pair
                                       for k in (n-1,n+1)):
            p.possible_pair=''
            p.check_pair=False
    return result
