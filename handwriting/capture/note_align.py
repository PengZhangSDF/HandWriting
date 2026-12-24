# SPDX-License-Identifier: AGPL-3.0-only
"""Align an exact transcription to physical ink, scoring alternative boundaries locally."""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from PIL import Image

from handwriting.capture import note_extract as ne


def weight(c):
    if c in '，。、；：,.、;:“”‘’"\'！!':
        return .34
    if c in 'iIl1':
        return .38
    if c=='一':
        return .68
    return ne.weight(c)


def recognize(crops, cancel):
    """Use the installed, checksum-verified character reader if present. No downloads."""
    if not crops:
        return {}
    try:
        from handwriting.pen import pen_audit
        from handwriting.render import neural
        import torch
        if not (pen_audit.ASSETS/'recognizer.pt').is_file():
            return {}
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net, alphabet = (pen_audit.recognizer() if device.type=='cuda'
                         else pen_audit.recognizer('cpu'))
    except (ImportError,OSError,RuntimeError,ValueError):
        return {}
    keys = list(crops)
    result = {}
    for start in range(0,len(keys),160):
        cancel()
        part = keys[start:start+160]
        try:
            with torch.inference_mode():
                batch = neural.as_tensor([pen_audit.crop(crops[k]) for k in part], device)
                values, indices = net(batch)[0].softmax(dim=1).topk(10)
                values, indices = values.tolist(), indices.tolist()
        except RuntimeError:
            return {}
        for key, ids, scores in zip(part,indices,values):
            result[key] = {alphabet[i]:p for i,p in zip(ids,scores)}
    return result


def _valleys(ink, pitch):
    """Keep real spaces and a few low-cost alternatives in each joined cluster."""
    mass = (ink>72).sum(0)/pitch
    smooth = cv2.blur(mass[None], (max(3,round(pitch*.115)|1),1))[0]
    cost = np.r_[mass+smooth*.6,0.]
    active = np.flatnonzero(mass>0)
    if not len(active):
        return [],cost
    left, right = max(0,int(active[0])-2), min(ink.shape[1],int(active[-1])+3)
    choices = [left,right]
    gap = max(2,round(.12*pitch))
    for a,b in np.flatnonzero(np.diff(np.r_[0,mass==0,0])).reshape(-1,2):
        if a>left and b<right and b-a>=max(1,.024*pitch):
            choices.append(int((a+b)//2))
    low = cv2.erode(cost[None],np.ones((1,2*gap+1),np.uint8))[0]
    for i in np.flatnonzero((cost==low)&(cost<.42)):
        if left<i<right and min(abs(i-j) for j in choices)>gap:
            choices.append(int(i))
    ordered = sorted(set(choices))
    for a,b in zip(ordered,ordered[1:]):
        if b-a>1.15*pitch:
            for t in np.arange(a+.52*pitch,b-.25*pitch,.55*pitch):
                l,r = int(t-.17*pitch),round(t+.17*pitch)
                choices.append(l+int(cost[l:r].argmin()))
    cost[left]=cost[right]=0
    return sorted(set(choices)),cost


def _tile(a):
    x,y,w,h = cv2.boundingRect(np.uint8(a>76))
    if not w:
        return None
    ratio = 110/max(w,h)
    tile = Image.fromarray(a[y:y+h,x:x+w]).resize(
        (max(1,round(w*ratio)),max(1,round(h*ratio))),Image.Resampling.LANCZOS)
    out = Image.new('L',(128,128))
    out.paste(tile,((128-tile.width)//2,(128-tile.height)//2))
    return out


@dataclass
class Piece:
    left: int
    right: int
    label: str
    confidence: float
    probabilities: dict
    edge: float
    width: float
    height: float
    mass: float
    inferred: bool = False
    pixels: np.ndarray | None = field(default=None,compare=False,repr=False)
    pixel_left: int | None = None
    possible_pair: str = ''
    merged_from: str = ''
    moved_mark: bool = False
    regrouped: str = ''
    check_pair: bool = False
    suggestion: str = ''

    @property
    def best(self):
        return next(iter(self.probabilities),'')

    def glyph(self, band, number, pos):
        tile = _tile(self.pixels if self.pixels is not None else band.ink[:,self.left:self.right])
        if tile is None:
            return
        c = self.label
        # The reader never sees the line transcript. Agreement is useful only
        # for a complete, well separated tile with a confident transcription.
        match = self.probabilities.get(c,0.)
        verified = self.best==c and match>=.30 and not self.inferred
        span = max(self.width,self.height)
        penalty = max(0.,.54-span)+.35*max(0.,span-1.55)
        penalty += max(0.,.036-self.mass)*3+max(0.,self.mass-.52)
        penalty += min(.42,.55*self.edge)
        reason = ''
        if c=='□':
            reason = '未识别，请右键改字'
        elif not ne.han(c):
            reason = '英数待核对，确认后计入英数样本'
        elif self.edge>.23:
            reason = '边缘疑似截断'
        elif self.confidence<.68 and not (verified and match>.92):
            reason = '行转写待核'
        elif span<.32 or span>1.95 or self.mass>.72:
            reason = '字幅异常'
        elif self.height<.22 and c not in '一二三':
            reason = '疑似残字'
        elif self.inferred:
            reason = '行文与独立字图不一致'
        if self.merged_from:
            reason = f'原行「{self.merged_from}」，疑似同一字的部件，已合并为「{c}」，请核对字界'
        elif self.regrouped:
            reason = f'原行「{self.regrouped}」，已按字形复核，请核对边界和读法'
        elif self.possible_pair:
            reason = f'相邻字可能合为「{self.possible_pair}」，请预览后确认'
        elif self.moved_mark:
            reason = '已按字形调整独立点画，请核对归属'
        elif self.suggestion and c=='□':
            reason = f'未识别，局部疑似「{self.suggestion}」，请右键核对'
        quality = float(np.clip(.8+.2*self.confidence-penalty,0,1))
        left=self.left if self.pixel_left is None else self.pixel_left
        ink=self.pixels if self.pixels is not None else band.ink[:,self.left:self.right]
        source=Image.fromarray(band.raw[:,left:left+ink.shape[1]].copy())
        choices=''.join(ch for ch in self.probabilities if ne.han(ch))[:4]
        if self.suggestion and self.suggestion not in choices:
            choices=self.suggestion+choices
        if self.regrouped:
            choices=''.join(dict.fromkeys(choices+''.join(filter(ne.han,self.regrouped))))
        if c.isascii():
            # The local shape recognizer is trained on Chinese characters.
            # Its guesses for Latin letters and numbers would be misleading.
            choices=next((s for s in ('0Oo','1Il','2Zz','5Ss','8B') if c in s),
                         c.swapcase() if c.isalpha() else '')
        return ne.Glyph(c,tile,source,quality,band.writer,number,pos,reason,verified,
                        ink=Image.fromarray(ink.copy()),origin=int(left),alternatives=choices,
                        merge_hint=self.possible_pair,split_hint=self.merged_from)


def _seam(ink, x, radius):
    """Route a cut between interlocking stroke tips without moving its endpoints too far."""
    # A boundary at x passes between columns x-1 and x. Crossing a pair of
    # dark pixels is expensive. Touching just one is allowed in a narrow gap.
    stripe=ink[:,x-radius-1:x+radius+1].astype('float32')/255
    darkness=np.minimum(stripe[:,:-1],stripe[:,1:])
    center=float(darkness[:,radius].sum())
    if center<.5:
        return
    distance=(np.arange(-radius,radius+1,dtype='float32')/radius)**2
    cost=darkness+.024*distance
    previous=cost[0].copy()
    offsets=np.zeros_like(cost,dtype=np.int8)
    for y in range(1,len(cost)):
        same=previous
        less=np.r_[np.float32(1e5),previous[:-1]]+.031
        more=np.r_[previous[1:],np.float32(1e5)]+.031
        offsets[y]=np.where(less<np.minimum(same,more),-1,np.where(more<same,1,0))
        previous=cost[y]+np.minimum(same,np.minimum(less,more))
    path=np.empty(len(cost),int)
    path[-1]=previous.argmin()
    for y in range(len(path)-1,0,-1):
        path[y-1]=path[y]+offsets[y,path[y]]
    residual=float(darkness[np.arange(len(cost)),path].sum())
    if residual<.62*center:
        return path+x-radius,residual


def refine(band,pieces,pitch,cancel,*,local):
    """Share one seam on both sides; pixels belong to exactly one character."""
    ink=band.ink
    seams={}
    for i,(a,b) in enumerate(zip(pieces,pieces[1:]),1):
        x=a.right
        if b.left!=x or not (ne.supported(a.label) or ne.supported(b.label)):
            continue
        radius=int(min(36,.22*pitch,.38*(x-a.left),.38*(b.right-x),x-1,ink.shape[1]-x-1))
        if radius<2:
            continue
        result=_seam(ink,x,radius)
        if result is not None:
            seams[i]=result
    changed={}
    for i,p in enumerate(pieces):
        if i not in seams and i+1 not in seams:
            continue
        a,ca=seams.get(i,(np.full(len(ink),p.left),float((ink[:,p.left]>72).sum())))
        b,cb=seams.get(i+1,(np.full(len(ink),p.right),float((ink[:,p.right-1]>72).sum())))
        u,v=int(a.min()),int(b.max())
        xx=np.arange(u,v)
        arr=ink[:,u:v].copy()
        arr[(xx<a[:,None])|(xx>=b[:,None])]=0
        _,_,w,h=cv2.boundingRect(np.uint8(arr>76))
        if not w:
            continue
        p.pixels=arr
        p.pixel_left=u
        p.width,p.height=w/pitch,h/pitch
        p.mass=cv2.countNonZero(np.uint8(arr>82))/pitch**2
        p.edge=max(ca,cb)/pitch
        changed[i]=arr
    if changed and local:
        new=recognize(changed,cancel)
        for i in changed:
            pieces[i].probabilities=new.get(i,{})


class Alignment:
    """A sparse graph of neighboring ink valleys, reused for all readings of this line."""
    def __init__(self, band, texts, cancel):
        self.band = band
        self.texts = texts
        self.ink = ink = band.ink
        xs = np.flatnonzero((ink>78).any(0))
        weights = [sum(map(weight,t)) for t in texts if t]
        nominal = (np.ptp(xs)+1 if len(xs) else ink.shape[1])/max(.5,float(np.median(weights)) if weights else 1.)
        self.pitch = pitch = float(np.clip(nominal,max(5,.23*len(ink)),1.6*len(ink)))
        self.cuts, self.cost = _valleys(ink,pitch)
        # A detached final stroke may look like part of the next character to
        # a single-glyph recognizer. Prefer the wider *real* gap when the two
        # readings are close. Saturate before paragraph indentation matters.
        occupied=(ink>72).any(0)
        x=np.arange(ink.shape[1])
        left=np.r_[-1,np.maximum.accumulate(np.where(occupied,x,-1))]
        right=np.r_[np.minimum.accumulate(np.where(occupied,x,len(x))[::-1])[::-1],len(x)]
        self.gap_cost=np.maximum(-.88,.63-8.6*(right-left-1)/pitch)
        if self.cuts:
            self.gap_cost[self.cuts[-1]]=0.
        self.edges = []
        self.ascii_gap = {}
        self.dashes = set()
        digits=any(c.isascii() and c.isdigit() for text in texts for c in text)
        dashes=any(c in '—–-' for text in texts for c in text)
        crops = {}
        for i,l in enumerate(self.cuts):
            for j in range(i+1,len(self.cuts)):
                r = self.cuts[j]
                step = (r-l)/pitch
                if step>2.2:
                    break
                if step<.105:
                    continue
                a = ink[:,l:r]
                x,y,w,h = cv2.boundingRect(np.uint8(a>76))
                if w==0:
                    continue
                mass = cv2.countNonZero(np.uint8(a>82))/pitch**2
                self.edges.append((i,j,step,w/pitch,h/pitch,mass))
                if (dashes and .36*pitch<w<1.75*pitch and mass<.19 and .4<step<1.83
                        and max(self.cost[l],self.cost[r])<=.07
                        and min(self.gap_cost[l],self.gap_cost[r])<=0):
                    # A stray dot from the previous line can give a dash the
                    # bounding height of a whole character. Ignore only the
                    # tails of its vertical projection when classifying it.
                    rows=(a>76).sum(1).cumsum()
                    lo,hi=np.searchsorted(rows,rows[-1]*np.array([.052,.948]))
                    if hi-lo<=min(.265*pitch,.305*w):
                        self.dashes.add((i,j))
                if digits and j>i+1 and w>.72*pitch:
                    # A wide digit rarely contains a column of bare paper as
                    # wide as a word gap. Letters may have detached stems.
                    valley=min(self.gap_cost[t] for t in self.cuts[i+1:j])
                    if valley<0:
                        self.ascii_gap[i,j]=min(1.8,-2.6*valley)
                if .32<step<1.9 and mass>.014 and max(w,h)>.32*pitch and w>.12*pitch:
                    crops[i,j] = a[y:y+h,x:x+w]
        self.probs = recognize(crops,cancel) if len(crops)<4800 else {}
        self.local = bool(self.probs)

    def phrase_guide(self):
        """Estimate whole characters without trusting either OCR character count."""
        y,x=np.nonzero(self.ink>80)
        if not len(x) or not self.local:
            return
        height=float(np.ptp(y)+1)
        count=max(1,round((np.ptp(x)+1)/height))
        pitch=(np.ptp(x)+1)/count
        # The gap between two identical radicals can be bigger than a true
        # word space. Limit the bonus for a gap, and score the whole body.
        path={0:(0.,'',[self.cuts[0]])}
        for i,j,_,w,h,_ in self.edges:
            if i not in path:
                continue
            l,r=self.cuts[i],self.cuts[j]
            best=next(iter(self.probs.get((i,j),{})),'')
            prob=self.probs.get((i,j),{}).get(best,0.)
            value,letters,edges=path[i]
            cost=value+3.8*((r-l)/height-.92)**2+.25+self.cost[r]*6-1.3*(prob-.4)
            cost+=3*max(0,.38-h*self.pitch/pitch)+5*max(0,.52-w*self.pitch/pitch)
            if r!=self.cuts[-1]:
                cost+=.46*max(-.25,self.gap_cost[r])
            if j not in path or cost<path[j][0]:
                cue=best if prob>=.65 and best and ne.han(best) else '□'
                path[j]=(cost,letters+cue,edges+[r])
        if len(self.cuts)-1 in path:
            _,letters,edges=path[len(self.cuts)-1]
            if 2<=len(letters)<=9 and letters.count('□')<=.4*len(letters):
                return letters,edges

    def _score(self,c,i,j,step,w,h,mass):
        r = self.cuts[j]
        cut = self.cost[r]*5+self.gap_cost[r]
        if c and (i,j) in self.dashes:
            if c in '—–-':
                return cut-1.1+1.1*(step-.84)**2
            if ne.han(c) and c not in '一二三工':
                cut+=1.7
        if c=='一' and h<.32 and w>1.8*h and w>.15:
            return cut+1.5*(step-.72)**2-.9
        if c and ne.han(c):
            penalty = 2.5*(step-1)**2+max(0.,.47-max(w,h))*6+max(0.,.035-mass)*10
            if c not in '一二三':
                penalty += max(0.,.38-h)*4
            if self.local:
                evidence = self.probs.get((i,j),{})
                prob = evidence.get(c)
                if prob is not None:
                    penalty += min(3.,-.42*math.log(max(prob,.0005)))-1.6
                elif evidence:
                    # A well-formed visual word can be mistranscribed. Don't
                    # split it into two weak half-characters to satisfy OCR.
                    penalty += 1.65
                else:
                    penalty += 2.4
        elif c and (c.isalnum() or c=='□'):
            ideal=.85 if c in 'ABCDGHKMNOQRUVWXYZmw' else weight(c)
            penalty = 2.6*(step-ideal)**2+max(0.,.36-max(w,h))*3
            if c.isascii() and c.isdigit():
                penalty+=self.ascii_gap.get((i,j),0.)
        elif c and c in '—–-':
            penalty = 1.1*(step-.62)**2+max(0.,h-.23)*4
        else:
            # A missed comma or a strikethrough must not shift all following characters.
            penalty = 3.3*(step-.38)**2+max(0.,h-.42)*2+max(0.,mass-.076)*8
            if c and c in '，、,':
                # The isolated left stroke of the next character can score as
                # a comma. A real comma normally sits low and is very narrow.
                penalty+=5*max(0.,w-.17)+4*max(0.,h-.33)
            if c and c in '“”"‘’\'' and mass>.049 and max(w,h)>.46:
                penalty+=min(3.75,(max(h,w)-.41)*4+max(0.,mass-.06)*15)
            if not c:
                penalty += 1.05
        return cut + penalty

    def solve(self, text, confidence):
        """Minimum-cost joint alignment, allowing a missed mark, a word or an extra OCR token."""
        n,m = len(text), len(self.cuts)
        if not n or m<2 or not self.edges:
            return float('inf'),[]
        d = np.full((n+1,m),np.inf)
        d[0,0] = 0.
        parent = {}
        prefix = np.r_[0,np.cumsum([weight(c) for c in text])]
        for k in range(n+1):
            c = text[k] if k<n else ''
            if c:
                # OCR sometimes inserts a second dash, a quote or a whole fluent word.
                skipped = d[k]+(4.2 if ne.supported(c) or c=='□' else 1.2)
                for j in np.flatnonzero(skipped<d[k+1]):
                    d[k+1,j] = skipped[j]
                    parent[k+1,j] = (k,int(j),None)
            for i,j,step,w,h,mass in self.edges:
                if not np.isfinite(d[k,i]):
                    continue
                if abs((self.cuts[i]-self.cuts[0])/self.pitch-prefix[k])>max(4,.21*n):
                    continue
                def advance(dest, token, price, inferred=False):
                    if d[k,i]+price < d[dest,j]:
                        d[dest,j] = d[k,i]+price
                        parent[dest,j] = k,i,(token,i,j,w,h,mass,inferred)
                if c:
                    advance(k+1,c,self._score(c,i,j,step,w,h,mass))
                if max(w,h)<.6 or mass<.045:
                    advance(k,'',self._score('',i,j,step,w,h,mass))
                elif .45<step<1.65 or (.25<step<=.45 and w>.16 and h>.72 and mass>.067):
                    evidence = self.probs.get((i,j),{})
                    prob = next(iter(evidence.values()),0.)
                    price = 3.65-1.65*prob+2*(step-1)**2+self.cost[self.cuts[j]]*5
                    # Quoted phrases are often completed from memory by OCR.
                    # Keep an extra full-height body between two real gaps as
                    # an unchecked tile instead of absorbing it into a quote.
                    if (c and c in '”“‘’' and .53<h<1.8 and w>.34 and .077<mass<.65
                            and prob>.24 and max(self.gap_cost[self.cuts[i]],self.gap_cost[self.cuts[j]])<-.15):
                        price-=1.4
                    advance(k,'□',price,True)
        value = d[n,-1]
        if not np.isfinite(value):
            return float('inf'),[]
        pieces = []
        k,j = n,m-1
        while k or j:
            k,j,edge = parent[k,j]
            if edge is None:
                continue
            token,i,r,w,h,mass,inferred = edge
            left,right = self.cuts[i],self.cuts[r]
            cost = float(max(self.cost[left],self.cost[right]))
            pieces.append(Piece(left,right,token,confidence,self.probs.get((i,r),{}),cost,
                                w,h,mass,inferred))
        return float(value),pieces[::-1]

    def practice_marks(self,pieces):
        """Check the owner of a detached dot only on unpunctuated character drills."""
        if not self.local or len(pieces)<2:
            return pieces
        lookup={x:i for i,x in enumerate(self.cuts)}
        def trial(p,l,r):
            probs=self.probs.get((lookup[l],lookup[r]))
            if not probs:
                return
            fg=np.uint8(self.ink[:,l:r]>76)
            _,_,w,h=cv2.boundingRect(fg)
            return Piece(l,r,p.label,p.confidence,probs,float(max(self.cost[l],self.cost[r])),
                         w/self.pitch,h/self.pitch,cv2.countNonZero(fg)/self.pitch**2,moved_mark=True)
        def best(p):
            return p.probabilities.get(p.best,0.)
        out=[]
        for b in pieces:
            if not out or not ne.han(out[-1].label) or out[-1].right!=b.left or b.inferred:
                out.append(b)
                continue
            a=out[-1]
            # A dot detached from the last stroke may be transcribed as a
            # full stop. Require a large improvement on the very same label.
            if b.label in ('.','·','') and max(b.width,b.height)<.2 and b.mass<.022:
                both=trial(a,a.left,b.right)
                confirmed=(b.label in ('.','·') and len(self.texts)>1
                           and all(a.label+b.label in s for s in self.texts))
                if (both and both.best==a.label and best(both)>(.46 if confirmed else .6)
                        and best(both)-a.probabilities.get(a.label,0.)>(.39 if confirmed else .42)):
                    out[-1]=both
                    continue
            out.append(b)
            x=a.right
            if not ne.han(b.label) or self.cost[x]>.08 or min(a.height,b.height)<.44:
                continue
            for k in (lookup[x]+1,lookup[x]-1):
                if not 0<k<len(self.cuts)-1:
                    continue
                y=self.cuts[k]
                if not a.left<y<b.right or self.cost[y]>.08 or abs(x-y)>.38*self.pitch:
                    continue
                mark=np.uint8(self.ink[:,min(x,y):max(x,y)]>76)
                _,_,w,h=cv2.boundingRect(mark)
                if not w or max(w,h)>.23*self.pitch or cv2.countNonZero(mark)>.022*self.pitch**2:
                    continue
                l,r=trial(a,a.left,y),trial(b,y,b.right)
                if not l or not r or min(best(l),best(r))<.5:
                    continue
                # Do not exchange whole radicals or undo a strong recognition.
                if any(best(p)>.57 and p.best!=q.best for p,q in ((a,l),(b,r))):
                    continue
                if (a.best==a.label and b.best==b.label
                        and (l.best!=a.label or r.best!=b.label)):
                    # A higher score for a *different* character is not a gain
                    # when both isolated bodies already support the line.
                    continue
                gap=self.gap_cost[x]-self.gap_cost[y]
                gain=best(l)+best(r)-best(a)-best(b)
                # An isolated top or side stroke can make a different letter
                # look convincing. Do not move it across the larger real gap
                # if that leaves a severely narrowed word with a worse score.
                donor,remainder=(b,r) if y>x else (a,l)
                if (gap<-.22 and remainder.width<.46*remainder.height
                        and best(donor)>.64 and best(remainder)<best(donor)):
                    continue
                stronger=gain>.2 and min(best(a),best(b))<.4 and self.gap_cost[y]<.12
                separated=(gap>.4 and gain>-.15 and l.best==a.label and r.best==b.label
                           and min(best(l),best(r))>.70)
                if stronger or separated:
                    out[-2:]=[l,r]
                    break
        return out

    def adjust_boundary(self,pieces):
        """Recover a detached stroke when both adjacent words improve on the same cut."""
        if not self.local or len(pieces)<2:
            return pieces
        index={x:i for i,x in enumerate(self.cuts)}
        out=list(pieces)
        for n in range(1,len(out)):
            a,b=out[n-1:n+1]
            if (a.right!=b.left or any(p.inferred or p.moved_mark or p.possible_pair or p.regrouped
                        or not ne.han(p.label) or not p.best for p in (a,b))):
                continue
            old=[p.probabilities.get(p.label,0.) for p in (a,b)]
            if min(old)>.72 or sum(old)>1.45:
                continue
            i,j,k=index[a.left],index[a.right],index[b.right]
            best=None
            for t in range(max(j-2,i+1),min(k,j+3)):
                x=self.cuts[t]
                if (t==j or abs(x-a.right)>.35*self.pitch or self.cost[x]>.17
                        or self.gap_cost[x]>.09):
                    continue
                pairs=[self.probs.get(pair,{}) for pair in ((i,t),(t,k))]
                improved=[v.get(p.label,0.) for p,v in zip((a,b),pairs)]
                if min(improved)<.76 or min(v-u for u,v in zip(old,improved))<.12:
                    continue
                gain=sum(improved)-sum(old)
                if gain<.49 or (best and gain<=best[0]):
                    continue
                best=gain,x,pairs
            if not best:
                continue
            _,x,pairs=best
            for pos,l,r,p,probs in ((n-1,a.left,x,a,pairs[0]),(n,x,b.right,b,pairs[1])):
                area=self.ink[:,l:r]
                _,_,w,h=cv2.boundingRect(np.uint8(area>76))
                out[pos]=Piece(l,r,p.label,p.confidence,probs,float(max(self.cost[l],self.cost[r])),
                               w/self.pitch,h/self.pitch,cv2.countNonZero(np.uint8(area>82))/self.pitch**2,
                               moved_mark=True)
        return out

    def join(self,a,b,label,merged):
        """Keep both halves at their original positions and make the decision reversible."""
        area=self.ink[:,a.left:b.right]
        _,_,w,h=cv2.boundingRect(np.uint8(area>76))
        return Piece(a.left,b.right,label,min(a.confidence,b.confidence),merged,
                     float(max(self.cost[a.left],self.cost[b.right])),
                     w/self.pitch,h/self.pitch,cv2.countNonZero(np.uint8(area>82))/self.pitch**2,
                     inferred=True,merged_from=a.label+b.label)

    def repair_splits(self,pieces,*,practice=False):
        """Test one glyph against two radicals, preserving both sides of a real word."""
        if not self.local:
            return pieces
        out=[]
        cuts={x:i for i,x in enumerate(self.cuts)}
        i=0
        while i<len(pieces):
            a=pieces[i]
            i+=1
            out.append(a)
            if i==len(pieces) or not ne.han(a.label):
                continue
            b=pieces[i]
            step=(b.right-a.left)/self.pitch
            if (not ne.han(b.label) or not .54<step<1.72 or
                    min(a.height,b.height)<.37 or min(a.width,b.width)>(.72 if practice else .62)):
                continue
            merged=self.probs.get((cuts[a.left],cuts[b.right]),{})
            label=next(iter(merged),'')
            if not label or merged[label]<(.53 if practice else .58):
                continue
            weak,strong=sorted([a.probabilities.get(a.label,0.),b.probabilities.get(b.label,0.)])
            # A single crossing stroke can fool both the line reader and the
            # recognizer of one half. Require a real bridge that a curved
            # seam cannot bypass and a disagreement between the two readings.
            bridge=False
            if (practice and step<1.6 and max(a.width,b.width)<.82 and weak<.45
                    and strong<.86 and merged[label]>.58 and self.cost[a.right]>.09
                    and label not in (a.label,b.label) and len(self.texts)>1
                    and any(a.label+b.label not in text for text in self.texts)):
                x=a.right
                radius=int(min(36,.22*self.pitch,.38*(x-a.left),.38*(b.right-x),x-1,self.ink.shape[1]-x-1))
                shared=np.minimum(self.ink[:,x-1],self.ink[:,x]).sum()/255
                if radius>=2 and shared>.055*self.pitch:
                    seam=_seam(self.ink,x,radius)
                    bridge=seam is None or seam[1]>.025*self.pitch
            if min(a.width,b.width)>.62 and not bridge:
                continue
            # The other transcription must show the *same* neighborhood.
            # Seeing this character somewhere in the paragraph is insufficient.
            before=pieces[i-2].label if i>1 else ''
            after=pieces[i+1].label if i+1<len(pieces) else ''
            corroborated=any(((before and before+label in s) or (after and label+after in s))
                             and a.label+b.label not in s for s in self.texts)
            narrow=(step<1.46 and strong<=.32 and merged[label]>=.88)
            reread=(corroborated and weak<.42 and merged[label]>=.81)
            # A clear collision at the proposed seam, plus a compact whole
            # reading, can recover a joined form even if both reads split it.
            joined=(self.cost[a.right]>.085 and weak<.12 and min(a.width,b.width)<.57
                    and merged[label]>.58 and step<1.56 and max(a.confidence,b.confidence)<.72)
            # In unrelated character drills both OCR passes can read the same
            # two radicals as two characters. Require physical evidence too:
            # a shared stroke, or very weak halves with compact whole ink.
            collision=(practice and self.cost[a.right]>.06 and merged[label]>.88
                       and weak<.5 and a.label==b.label)
            halves=(practice and weak<.04 and strong<.68 and
                    ((merged[label]>.85 and step<1.55) or
                     (strong<.16 and merged[label]>.6 and step<1.26)))
            if not (narrow or reread or joined or collision or halves or bridge):
                if (practice and step<1.6 and merged[label]>=.55 and weak<.30
                        and label not in (a.label,b.label) and max(a.width,b.width)<.79):
                    a.possible_pair=b.possible_pair=label
                continue
            out[-1]=self.join(a,b,label,merged)
            i+=1
        return out
