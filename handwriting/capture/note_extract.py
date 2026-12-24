# SPDX-License-Identifier: AGPL-3.0-only
"""Photographed notes: full-resolution geometry and local ink extraction."""
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image


@dataclass
class Page:
    gray: np.ndarray
    ink: np.ndarray
    corrected: bool

    def preview(self):
        return Image.fromarray(255-self.ink)


def rectify(gray):
    h,w=gray.shape
    scale=min(1.,1400/max(w,h))
    thumb=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    edges=cv2.adaptiveThreshold(thumb,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,29,8)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(contours,key=cv2.contourArea,reverse=True)[:12]:
        if cv2.contourArea(cnt)<.46*thumb.size:
            break
        q=cv2.approxPolyDP(cnt,cv2.arcLength(cnt,True)*.021,True)
        if len(q)!=4 or not cv2.isContourConvex(q):
            continue
        q=q[:,0].astype('float32')/scale
        x,y=q.T
        quad=q[[np.argmin(x+y),np.argmax(x-y),np.argmax(x+y),np.argmin(x-y)]]
        lengths=np.linalg.norm(quad-np.roll(quad,-1,axis=0),axis=1)
        if lengths.min()<.45*min(w,h) or max(lengths[:2]/lengths[2:])>1.38 or min(lengths[:2]/lengths[2:])<.72:
            continue
        # Retain the margins outside a printed frame as well.
        a,b=np.maximum(lengths[:2],lengths[2:])
        matrix=cv2.getPerspectiveTransform(quad,np.float32([[0,0],[a,0],[a,b],[0,b]]))
        corners=cv2.perspectiveTransform(np.float32([[[0,0],[w,0],[w,h],[0,h]]]),matrix)[0]
        size=np.ceil(np.ptp(corners,axis=0)).astype(int)
        if min(size)<1 or size[0]>1.6*w or size[1]>1.6*h or size.max()>32000 or size.prod()>36_000_000:
            continue
        shift=np.eye(3)
        shift[:2,2]=-corners.min(0)
        return cv2.warpPerspective(gray,shift@matrix,tuple(map(int,size)),borderMode=cv2.BORDER_REPLICATE),True
    return gray,False


def contrast(gray, span, strength=1.):
    # Estimate paper with a closing operation, then local noise and ink strength.
    k=max(5,int(span*.24)|1)
    paper=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    paper=cv2.blur(paper,(k,k))
    delta=cv2.subtract(paper,gray).astype(np.float32)
    size=max(11,round(span*1.35))
    rms=np.sqrt(cv2.blur(delta**2,(size,size)))
    noise=cv2.absdiff(gray,cv2.GaussianBlur(gray,(3,3),.9))
    floor=np.maximum(6.,cv2.blur(noise.astype(np.float32),(size,size))*2.6)
    threshold=np.maximum(floor,np.minimum(rms*.53,31))*strength
    return np.clip((delta-threshold)*255/np.maximum(24,rms*1.65),0,255).astype('uint8')


def prepare(im):
    gray=np.asarray(im.convert('L'))
    if gray.size>36_000_000 or min(gray.shape)<32 or max(gray.shape)>32000:
        raise ValueError('笔记照片过大或过小，请裁剪为清晰的单页')
    gray,ok=rectify(gray)
    return Page(gray,contrast(gray,min(100,max(18,gray.shape[1]/34))),ok)

def box(value,w,h):
    if not isinstance(value,list) or len(value)!=4 or any(type(x) not in (int,float) or not 0<=x<=1000 for x in value):
        return None
    l,t,r,b=[round(v*d/1000) for v,d in zip(value,(w,h,w,h))]
    if r-l>=10 and b-t>=8:
        return l,t,r,b


def regions(page, layout):
    h,w=page.gray.shape
    seen=[]
    for row in layout.get('regions',[])[:12]:
        area=box(row.get('box'),w,h) if isinstance(row,dict) else None
        if not area or area in seen:
            continue
        seen.append(area)
        l,t,r,b=area
        writer=row.get('writer',0)
        if type(writer)!=int or writer not in (1,2,3):
            writer=0
        pad=min(100,round(w*.032))
        left=max(0,l-pad)
        right=min(w,r+pad)
        # Split tall regions horizontally with overlap, never downsample a line.
        count=max(1,int(np.ceil((b-t)/1100)))
        for y1,y2 in zip(np.linspace(t,b,count+1,dtype=int)[:-1],np.linspace(t,b,count+1,dtype=int)[1:]):
            top=max(0,int(y1)-pad)
            bottom=min(h,int(y2)+pad)
            yield (left,top,right,bottom),writer

@dataclass
class Line:
    text: str
    area: tuple
    centers: tuple
    confidence: float
    writer: int

    @property
    def pitch(self):
        return (self.area[2]-self.area[0])/sum(map(weight,self.text))


def han(c):
    return '\u3400'<=c<='\u9fff'


def supported(c):
    return han(c) or (c.isascii() and c.isalnum())


def weight(c):
    if han(c) or c=='□':
        return 1.
    if c.isalnum():
        return .65
    return .49


def parse_rows(result,bounds,writer):
    left,top,r,b=bounds
    w,h=r-left,b-top
    rows=result.get('rows')
    if not isinstance(rows,list):
        raise ValueError('未返回有效手写行')
    for item in rows[:80]:
        if not isinstance(item,dict) or not isinstance(item.get('text'),str):
            continue
        text=''.join(item['text'].split())
        area=box(item.get('box'),w,h)
        if not text or len(text)>150 or not area or not any(map(supported,text)):
            continue
        x1,y1,x2,y2=area
        centers=item.get('center')
        if (not isinstance(centers,list) or len(centers)!=3 or
                not all(type(v) in (float,int) and y1<=v*h/1000<=y2 for v in centers)):
            centers=[500*(y1+y2)/h]*3
        conf=item.get('confidence',0)
        if type(conf) not in (int,float) or not 0<=conf<=100:
            conf=0
        line=Line(text,(left+x1,top+y1,left+x2,top+y2),
                  tuple(top+h*v/1000 for v in centers),conf/100,writer)
        if 7<=line.pitch<=min(800,3.5*(y2-y1)):
            yield line


def deduplicate(rows):
    result=[]
    for row in sorted(rows,key=lambda r: (r.confidence+.012*min(20,len(r.text))),reverse=True):
        a,_,b,_=row.area
        for other in result:
            l,_,r,_=other.area
            if min(b,r)-max(l,a)<.55*min(b-a,r-l):
                continue
            if abs(np.mean(row.centers)-np.mean(other.centers))<.62*min(row.pitch,other.pitch):
                break
        else:
            result.append(row)
    return sorted(result,key=lambda r:(round(np.mean(r.centers)),r.area[0]))


def clean(ink,pitch):
    # Detect long ruled lines, subtract only their thin continuous core.
    binary=(ink>54).astype('uint8')
    k=max(18,round(pitch*2.6))
    for shape in ((1,k),(k,1)):
        # OpenCV's default border allows rules continuing beyond the crop.
        line=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones(shape,np.uint8))
        if line.any():
            ink[cv2.dilate(line,np.ones((3,3),np.uint8))>0]=0
    _,ids,stats,_=cv2.connectedComponentsWithStats((ink>48).astype('uint8'))
    keep=stats[:,4]>=max(4,pitch**2*.0025)
    keep[0]=False
    ink[~keep[ids]]=0
    return ink


def strip(page,line,strength=1.):
    x,y,r,b=line.area
    pitch=line.pitch
    left=max(0,x-round(.32*pitch))
    right=min(page.gray.shape[1],r+round(.32*pitch))
    xs=np.arange(left,right,dtype=np.float32)
    centers=np.interp(xs,[x,(x+r)/2,r],line.centers)
    radius=max(8,round(pitch*1.05))
    def remap(source,ys,background):
        return cv2.remap(source,np.broadcast_to(xs,(radius*2,len(xs))),
                         (ys[None,:]+np.arange(-radius,radius)[:,None]).astype('float32'),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=background)
    # Refine noisy AI coordinates against local ink peaks in overlapping windows.
    initial=remap(page.ink,centers,0)
    windows=max(2,int(len(xs)/pitch/2))
    points=np.linspace(0,len(xs)-1,windows)
    offsets=[]
    for i in points:
        window=initial[:,max(0,int(i-1.8*pitch)):int(i+1.8*pitch)]
        density=(window>90).mean(1)
        axis=np.arange(-radius,radius)
        mass=density*np.exp(-.5*(axis/(pitch*.43))**2)
        offsets.append((mass@axis)/(mass.sum()+.001))
    centers+=np.interp(xs-left,points,offsets)*1.15
    raw=remap(page.gray,centers,255)
    ink=clean(contrast(raw,pitch,strength),pitch)
    # Choose local valleys above/below the baseline to suppress adjacent rows.
    profile=cv2.blur((ink>72).astype('float32'),(max(1,int(pitch*3)),3))
    for sign in (-1,1):
        d=np.arange(round(.41*pitch),round(.86*pitch))
        cost=profile[radius+sign*d]+.22*(d[:,None]/pitch-.60)**2
        limits=d[np.argmin(cost,axis=0)]
        limits=cv2.blur(limits.astype('float32')[None],(max(3,int(.6*pitch)),1))[0]
        ink[sign*np.arange(-radius,radius)[:,None]>limits[None,:]]=0
    return ink,raw,x-left,r-left


def boundaries(ink,line,start,end,flex=1.):
    # Dynamic programming across the entire line. Width is a soft prior.
    pitch=line.pitch
    widths=np.array([weight(c)*pitch for c in line.text])
    targets=np.r_[0,np.cumsum(widths)]+start
    profile=(ink>75).sum(0)/pitch
    profile=np.r_[profile,0]
    cuts=profile+cv2.blur(profile[None],(max(3,round(pitch*.13)),1))[0]*.75
    paths=[]
    previous=total=None
    for j,target in enumerate(targets):
        outer=j==0 or j==len(widths)
        margin=(.30 if outer else 1.05*flex)*pitch
        xs=np.arange(max(0,round(target-margin)),min(ink.shape[1],round(target+margin))+1)
        cost=cuts[xs]*2.5+(.36 if outer else .08)*((xs-target)/pitch)**2
        if j:
            dx=(xs[None,:]-previous[:,None])/pitch
            expected=widths[j-1]/pitch
            penalty=.56*((dx-expected)/flex)**2
            penalty[(dx<max(.13,expected*.41))|(dx>expected+1.04)]=1e5
            matrix=total[:,None]+penalty
            parent=matrix.argmin(0)
            cost+=matrix[parent,np.arange(len(xs))]
        else:
            parent=None
        paths.append((xs,parent))
        previous,total=xs,cost
    k=total.argmin()
    result=[]
    for xs,parent in reversed(paths):
        result.append(int(xs[k]))
        if parent is not None:
            k=parent[k]
    return result[::-1]


@dataclass
class Glyph:
    label: str
    tile: Image.Image
    source: Image.Image
    quality: float
    writer: int
    line: int
    position: int
    reason: str=''
    verified: bool=False
    retried: bool=False
    # Local, unscaled pixels with the neighbouring seam already masked.
    # Older pending files and legacy extractors only have a normalized tile.
    ink: Image.Image | None=None
    origin: int=0
    # Review hints are local to the photographed row and never training labels.
    alternatives: str=''
    merge_hint: str=''
    split_hint: str=''

    @property
    def score(self):
        return min(99,round(self.quality*100)) if self.verified else min(69,round(self.quality*100))

    @property
    def recommended(self):
        return han(self.label) and self.verified and self.score>=80 and not self.reason and self.writer>0


def glyph(line,number,pos,ink,raw,l,r):
    a=ink[:,l:r].copy()
    pitch=line.pitch
    if a.shape[1]<3:
        return None
    # The cut may graze the previous line or a detached comma. Preserve
    # plausible dots in the body of a character, reject border debris.
    _,ids,stats,centers=cv2.connectedComponentsWithStats((a>64).astype('uint8'))
    for index,(xx,yy,ww,hh,area) in enumerate(stats[1:],1):
        cx,cy=centers[index]
        if (area<pitch**2*.055 and
                (abs(cy-a.shape[0]/2)>.49*pitch or
                 (min(cx,a.shape[1]-cx)<pitch*.11 and max(ww,hh)<.25*pitch))):
            a[ids==index]=0
    y,x=np.nonzero(a>96)
    if len(x)<max(10,pitch**2*.011):
        return None
    y1,y2=y.min(),y.max()+1
    x1,x2=x.min(),x.max()+1
    w,h=x2-x1,y2-y1
    edge=max((a[:,:1]>90).sum(),(a[:,-1:]>90).sum())/pitch
    mass=len(x)/(pitch*pitch)
    span=max(w,h)/pitch
    if span<.19 or mass>.76:
        return None
    penalty=max(0.,.62-span)+max(0.,span-1.34)*.7
    penalty+=max(0.,.045-mass)*4+max(0.,mass-.40)
    penalty+=min(.42,edge*1.25)+max(0.,abs((r-l)/pitch-1.)-.28)*.6
    penalty+=max(0.,abs(y.mean()-a.shape[0]/2)/pitch-.21)
    reason='边缘疑似截断' if edge>.12 else '字幅异常' if penalty>.25 else ''
    if line.confidence<.75:
        reason='行转写待核'
    if line.text[pos] not in '一二三十工土士上七' and (w<.29*pitch or h<.29*pitch):
        reason='疑似残字'
    quality=float(np.clip(.74+.26*line.confidence-penalty,0.,1.))
    tile=Image.fromarray(a[y1:y2,x1:x2])
    ratio=110/max(tile.size)
    tile=tile.resize((max(1,round(w*ratio)),max(1,round(h*ratio))),Image.Resampling.LANCZOS)
    im=Image.new('L',(128,128))
    im.paste(tile,((128-tile.width)//2,(128-tile.height)//2))
    mid=raw.shape[0]//2
    source=Image.fromarray(raw[mid-round(.7*pitch):mid+round(.7*pitch),l:r])
    return Glyph(line.text[pos],im,source,quality,line.writer,number,pos,reason)


def split(page,line,number,strength=1.,flex=1.):
    ink,raw,start,end=strip(page,line,strength)
    cuts=boundaries(ink,line,start,end,flex)
    results={}
    for pos,c in enumerate(line.text):
        if supported(c):
            g=glyph(line,number,pos,ink,raw,cuts[pos],cuts[pos+1])
            if g:
                if not han(c):
                    g.reason='英数待核对，确认后计入英数样本'
                results[pos]=g
    return results
