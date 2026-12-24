# SPDX-License-Identifier: AGPL-3.0-only
"""Place measured handwriting on a photograph, with curved baselines and local paper light."""
import math
import random

import cv2
import numpy as np
from PIL import Image, ImageColor

from handwriting.assistant.ink_paper import Surface, baseline, slope


def number(obj, name, default, lo, hi):
    try:
        raw = obj.get(name,default)
        if isinstance(raw,bool):
            raise ValueError
        value = float(raw)
    except (ValueError,TypeError,OverflowError):
        raise ValueError(f'{name} 必须为数值') from None
    if not math.isfinite(value):
        raise ValueError(f'{name} 必须为有限数值')
    return max(lo,min(hi,value))


def trim(mask):
    a = np.asarray(mask)
    x,y,w,h = cv2.boundingRect(np.uint8(a>22))
    if not w or not h:
        raise ValueError('文字没有可见笔迹，请检查空格、公式和所选模型')
    return a[max(0,y-1):y+h+1,max(0,x-1):x+w+1]


def _map(a, surface, curve, mid, width, height, gap, extra, lean, convergence, weight, jitter):
    """Inverse projection in page-width units; supersample in bounded horizontal strips."""
    scale = surface.scale
    left = mid-width/2
    gx,gy=convergence
    gx=float(np.clip(gx,-.30/width,.30/width))
    gy=float(np.clip(gy,-.18/height,.18/height))
    spread=abs(gx)*width*.5
    margin = 4+height*(abs(lean)*(1+spread)+abs(gy)*width*.65)
    xs = np.linspace(left-margin,left+width+margin,65)
    base = baseline(curve,xs)-gap+extra*(xs-mid)
    l = max(0,math.floor((left-margin)*scale))
    r = min(round(1000*scale),math.ceil((left+width+margin)*scale))
    u = max(0,math.floor((min(base)-height*(1+spread)-5)*scale))
    b = min(round(surface.height*scale),math.ceil((max(base)+5)*scale))
    if r<=l or b<=u or (r-l)*(b-u)>36000000 or max(a.shape)>=32767:
        raise ValueError('书写区域超出页面或文字过长，请拆分文本')
    ss = max(1,min(5,math.ceil(3.5/scale),24000//(r-l)))
    out = np.zeros((b-u,r-l),'uint8')
    x = ((np.arange(l*ss,r*ss,dtype='float32')+.5)/(scale*ss))[None]
    offset = x-mid
    line = baseline(curve,x)-gap+extra*offset
    # For ink at vertical offset t the photographed column moves by lean*t.
    # Invert both axes together. Using the observed x as the unstretched
    # column gives visibly tilted verticals when the camera is rotated.
    axis = np.maximum(.5,1-lean*(slope(curve,x)+extra))
    bend = curve[2]*lean**2
    delta = max(1,round(.22*ss*scale))
    block = max(16,min(1024,2200000//((r-l)*ss**2)))
    for row in range(u,b,block):
        top = max(u,row-2)
        bottom = min(b,row+block+2)
        y = ((np.arange(top*ss,bottom*ss,dtype='float32')+.5)/(scale*ss))[:,None]
        # Project each column through its own tangent. The horizontal component
        # of the vertical vector is derived from the photographed page edges.
        delta_y=y-line
        if bend:
            # Stable small root of bend*t² + axis*t = y-line.
            dy = 2*delta_y/(axis+np.sqrt(np.maximum(.01,axis**2+4*bend*delta_y)))
        else:
            dy = delta_y/axis
        dx = offset-lean*dy
        if jitter and width>100:
            dy += .018*min(30,height)*jitter*np.sin(dx/53.+mid*.13)
        if gx or gy:
            # Homogeneous division accounts for both vanishing directions.
            # Normalize along the baseline so the two fitted endpoints and
            # the estimated height at the centre of the line stay fixed.
            denom=np.maximum(.55,1+gx*dx+gy*dy)
            dx=(1-spread**2)*dx/denom+gx*(width/2)**2
            dy=(1-gy*height)*dy/denom
        mask = cv2.remap(a, np.float32((dx/width+.5)*a.shape[1]-.5),
                        np.float32((1+dy/height)*a.shape[0]-.5), cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        if weight:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*delta+1,)*2)
            other = (cv2.dilate if weight>0 else cv2.erode)(mask,kernel)
            mask = cv2.addWeighted(mask,1-abs(weight),other,abs(weight),0)
        if ss>1:
            mask = cv2.resize(mask,(r-l,bottom-top),interpolation=cv2.INTER_AREA)
        end = min(row+block,b)
        out[row-u:end-u] = mask[row-top:end-top]
    return l,u,out


class Photo:
    def __init__(self, image, surface=None):
        self.paper = surface or Surface(image)
        self.rgb = np.array(image.convert('RGB'))
        # Normalizing a small page to width 1000 alters its edge spread. Keep
        # the original for this measurement, independent of previous answers.
        self._native=np.asarray(image.convert('L')) if image.width<1000 else None
        self.used = self.paper.blocked.copy()

    def image(self):
        return Image.fromarray(self.rgb)

    def project(self, mask, curve, mid, width, height, gap, extra, options):
        p = self.paper
        y = baseline(curve,mid)
        optical = options.get('optical',True)
        lean = p.lean(mid,y) if optical else 0.
        # Include the local tangent where the line is visibly more curved than
        # the overall text field (book gutter). Limit the extra slant on letters.
        if optical:
            lean = float(np.clip(lean-.45*(slope(curve,mid)-p.pitch(mid,y)),-.35,.35))
        lean -= extra
        convergence=(0.,0.)
        if optical and (p.corners is not None or height>28):
            convergence=p.convergence(mid,y-gap,slope(curve,mid)+extra,lean)
        weight = number(options,'weight',.26,-.8,1.)
        jitter = number(options,'jitter',.65,0,2)
        l,u,a = _map(mask,p,curve,mid,width,height,gap,extra,lean,convergence,weight,jitter)
        a = a[:self.rgb.shape[0]-u,:self.rgb.shape[1]-l]
        if not a.size or not np.any(a>24):
            raise ValueError('书写区域内无可见墨迹')
        return l,u,a

    def coverage(self, patch):
        """Check actual projected ink (including ascenders), not just its rectangle."""
        l,u,a = patch
        h,w = a.shape
        p = self.paper
        if (a[0].max()>50 or a[-1].max()>50 or a[:,0].max()>50 or a[:,-1].max()>50):
            return 1.,None
        x,y = max(0,int(l/p.scale)),max(0,int(u/p.scale))
        r,b = min(1000,math.ceil((l+w)/p.scale)),min(p.height,math.ceil((u+h)/p.scale))
        if r<=x or b<=y:
            return 1.,None
        # Match the sample centres used by plane(). Rounding both bounds and
        # stretching the patch can otherwise shift a small subscript by a pixel.
        transform=np.float32([[p.scale,0,(x+.5)*p.scale-.5-l],
                              [0,p.scale,(y+.5)*p.scale-.5-u]])
        smooth=cv2.GaussianBlur(a,(0,0),.32*p.scale) if p.scale>1.4 else a
        plane=cv2.warpAffine(smooth,transform,(r-x,b-y),
                             flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        m = plane>55
        seen = self.used[y:b,x:r]
        overlap = np.count_nonzero((seen!=0)&m)/max(1,np.count_nonzero(m))
        return overlap,(seen,plane)

    def _optics(self,l,u,w,h):
        """Estimate photographic softness and local contrast from nearby printed edges."""
        p=self.paper
        x,y=round((l+w*.5)/p.scale),round((u+h*.5)/p.scale)
        region=p.gray[max(0,y-72):y+73,max(0,x-140):x+141]
        if region.size<100:
            return .28,1.
        detail=cv2.morphologyEx(region,cv2.MORPH_BLACKHAT,np.ones((9,9),np.uint8))
        dark=float(np.percentile(detail,98.5))
        light=float(np.percentile(region,82))
        if dark<17 or light<50:
            return .28,1.
        gx=cv2.Sobel(region,cv2.CV_32F,1,0,ksize=3,scale=.125)
        gy=cv2.Sobel(region,cv2.CV_32F,0,1,ksize=3,scale=.125)
        gradient=float(np.percentile(cv2.magnitude(gx,gy),98.5))
        # Match camera softness conservatively. Narrow pen strokes should
        # survive even when a neighboring printed header is badly out of focus.
        softness=float(np.clip(.35*dark/max(1.,gradient)-.43,.28,.63))
        density=float(np.clip(.80+.35*dark/light,.86,1.))
        return softness,density

    def _native_blur(self,x,y):
        """Estimate the remaining softness of nearby print at native resolution."""
        if self._native is None:
            return 0.
        area=self._native[max(0,y-56):y+56,max(0,x-112):x+112]
        if area.size<900 or min(area.shape)<14:
            return 0.
        def edges(region):
            gx=cv2.Sobel(region,cv2.CV_32F,1,0,ksize=3,scale=.125)
            gy=cv2.Sobel(region,cv2.CV_32F,0,1,ksize=3,scale=.125)
            return cv2.magnitude(gx,gy)
        gray=area.astype('float32')
        original=edges(gray)
        strong=original>max(4.,np.percentile(original,90))
        if np.count_nonzero(strong)<max(48,.025*area.size) or np.percentile(original,98.5)<7:
            return 0.
        # A known additional defocus attenuates sharp edges more than edges
        # already softened by a phone lens. Ignore smooth shading and noise.
        blurred=edges(cv2.GaussianBlur(gray,(0,0),.70))
        ratio=float(blurred[strong].sum()/original[strong].sum())
        return float(np.clip((ratio-.67)/.075,0,1))

    @staticmethod
    def _thin_gain(a,soft,height):
        """Recover contrast on subpixel pen strokes without widening their footprint."""
        if height>=24 or height<3 or soft.max()>=210:
            return 1.
        cores=soft[a>52]
        if not cores.size:
            return 1.
        # Defocus can leave no opaque pixel in an entire short answer. Measure
        # the stroke cores, independently of illumination and pigment, so a
        # shadow still attenuates this ink by the same ratio as the paper.
        solid=max(float(np.percentile(cores,90)),.83*float(soft.max()))
        target=155+float(np.clip((16-height)*2.4,0.,16.))
        gain=float(np.clip(target/max(1.,solid)-1.,0.,.52))
        return 1.+min(1.,(24-height)/8)*gain

    def paint(self, patch, options, seed):
        l,u,a = patch
        overlap, footprint = self.coverage(patch)
        if footprint is None:
            raise ValueError('检测到笔迹可能被页边裁切，请内移或扩大书写区')
        if options.get('protect',True) and overlap>.018:
            raise ValueError(f'新笔迹有 {overlap:.1%} 与原文或其他字块重叠，请调整区域')
        seen, plane = footprint
        seen[plane>28] = 1
        paper = self.rgb[u:u+len(a),l:l+a.shape[1]]
        shade = number(options,'shadow',.11,0,.4)
        jitter = number(options,'jitter',.65,0,2)
        color=options.get('color','#182943')
        if not isinstance(color,str):
            raise ValueError('color 应为颜色字符串，例如 #182943')
        pigment = np.float32(ImageColor.getrgb(color)[:3])/255
        scale = self.paper.scale
        # Fine edge softness, a diffuse contact shadow and pressure modulation
        # all attenuate the existing reflected paper colour, including its texture.
        softness,density=self._optics(l,u,a.shape[1],a.shape[0]) if options.get('optical',True) else (.26,1.)
        sigma=max(.32,scale*softness)
        blur=0.
        if self._native is not None and options.get('optical',True):
            blur=self._native_blur(l+a.shape[1]//2,u+a.shape[0]//2)
            if blur:
                # A full photographic blur can close the holes in 8 px
                # digits. Cap the extra filter by actual ink height.
                height=cv2.boundingRect(np.uint8(a>52))[3]
                limit=float(np.clip(.38+.015*height,.45,.61))
                sigma=max(sigma,.32+(limit-.32)*blur)
        soft = cv2.GaussianBlur(a,(0,0),sigma)
        gain=1.
        if blur and 'weight' not in options:
            gain+=blur*(self._thin_gain(a,soft,height)-1.)
        contact = cv2.GaussianBlur(a,(0,0),max(.65,scale*.72)) if shade else None
        rng = np.random.default_rng(int(seed)%(1<<63))
        for start in range(0,len(a),384):
            region = paper[start:start+384]
            m = soft[start:start+384].astype('float32')/255
            h,w=m.shape
            if jitter:
                coarse = rng.standard_normal((max(2,h//11),max(2,w//17)),dtype='float32')
                pressure = cv2.resize(coarse,(w,h),interpolation=cv2.INTER_CUBIC)
                m *= 1.045+jitter*(.035*pressure+.021*rng.standard_normal((h,w),dtype='float32'))
            if shade:
                m += contact[start:start+384]*(shade/255)
            if gain>1.:
                m*=gain
            alpha = (np.clip(m,0.,1.)*density)[:,:,None]
            region[:] = np.rint(region*(1-alpha*(1-pigment))).astype('uint8')
        return overlap


def measured_lines(text, seed, spacing=1., jitter=.65):
    """Generate each glyph once and keep its exact width for all subsequent wraps."""
    from handwriting.assistant.ink_tools import handwriting_inputs
    from handwriting.render import hand_layout
    text = text.replace('\r\n','\n').replace('\r','\n').expandtabs(4)
    masks,style = handwriting_inputs(text,seed)
    lines=[]
    rng=random.Random(seed)
    for line,offset,_ in hand_layout.logical_lines(text.split('\n'),style):
        cells=list(hand_layout.glyphs(line,masks,rng,spacing,jitter,style,None,offset))
        lines.append((line,cells))
    return lines,style


def flow_count(text,cells,first,width,*,flexible=False):
    """Choose a break in measured ink. Keep a short Chinese ending with its phrase."""
    from handwriting.render import hand_layout
    positions=((cells[j][0],cells[j][1],cells[j][1]+cells[j][3].shape[1])
               for j in range(first,len(cells)))
    _,count=next(hand_layout.line_ranges(text,positions,width))
    remain=len(cells)-first-count
    if not 0<remain<=3 or count<7:
        return count
    # A long formula is a single cell. Never treat it like a stray final comma.
    right=cells[-1][1]+cells[-1][3].shape[1]
    tail=right-cells[first+count][1]
    if tail>.24*width:
        return count
    if flexible and right-cells[first][1]<=width*1.072:
        # The caller fits the full line proportionally in its slot.
        return count+remain
    # In a fixed-size box move a few whole characters to the next line.
    # The normal break rules still apply to Latin words, formulas and numbers.
    total=count+remain
    for n in range(max((total+1)//2,total-5),count):
        i,j=cells[first+n-1][0],cells[first+n][0]
        if (text[j] in '，。；：、！？）”’》】〕〉」』…,.!?;:)]}' or
                text[i] in '（“‘《【〔〈「『([{'):
            continue
        if not ('\u3400'<=text[j]<='\u9fff' or i+1<j):
            continue
        if right-cells[first+n][1]<=width:
            return n
    return count


def wrap(lines,style,width):
    from handwriting.render import hand_layout
    for text,cells in lines:
        if not cells:
            yield None,0
            continue
        start=0
        while start<len(cells):
            end=start+flow_count(text,cells,start,width)
            yield hand_layout.raster_row(cells[start:end],style,text)
            start=end


def _block_mask(lines,style,width,leading):
    from handwriting.render import hand_layout
    rows=[]
    y=0
    bottom=None
    for a,dy in wrap(lines,style,width):
        if a is None:
            y+=round(115*leading)
            continue
        top=y+dy
        if bottom is not None:
            top=max(bottom+5,top)
        rows.append((a,top))
        bottom=top+a.shape[0]
        y=top-dy+round(max(112,a.shape[0]+14)*leading)
    if not rows:
        raise ValueError('请提供需要书写的正文')
    if max(a.shape[1] for a,_ in rows)*(bottom-rows[0][1])>38000000:
        raise ValueError('字块过大，请按段拆分')
    return trim(hand_layout.combine_rows(rows))


def paint_blocks(photo, blocks, seed):
    if (not isinstance(blocks,list) or not 1<=len(blocks)<=80 or
        any(not isinstance(b,dict) or not isinstance(b.get('text'),str) for b in blocks) or
        sum(len(b['text']) for b in blocks)>5000):
        raise ValueError('每页需要 1 至 80 块正文，合计不超过 5000 字')
    p=photo.paper
    metrics=[]
    for i,b in enumerate(blocks):
        if 'zone' in b:
            zones=p.zones()
            z=int(str(b['zone']).lstrip('Zz'))
            if not 1<=z<=len(zones):
                raise ValueError('未检测到该留白编号，请重新查看纸面')
            x,y,r,v=zones[z-1]
        else:
            x=number(b,'x',75,0,999)
            y=number(b,'y',80,0,999)*p.height/1000
            r=min(1000,x+number(b,'w',850,1,1000))
            v=min(p.height,y+number(b,'h',850,1,1000)*p.height/1000)
        bw,bh=r-x,v-y
        if min(bw,bh)*p.scale<5:
            raise ValueError('文字区域过小或已超出页面')
        spacing=number(b,'spacing',.92,.35,3)
        leading=number(b,'leading',1.08,.84,2.4)
        jitter=number(b,'jitter',.65,0,2)
        angle=number(b,'angle',0,-180,180)
        optical=b.get('optical',True)
        body=p.font((x+r)/2,y+min(30,bh/2))
        size=number(b,'size',body*1.24 if len(p.letters)>=5 else 42,4,300)
        lines,style=measured_lines(b['text'],seed+i,spacing,jitter)
        scale=size/112
        if 'height' in b:
            heights=[a.shape[0] for _,cells in lines for _,_,_,a in cells]
            if heights:
                scale=number(b,'height',body,5,160)/np.median(heights)
        if angle:
            # Rotate before the camera transform. A slope alone would shear
            # the characters and leave their vertical strokes upright.
            initial=_block_mask(lines,style,bw/scale,leading)
            initial=trim(Image.fromarray(initial).rotate(angle,Image.Resampling.BICUBIC,expand=True))
        else:
            initial=None
        placed=None
        for attempt in range(8):
            bend=p.field[1]/2000 if optical else 0.
            lean=abs(p.lean(x,y)) if optical else 0.
            cap=max(.45*bw,bw-lean*min(bh,scale*120*len(lines))-4)
            a=initial if initial is not None else _block_mask(lines,style,cap/scale,leading)
            height,width=a.shape[0]*scale,a.shape[1]*scale
            k=p.pitch(x+width/2,y+height) if optical else 0.
            arc=abs(k*width)+abs(bend)*width**2/4
            factor=min(1.,(bw-2)/max(1,width+height*lean),
                       (bh-2)/max(1,height+arc))
            if factor<.997:
                scale*=max(.35, min(.97, factor**.66 if attempt<4 else factor))
                continue
            if height < 4 or scale*112 < 5:
                break
            room=max(0.,bw-width-height*lean-2)
            top=y+1
            if b.get('align')=='center':
                room*=.5
            elif b.get('align')!='right':
                room=0
            # Shift down/right into clean paper if an approximate selection
            # included a short piece of the question above or a margin mark.
            for shift in (0,.33,.7,1.12,1.65):
                dy=shift*min(body,35)
                if height+arc+dy>bh:
                    break
                mid=x+1+room+width/2+max(0.,p.lean(x,y)*height if optical else 0.)
                first=k-bend*width
                base=top+dy+height+max(0.,-k*width)+abs(bend)*width**2/4
                curve=(mid-width/2,mid+width/2,bend,first,base)
                patch=photo.project(a,curve,mid,width,height,0,0,{**b,'jitter':0})
                overlap,_=photo.coverage(patch)
                if overlap==0 or (not b.get('protect',True) and overlap<1):
                    placed=patch
                    break
            if placed:
                break
            scale*=.91
        if not placed:
            raise ValueError(f'第 {i+1} 块无法完整放入留白，请放大区域、换区或拆段，原文未删减')
        overlap=photo.paint(placed,{**b,'jitter':jitter},seed+i)
        metrics.append(dict(block=i+1,chars=len(b['text']),size=round(float(scale*112),1),
                            angle=round(angle-math.degrees(math.atan(k)),2),overlap=round(overlap,4)))
    return metrics
