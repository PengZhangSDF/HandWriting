# SPDX-License-Identifier: AGPL-3.0-only
"""Compact handwritten lines. Coordinates are expressed in pen ems of 96 pixels."""
import math
from PIL import Image,ImageOps
import cv2
import numpy as np
from handwriting.render import neural as n
from handwriting.render import ink_lines

SUB='₀₁₂₃₄₅₆₇₈₉'
SUP='⁰¹²³⁴⁵⁶⁷⁸⁹ᵐ'
MAP=str.maketrans(SUB+SUP+'，。；：、（）','0123456789'+'0123456789m'+',.;:,()')
MAP.update(str.maketrans('’‘“”–—‑', "''\"\"---"))

def glyphs(text,masks,rng,spacing,jitter,style,char_styles,index_offset):
    # Keep source indices until the final line breaks are known.
    plan=ink_lines.placements(text,rng,jitter,style)
    pen=0
    phase=rng.uniform(-3,3)
    slant=rng.uniform(-.08,.035)
    size=rng.uniform(.96,1.04)
    sway=0
    formulas=(style or {}).get('formulas',{})
    skip_until=0
    for i,c in enumerate(text):
        if index_offset+i<skip_until:
            continue
        char_style=(char_styles[index_offset+i] if char_styles and index_offset+i<len(char_styles) else {})
        if index_offset+i in formulas:
            from handwriting.formula.ink_math import format_box
            skip_until,box=formulas[index_offset+i]
            a,top=format_box(box,char_style)
            yield i,round(pen),top,a
            pen+=a.shape[1]+10*spacing*char_style.get('space',1.)
            continue
        if c.isspace():
            pen+=rng.uniform(27,33)*spacing*char_style.get('space',1.)
            continue
        a=next(masks)
        cn=n.han(c) or c in (style or {}).get('extended',())
        optical=(style or {}).get('small_symbols',False)
        if optical and c=='、':
            # The alphabet stores a comma. A Chinese enumeration mark descends
            # to the right, and its tip sits above the typographic baseline.
            from handwriting.training.latin_model import enumeration_mark
            a=enumeration_mark(a)
        k=1.21 if cn else 1.53
        if c in SUB+SUP:
            k=1.01
        if c=='、':
            k=1.34 if optical else 1.19
        k*=size*rng.uniform(.932,1.055)
        k*=char_style.get('size',1.)
        ws=(style or {}).get('latin_words') if style else None
        if ws and c.isascii() and c.isalpha():
            left=i
            while left and not text[left-1].isspace(): left-=1
            right=i
            while right+1<len(text) and not text[right+1].isspace(): right+=1
            span=max(1,right-left)
            position=(i-left)/span-.5
            k*=1.+float(ws.get('size_drift',0.)) * position
        placement=plan.get(i)
        personal=cn and bool(style or placement)
        native=placement is not None or (personal and 'native_extent' in style)
        if native:
            from inkmotion.studio_scale import native_factor
            # Replace the old template multiplier and per-letter size jitter.
            # Keep the user's font size and any explicit span formatting.
            k=1.21*char_style.get('size',1.)
            extent=placement.extent if placement else style['native_extent'].get(c)
            if extent is not None:
                k*=native_factor(a,extent)
        elif personal and 'sizes' in style:
            # Restore relative sheet-cell size after single-character
            # normalization. Keep the line height under the user's control.
            cell=style['sizes'].get(c,1.)
            reach=np.clip(style['reach']/2.1,.93,1.08)
            k*=cell*reach*np.clip(style['median_cell']/.48,.92,1.08)
        sy=48 if cn else 76
        # Small correlated shifts along a word, with less movement within a pair.
        sway=.62*sway+rng.uniform(-2.9,2.9)
        dy=sway+2.7*math.sin(i*.45+phase)+rng.uniform(-1.6,1.6)
        offset=dy*jitter+(-43 if cn else -55 if c in SUP else 14 if c in SUB else 0)
        t=rng.uniform(-.069,.069)*jitter
        lean=math.tan(math.radians(char_style.get('tilt',0)))
        m=np.array([[k*rng.uniform(.9,1.025),k*(slant-t+rng.uniform(-.048,.048)+lean)],[t*k,k]])
        if optical and c in '1₁¹':
            # The writer's own lean and the paper projection remain. Random
            # shear on a single stem can otherwise turn it into a slash.
            m[0,1]=k*lean+.18*(m[0,1]-k*lean)
        if native:
            # Preserve width-to-height and natural slant in the source.
            m=np.array([[k,k*lean],[0.,k]])
        elif personal:
            # The trained character already has its own lean and aspect.
            m=np.eye(2)*k+.36*(m-np.eye(2)*k)
        mid=np.float32([102,136+offset])
        pad_x=pad_y=0
        path=getattr(a,'path',None) if native else None
        if path is not None:
            b=path.print_mask(m[0,0],m[0,1],char_style.get('size',1.))
            # Anchor the path origin to the same baseline as a 96 px tile.
            pad_y=b.shape[0]//2-round(float(mid[1]))
        elif native:
            # Let tall/wide ink expand the scratch image. A shift in the line
            # should never change the size or trim the end of a stroke.
            mid[1]=round(mid[1])
            yy,xx=np.nonzero(a>34)
            if len(xx):
                span=np.abs(m@np.stack((xx-48,yy-sy))).max(1)+4
                if not np.isfinite(span).all() or span.max()>2048:
                    raise ValueError('字幅过大，请检查原始样本尺寸或减小局部字号')
                pad_x,pad_y=np.maximum(0,np.ceil(span-np.minimum(mid,[206,202]-mid))).astype(int)
                mid+=[pad_x,pad_y]
        if path is None:
            dims=(206+2*pad_x,202+2*pad_y)
            trans=mid-m@np.array([48,sy])
            affine=np.float32(np.column_stack([m,trans]))
            if native and m[0,0]<1:
                # Fallback bitmaps need extra sampling to keep fine lines.
                up=cv2.warpAffine(a,affine*3,(3*dims[0],3*dims[1]),flags=cv2.INTER_CUBIC)
                radius=round(3*1.25*(1.-m[0,0]))
                if radius:
                    size_px=2*radius+1
                    up=cv2.dilate(up,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size_px,size_px)))
                b=cv2.resize(up,dims,interpolation=cv2.INTER_AREA)
            else:
                b=cv2.warpAffine(a,affine,dims,flags=cv2.INTER_CUBIC)
        local_weight=char_style.get('weight',0)
        if local_weight:
            kernel=np.ones((3,3),np.uint8)
            op=cv2.dilate if local_weight>0 else cv2.erode
            amount=abs(local_weight)
            for _ in range(int(amount)):
                b=op(b,kernel)
            fraction=amount%1
            if fraction:
                b=cv2.addWeighted(b,1-fraction,op(b,kernel),fraction,0)
        x,y,w,h=cv2.boundingRect(np.uint8(b>34))
        if not w:
            raise ValueError('缺字 '+c)
        b=b[y:y+h,x:x+w]
        if cn and not personal:
            b=cv2.addWeighted(b,.55,cv2.dilate(b,np.ones((3,3),np.uint8)),.45,0)
        elif personal and path is None and not (style or {}).get('pencil') and b.min()<=90:
            # Very faint template lines can be subpixel after downsizing.
            # Give just these lines a minimum print weight for legibility.
            # A solid crop has no background pixel for the distance transform.
            dist=cv2.distanceTransform((b>90).astype('uint8'),cv2.DIST_L2,5)
            ridge=(dist>0)&(dist>=cv2.dilate(dist,np.ones((3,3),'uint8')))
            if ridge.any():
                gain=float(np.clip(1.82-np.median(dist[ridge])/k,0.,.64))
                if gain:
                    b=cv2.addWeighted(b,1-gain,cv2.dilate(b,np.ones((3,3),np.uint8)),gain,0)
        elif not cn and c not in '.,;:' and not (optical and c=='、'):
            b=cv2.addWeighted(b,.36,cv2.erode(b,np.ones((3,3),np.uint8)),.64,0)
        # Align the measured ink centre, not the centre of the source tile.
        top=round(136-43+placement.center-h/2) if placement else y-int(pad_y)
        opacity=rng.uniform(.89,1)
        yield i,round(pen),top,b if cn and (style or {}).get('r4_black') else np.uint8(b*opacity)
        gap=rng.uniform(5,10) if cn else rng.uniform(6,10.5)
        if ws and c.isascii() and c.isalpha() and i+1<len(text) and text[i+1].isascii() and text[i+1].isalpha():
            gap*=float(ws.get('spacing_scale',1.))
        if placement and placement.gap is not None:
            gap=placement.gap*char_style.get('size',1.)
        elif personal and style and 'sentence_gap' in style:
            gap*=style['sentence_gap']/7.5
        if c in ',.，。：；、;':
            gap+=5
        pen+=w+gap*spacing*char_style.get('space',1.)


def raster_row(cells, style=None, text=None):
    if not cells:
        return None,0
    origin=cells[0][1]
    top=min(0,min(y for _,x,y,a in cells))
    bottom=max(202,max(y+a.shape[0] for _,x,y,a in cells))
    out=np.zeros((bottom-top,max(x+a.shape[1] for _,x,y,a in cells)-origin),np.uint8)
    for _,x,y,a in cells:
        y-=top
        out[y:y+a.shape[0],x-origin:x-origin+a.shape[1]]=a
    # Continuous Latin writing is represented by a narrow bridge between
    # neighbouring glyphs.  The bridge is learned from the reviewed word
    # crops and is disabled when no word-level evidence is installed.
    ws=(style or {}).get('latin_words') if style else None
    # Synthetic connectors are intentionally disabled.  A connector needs a
    # reviewed stroke path or it looks like a repeated computer-drawn dash.
    # Recorded complete words are replayed by latin_word_model instead.
    if ws and ws.get('bridge_mode') == 'synthetic' and text:
        by_index={i:(x,y,a) for i,x,y,a in cells}
        alpha=float(ws.get('bridge_alpha',.55))
        for i,(x,y,a) in by_index.items():
            if i <= 0 or i-1 not in by_index or not text[i].isascii() or not text[i-1].isascii():
                continue
            if not (text[i].isalpha() and text[i-1].isalpha()):
                continue
            # A space or punctuation breaks a word even when a preceding
            # cell happens to be adjacent in the compact cell list.
            if text[i-1].isspace() or text[i].isspace():
                continue
            px,py,pa=by_index[i-1]
            def endpoint(mask, right):
                lower=np.zeros_like(mask)
                lo=round(mask.shape[0]*.34)
                hi=round(mask.shape[0]*.92)
                lower[lo:hi]=mask[lo:hi]
                cols=np.flatnonzero((lower>34).any(0))
                if not len(cols): return None
                col=int(cols[-1] if right else cols[0])
                ys=np.flatnonzero(lower[:,col]>34)
                return (col,int(np.median(ys))) if len(ys) else None
            p=endpoint(pa,True); q=endpoint(a,False)
            if p is None or q is None: continue
            gap=x-(px+pa.shape[1])
            if gap < 0 or gap > 22: continue
            p=np.array([px+p[0]-origin,py+p[1]],np.float32)
            q=np.array([x+q[0]-origin,y+q[1]],np.float32)
            # Skip pairs whose contact levels differ too much.  A long
            # diagonal across a tall ascender is a layout artefact, not a
            # cursive connection.
            if abs(float(p[1]-q[1])) > 10:
                continue
            mid=(p+q)*.5+np.array([0,-1.8],np.float32)
            points=np.vstack([p,(p+mid)*.5,(mid+q)*.5,q]).round().astype(np.int32)
            layer=np.zeros_like(out)
            cv2.polylines(layer,[points],False,255,max(1,round(alpha*2.5)),cv2.LINE_AA)
            out=np.maximum(out,layer)
    x,y,w,h=cv2.boundingRect(out)
    return out[y:y+h,x:x+w],y+top-136


def row(text,masks,rng,spacing=1.,jitter=1.,style=None,char_styles=None,index_offset=0):
    return raster_row(list(glyphs(text,masks,rng,spacing,jitter,style,char_styles,index_offset)),style,text)


def line_ranges(text,positions,width,extended=()):
    """Yield slices of non-space glyphs. Keep a word intact even on a narrow page."""
    start=word_start=0
    left=None
    previous=-1
    for j,(i,x,right) in enumerate(positions):
        # A formula occupies one cell but can span many source characters.
        # The index jump must not push its closing punctuation onto a new line.
        if (j and text[i] not in '，。；：、！？）”’》】〕〉」』…,.!?;:)]}' and
                text[previous] not in '（“‘《【〔〈「『([{' and
                (i>previous+1 or text[i]=='$' or n.han(text[i]) or text[i] in extended or
                 n.han(text[previous]) or text[previous] in extended)):
            word_start,word_x=j,x
        if left is None:
            left=x
        elif right-left>width and word_start>start:
            yield start,word_start
            start,left=word_start,word_x
        previous=i
    if left is not None:
        yield start,j+1


def logical_lines(lines,style):
    """Split display math out of prose, retaining offsets into the original editor."""
    if style and 'formula_text' in style:
        lines=style['formula_text'].split('\n')
    displays=iter((style or {}).get('display_math',{}).items())
    block=next(displays,None)
    offset=0
    for line in lines:
        left=0
        while block and block[0]<offset+len(line):
            start,end=block
            before=line[left:start-offset]
            if before.strip():
                yield before,offset+left,False
            yield line[start-offset:end-offset],start,True
            left=end-offset
            block=next(displays,None)
        if not left or line[left:].strip():
            yield line[left:],offset+left,False
        offset+=len(line)+1


def wrapped_rows(lines,masks,rng,spacing,jitter,style,char_styles,width):
    for line,offset,display in logical_lines(lines,style):
        if width is None:
            yield (*row(line,masks,rng,spacing,jitter,style,char_styles,offset),display)
        else:
            cells=list(glyphs(line,masks,rng,spacing,jitter,style,char_styles,offset))
            positions=((i,x,x+a.shape[1]) for i,x,y,a in cells)
            for start,end in line_ranges(line,positions,width,(style or {}).get('extended',())):
                yield (*raster_row(cells[start:end],style,line),display)
            if not cells:
                yield None,0,False

def rotate_row(image,angle):
    if not angle:
        return image
    h,w=image.shape
    matrix=cv2.getRotationMatrix2D((w/2,h/2),-angle,1.)
    cosine,sine=abs(matrix[0,0]),abs(matrix[0,1])
    nw,nh=int(h*sine+w*cosine),int(h*cosine+w*sine)
    matrix[0,2]+=(nw-w)/2
    matrix[1,2]+=(nh-h)/2
    return cv2.warpAffine(image,matrix,(nw,nh),flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def positioned_rows(lines,masks,rng,spacing,leading,jitter,style,char_styles,line_tilt,width):
    line_top=0
    previous_bottom=None
    after_display=False
    blank_space=0
    line_step=round(123*leading/1.2)
    for a,dy,display in wrapped_rows(lines,masks,rng,spacing,jitter,style,char_styles,width):
        if a is None:
            line_top+=line_step
            blank_space+=line_step
            continue
        if width and a.shape[1]>width:
            # Only an indivisible token can overflow. Fit just that line.
            scale=width/a.shape[1]
            a=cv2.resize(a,(width,max(1,round(a.shape[0]*scale))),interpolation=cv2.INTER_AREA)
            dy*=scale
        angle=line_tilt+rng.uniform(-.25,.25)*jitter
        a=rotate_row(a,angle)
        h,w=a.shape
        drift=rng.uniform(-.021,.021)*min(w,900)*jitter
        pad=round(abs(drift))+2
        a=cv2.warpAffine(a,np.float32([[1,0,0],[drift/w,1,pad]]),(w,h+pad*2))
        y=round(line_top+dy-pad+rng.uniform(-3,3)*jitter)
        x0,y0,w0,h0=cv2.boundingRect(a)
        if previous_bottom is not None and style and ('formulas' in style or ('native_extent' in style and leading>=1)):
            # Make room for an unusually tall neighbour at ordinary leading.
            extra=max(0,previous_bottom+5-y-y0)
            if display or after_display:
                # A fraction can extend much farther above its axis than a
                # letter. Give it equal space on both sides, measured from ink.
                gap=max(16,line_step-96+18)
                extra=previous_bottom+blank_space+gap-y-y0
            line_top+=extra
            y+=extra
        after_display=display
        blank_space=0
        previous_bottom=y+y0+h0
        ink=a[y0:y0+h0,x0:x0+w0]
        if display and width and w0<width:
            ink=np.pad(ink,((0,0),((width-w0)//2,0)))
        yield ink,y+y0
        line_top+=round(max(123,a.shape[0]+20)*leading/1.2)


def combine_rows(rows):
    top=min(y for a,y in rows)
    out=np.zeros((max(y+a.shape[0] for a,y in rows)-top,max(a.shape[1] for a,y in rows)),np.uint8)
    for a,y in rows:
        r=out[y-top:y-top+a.shape[0],:a.shape[1]]
        np.maximum(r,a,out=r)
    im=Image.fromarray(out)
    box=im.getbbox()
    image=ImageOps.expand(im.crop(box),18)
    if box and box[0]:
        # A page containing only centered equations has no left-aligned row
        # anchoring its ink. Center again after any final fit to page height.
        image.info['ink_centered']=True
    return image


def page_masks(rows,height):
    """Start a new page before a complete sloping line crosses the bottom."""
    page=[]
    top=bottom=0
    for a,y in rows:
        if page and max(bottom,y+a.shape[0])-min(top,y)>height:
            yield combine_rows(page)
            page=[]
        if not page:
            top,bottom=y,y+a.shape[0]
        else:
            top,bottom=min(top,y),max(bottom,y+a.shape[0])
        page.append((a,y))
    if page:
        yield combine_rows(page)


def compose(lines,masks,rng,spacing=1.,leading=1.,jitter=1.,style=None,char_styles=None,line_tilt=0):
    return combine_rows(list(positioned_rows(lines,masks,rng,spacing,leading,jitter,
                                              style,char_styles,line_tilt,None)))
