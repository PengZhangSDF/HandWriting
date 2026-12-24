# SPDX-License-Identifier: AGPL-3.0-only
"""Measure ink and paper geometry. Both axes use 1/1000 of the oriented page width."""
import math

import cv2
import numpy as np


def baseline(curve, x):
    left, _, a, m, c = curve
    dx = x - left
    return (a*dx + m)*dx + c


def plane(im):
    h = round(im.height * 1000 / im.width)
    if not 8 <= h <= 12000:
        raise ValueError('请裁剪为单页照片后再定位纸面')
    return cv2.resize(np.asarray(im.convert('L')), (1000, h), interpolation=cv2.INTER_AREA)


def ridges(gray):
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 1), np.uint8))


def _follow(delta, initial):
    """Fit the centre of an entire printed rule despite letters touching it."""
    xs = np.arange(delta.shape[1])
    center = baseline(initial, xs)
    for radius in (6, 4, 3):
        y = np.rint(center).astype(int)
        stripe = delta[np.clip(y[None]+np.arange(-radius, radius+1)[:, None], 0, len(delta)-1), xs]
        # A closer peak wins at intersections with handwriting.
        peak = (stripe.astype(float) - 4*np.abs(np.arange(-radius, radius+1)[:,None])).argmax(0)
        best = y + peak - radius
        ids = np.clip(best[None]+np.arange(-1, 2)[:, None], 0, len(delta)-1)
        w = delta[ids, xs].astype(float)
        pos = (ids*w).sum(0) / np.maximum(1, w.sum(0))
        valid = (w.max(0) > 17) & (np.abs(pos-center) < radius-.25) & (best>1) & (best<len(delta)-2)
        if valid.sum() < 420:
            return
        coeff = np.polyfit(xs[valid], pos[valid], 2)
        center = np.polyval(coeff, xs)
    valid &= np.abs(pos-center)<1.5
    if valid.sum() < 465:
        return
    # A speck on the spine or a stroke on the facing page is not a continuation
    # of this rule. Keep the longest span, allowing small interruptions.
    hits = np.flatnonzero(valid)
    span = max(np.split(hits, np.flatnonzero(np.diff(hits)>22)+1), key=len)
    left, right = span[[0,-1]]
    valid &= (xs >= left) & (xs <= right)
    if valid.sum() < 420:
        return
    if valid.sum() < .71*(right-left):
        return
    a, b, c = np.polyfit(xs[valid]-left, pos[valid], 2)
    if abs(a)*1000 > .26 or abs(b+a*(right-left)) > .35:
        return
    return list(map(float, (left, right, a, b, c)))


def ruled_lines(im):
    delta = ridges(plane(im))
    lines = cv2.HoughLinesP(np.uint8(delta>20), 1, np.pi/720, 95,
                            minLineLength=135, maxLineGap=15)
    if lines is None:
        return []
    result = []
    for x, y, u, v in sorted(lines[:,0].tolist(), key=lambda s: -abs(s[2]-s[0]))[:240]:
        if abs(u-x)<130 or abs(v-y)>.37*abs(u-x):
            continue
        if any(abs(baseline(c, (x+u)/2)-(y+v)/2) < 4 for c in result):
            continue
        c = _follow(delta, (x, u, 0, (v-y)/(u-x), y))
        if c and not any(abs(baseline(other,500)-baseline(c,500))<6 for other in result):
            result.append(c)
    return sorted(result, key=lambda c: baseline(c,500))


def ruling(im):
    """Return a regular family of long rules, including mildly foreshortened paper."""
    curves = ruled_lines(im)
    if len(curves) < 3:
        return [], 0.
    ys = np.array([baseline(c, 500) for c in curves])
    steps = np.diff(ys)
    good = steps[(steps >= 12) & (steps <= 220)]
    if len(good) < 2:
        return [], 0.
    spacing = float(np.median(good))
    close = np.abs(steps/spacing-1) < .32
    if close.sum() < max(2, .47*len(steps)):
        return [], 0.
    family = [c for c, keep in zip(curves, np.r_[close,False] | np.r_[False,close]) if keep]
    return family, spacing


def _trim_junction(pos):
    """When the end touches a bracket, fit the line core and discard the hooked end."""
    n=len(pos)
    x=np.arange(n)
    pad=min(16,max(5,round(n*.16)))
    middle=slice(pad,n-pad)
    poly=np.polyfit(x[middle],pos[middle],2)
    error=np.abs(pos-np.polyval(poly,x))
    if np.percentile(error[middle],90)>1.05:
        return
    start=next((i+1 for i in range(pad-1,-1,-1) if error[i]>1.22),0)
    stop=next((i for i in range(n-pad,n) if error[i]>1.22),n)
    if stop-start<37 or (not start and stop==n):
        return
    a,b,c=np.polyfit(np.arange(stop-start),pos[start:stop],2)
    if abs(a)*(stop-start)**2<38 and abs(b+a*(stop-start))<.48:
        return start,stop,a,b,c


def _segment_curves(delta, threshold, *, rescue=False):
    # Vertical black-hat filtering retains a narrow, curved underline and
    # separates it from the vertical strokes of its neighbouring question.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(delta>threshold))
    for i, rect in enumerate(stats[1:], 1):
        x,y,w,h,n = map(int, rect)
        if x<3 or y<8 or x+w>997 or y+h>len(delta)-5:
            continue
        if not 39<=w<=470 or h>w*.57+6 or not .85*w<n<w*6:
            continue
        sl = np.s_[y:y+h, x:x+w]
        weights = delta[sl]*(labels[sl]==i)
        pos = (weights.T @ np.arange(h)) / np.maximum(1,weights.sum(0)) + y
        xs = np.arange(w)
        a,b,c = np.polyfit(xs,pos,2)
        err = np.abs(pos-np.polyval([a,b,c],xs))
        if np.percentile(err,90)>1.25 or abs(a)*w*w>45 or abs(a)*w>.32 or abs(b+a*w)>.54:
            if rescue:
                trimmed=_trim_junction(pos)
                if trimmed:
                    l,r,a,b,c=trimmed
                    yield list(map(float,(x+l,x+r-1,a,b,c)))
            continue
        yield list(map(float,(x,x+w-1,a,b,c)))


def _inline(curve,detail):
    """Check for typeset strokes above the baseline just before the rule."""
    l=curve[0]
    x=np.arange(round(l)-39,round(l))
    y=np.rint(curve[4]+curve[3]*(x-l)).astype(int)
    area=detail[np.clip(y+np.arange(-15,13)[:,None],0,len(detail)-1),np.clip(x,0,999)]>15
    above,below=area[:15],area[19:]
    return (np.count_nonzero(above.sum(0)>=3)>=7 and np.count_nonzero(above.sum(1)>=2)>=8
            and above.sum()>=1.60*below.sum())


def _vertices(detail):
    """Closed rings in a textbook diagram survive different shadow thresholds."""
    for level in (12,22,40):
        mask=cv2.morphologyEx(np.uint8(detail>level),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for contour in cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv2.boundingRect(contour)
            if not (15<=w<=77 and .68<=h/w<=1.48):
                continue
            area=cv2.contourArea(contour)
            if .58*w*h<area<.87*w*h and cv2.arcLength(contour,True)**2<17.7*area:
                yield x+(w-1)/2,y+(h-1)/2,w/2,h/2


def _from_vertex(c,vertices):
    # The center of a circled question number is *above* a blank. Only a
    # diagram edge is tangent to the radius and level with the circle center.
    x=c[0]
    return any(abs(x-rx-cx)<max(5.,.55*rx)
               and abs(c[-1]-rx*c[3]-cy)<.63*ry for cx,cy,rx,ry in vertices)


def _free_rule(curve, detail, vertical, threshold=24):
    x, r = map(round, curve[:2])
    xs = np.arange(x+4, r-4)
    ys = np.rint(baseline(curve,xs)).astype(int)
    if ys.min()<5 or ys.max()>=len(detail)-3:
        return False
    above = detail[np.maximum(0,ys[None]+np.arange(-14,-4)[:,None]),xs]
    if (above>threshold).mean()>.006:
        return False
    # Table bars continue vertically across many consecutive pixels at BOTH ends.
    def upright(u):
        v = round(baseline(curve,u))
        for sign in (-1,1):
            stripe = vertical[np.clip(v+sign*np.arange(2,28),0,len(detail)-1),max(0,u-8):u+9]
            if np.mean(stripe>19,axis=0).max()>.94:
                return True
        return False
    if upright(x) and upright(r):
        return False
    # An edge linking two circles of a graph also looks like an underline.
    # A genuine blank does not join vertical ink on all four sides.
    for u in (x,r):
        v=round(baseline(curve,u))
        for sign in (-1,1):
            zone=detail[np.clip(v+sign*np.arange(3,12),0,len(detail)-1),max(0,u-6):u+7]
            if (zone>min(21,threshold)).any(1).sum()<8:
                return True
    return False


def _context(curve,gray,delta,detail):
    """Reject page rims and graph/table edges without assuming horizontal printing."""
    left,right=map(round,curve[:2])
    xs=np.arange(left,right+1)
    ys=np.rint(baseline(curve,xs)).astype(int)
    def strip(img,xx,yy,offset):
        return img[np.clip(yy[None]+offset[:,None],0,len(img)-1),xx]
    above=strip(gray,xs,ys,np.arange(-12,-4)).mean(0)
    below=strip(gray,xs,ys,np.arange(4,9)).mean(0)
    if np.median(np.abs(above-below))>13 or np.median(above)<38:
        return
    peak=strip(delta,xs,ys,np.arange(-2,3)).max(0)
    threshold=float(np.clip(np.median(peak)*.31,9,23))
    nearby=0.
    for start,direction in ((left,-1),(right,1)):
        xx=start+direction*np.arange(2,50)
        xx=xx[(xx>=0)&(xx<1000)]
        if len(xx)<5:
            continue
        yy=np.rint(baseline(curve,xx)).astype(int)
        # A continuing, uninterrupted hairline beyond a junction usually
        # indicates another cell of a table rather than a new short blank.
        extension=strip(delta,xx,yy,np.arange(-2,3))
        if len(xx)>30 and (extension[:,:30].max(0)>threshold).mean()>.94:
            ridge=np.argmax(extension[:,:30],axis=0)
            if np.std(ridge)<1.05 and np.std(extension[:,:30].max(0))<.31*np.mean(extension[:,:30].max(0)):
                return
        side=strip(detail,xx,yy,np.arange(-22,3))
        nearby=max(nearby,float(np.mean(side>threshold)))
    return threshold,nearby,float(np.median(peak))


def short_rules(gray):
    delta = ridges(gray)
    vert = cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((1,11),np.uint8))
    detail = np.maximum(delta,vert)
    vertical = cv2.dilate(vert,np.ones((1,3),np.uint8))
    context_ink=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((11,11),np.uint8))
    found = []
    neighbors = []
    for threshold in (25,13,35,19,9):
        rescue=threshold not in (25,13)
        for c in _segment_curves(delta, threshold,rescue=rescue):
            x,r = map(round,c[:2])
            mid = (x+r)//2
            y = round(baseline(c,mid))
            same=[i for i,u in enumerate(found)
                  if min(r,u[1])-max(x,u[0])>0 and abs(baseline(u,mid)-y)<5]
            if same:
                # In a shadow the high threshold may see just the darker end
                # of a rule. A complete lower-contrast observation replaces
                # that fragment only when the fitted paths agree throughout.
                def extends(old):
                    if (x>old[0]+1 or r<old[1]-1 or r-x<old[1]-old[0]+5):
                        return False
                    sample=np.linspace(*old[:2],7)
                    return np.max(np.abs(baseline(old,sample)-baseline(c,sample)))<2.3
                if threshold>=20 or not all(extends(found[i]) for i in same):
                    continue
            if rescue and not _inline(c,context_ink):
                continue
            context=_context(c,gray,delta,detail)
            if context is None:
                continue
            floor,nearby,peak=context
            if threshold<20 and peak>50 and not same and not rescue:
                continue
            if rescue and (peak<11 or abs(slope(c,mid))>.47):
                continue
            if _free_rule(c,detail,vertical,floor):
                for i in reversed(same):
                    del found[i],neighbors[i]
                found.append(c)
                neighbors.append(nearby)
    # Preserve stand-alone lines on plain worksheets. Printed pages with many
    # inline blanks also have page headers, book spines and clipped margin rules.
    if sum(n>.05 for n in neighbors)>=3:
        found=[c for c,n in zip(found,neighbors)
               if n>.025 or (min(c[:2])>90 and max(c[:2])<910 and
                             .14*len(gray)<c[-1]<.96*len(gray))]
    if found:
        vertices=list(_vertices(context_ink))
        found=[c for c in found if not _from_vertex(c,vertices)]
    anchored=[_inline(c,context_ink) for c in found]
    if sum(anchored)>=2:
        def standalone(c):
            if not .2*len(gray)<c[-1]<.96*len(gray) or abs(slope(c,sum(c[:2])/2))>.35:
                return False
            # A broken fragment of an arrow may have lost the starting circle.
            # Reject a fragment with more ink below its start than above.
            x=np.arange(max(0,round(c[0])-30),round(c[0]))
            y=np.rint(baseline(c,x)).astype(int)
            area=context_ink[np.clip(y+np.arange(-15,13)[:,None],0,len(gray)-1),x]>15
            return area[:15].sum()+8>=area[19:].sum()
        found=[c for c,ok in zip(found,anchored) if ok or standalone(c)]
    return sorted(found,key=lambda c: baseline(c,(c[0]+c[1])/2))


def slope(curve, x):
    return curve[3]+2*curve[2]*(x-curve[0])


def _text_runs(mask):
    """Measure tangents of printed text without OCR, using the local ink envelope."""
    binary = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,16),np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (w>=90 and 5<=h<=.32*w+23 and area>=w*1.6):
            continue
        yy,xx = np.nonzero((labels[y:y+h,x:x+w]==i) & (mask[y:y+h,x:x+w]!=0))
        centers=[]
        for a in range(0,w-13,23):
            use = (xx>=a)&(xx<a+23)
            if use.sum()>=10:
                centers.append((np.mean(xx[use])+x, np.median(yy[use])+y))
        if len(centers)<4:
            continue
        xs,ys = np.asarray(centers).T
        mx = float(xs.mean())
        k,b = np.polyfit(xs-mx,ys,1)
        error = np.median(np.abs(ys-b-k*(xs-mx)))
        if abs(k)>.35 or error>5:
            continue
        if w>=300 and len(xs)>10:
            a,k,b = np.polyfit(xs-mx,ys,2)
            if abs(a)*w<.26:
                for d in (-w/3,0,w/3):
                    yield mx+d,b+k*d+a*d*d,k+2*a*d,float(w)/3
                continue
        yield mx,b,k,float(w)


def _gaps(flags):
    return np.flatnonzero(np.diff(np.r_[0,flags,0])).reshape(-1,2)


def _page_edges(gray):
    """Measure a visible, near-full-page quadrilateral. Return no guess on cropped photos."""
    if gray.shape[0]<100:
        return
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1.2),26,76)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:4]:
        if cv2.contourArea(c)<.42*gray.size:
            break
        points=cv2.approxPolyDP(c,.018*cv2.arcLength(c,True),True)
        if len(points)!=4 or not cv2.isContourConvex(points):
            continue
        x,y=points[:,0].T
        a,b,d,e=points[[np.argmin(x+y),np.argmax(x-y),np.argmax(x+y),np.argmin(x-y)],0].astype(float)
        if min(b[0]-a[0],d[0]-e[0])<510 or min(e[1]-a[1],d[1]-b[1])<.51*len(gray):
            continue
        top=(b[1]-a[1])/(b[0]-a[0])
        bottom=(d[1]-e[1])/(d[0]-e[0])
        left=(e[0]-a[0])/(e[1]-a[1])
        right=(d[0]-b[0])/(d[1]-b[1])
        if (max(map(abs,(top,bottom,left,right)))>.48 or abs(top-bottom)>.31 or
                abs(left-right)>.31):
            continue
        # An internal printed frame has paper on both sides. Require a real
        # brightness change outside at least two of the photographed edges.
        q=np.array([a,b,d,e])
        centre=q.mean(0)
        def sample(pts):
            px,py=np.rint(pts).astype(int).T
            return gray[np.clip(py,0,len(gray)-1),np.clip(px,0,999)].astype(float)
        visible=0
        for start,end in zip(q,np.roll(q,-1,axis=0)):
            pts=np.linspace(start,end,41)[3:-3]
            delta=(centre-pts)*.036
            if np.median(sample(pts+delta)-sample(pts-delta))>16:
                visible+=1
        if visible>=2:
            return q


class Surface:
    """Measurements from one original page, never from an already marked-up draft."""
    def __init__(self, image):
        self.gray = plane(image)
        self.scale = image.width/1000.
        self.height = self.gray.shape[0]
        detail = cv2.morphologyEx(self.gray,cv2.MORPH_BLACKHAT,np.ones((11,11),np.uint8))
        # Local paper brightness handles shadows. Exclude low-contrast show-through.
        threshold = float(np.clip(np.percentile(detail,99.3)*.22,14,35))
        self.mask = np.uint8(detail>threshold)
        self.mask = cv2.morphologyEx(self.mask,cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
        stats = cv2.connectedComponentsWithStats(cv2.morphologyEx(
            np.uint8(detail>threshold),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))[2][1:]
        x,y,w,h,n = stats.T
        body = (h>=7)&(h<47)&(w>h*.42)&(w<4*h)&(n>=20)
        self.letters = np.column_stack((x+w/2,y+h/2,h))[body]
        self.body = float(np.median(h[body])) if body.sum()>=5 else 18.
        self._zones = None
        self._free = None
        self._field = None
        self.corners = _page_edges(self.gray)
        self._horizon = None
        if self.corners is not None:
            square=np.float32([[0,0],[1,0],[1,1],[0,1]])
            self._horizon=cv2.getPerspectiveTransform(np.float32(self.corners),square)[2]
        # Blackhat detects thin strokes but misses the middle of filled-in
        # answers, thick highlighter bars and solid parts of diagrams. Keep
        # these out of the writing area without using them as type samples.
        local=cv2.blur(self.gray,(61,61))
        thick=(self.gray<30)|((self.gray<112)&(cv2.subtract(local,self.gray)>32))
        self.occupied=self.mask|np.uint8(thick)
        self.blocked=self.occupied.copy()
        if self.corners is not None:
            outside=np.ones_like(self.mask)
            cv2.fillConvexPoly(outside,self.corners.astype(np.int32),0)
            self.blocked|=outside
        self.rules,self.step = ruling(image)

    def font(self,x,y):
        if len(self.letters)<5:
            return self.body
        xs,ys,hs = self.letters.T
        distance = ((xs-x)/240)**2+((ys-y)/95)**2
        use = (distance<1.5)&(hs>.54*self.body)&(hs<1.55*self.body)
        if use.sum()<6:
            use = np.argsort(distance)[:30]
        return float(np.clip(np.median(hs[use]),.6*self.body,1.46*self.body))

    @property
    def field(self):
        """A robust first-order tangent field: rotation, perspective and page curl."""
        if self._field is not None:
            return self._field
        runs = list(_text_runs(self.mask))
        if self.corners is not None:
            a,b,d,e=self.corners
            for start,end in ((a,b),(e,d)):
                k=(end[1]-start[1])/(end[0]-start[0])
                runs.append((*(.5*(start+end)),k,380.))
        for c in self.rules:
            for x in np.linspace(*c[:2],4):
                runs.append((x,baseline(c,x),slope(c,x),370.))
        if not runs:
            self._field = (0.,0.,0.)
            return self._field
        x,y,k,w = np.asarray(runs).T
        basis = np.stack((np.ones_like(x),(x-500)/1000,(y-self.height/2)/1000),axis=1)
        weights = np.clip(w/220,.3,2.)
        for _ in range(4):
            lhs = basis.T*weights
            coef = np.linalg.solve(lhs@basis+np.diag([.001,.25,.12]),lhs@k)
            residual = np.abs(basis@coef-k)
            weights = np.clip(w/220,.3,2.)/np.maximum(1,residual/.025)**2
        self._field = tuple(np.clip(coef,[-.35,-.45,-.22],[.35,.45,.22]))
        return self._field

    def pitch(self,x,y):
        k,dx,dy = self.field
        return float(np.clip(k+dx*(x-500)/1000+dy*(y-self.height/2)/1000,-.4,.4))

    def convergence(self,x,y,tangent,lean):
        """Inverse perspective denominator in the two local writing directions."""
        if self._horizon is None:
            # Without visible corners, only horizontal convergence can be
            # estimated from the change in the paper's baseline slopes.
            return self.field[2]/1000.,0.
        a,b,c=self._horizon
        scale=a*x+b*y+c
        if abs(scale)<1e-6:
            return 0.,0.
        return (a+b*tangent)/scale,(a*lean+b)/scale

    def lean(self,x,y):
        """Horizontal drift per vertical unit due to rotation and convergence."""
        if self.corners is not None:
            a,b,d,e=self.corners
            left=(e[0]-a[0])/(e[1]-a[1])
            right=(d[0]-b[0])/(d[1]-b[1])
            l=a[0]+left*(y-a[1])
            r=b[0]+right*(y-b[1])
            f=float(np.clip((x-l)/max(1.,r-l),0,1))
            return float(left*(1-f)+right*f)
        if self.rules:
            a,b = self.rules[0], self.rules[-1]
            f = np.clip((x-a[0])/max(1,a[1]-a[0]),0,1)
            drift = (b[0]-a[0])*(1-f)+(b[1]-a[1])*f
            height = baseline(b,x)-baseline(a,x)
            if height>100 and abs(drift)<.3*height:
                return float(drift/height)
        return float(np.clip(-self.field[0]+self.field[2]*(x-500)/1000,-.32,.32))

    def _margins(self,l,r,top,bottom):
        """Carry the previous question's left margin down to its answer area."""
        pad=round(self.body*.85)
        if self.corners is not None:
            a,b,d,e=self.corners
            for y in (top,bottom):
                left=a[0]+(y-a[1])*(e[0]-a[0])/(e[1]-a[1])
                right=b[0]+(y-b[1])*(d[0]-b[0])/(d[1]-b[1])
                l=max(l,round(left+pad))
                r=min(r,round(right-pad))
        if len(self.letters)>=5:
            xs,ys,hs=self.letters.T
            use=(ys<top)&(ys>top-6*self.body)&(xs>l)&(xs<r)&(hs>.55*self.body)
            if use.sum()>=4:
                start=np.percentile(xs[use],5)-.5*self.body
                if l<start<l+.28*(r-l):
                    l=max(l,round(start+self.lean(start,top)*(top-ys[use].mean())))
        return int(l),int(r)

    def free_rules(self):
        """Longest clean writing span above each long rule; do not overwrite existing text."""
        if self._free is not None:
            return self._free
        free=[]
        for i,c in enumerate(self.rules):
            x,r = map(round,c[:2])
            step = self.step
            if i:
                step = min(step*1.20, baseline(c,500)-baseline(self.rules[i-1],500))
            if step<10 or r-x<100:
                continue
            xx = np.arange(x+6,r-6)
            yy = np.rint(baseline(c,xx)).astype(int)
            zone = yy[None]-np.arange(4,max(9,round(.9*step)))[:,None]
            taken = self.blocked[np.clip(zone,0,self.height-1),xx].sum(0)>1
            taken |= yy<.8*step
            occupied = cv2.dilate(np.uint8(taken)[None],np.ones((1,max(9,round(.62*step))),np.uint8))[0]
            gaps = _gaps(occupied==0)
            if not len(gaps):
                continue
            a,b = max(gaps,key=lambda ab:ab[1]-ab[0])
            if b-a<max(115,.30*(r-x)):
                continue
            free.append((i+1,c,int(xx[a]),int(xx[b-1]),float(step)))
        self._free=free
        return free

    def zones(self):
        """Broad empty answer areas bounded by print, margins, and the book edge."""
        if self._zones is not None:
            return self._zones
        # A row may contain a thin spine or a vertical border but no question.
        inside = self.occupied[:,48:952].copy()
        if self.corners is not None:
            # Intersect each free rectangle with the photograph's paper.
            # Dark objects on the desk outside it are not question rows.
            sheet=np.zeros_like(self.mask)
            cv2.fillConvexPoly(sheet,self.corners.astype(np.int32),1)
            inside &= sheet[:,48:952]
        text = (inside.sum(1)>max(6,.48*self.body)) | ((self.gray[:,48:952]<55).mean(1)>.22)
        join = max(3,round(self.body*.75))
        text = cv2.morphologyEx(np.uint8(text)[:,None],cv2.MORPH_CLOSE,np.ones((join,1),np.uint8))[:,0]
        zones=[]
        for a,b in _gaps(text==0):
            pad = round(.46*self.body)
            a,b = max(round(.028*self.height),a+pad),min(round(.972*self.height),b-pad)
            if self.corners is not None:
                a=max(a,math.ceil(max(self.corners[:2,1]))+pad)
                b=min(b,math.floor(min(self.corners[2:,1]))-pad)
            if b-a<max(29,1.7*self.body):
                continue
            block = self.blocked[a:b]
            bad = (block.sum(0)>max(2,(b-a)*.032)) | (np.median(self.gray[a:b],axis=0)<64)
            bad[:50]=bad[950:]=True
            bad = cv2.dilate(np.uint8(bad)[None],np.ones((1,13),np.uint8))[0]
            gaps = _gaps(bad==0)
            if not len(gaps):
                continue
            l,r = max(gaps,key=lambda ab:ab[1]-ab[0])
            l,r = self._margins(l,r,a,b)
            if r-l>=220:
                zones.append((int(l),int(a),int(r),int(b)))
        self._zones=zones[:36]
        return self._zones

    def overview(self, image):
        """Label the same physical regions and lines used for rendering, on a copy."""
        from PIL import Image, ImageDraw, ImageFont
        k=min(1.5,2200/self.height)
        copy=image.convert('RGB').resize((round(k*1000),round(k*self.height)),Image.Resampling.LANCZOS)
        draw=ImageDraw.Draw(copy)
        font=ImageFont.truetype('consolab.ttf',19)
        def tag(x,y,txt,color):
            x,y=max(1,min(copy.width-55,round(x*k))),max(1,min(copy.height-24,round(y*k)))
            draw.rounded_rectangle((x,y,x+52,y+22),3,fill=color)
            draw.text((x+26,y+11),txt,anchor='mm',font=font,fill='white')
        def bounds(x,y,r,b):
            return [round(x),round(1000*y/self.height),round(r-x),round(1000*(b-y)/self.height)]
        zones=[]
        for j,(l,t,r,b) in enumerate(self.zones(),1):
            draw.rectangle((k*l,k*t,k*r,k*b),outline='#2256ac',width=2)
            tag(l,t,'Z'+str(j),'#2256ac')
            zones.append(dict(zone=j,box=bounds(l,t,r,b),height=round(self.font((l+r)/2,t),1)))
        rules=[]
        for i,c,l,r,step in self.free_rules():
            draw.line([(k*x,k*baseline(c,x)) for x in np.linspace(l,r,80)],fill='#01725c',width=3)
            tag(max(0,l-40),baseline(c,l)-14,'R'+str(i),'#01725c')
            rules.append(dict(rule=i,x=l,y=round(1000*baseline(c,l)/self.height),
                              width=r-l,step=round(step,1)))
        return copy,dict(body=round(self.body,1) if len(self.letters)>=5 else None,
                         angle=round(-math.degrees(math.atan(self.field[0])),2),zones=zones,rules=rules)

    def clean_height(self,curve,xs,gap=2,limit=75):
        """Pixelwise clearance in the original photo above an underline."""
        xx = np.clip(np.rint(xs).astype(int),0,999)
        ys = np.rint(baseline(curve,xx)).astype(int)
        d = np.arange(max(4,math.ceil(gap+1)),max(6,round(limit+gap+3)))
        loc = ys[None]-d[:,None]
        ink = (self.blocked[np.clip(loc,0,self.height-1),xx]>0) | (loc<0)
        return np.where(ink,d[:,None],limit+gap+3).min(0)-gap-1
