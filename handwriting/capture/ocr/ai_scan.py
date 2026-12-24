# SPDX-License-Identifier: AGPL-3.0-only
"""Local text detection, CTC alignment and independent character review."""
import math
import cv2
import numpy as np
from . import note_work

MAX_ITEMS=512
MAX_LINES=56
LABELS=18385

def rectify(gray):
    h,w=gray.shape
    identity=(gray,None)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),10,28)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((7,7),'u1'))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for p in sorted(contours,key=cv2.contourArea,reverse=True):
        if cv2.contourArea(p)<=.45*h*w:return identity
        q=cv2.approxPolyDP(p,cv2.arcLength(p,True)*.02,True)
        if len(q)==4 and cv2.isContourConvex(q):
            q=q[:,0].astype('f')
            break
    else:return identity
    x,y=q.T
    corners=q[[np.argmin(x+y),np.argmax(x-y),np.argmax(x+y),np.argmin(x-y)]]
    lengths=np.linalg.norm(corners-np.roll(corners,-1,axis=0),axis=1)
    if lengths.min()<min(h,w)*.42:return identity
    ratio=lengths[:2]/lengths[2:]
    if np.any((ratio<.58)|(ratio>1.72)):return identity
    a,b=np.minimum(2560,np.rint((lengths[:2]+lengths[2:])*.5)).astype(int)
    eq=[]
    for (u,v),(k,j) in zip([(0,0),(a,0),(a,b),(0,b)],corners):
        eq.extend([[u,v,1,0,0,0,-u*k,-v*k],[0,0,0,u,v,1,-u*j,-v*j]])
    try:m=np.r_[np.linalg.solve(np.float64(eq),corners.ravel().astype('d')),1.].reshape(3,3)
    except np.linalg.LinAlgError:return identity
    if not np.isfinite(m).all():return identity
    out=cv2.warpPerspective(gray,m,(int(a),int(b)),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE)
    return out,m

def regions(prob):
    prob=np.ascontiguousarray(prob,'f')
    contours,_=cv2.findContours((prob>.30).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    for pts in contours:
        if len(result)>=512:break
        if len(pts)<3:continue
        (cx,cy),(w,h),angle=cv2.minAreaRect(pts)
        if min(w,h)<2.8:continue
        x,y,a,b=cv2.boundingRect(pts)
        mask=np.zeros((b,a),'u1')
        cv2.fillPoly(mask,[pts-np.int32([x,y])],255)
        score=cv2.mean(prob[y:y+b,x:x+a],mask)[0]
        result.append([cx,cy,w,h,angle,score])
    return result

def warp(gray,matrix,w,h):
    return cv2.warpAffine(gray,matrix,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)

def isolate(gray,span):
    h,w=gray.shape
    span=int(np.clip(span,4,2048))
    k=min(111,max(9,span//3))|1
    paper=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((k,k),'u1'))
    delta=cv2.subtract(cv2.blur(paper,(k,k)),gray)
    if w>1.85*span:
        extent=min(w,max(12,int(span*1.55)))
        delta=cv2.subtract(delta,cv2.morphologyEx(delta,cv2.MORPH_OPEN,np.ones((1,extent),'u1')))
    peak=float(np.percentile(delta,99.7))
    if peak<14:return np.zeros_like(gray)
    base=max(7.,.13*peak)
    return np.clip((delta.astype('f')-base)*(255./max(16.,peak-base)),0.,255.).astype('u1')

def decode(probs,keys,scale):
    ids=probs.argmax(1)
    result=[]
    k=0
    while k<len(ids):
        j=k+1
        while j<len(ids) and ids[j]==ids[k]:j+=1
        idx=int(ids[k])
        if idx:
            center=k+int(np.argmax(probs[k:j,idx]))
            row=probs[center]
            top=np.argpartition(-row,6)[:6]
            options=''.join(keys[int(t)] for t in sorted(top,key=lambda t:-row[t]) if t)
            result.append((keys[idx],float(row[idx]),(center+.5)*scale,options))
        k=j
    return result

def is_han(c):
    return len(c)==1 and ('\u3400'<=c<='\u9fff' or '\uf900'<=c<='\ufaff')

def is_alnum(c):
    return len(c)==1 and c.isascii() and c.isalnum()

def review_alnum(item):
    """Keep Latin handwriting out of the CJK classifier and default selections."""
    c=item['char']
    alternatives=next((group for group in ('0Oo','1Il','2Zz','5Ss','6G','8B','9g') if c in group),'')
    choices=''.join(dict.fromkeys(c+c.swapcase()+alternatives+item['choices']))
    item.update(score=min(.79,item['score']),recommended=False,verified=False,use=False,
                choices=choices[:12],flag='英数待核对，请确认大小写和字界')

def boundaries(mask,tokens,widths=None):
    """Prefer blank columns. Use the position of each CTC emission and an
    elastic pitch prior, so gaps within a two-part character do not dominate."""
    h,w=mask.shape
    if len(tokens)<2:return [0,w]
    ink=(mask>60)
    support=np.where(ink.sum(0)>max(0,h*.018))[0]
    if len(support)<2:return np.linspace(0,w,len(tokens)+1,dtype=int).tolist()
    left,right=support[0],support[-1]+1
    a=np.float64([1. if is_han(t[0]) else .57 for t in tokens]) if widths is None else widths
    pitch=max(5.,min(h*1.4,(right-left)/a.sum()))
    projection=ink.sum(0).astype('d')/max(1.,h)
    radius=max(1,int(.065*pitch))
    nearby=np.convolve(projection,np.ones(radius*2+1)/(radius*2+1),'same')
    cost=np.r_[projection*3+nearby*1.6,0]
    ideal=np.cumsum(a)[:-1]/a.sum()*(right-left)+left
    ctr=np.clip(np.float64([t[2] for t in tokens]),0,w)
    # CTC peaks can precede or follow ink centers slightly.
    ctc=(ctr[:-1]+ctr[1:])*.5
    estimates=.4*ideal+.6*ctc
    prev=np.array([0])
    total=np.array([0.])
    path=[]
    for j,goal in enumerate([*estimates,w]):
        end=j==len(tokens)-1
        if end:xs=np.array([w])
        else:
            rng=max(4.,.55*pitch)
            xs=np.arange(max(1,int(goal-rng)),min(w,int(goal+rng)+1))
            if len(xs)==0:return np.linspace(0,w,len(tokens)+1,dtype=int).tolist()
        delta=(xs[None,:]-prev[:,None])/pitch
        diff=delta-a[j]
        penalty=.47*diff**2
        penalty[delta<.28*a[j]]=1.e6
        links=penalty+total[:,None]
        parent=links.argmin(0)
        total=links[parent,np.arange(len(xs))]+cost[xs]+.72*((xs-goal)/pitch)**2
        path.append((xs,parent))
        prev=xs
    cuts=[]
    i=int(total.argmin())
    for xs,parent in path[::-1]:
        cuts.append(int(xs[i]));i=int(parent[i])
    return [0]+cuts[::-1]

def crop_region(gray,cx,cy,w,h,angle):
    # Inverse affine maps each rectified row coordinate to the input image.
    w=int(np.clip(round(w),8,4096));h=int(np.clip(round(h),8,4096))
    cs=math.cos(math.radians(angle));sn=math.sin(math.radians(angle))
    a=np.float64([[cs,-sn,cx-.5*(cs*w-sn*h)],[sn,cs,cy-.5*(sn*w+cs*h)]])
    return warp(gray,a,w,h),a

class Network:
    def __init__(self,folder):
        self.folder=folder
        self.keys=['']+(folder/'ppocrv5_dict.txt').read_text('utf8').splitlines()+[' ']
        if len(self.keys)!=LABELS:raise ValueError('识字字典版本不一致')
        self.sessions={}
        self.audit=folder.parent
        self.labels=(self.audit/'recognizer.txt').read_text('utf8')
        if len(self.labels)!=3755:raise ValueError('手写字表版本不一致')
    def classify(self,values):
        file=self.audit/'recognizer.onnx'
        for idx in range(0,len(values),12):
            masks=values[idx:idx+12]
            count=len(masks)
            x=np.zeros((count,1,64,64),'f')
            for i,v in enumerate(masks):
                yy,xx=np.where(v>35)
                if not len(xx):continue
                a,b=yy.min(),yy.max()+1
                l,r=xx.min(),xx.max()+1
                w,h=[max(1,round(n*56/max(b-a,r-l))) for n in (r-l,b-a)]
                left,top=(64-w)//2,(64-h)//2
                x[i,0,top:top+h,left:left+w]=cv2.resize(v[a:b,l:r],(w,h),interpolation=cv2.INTER_AREA)
            x/=255.
            import onnxruntime as ort
            if 2 not in self.sessions:
                opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
                self.sessions[2]=ort.InferenceSession(str(file),sess_options=opt,providers=['CPUExecutionProvider'])
            logits=self.sessions[2].run(None,{'image':x})[0]
            for row in logits:
                top=np.argpartition(-row,5)[:5]
                yield ''.join(self.labels[i] for i in sorted(top,key=lambda i:-row[i]))
    def __call__(self,kind,feature):
        f=np.ascontiguousarray(feature,dtype='f')
        if f.ndim!=3 or f.shape[0]!=3:raise ValueError('识别输入不正确')
        _,h,w=f.shape
        file=self.folder/('ch_PP-OCRv5_'+('det','rec')[kind]+'_mobile.onnx')
        import onnxruntime as ort
        if kind not in self.sessions:
            opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
            opt.add_session_config_entry('session.intra_op.allow_spinning','0')
            self.sessions[kind]=ort.InferenceSession(str(file),sess_options=opt,providers=['CPUExecutionProvider'])
        return self.sessions[kind].run(None,{'x':f[None]})[0].reshape((h,w) if not kind else (-1,LABELS))
    def close(self):
        self.sessions.clear()
    def detect(self,gray):
        h,w=gray.shape
        ratio=min(1280./max(h,w),max(1.,736./max(h,w)))
        a,b=[max(32,round(n*ratio/32)*32) for n in (w,h)]
        small=cv2.resize(gray,(a,b),interpolation=cv2.INTER_LINEAR).astype('f')/255.
        normalized=(small-np.float32([.485,.456,.406])[:,None,None])/np.float32([.229,.224,.225])[:,None,None]
        boxes=[]
        for cx,cy,x,y,angle,prob in regions(self(0,normalized)):
            if prob<.42:continue
            if angle>45:x,y,angle=y,x,angle-90.
            if angle<-45:x,y,angle=y,x,angle+90.
            if y>3*x:continue
            # Expand the eroded DB region by a fraction of its height.
            margin=max(3.,min(y,x)*.54)
            width=(x+2*margin)*w/a;height=(y+2*margin)*h/b
            if min(width,height)<10:continue
            if x<1.35*y and abs(angle)>10:angle=0.
            boxes.append((cx*w/a,cy*h/b,width,height,angle,prob))
        boxes.sort(key=lambda r:r[1])
        ordered=[]
        while boxes:
            row=[b for b in boxes if b[1]-boxes[0][1]<max(5.,boxes[0][3]*.42)]
            ordered+=sorted(row,key=lambda r:r[0])
            boxes=boxes[len(row):]
        return ordered
    def recognize(self,img):
        h,w=img.shape
        target=int(np.clip(math.ceil(w*48/h),12,1600))
        padded=max(320,(target+7)//8*8)
        stripe=cv2.resize(img,(target,48),interpolation=cv2.INTER_LINEAR)
        x=np.zeros((3,48,padded),'f')
        x[:,:,:target]=stripe.astype('f')/127.5-1.
        prob=self(1,x)
        return decode(prob,self.keys,(padded/len(prob))*(w/target))

class Scan:
    def __init__(self,gray,folder,alphabet):
        if gray.dtype!=np.uint8 or gray.ndim!=2 or not 16<=min(gray.shape)<=max(gray.shape)<=2560:
            raise ValueError('照片过小，请拍清楚纸上的文字')
        self.gray=np.ascontiguousarray(gray)
        self.net=Network(folder)
        self.alphabet=alphabet
        self.masks={}
        self.items=[]
        self.fragments={}
        self.strips=[]
        self.cut=False

    def add(self,mask,char,score,options):
        key=len(self.items)
        self.masks[key]=mask
        names=''.join(dict.fromkeys(s for s in options if s in self.alphabet or is_alnum(s)))
        data=dict(id=key,char=char,score=round(score,4),choices=names)
        self.items.append(data)
        return data

    def run(self,*,tile_fn,cancel=None):
        self.items.clear()
        self.masks.clear()
        self.fragments.clear()
        self.strips.clear()
        page,_=rectify(self.gray)
        h,w=page.shape
        pixels=0
        try:
            boxes=self.net.detect(page)
            if not boxes and w/h>.38:
                boxes=[(w/2,h/2,w,h,0,.35)]
            self.cut=len(boxes)>MAX_LINES
            for index,box in enumerate(boxes[:MAX_LINES]):
                if cancel:cancel()
                if len(self.items)>=MAX_ITEMS:self.cut=True;break
                cx,cy,width,height,angle,prob=box
                pixels+=round(width)*round(height)
                if pixels>14_000_000:self.cut=True;break
                row,_=crop_region(page,cx,cy,width,height,angle)
                tokens=self.net.recognize(row)
                pitch=min(len(row),row.shape[1]/max(1,len(tokens)))
                mask=isolate(row,pitch)
                mask=note_work.enhanced(row,mask,pitch)
                self.strips.append(row)
                if not tokens:continue
                limits=boundaries(mask,tokens)
                parts=note_work.partition(mask,limits,pitch)
                for idx,(c,conf,center,options) in enumerate(tokens):
                    if len(self.items)>=MAX_ITEMS:self.cut=True;break
                    latin=is_alnum(c)
                    if not latin and not is_han(c) and c!='□':continue
                    l,window,seam=parts[idx]
                    if window.shape[1]<4:continue
                    v=tile_fn(window)
                    if v is None:continue
                    if not np.any(window>62):continue
                    cross=max(np.mean(window[:,0]>72),np.mean(window[:,-1]>72))
                    if seam or cross>.09 or abs(angle)>15 or prob<.54:conf=min(.58,conf)
                    item=self.add(v,c if latin or c in self.alphabet else '',conf,options)
                    self.fragments[item['id']]=(index,l,window)
                    item.update(position=idx,reading=c,verified=False,
                                flag='已沿笔画调整字界' if seam else '')
                    if latin:review_alnum(item)
            self.net.close()
            pending=[t for t in self.items if not is_alnum(t['char'])]
            for item,other in zip(pending,self.net.classify([self.masks[t['id']] for t in pending])):
                c=item['char'];opts=item['choices']
                item['verified']=c==other[0]
                item['choices']=''.join(dict.fromkeys(opts[:2]+other[:2]+opts[2:]+other[2:]))[:8]
                if c in self.net.labels and not item['verified']:
                    item['score']=min(item['score'],.76)
                if not c and item['reading']!='□' and other[0] in self.alphabet:
                    item.update(char=other[0],score=min(.54,item['score']))
        finally:self.net.close()
        return dict(items=self.items,capped=self.cut)
