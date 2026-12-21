# SPDX-License-Identifier: AGPL-3.0-only
"""A4 single-page pen and continuous-writing calibration, marker IDs 32–35."""
from pathlib import Path
from PIL import Image,ImageOps
import cv2
import numpy as np
from handwriting.capture import sheets
from handwriting import profiles
PDF=sheets.PDF.with_name('code-handwriting-A4.pdf')
CHARS=sheets.LATIN_CHARS[:10]+'0O1'+sheets.LATIN_CHARS[10:62]+sheets.LATIN_CHARS[62:]+'i'
WORDS=('Graph Node Edge','Stack Queue DFS','quick brown fox','jumps over lazy dog',
       'int i=0; i<10; i++','while(p!=NULL)','p->next = q;','return a[i]+b[j];',
       '0123456789','A[2] = (x+y)*35;')
assert len(CHARS)==104
ID=8
@profiles.bind
def _profile(profile):
    global ROOT
    ROOT=profile.practice/'code'

def cell(i):
    return 15+14*(i%13),34+17.7*(i//13),12,12

def word(i):
    return 15+92*(i%2),181+18.8*(i//2),88,12.5

def create():
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.utils import ImageReader
    PDF.parent.mkdir(parents=True,exist_ok=True)
    for name,file in [('Han','msyh.ttc'),('Bold','msyhbd.ttc'),('Mono','consola.ttf')]:
        pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file,subfontIndex=0))
    c=Canvas(str(PDF),pagesize=A4)
    c.setTitle('个人笔迹专项采集 | 数字、英文、符号与单词')
    def label(x,y,text,size=9,font='Han',color='#263940',center=False):
        c.setFont(font,size)
        c.setFillColor(color)
        (c.drawCentredString if center else c.drawString)(x*mm,(297-y)*mm,text)
    def rect(x,y,w,h):
        c.setLineWidth(.48)
        c.setStrokeColor('#a2afb2')
        c.rect(x*mm,(297-y-h)*mm,w*mm,h*mm)
    for i,(x,y) in enumerate(sheets.MARKERS):
        a=cv2.aruco.generateImageMarker(sheets.ARUCO,ID*4+i,300)
        c.drawImage(ImageReader(Image.fromarray(a)),(x-6)*mm,(297-y-6)*mm,12*mm,12*mm)
    label(28,15,'数字、英文与符号专项采集',15,'Bold')
    label(151,15,'单页  /  01',11,'Bold','#116962')
    label(28,22,'上半页每格写一个字符，按平时习惯写，不用模仿印刷体。请区分大小写，避免碰线。',8.9)
    c.setStrokeColor('#116962')
    c.line(15*mm,271*mm,195*mm,271*mm)
    for i,ch in enumerate(CHARS):
        x,y,w,h=cell(i)
        label(x+w/2,y-1.65,ch,13.8 if ch.isascii() else 11.8,'Mono' if ch.isascii() else 'Han','#164f50',True)
        rect(x,y,w,h)
    label(15,174.2,'连续书写',10.5,'Bold','#116962')
    label(39,174.2,'每个长框抄上方一行，像记笔记一样自然连写，保留空格和标点。',8.7)
    for i,s in enumerate(WORDS):
        x,y,w,h=word(i)
        label(x+1,y-1.65,s,11.3,'Mono','#164f50')
        rect(x,y,w,h)
    label(28,279,'A4 单面打印，实际大小 100%。用黑色或深蓝色笔，写错可留空。',9,'Han')
    label(28,284,'拍照时展平整张纸，保留四角黑色定位标记。',9,'Han')
    c.showPage()
    c.save()

def read(im):
    gray=np.asarray(ImageOps.exif_transpose(im).convert('L'))
    corners,ids,_=cv2.aruco.ArucoDetector(sheets.ARUCO).detectMarkers(gray)
    marks={} if ids is None else dict(zip(ids.ravel(),[c[0] for c in corners]))
    keys=[i for i in range(4) if ID*4+i in marks]
    if len(keys)<3:
        raise ValueError('请使用单页专项表并拍全四角定位标记')
    src=np.concatenate([marks[ID*4+i] for i in keys])
    dst=np.float32([(x+dx,y+dy) for i,(x,y) in enumerate(sheets.MARKERS) if i in keys
                    for dx,dy in [(-6,-6),(6,-6),(6,6),(-6,6)]])*10
    H,_=cv2.findHomography(src,dst,0)
    page=cv2.warpPerspective(gray,H,(2100,2970),borderValue=255)
    binary=cv2.adaptiveThreshold(page,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,25,10)
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    frames={}
    for cnt in cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        area=cv2.contourArea(cnt)
        if not (10200<area<19500 or 89000<area<134000):
            continue
        quad=cv2.approxPolyDP(cnt,7,True)
        if len(quad)!=4 or not cv2.isContourConvex(quad):continue
        pts=quad[:,0].astype('float32')
        x,y=pts.mean(0)
        if area<20000:
            col,row=round((x-210)/140),round((y-400)/177)
            if not(0<=col<13 and 0<=row<8): continue
            idx=row*13+col
            a,b,w,h=cell(idx)
        else:
            col,row=round((x-590)/920),round((y-1872.5)/188)
            if not(0<=col<2 and 0<=row<5):continue
            idx=104+row*2+col
            a,b,w,h=word(idx-104)
        target=np.float32([[a,b],[a+w,b],[a+w,b+h],[a,b+h]])*10
        dist=np.linalg.norm(target[:,None]-pts[None],axis=2)
        if dist.min(1).max()>57:continue
        if idx not in frames or area>cv2.contourArea(frames[idx]):
            frames[idx]=pts[dist.argmin(1)]
    if len(frames)<100:
        raise ValueError('字格识别不足，请展平纸面后正对拍摄')
    results=[]
    for i,c in enumerate(list(CHARS)+list(WORDS)):
        a,b,w,h=cell(i) if i<104 else word(i-104)
        w,h=round(w*10),round(h*10)
        src=frames.get(i,np.float32([[a*10,b*10],[a*10+w,b*10],[a*10+w,b*10+h],[a*10,b*10+h]]))
        mat=cv2.getPerspectiveTransform(src,np.float32([[0,0],[w,0],[w,h],[0,h]]))
        gray=cv2.warpPerspective(page,mat,(w,h))
        delta=cv2.GaussianBlur(gray,(0,0),10).astype('float32')-gray
        delta[:6]=delta[-6:]=delta[:,:6]=delta[:,-6:]=0
        ink=np.clip((delta-29)*4.8,0,255).astype('uint8')
        _,cc,stats,_=cv2.connectedComponentsWithStats(np.uint8(ink>40))
        ok=stats[:,4]>=7
        ok[0]=False
        ink[~ok[cc]]=0
        count=(ink>90).sum()
        limit=9 if c in ".,'\"`:;" else 28 if i<104 else 160
        flag='空白' if count<limit else '越界' if (ink[6:8]>90).sum()+(ink[-8:-6]>90).sum()>5 else ''
        results.append((c,Image.fromarray(ink),flag))
    return results

def approve(tiles,selected,root=None):
    import tempfile,uuid
    if root is None:
        root=ROOT
    if not selected or [t[0] for t in tiles]!=list(CHARS)+list(WORDS):
        raise ValueError('专项表内容不匹配或无选中样本')
    root.mkdir(parents=True,exist_ok=True)
    folder=root/uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage=Path(tmp)/'sheet'
        stage.mkdir()
        for i in sorted(selected):
            c,tile,flag=tiles[i]
            if flag:continue
            name=f'{ord(c):04x}-{i:03}.png' if i<104 else f'word-{i-104:02}.png'
            tile.save(stage/name)
        if not any(stage.iterdir()):
            raise ValueError('没有选中有效样本')
        stage.rename(folder)
    return folder


def save_review(tiles,selected):
    """Replace only the editor's single-page import. Keep curated batches intact."""
    import tempfile,uuid
    if not selected or not all(0<=i<len(CHARS) and tiles[i][2]!='空白' for i in selected):
        raise ValueError('请选择有效的单字格')
    reviewed=[(c,a,'' if i in selected else flag) for i,(c,a,flag) in enumerate(tiles)]
    words={i for i in range(len(CHARS),len(tiles)) if not tiles[i][2]}
    ROOT.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'sheet'
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
        bundle=approve(reviewed,selected|words,Path(tmp))
        backup=ROOT.parent/('previous-code-'+uuid.uuid4().hex)
        if dest.exists():
            dest.rename(backup)
        try:
            bundle.rename(dest)
        except Exception:
            if backup.exists():
                backup.rename(dest)
            raise

if __name__=='__main__':
    create()
