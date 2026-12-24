# SPDX-License-Identifier: AGPL-3.0-only
"""Print and rectify A4 personal handwriting sheets. All geometry in millimetres."""
from handwriting import PROJECT_ROOT
from pathlib import Path
import cv2
import numpy as np
from handwriting import profiles
from handwriting.assistant import ink_grid
from PIL import Image,ImageOps
from pencil.latin_plan import CHARS as LATIN_CHARS

BASE=PROJECT_ROOT
@profiles.bind
def _profile(profile):
    global HOME
    HOME=profile.practice

PDF=BASE/'output'/'pdf'/'handwriting-A4.pdf'
PAGES=(BASE/'practice'/'labels.txt').read_text('utf8').splitlines()
assert len(PAGES)==5 and all(len(p)==100 for p in PAGES) and len(set(''.join(PAGES)))==500
LATIN_PDF=PDF.with_name('letters-numbers-symbols-A4.pdf')
assert len(set(LATIN_CHARS))==len(LATIN_CHARS)==100

def latin_files(*,notes_only=False):
    roots=(HOME/'note-symbols',) if notes_only else (HOME/'code', HOME/'approved', HOME/'note-symbols')
    for root in roots:
        for path in sorted(root.glob('*/*-*.png')):
            if path.name.startswith('word-'):
                continue
            c=chr(int(path.stem.split('-')[0],16))
            if c in LATIN_CHARS:
                yield c,path


def missing_latin():
    available={c for c,_ in latin_files()}
    return ''.join(c for c in LATIN_CHARS if c not in available)

SUPPLEMENT=[LATIN_CHARS,LATIN_CHARS[36:62]+LATIN_CHARS[:36]+LATIN_CHARS[62:],
            ''.join(LATIN_CHARS[i::2] for i in (0,1))]
ALL_PAGES=PAGES+SUPPLEMENT
MARKERS=((16,16),(194,16),(194,281),(16,281))
ARUCO=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PX=10


def coords(i):
    return 24+18*(i%10), 36+24*(i//10)


def create(supplement=False):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.utils import ImageReader
    PDF.parent.mkdir(parents=True,exist_ok=True)
    pdfmetrics.registerFont(TTFont('Han',r'C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('Bold',r'C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('Code',r'C:/Windows/Fonts/consola.ttf'))
    c=Canvas(str(LATIN_PDF if supplement else PDF),pagesize=A4)
    c.setTitle('个人笔迹采集 · 数字、英文字母与符号' if supplement else '个人笔迹采集 • 500 字练习纸')
    def label(x,y,s,size=10,font='Han',color='#222f36',center=False):
        c.setFillColor(color)
        c.setFont(font,size)
        (c.drawCentredString if center else c.drawString)(x*mm,(297-y)*mm,s)
    for j,chars in enumerate(SUPPLEMENT if supplement else PAGES):
        for i,(x,y) in enumerate(MARKERS):
            a=cv2.aruco.generateImageMarker(ARUCO,(j+5*int(supplement))*4+i,300)
            c.drawImage(ImageReader(Image.fromarray(a)),(x-6)*mm,(297-y-6)*mm,12*mm,12*mm)
        if supplement:
            label(28,16,'数字、英文与符号',16,'Bold')
            label(28,22,'用深色笔，每格照写一个字符。按平时习惯写，注意大小写，四周留白。',9)
            label(157,16,f'{j+1:02}  /  03',15,'Helvetica-Bold','#136660')
            label(157,22,('日常书写','自然快写','自由复写')[j],9,'Han','#485559')
        else:
            label(28,16,'个人笔迹采集',17,'Bold')
            label(28,22,'用黑色或深蓝色笔，在示范字下方按平时习惯书写。每格一字，四周留白。',9)
            label(157,16,f'{j+1:02}  /  05',15,'Helvetica-Bold','#136660')
            label(157,22,f'{j*100+1:03} - {j*100+100:03}',9,'Helvetica','#485559')
        c.setStrokeColor('#17645f')
        c.setLineWidth(.9)
        c.line(15*mm,271*mm,195*mm,271*mm)
        for i,ch in enumerate(chars):
            x,y=coords(i)
            label(x,y-2,ch,15 if supplement else 13,'Code' if supplement and ch.isascii() else 'Han','#214e51',True)
            c.setStrokeColor('#9da9ad')
            c.setLineWidth(.55)
            c.rect((x-7.6)*mm,(297-y-15.2)*mm,15.2*mm,15.2*mm)
        label(28,281,'A4 单面打印  /  实际大小 100%     ·     拍照时展平纸张，保留四角黑色标记。',9)
        c.showPage()
    c.save()


def _cell_frames(page):
    """Find printed squares after global alignment to compensate for page curl."""
    binary=cv2.adaptiveThreshold(page,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV,25,10)
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    frames={}
    for contour in contours:
        if not 15500<cv2.contourArea(contour)<31000:
            continue
        quad=cv2.approxPolyDP(contour,8,True)
        if len(quad)!=4 or not cv2.isContourConvex(quad):
            continue
        points=quad[:,0].astype(np.float32)
        x,y=points.mean(0)
        col,row=round((x-240)/180),round((y-436)/240)
        if not (0<=col<10 and 0<=row<10):
            continue
        index=row*10+col
        cx,cy=coords(index)
        # Allow for perspective extrapolation at a missing corner. Require
        # an unambiguous position within 40% of the pitch along each axis.
        if abs(x-cx*PX)>.4*18*PX or abs(y-cy*PX-76)>.4*24*PX:
            continue
        # Match the four vertices in reading order independent of contour direction.
        expected=np.float32([[-76,-76],[76,-76],[76,76],[-76,76]])+[x,y]
        dist=np.linalg.norm(expected[:,None]-points[None,:],axis=2)
        if dist.min(1).max()>20:
            continue
        ordered=points[dist.argmin(1)]
        # Prefer the outer contour when both edges of a grid line are detected.
        if index not in frames or cv2.contourArea(ordered)>cv2.contourArea(frames[index]):
            frames[index]=ordered
    return frames


class IncompleteSheet(ValueError):
    """Recognizable form with unreliable registration. It is not a notebook."""


def read_sheet(im, *, include_code=False):
    gray=np.asarray(ImageOps.exif_transpose(im).convert('L'))
    marks=ink_grid.markers(gray,ARUCO)
    pages=[j for j in range(len(ALL_PAGES)) if sum(4*j+i in marks for i in range(4))>=3]
    forms=[j for j in range(10) if sum(4*j+i in marks for i in range(4))>=2]
    if len(forms)>1:
        raise IncompleteSheet("请一次只拍一张表")
    if forms and sum(4*forms[0]+i in marks for i in range(4))<3:
        raise IncompleteSheet("已识别采集表，但角标不足三个，请拍全四角")
    if include_code:
        from handwriting.capture import code_sheet
        from handwriting.capture import latin_sheet
        try:
            if latin_sheet.ID in forms:
                return latin_sheet.ID,latin_sheet.read(gray,marks)
            if code_sheet.ID in forms:
                return code_sheet.ID,code_sheet.read(im,marks=marks)
        except ValueError as exc:
            raise IncompleteSheet(str(exc)) from exc
    if len(pages)!=1:
        raise ValueError("无法识别唯一一页，请展平纸张并拍全四角标记")
    j=pages[0]
    visible=[i for i in range(4) if 4*j+i in marks]
    src=np.concatenate([marks[4*j+i] for i in visible])
    dst=np.array([(x+dx,y+dy) for i,(x,y) in enumerate(MARKERS) if i in visible
                  for dx,dy in [(-6,-6),(6,-6),(6,6),(-6,6)]],np.float32)*PX
    H,_=cv2.findHomography(src,dst,0)
    if H is None:
        raise IncompleteSheet("纸张定位误差过大，请重新拍摄")
    error=np.linalg.norm(cv2.perspectiveTransform(src[None],H)[0]-dst,axis=1).max()
    page=cv2.warpPerspective(gray,H,(210*PX,297*PX),borderValue=255)
    frames=_cell_frames(page)
    if len(frames)<100 or error>14:
        curved=ink_grid.frame_grid(page,10,10,(240,436),(180,240),(152,152))
        if len(curved)>len(frames):
            frames=curved
    if len(visible)==3 and len(frames)!=100:
        raise IncompleteSheet("缺少角标且未找齐 100 个字格，请拍全页面和四角标记")
    if error>14 and (error>48 or len(frames)<96):
        raise IncompleteSheet("纸张弯曲或定位误差过大，请重新拍摄")
    frames=ink_grid.interpolate(frames,10,10)
    tiles=[]
    corners=np.float32([[6,6],[158,6],[158,158],[6,158]])
    for i,ch in enumerate(ALL_PAGES[j]):
        if i in frames:
            transform=cv2.getPerspectiveTransform(frames[i],corners)
            b=cv2.warpPerspective(page,transform,(165,165))
        else:
            x,y=coords(i)
            b=page[y*PX+9:y*PX+143,x*PX-67:x*PX+67]
        delta=cv2.GaussianBlur(b,(0,0),12).astype(float)-b
        if i in frames:
            # Keep high-contrast stroke tips touching the lighter printed border.
            # Ignore grid pixels and detached flecks outside the writing area.
            rim=np.ones_like(b,bool)
            rim[12:-12,12:-12]=False
            delta[rim & (delta<57)]=0
        ink=np.clip((delta-29)*4.6,0,255).astype('uint8')
        _,cc,stats,_=cv2.connectedComponentsWithStats((ink>30).astype('uint8'))
        valid=stats[:,4]>=9
        valid[0]=False
        if i in frames:
            inside=np.zeros(len(stats),bool)
            inside[cc[12:-12,12:-12]]=True
            valid &= inside
        ink[~valid[cc]]=0
        count=(ink>90).sum()
        edge=6 if i in frames else 2
        border=np.concatenate([ink[:edge].ravel(),ink[-edge:].ravel(),ink[:,:edge].ravel(),ink[:,-edge:].ravel()])
        minimum=10 if ch in ".,'\"`:;" else 30 if j>=5 else 55
        if count<minimum:
            ink,flag=ink_grid.recover_faint(b,ink,minimum,13 if i in frames else 6)
        else:
            flag='越界' if count>7600 or (border>90).sum()>3 else ''
        tiles.append((ch,Image.fromarray(ink).resize((128,128),Image.Resampling.LANCZOS),flag))
    return j,tiles


def approve(page,tiles,selected,root=None):
    import tempfile
    if root is None:
        root=HOME
    if not selected:
        raise ValueError('没有选中可用样本')
    if ''.join(c for c,_,_ in tiles)!=ALL_PAGES[page]:
        raise ValueError('页码与字表不一致')
    dest=root/'approved'
    dest.mkdir(parents=True,exist_ok=True)
    # Use one directory per sheet so a repeated import cannot duplicate the batch.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        bundle=Path(temp)/'page'
        bundle.mkdir()
        for i in selected:
            ch,tile,flag=tiles[i]
            if flag not in ('','越界','浅墨') or not tile.getbbox():
                raise ValueError('请跳过空白字格')
            tile.save(bundle/f'{ord(ch):04x}-{i:02}.png')
        folder=dest/f'{page+1:02}'
        old=root/f'previous-{page+1:02}'
        if folder.exists():
            import uuid
            old=root/('previous-'+uuid.uuid4().hex)
            folder.rename(old)
        try:
            bundle.rename(folder)
        except Exception:
            if old.exists() and not folder.exists():
                old.rename(folder)
            raise


def ensure_template(path):
    """Generate only the requested blank PDF on first use."""
    from handwriting.capture import code_sheet
    from handwriting.capture import latin_sheet
    builders = {PDF: create, LATIN_PDF: lambda: create(supplement=True),
                code_sheet.PDF: code_sheet.create, latin_sheet.PDF: latin_sheet.create}
    if path not in builders:
        raise ValueError('未知采集表')
    if not path.is_file():
        builders[path]()
    return path


if __name__=='__main__':
    create()
    create(True)
