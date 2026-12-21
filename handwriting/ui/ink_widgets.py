# SPDX-License-Identifier: AGPL-3.0-only
"""Reusable controls and paper illustration for the desktop studio."""
import math
import random
from handwriting import PROJECT_ROOT
from PySide6.QtCore import Qt, QSize, Signal, QRectF, QPointF, QVariantAnimation
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QColor, QPixmap, QImage, QPen, QLinearGradient, QGradient, QBrush
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QFrame,QWidget,QLabel,QPushButton,QVBoxLayout,QHBoxLayout,
    QSizePolicy,QScrollArea,QDialog,QDialogButtonBox,QGridLayout,QToolButton,QComboBox,
    QLineEdit,QMessageBox,QGraphicsEffect)
from PIL import ImageOps,Image
from handwriting.capture import code_sheet

ICONS={
'pen':'M12 19l7-7-2-2-5-5-7 7-2 9 9-2z M3 21l6-6 M14 3l2-2 7 7-2 2 M12 13a1.6 1.6 0 1 1-3.2 0 1.6 1.6 0 1 1 3.2 0',
'train':'M3 5l9-3 9 3-9 4z M3 10l9 4 9-4 M3 15l9 5 9-5',
'view':'M3 20L10 4h1l7 16 M6 14h10 M19 5h3 M20.5 5v10 M19 15h3',
'ai':'M10 4Q10 12 2 13Q10 14 10 22Q11 14 19 13Q11 12 10 4Z M19 2v6 M16 5h6',
'settings':'M4 6h5 M13 6h7 M4 17h9 M17 17h3 M13 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
'add':'M5 12h14 M12 5v14',
'upload':'M4 15v4q0 2 2 2h12q2 0 2-2v-4 M12 16V3 M6 9l6-6 6 6',
'save':'M4 15v4q0 2 2 2h12q2 0 2-2v-4 M12 3v13 M6 10l6 6 6-6',
'folder':'M2 6q0-2 2-2h6l2 3h8q2 0 2 2v9q0 2-2 2H4q-2 0-2-2z M3 10h18',
'check':'M4 12l5 5 11-11',
'play':'M6 4l14 8-14 8z',
'file':'M5 3h9l5 5v13H5z M14 3v6h5 M9 13h6 M9 17h4',
'refresh':'M20 11a8 8 0 1 0-2.5 7 M20 5v6h-6',
'attach':'M8 13l7-7q4-3 6 0 2 2-1 5L10 21Q6 24 3 21 0 18 3 14L14 3 M8 13q-2 3 1 3l8-8',
'send':'M3 4l18 8-18 8 3-8z M6 12h14',
'user':'M16 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M4 21q0-7 8-7t8 7',
'stop':'M6 6h12v12H6z',
'log':'M3 5h18 M3 12h18 M3 19h12',
'eye':'M2 12Q12 -2 22 12Q12 26 2 12Z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
}

def icon(key,color='#305e59',size=20):
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{ICONS[key]}" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'
    pix=QPixmap(size*2,size*2)
    pix.fill(Qt.transparent)
    paint=QPainter(pix)
    QSvgRenderer(svg.encode()).render(paint)
    paint.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def pixmap(image):
    im=image.convert('RGBA')
    return QPixmap.fromImage(QImage(im.tobytes(),im.width,im.height,im.width*4,QImage.Format_RGBA8888).copy())


STYLE="""
QWidget {font-family:"Microsoft YaHei UI"; font-size:14px; color:#203e3b;}
QMainWindow,QDialog,QWidget#base {background:#f4f6f5;}
QFrame#rail {background:#153e3c;}
QFrame#panel {background:#ffffff; border:1px solid #dfe7e4; border-radius:17px;}
QFrame#soft {background:#edf5f2; border-radius:12px;}
QFrame#rule {background:#e5ebe8;}
QLabel {background:transparent;}
QLabel#title {font-size:27px;font-weight:700;color:#153a37;}
QLabel#heading {font-size:17px;font-weight:600;}
QLabel#muted {color:#687e79;font-size:13px;}
QLabel#small {color:#71837f;font-size:12px;}
QLabel#aiNotice {color:#185572;background:#e9f4fc;border:1px solid #cde4f2;border-radius:9px;padding:8px 10px;font-size:13px;font-weight:600;}
QLabel#offline {color:#23675b;background:#e9f5ef;border-radius:9px;padding:8px 10px;font-size:13px;font-weight:600;}
QPushButton#danger {color:#ad3028;background:#fff0eb;border:1px solid #eba194;font-weight:600;}
QPushButton#danger:hover {background:#ffdfd6;}
QLabel#tag {font-size:12px;color:#0c7568;background:#dff3ea;border-radius:10px;padding:5px 10px;font-weight:600;}
QLabel#badge {color:#d9ede6;font-weight:600;font-size:12px;}
QLabel#white {color:#fff;font-size:20px;font-weight:600;}
QLabel#caption {color:#92b8af;font-size:12px;}
QPushButton, QToolButton {background:white;border:1px solid #d7e3de;border-radius:9px;padding:8px 13px;font-weight:500;min-height:18px;}
QPushButton:hover, QToolButton:hover {background:#eef7f4;border-color:#94bfb3;}
QPushButton:pressed {background:#daede6;}
QPushButton#primary {background:#116f62;color:white;border:1px solid #116f62;font-weight:600;}
QPushButton#primary:hover {background:#0b5b51;}
QPushButton#link {background:transparent;color:#157568;border:none;padding:5px;}
QPushButton#link:hover {background:#e7f2ef;}
QPushButton#nav {padding:13px 15px;text-align:left;background:transparent;color:#bcd3ce;border:0;font-size:15px;}
QPushButton#nav:checked {color:white;background:#2c5954;font-weight:600;}
QPushButton#nav:hover {background:#28504e;}
QPushButton#dark {color:#c6e1d9;background:#214a48;border:1px solid #38605b;}
QPushButton#preset {text-align:left;padding:10px;}
QPushButton#preset:checked {color:#0d695c;background:#e4f4ed;border:1px solid #80b7a5;}
QPushButton:disabled,QPushButton#primary:disabled,QPushButton#danger:disabled {background:#e4ebe8;color:#798b85;border-color:#e4ebe8;}
QLineEdit,QPlainTextEdit,QTextBrowser,QTextEdit,QSpinBox,QDoubleSpinBox,QComboBox {background:#fbfcfc;border:1px solid #d9e3df;selection-background-color:#177667;border-radius:9px;padding:8px;}
QLineEdit:focus,QPlainTextEdit:focus,QTextEdit:focus,QComboBox:focus {border:1px solid #308e7e;}
QComboBox#writer {background:#edf6f3;border:1px solid #99bdb2;color:#123e39;font-size:14px;font-weight:600;selection-color:#ffffff;selection-background-color:#10695c;}
QComboBox#writer:hover,QComboBox#writer:focus {background:#ffffff;color:#103d37;border-color:#65cbb2;}
QComboBox#writer:disabled {background:#d3e2dd;color:#45635e;}
QComboBox#writer QAbstractItemView {background:#ffffff;color:#163f39;selection-background-color:#10695c;selection-color:#ffffff;outline:none;border:1px solid #9dbbb4;}
QComboBox#writer QAbstractItemView::item {background:#ffffff;color:#163f39;min-height:30px;padding:2px 6px;}
QComboBox#writer QAbstractItemView::item:selected,QComboBox#writer QAbstractItemView::item:hover {background:#10695c;color:#ffffff;}
QComboBox::drop-down {border:none;width:24px;}
QComboBox::down-arrow {image:url("CHEVRON_PATH");width:16px;height:16px;}
QComboBox QAbstractItemView {background:white;color:#203e3b;selection-background-color:#d5ede6;selection-color:#153e3c;padding:4px;}
QFrame#drop {border:1.5px dashed #7eb6a9;background:#f3faf7;border-radius:14px;}
QFrame#drop:hover {background:#e8f6f0;}
QScrollArea {border:0;background:transparent;}
QScrollBar:vertical {background:transparent;width:8px;}
QScrollBar::handle:vertical {background:#cedbd6;border-radius:4px;min-height:22px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QSlider::groove:horizontal {height:5px;background:#dfe9e5;border-radius:2px;}
QSlider::sub-page:horizontal {background:#268679;border-radius:2px;}
QSlider::handle:horizontal {width:14px;background:white;border:2px solid #207c6f;border-radius:8px;margin:-6px 0;}
QProgressBar {background:#e8eeeb;border:0;border-radius:3px;height:6px;max-height:6px;}
QProgressBar::chunk {background:#2b947e;border-radius:3px;}
QToolTip {color:white;background:#153e3c;padding:6px;}
QToolButton:checked {border:2px solid #268679;background:white;}
QToolButton:!checked {background:#f1ddda;}
QCheckBox {spacing:8px;}
""".replace('CHEVRON_PATH',(PROJECT_ROOT/'assets'/'chevron.svg').as_posix())

def layout(widget=None,h=False,pad=0,gap=10):
    result=(QHBoxLayout if h else QVBoxLayout)(widget)
    result.setContentsMargins(pad,pad,pad,pad)
    result.setSpacing(gap)
    return result


def card(parent,stretch=0,kind='panel',pad=21,gap=12,h=False):
    frame=QFrame()
    frame.setObjectName(kind)
    parent.addWidget(frame,stretch)
    return layout(frame,h,pad,gap)


def row(parent,gap=10):
    bar=layout(h=True,gap=gap)
    parent.addLayout(bar)
    return bar


def label(parent,text='',style='',wrap=False,stretch=0):
    item=QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(style)
    item.setWordWrap(wrap)
    parent.addWidget(item,stretch)
    return item


def button(parent,text,slot,key='',style='',stretch=0):
    item=QPushButton(text)
    item.setObjectName(style)
    if key:
        color='#fff' if style=='primary' else '#c0e0d7' if style in ('nav','dark') else '#236e62'
        item.setIcon(icon(key,color))
        item.setIconSize(QSize(19,19))
    item.setCursor(Qt.PointingHandCursor)
    if slot:
        item.clicked.connect(lambda:slot())
    parent.addWidget(item,stretch)
    return item


class GuideGlow(QGraphicsEffect):
    """Moving rainbow rim for the unread model guide."""
    colors=('#ff5585','#ff963f','#ffe459','#4cf99d','#36e7ff','#7996ff','#d666ff','#ff5585')

    def __init__(self,parent):
        super().__init__(parent)
        self.phase=QVariantAnimation(self)
        self.phase.setStartValue(0.0)
        self.phase.setEndValue(1.0)
        self.phase.setDuration(4200)
        self.phase.setLoopCount(-1)
        self.phase.valueChanged.connect(self.update)
        self.phase.start()

    def draw(self,painter):
        self.drawSource(painter)
        rect=self.sourceBoundingRect().adjusted(4,4,-4,-4)
        span=QPointF(rect.width(),rect.height())
        start=rect.topLeft()-span*self.phase.currentValue()
        gradient=QLinearGradient(start,start+span)
        gradient.setSpread(QGradient.RepeatSpread)
        for i,color in enumerate(self.colors):
            gradient.setColorAt(i/(len(self.colors)-1),QColor(color))
        brush=QBrush(gradient)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(Qt.NoBrush)
        for width,opacity in ((10,.06),(8,.13),(6,.23),(3.5,.38),(2,1)):
            painter.setOpacity(opacity)
            painter.setPen(QPen(brush,width))
            painter.drawRoundedRect(rect,9,9)
        painter.restore()


class Drop(QFrame):
    dropped=Signal(list)
    clicked=Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName('drop')
        box=layout(self,pad=14,gap=6)
        box.addStretch()
        img=label(box)
        img.setPixmap(icon('upload','#197666',32).pixmap(32,32))
        img.setAlignment(Qt.AlignCenter)
        label(box,'点击选择或拖入训练图片','heading').setAlignment(Qt.AlignCenter)
        label(box,'支持多张 JPG、PNG、WebP 及扫描件','muted').setAlignment(Qt.AlignCenter)
        box.addStretch()
        self.setMinimumHeight(124)

    def mouseReleaseEvent(self,ev):
        if ev.button()==Qt.LeftButton:
            self.clicked.emit()

    def dragEnterEvent(self,ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self,ev):
        self.dropped.emit([url.toLocalFile() for url in ev.mimeData().urls() if url.isLocalFile()])


class Landscape(QFrame):
    """Layered mist and ridgelines, painted at native resolution."""
    def paintEvent(self,ev):
        paint=QPainter(self)
        paint.setRenderHint(QPainter.Antialiasing)
        w,h=self.width(),self.height()
        clip=QPainterPath()
        clip.addRoundedRect(QRectF(0,0,w,h),16,16)
        paint.setClipPath(clip)
        sky=QLinearGradient(0,0,w,h)
        sky.setColorAt(0,QColor('#dcefe8'))
        sky.setColorAt(1,QColor('#fbf1dc'))
        paint.fillRect(self.rect(),sky)
        paint.setPen(Qt.NoPen)
        paint.setBrush(QColor('#e8a473'))
        paint.drawEllipse(QPointF(.81*w,.30*h),.122*h,.122*h)
        for k,col in enumerate(('#aecdc1','#79afa4','#44897e','#206259')):
            path=QPainterPath(QPointF(0,h))
            noise=random.Random(44+k)
            for x in range(0,w+4,3):
                u=x/w
                y=1.03-(u**1.8)*(.84-.14*k+.13*math.sin(13*u+2*k)+.09*math.sin(28*u+k*3)+.018*math.sin(74*u+5*k))
                path.lineTo(x,h*y+noise.uniform(-1.3,1.3)+k*5)
            path.lineTo(w,h)
            paint.fillPath(path,QColor(col))
        paint.setPen(QPen(QColor('#45716a'),1.4))
        for u,v in ((.63,.32),(.66,.25),(.68,.35)):
            x,y=w*u,h*v
            paint.drawLine(QPointF(x-5,y-2),QPointF(x,y+1))
            paint.drawLine(QPointF(x,y+1),QPointF(x+4,y-3))
        paint.end()


class Picture(QWidget):
    regionSelected=Signal(object)

    def __init__(self):
        super().__init__()
        self.pix=None
        self.ink_page=None
        self.scaled=None
        self.zoom_point=None
        self.selectable=False
        self.selection=None
        self.drag_start=None
        self.setMinimumSize(260,190)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)

    def show_image(self,im,ink_page=None):
        self.ink_page=ink_page
        self.scaled=None
        self.zoom_point=None
        self.setToolTip('按住鼠标左键并拖动，放大查看笔画。' if ink_page else '')
        self.pix=pixmap(im) if im is not None else None
        self.selection=None
        self.update()

    def image_rect(self):
        if not self.pix:
            return QRectF()
        size=self.pix.size().scaled(self.size()-QSize(22,22),Qt.KeepAspectRatio)
        return QRectF((self.width()-size.width())/2,(self.height()-size.height())/2,
                      size.width(),size.height())

    def region_at(self,point):
        rect=self.image_rect()
        return ((point.x()-rect.left())/rect.width(),(point.y()-rect.top())/rect.height())

    def mousePressEvent(self,event):
        if self.ink_page and event.button()==Qt.LeftButton and self.image_rect().contains(event.position()):
            self.zoom_point=event.position()
            self.update()
            event.accept()
        elif self.selectable and self.pix and event.button()==Qt.LeftButton and self.image_rect().contains(event.position()):
            self.drag_start=event.position()
            self.selection=None
            self.update()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        if self.zoom_point is not None:
            self.zoom_point=event.position()
            self.update()
            event.accept()
        elif self.drag_start is not None:
            self.selection=(*self.region_at(self.drag_start),*self.region_at(event.position()))
            self.update()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if self.zoom_point is not None and event.button()==Qt.LeftButton:
            self.zoom_point=None
            self.update()
            event.accept()
        elif self.drag_start is not None and event.button()==Qt.LeftButton:
            start=self.region_at(self.drag_start)
            end=self.region_at(event.position())
            x0,x1=sorted((max(0.,min(1.,start[0])),max(0.,min(1.,end[0]))))
            y0,y1=sorted((max(0.,min(1.,start[1])),max(0.,min(1.,end[1]))))
            self.selection=(x0,y0,x1,y1)
            self.drag_start=None
            self.regionSelected.emit(self.selection)
            self.update()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def paintEvent(self,ev):
        p=QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.ink_page is None)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor('#eaf0ee'))
        p.drawRoundedRect(self.rect(),12,12)
        if self.pix:
            rect=self.image_rect()
            if self.ink_page is not None:
                size=rect.toRect().size()*self.devicePixelRatioF()
                if self.scaled is None or self.scaled.size()!=size:
                    self.scaled=pixmap(self.ink_page.raster((size.width(),size.height())))
                if self.zoom_point is None:
                    p.drawPixmap(rect.toRect(),self.scaled)
                else:
                    # Re-sample the outlines instead of enlarging the thumbnail.
                    u,v=self.region_at(self.zoom_point)
                    w,h=self.ink_page.size
                    dw,dh=min(w,self.width()/4),min(h,self.height()/4)
                    x=max(0,min(w-dw,w*u-dw/2))
                    y=max(0,min(h-dh,h*v-dh/2))
                    pixels=self.size()*self.devicePixelRatioF()
                    detail=self.ink_page.raster((pixels.width(),pixels.height()),(x,y,x+dw,y+dh))
                    p.drawPixmap(self.rect(),pixmap(detail))
            else:
                p.drawPixmap(rect.toRect(),self.pix)
            if self.selection:
                x0,y0,x1,y1=self.selection
                select=QRectF(rect.left()+x0*rect.width(),rect.top()+y0*rect.height(),
                              (x1-x0)*rect.width(),(y1-y0)*rect.height())
                p.setPen(QPen(QColor('#d34f3e'),2,Qt.DashLine))
                p.setBrush(QColor(211,79,62,35))
                p.drawRect(select)
        else:
            p.setPen(QColor('#51736f'))
            p.drawText(self.rect(),Qt.AlignCenter,'等待生成预览')
        p.end()


class ReviewDialog(QDialog):
    LATER=2
    def __init__(self,parent,batch,name):
        super().__init__(parent)
        self.setWindowTitle('核对训练样本 · '+name)
        self.resize(min(1080,parent.width()),min(820,parent.height()))
        stack=layout(self,pad=18)
        special=batch.page==code_sheet.ID
        from handwriting.capture import latin_sheet
        connected=batch.page==latin_sheet.ID
        labels=['汉字表 '+str(i+1) for i in range(5)]+['英数补写 '+str(i+1) for i in range(3)]+['英数专项表','英数连写','笔记']
        label(stack,labels[batch.page]+'   /   '+name,'heading')
        label(stack,batch.tip,'muted',True)
        self.batch=batch
        if batch.notes:
            label(stack,'绿色选中，红色跳过。右键对照原图、改字。分数用于筛选，不代表准确率。组号仅区分本页笔迹，请核对书写者。','small',True)
            if any(g.label=='□' for g in batch.notes):
                label(stack,'□ 保留了未认出的笔迹。请右键填写正确的字，改字后才能导入。','aiNotice',True)
            tools=row(stack)
            self.groups=QComboBox()
            self.groups.addItem('全部笔迹',None)
            for group in sorted({g.writer for g in batch.notes}):
                self.groups.addItem('笔迹组 '+str(group) if group else '待定笔迹',group)
            tools.addWidget(self.groups)
            self.filter=QComboBox()
            self.filter.addItems(['全部字样','只看待核对','只看推荐','只看重切后采用'])
            if any(g.label=='□' for g in batch.notes):
                self.filter.addItem('只看未识别')
            tools.addWidget(self.filter)
            tools.addStretch()
            button(tools,'选中本组推荐',self.select_recommended)
            button(tools,'清空全部',lambda:self.mark(set()))
        else:
            label(stack,'绿色为选中，红色为跳过。点击可切换，空白不可选。'+
                (' 确认后另存一批，不覆盖单字模型。' if connected else
                 ' 连写行仅归档，重导将备份上次选中的单字。' if special else ' 同页重导会先备份旧样本。'),'small',True)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        body=QWidget()
        grid=QGridLayout(body)
        grid.setAlignment(Qt.AlignTop)
        self.grid=grid
        grid.setSpacing(5)
        scroll.setWidget(body)
        stack.addWidget(scroll,1)
        self.tiles=[]
        columns=3 if connected else 13 if special else 10
        for i,(c,tile,flag) in enumerate(batch.tiles[:104] if special else batch.tiles):
            opt=QToolButton()
            opt.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            opt.setText(('? ' if i in batch.suspect else '')+c.replace('&','&&')+flag)
            if batch.notes:
                g=batch.notes[i]
                opt.setText(f'{c}  {g.score}分\n组{g.writer or "?"} · '+('推荐' if g.recommended else '待核'))
                opt.setToolTip(f'第 {g.line+1} 行第 {g.position+1} 字 · '+(g.reason or '复核一致')+
                               (' · 已重切' if g.retried else '')+'\n右键查看原图或更正标签')
                opt.setContextMenuPolicy(Qt.CustomContextMenu)
                opt.customContextMenuRequested.connect(lambda _,idx=i:self.edit_note(idx))
            opt.setIcon(QIcon(pixmap(ImageOps.invert(tile.convert('L')))))
            opt.setIconSize(QSize(230 if connected else 46,46))
            opt.setCheckable(not batch.notes or c!='□')
            opt.setStyleSheet('padding:3px;font-size:12px;min-height:'+('90px;' if batch.notes else '72px;'))
            opt.setEnabled(not flag or (special or connected) and flag=='越界')
            opt.setChecked(not flag and i not in batch.suspect)
            opt.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
            opt.toggled.connect(self.update_count)
            grid.addWidget(opt,i//columns,i%columns)
            self.tiles.append(opt)
        footer=row(stack)
        button(footer,'跳过本页',self.reject)
        if batch.notes:
            button(footer,'稍后核对',lambda:self.done(self.LATER))
        footer.addStretch()
        self.confirm=button(footer,'确认',self.finish_review,'check','primary')
        if batch.notes:
            self.selection_info=label(footer,'','small')
            self.groups.currentIndexChanged.connect(self.show_subset)
            self.filter.currentIndexChanged.connect(self.show_subset)
            self.show_subset()
        self.update_count()

    def show_subset(self):
        group=self.groups.currentData()
        mode=self.filter.currentIndex()
        visible=0
        for i,opt in enumerate(self.tiles):
            g=self.batch.notes[i]
            show=(group is None or g.writer==group) and (True,not g.recommended,g.recommended,g.retried,g.label=='□')[mode]
            self.grid.removeWidget(opt)
            opt.setVisible(show)
            if show:
                self.grid.addWidget(opt,visible//10,visible%10)
                visible+=1
        self.selection_info.setText(f'显示 {visible} 项'+(' · 导入含隐藏选项' if visible!=len(self.tiles) else ''))

    def mark(self,ids):
        for i,opt in enumerate(self.tiles):
            opt.blockSignals(True)
            opt.setChecked(i in ids)
            opt.blockSignals(False)
        self.update_count()

    def select_recommended(self):
        group=self.groups.currentData()
        if group is None and len({g.writer for g in self.batch.notes})>1:
            QMessageBox.information(self,'选择笔迹组','请先选择与当前档案相符的一组笔迹。')
            return
        self.mark({i for i,g in enumerate(self.batch.notes)
                   if g.recommended and (group is None or group==g.writer)})

    def edit_note(self,i):
        g=self.batch.notes[i]
        view=QDialog(self)
        view.setWindowTitle('核对单字')
        stack=layout(view,pad=18)
        label(stack,f'第 {g.line+1} 行第 {g.position+1} 字 · '+(g.reason or '复核一致'),'heading')
        bar=row(stack)
        for title,im in [('原图局部',g.source),('提取结果',ImageOps.invert(g.tile))]:
            col=layout()
            bar.addLayout(col)
            label(col,title,'muted')
            label(col).setPixmap(pixmap(im).scaled(158,158,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        text=QLineEdit(g.label)
        stack.addWidget(text)
        label(stack,'更正后仍需在本页点击确认导入。','small')
        actions=row(stack)
        button(actions,'取消',view.reject)
        save=button(actions,'采用并选中',view.accept,'check','primary')
        save.setEnabled(len(g.label)==1 and g.label.isalnum())
        text.textChanged.connect(lambda t:save.setEnabled(len(t)==1 and t.isalnum()))
        if view.exec():
            c=text.text()
            if len(c)==1 and c.isalnum():
                if c!=g.label:
                    g.label=c
                    g.verified=False
                    g.reason='人工更正'
                    self.batch.tiles[i]=(c,g.tile,'')
                self.tiles[i].setText(c+'\n人工核对')
                self.tiles[i].setToolTip('已人工核对，右键查看原图')
                self.tiles[i].setCheckable(True)
                self.tiles[i].setChecked(True)
                self.show_subset()
        view.deleteLater()

    def finish_review(self):
        if self.batch.notes and len({self.batch.notes[i].writer for i in self.selected()})>1:
            if QMessageBox.question(self,'核对书写者','已选择多个笔迹组，确认都属于当前书写者并合并导入？',
                                    QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                return
        self.accept()

    def selected(self):
        return {i for i,t in enumerate(self.tiles) if t.isChecked()}

    def update_count(self):
        count=len(self.selected())
        self.confirm.setText(f'确认导入 {count} 个字样')
        self.confirm.setEnabled(count>0)
