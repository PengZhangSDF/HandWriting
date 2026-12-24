# SPDX-License-Identifier: AGPL-3.0-only
"""Reusable controls and paper illustration for the desktop studio."""
from handwriting import PROJECT_ROOT
import re
from PySide6.QtCore import (Qt, QSize, Signal, QRectF, QPointF, QVariantAnimation,
    QEasingCurve, QEvent)
from PySide6.QtGui import (QIcon, QPainter, QPainterPath, QColor, QPixmap, QImage, QPalette,
    QPen, QFont, QFontDatabase)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QFrame,QWidget,QLabel,QPushButton,QVBoxLayout,QHBoxLayout,
    QSizePolicy,QScrollArea,QDialog,QGridLayout,QToolButton,QComboBox,
    QLineEdit,QMessageBox,QGraphicsOpacityEffect,QStackedWidget,QSlider,QToolTip,
    QStyle,QStyleOptionFrame)
from PIL import ImageOps
from handwriting.capture import code_sheet

ASSETS=PROJECT_ROOT/'assets'


def load_brush_font():
    if 'Ma Shan Zheng' not in QFontDatabase.families():
        QFontDatabase.addApplicationFont(str(ASSETS/'ma-shan-zheng.ttf'))


ICONS={
'pen':'M12 19l7-7-2-2-5-5-7 7-2 9 9-2z M3 21l6-6 M14 3l2-2 7 7-2 2 M12 13a1.6 1.6 0 1 1-3.2 0 1.6 1.6 0 1 1 3.2 0',
'train':'M3 5l9-3 9 3-9 4z M3 10l9 4 9-4 M3 15l9 5 9-5',
'view':'M5 19l1-4L17 4a2.2 2.2 0 0 1 3 3L9 18z M15 6l3 3 M4 21h16',
'ai':'M12 2.2a9.8 9.8 0 1 0 0 19.6 9.8 9.8 0 1 0 0-19.6 M6.6 15.6l3-7.2h.6l3 7.2 M7.8 13h4.4 M16 8.4v7.2',
'shield':'M12 2L4 5v6c0 5 4 9 8 11 4-2 8-6 8-11V5z M9 11l2 2 4-4',
'book':'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14',
'back':'M15 5l-7 7 7 7',
'next':'M9 5l7 7-7 7',
'copy':'M9 8h11v13H9z M15 5V3H4v13h2',
'photo':'M4 3h16q1 0 1 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 1-2 M3 17l4-4 4 4 6-7 4 5 M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0',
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

def icon(key,color='#325e53',size=20):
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
QWidget {font-family:"Microsoft YaHei UI"; font-size:14px; color:#243632;}
QMainWindow,QDialog,QWidget#base {background:#f6f6f2;}
QFrame#rail {background:#193531;}
QFrame#panel {background:#ffffff; border:1px solid #e1e6e1; border-radius:14px;}
QFrame#soft {background:#f4f6f3; border-radius:10px;}
QFrame#rule {background:#e7eae6;}
QLabel,QCheckBox {background:transparent;}
QLabel#title {font-size:25px;font-weight:700;color:#1a302c;}
QLabel#heading {font-size:16px;font-weight:600;color:#1e3732;}
QLabel#muted {color:#536860;font-size:13px;}
QLabel#small {color:#61716c;font-size:12px;}
QLabel#value {font-family:"Segoe UI";font-size:14px;font-weight:600;color:#2a544b;}
QLabel#caption {color:#a7beb5;font-size:12px;}
QLabel#brand {color:#fff8e9;font-family:"Ma Shan Zheng","KaiTi";font-size:35px;}
QLabel#calligraphy {color:#254c43;font-family:"Ma Shan Zheng","KaiTi";font-size:32px;}
QLabel#tag {font-size:12px;color:#206652;background:#e7f3ed;border-radius:6px;padding:4px 8px;font-weight:600;}
QLabel#warning {font-size:13px;color:#9a422f;background:#fff2eb;padding:6px 9px;border-radius:6px;}
QLabel#aiNotice,QLabel#offline,QLabel#help {border:0;background:transparent;padding:0;}
QPushButton,QToolButton {background:white;border:1px solid #d9e1dd;border-radius:8px;padding:7px 12px;font-weight:500;min-height:18px;}
QPushButton:hover,QToolButton:hover {background:#f0f6f3;border-color:#86b0a4;}
QPushButton:pressed {background:#e1ede7;}
QPushButton:focus,QPushButton#link:focus,QPushButton#nav:focus {border:1px solid #77ac9c;}
QPushButton#primary {background:#216659;color:white;border:1px solid #216659;font-weight:600;padding:9px 14px;}
QPushButton#primary:hover {background:#174f45;}
QPushButton#primary:pressed {background:#103f36;}
QPushButton#primary:focus {border:1px solid #68aa95;}
QPushButton#link {background:transparent;color:#266858;border:1px solid transparent;padding:4px 5px;font-size:13px;}
QPushButton#link:hover {background:#eaf2ee;color:#14483e;}
QPushButton#nav {padding:12px 13px;text-align:left;background:transparent;color:#d1dfd9;border:1px solid transparent;font-size:15px;}
QPushButton#nav:hover,QPushButton#dark:hover {background:#294740;}
QPushButton#nav:checked {color:#fffdf7;background:#365b52;font-weight:600;}
QPushButton#seal {font-family:"Ma Shan Zheng","KaiTi";font-size:25px;background:#c35440;color:#fff8e9;border:1px solid #e18b74;padding:0;border-radius:7px;}
QPushButton#seal:hover {background:#db634b;}
QPushButton#seal:pressed {background:#973d31;}
QPushButton#dark {color:#dbe9e1;background:transparent;border:1px solid #47655d;}
QPushButton#edition {font-size:13px;padding:6px 4px;}
QPushButton#preset {text-align:left;padding:10px 12px;}
QPushButton#preset:checked,QPushButton#edition:checked {color:#145447;background:#eaf4ef;border:1px solid #6b9f8e;font-weight:600;}
QPushButton#danger {color:#a02d25;background:#fff7f4;border:1px solid #edb5a9;font-weight:600;}
QPushButton#danger:hover {background:#ffdfd6;}
QPushButton:disabled,QPushButton#primary:disabled,QPushButton#edition:disabled,QPushButton#danger:disabled {background:#e9eeeb;color:#74847d;border-color:#e1e6e3;}
QPushButton#link:disabled {color:#85958d;background:transparent;border:1px solid transparent;}
QLineEdit,QPlainTextEdit,QTextBrowser,QTextEdit,QSpinBox,QDoubleSpinBox,QComboBox {background:#fcfdfc;border:1px solid #d9e1dd;selection-background-color:#216659;selection-color:#fff;border-radius:8px;padding:7px;}
QLineEdit:focus,QPlainTextEdit:focus,QTextEdit:focus,QSpinBox:focus,QComboBox:focus {border:1px solid #4b8d7c;}
QSpinBox::up-button,QDoubleSpinBox::up-button {width:21px;border:none;subcontrol-origin:border;subcontrol-position:top right;}
QSpinBox::down-button,QDoubleSpinBox::down-button {width:21px;border:none;subcontrol-origin:border;subcontrol-position:bottom right;}
QSpinBox::up-arrow,QDoubleSpinBox::up-arrow {image:url("UP_PATH");width:13px;height:13px;}
QSpinBox::down-arrow,QDoubleSpinBox::down-arrow {image:url("CHEVRON_PATH");width:13px;height:13px;}
QComboBox {padding-right:24px;}
QComboBox:disabled,QSpinBox:disabled,QCheckBox:disabled {color:#768881;}
QComboBox#writer {background:#25443e;border:1px solid #3f5d55;color:#f4f7ef;font-size:14px;font-weight:500;}
QComboBox#writer:hover,QComboBox#writer:focus {background:#32564d;border-color:#82ada0;}
QComboBox#writer:disabled {color:#b2c7bf;}
QComboBox::drop-down {border:none;width:24px;}
QComboBox::down-arrow {image:url("CHEVRON_PATH");width:16px;height:16px;}
QComboBox QAbstractItemView {background:white;color:#243632;selection-background-color:#e2f1ea;selection-color:#173f34;padding:4px;outline:none;border:1px solid #b9ccc4;}
QComboBox QAbstractItemView::item {min-height:28px;padding:2px 6px;}
QFrame#drop {border:1px dashed #a9c4b8;background:#f6faf8;border-radius:10px;}
QFrame#drop:hover,QFrame#drop:focus,QFrame#drop[dragging="true"] {background:#eaf4ef;border-color:#558f7e;}
QScrollArea {border:0;background:transparent;}
QScrollBar:vertical {background:transparent;width:8px;}
QScrollBar::handle:vertical {background:#cad5cf;border-radius:4px;min-height:22px;}
QScrollBar::handle:vertical:hover {background:#92aaa0;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
QSlider::groove:horizontal {height:4px;background:#e2e9e5;border-radius:2px;}
QSlider::sub-page:horizontal {background:#438271;border-radius:2px;}
QSlider::handle:horizontal {width:12px;background:white;border:2px solid #276d5a;border-radius:8px;margin:-6px 0;}
QSlider::handle:horizontal:hover {background:#d8eee6;}
QProgressBar {background:#e7ede9;border:0;border-radius:3px;height:6px;max-height:6px;}
QProgressBar::chunk {background:#438271;border-radius:3px;}
QToolTip {color:#fffefa;background:#203c36;border:1px solid #42594a;padding:7px 9px;font-size:13px;}
QToolButton:checked {border:2px solid #527a62;background:#fffefa;}
QToolButton:!checked {background:#f1ddda;}
QCheckBox {spacing:8px;}
QCheckBox::indicator {width:15px;height:15px;border:1px solid #acbeb6;border-radius:4px;background:white;}
QCheckBox::indicator:checked {background:#216659;border-color:#216659;image:url("CHECK_PATH");}
QCheckBox::indicator:hover {border-color:#216659;}
QCheckBox::indicator:disabled {border-color:#bfcac6;background:#d6dfda;}
"""
for key,file in [('CHEVRON_PATH','chevron.svg'),('CHECK_PATH','ink-check.svg'),('UP_PATH','ink-up.svg')]:
    STYLE=STYLE.replace(key,(ASSETS/file).as_posix())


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
        color='#fff' if style=='primary' else '#d8e4de' if style in ('nav','dark') else '#356b5e'
        item.setIcon(icon(key,color))
        item.setIconSize(QSize(22,22) if key=='ai' else QSize(19,19) if style=='nav' else QSize(17,17))
    item.setCursor(Qt.PointingHandCursor)
    if slot:
        item.clicked.connect(lambda:slot())
    parent.addWidget(item,stretch)
    return item


class ShortLabel(QLabel):
    """Elide names or job text without losing the accessible string."""
    def __init__(self,bar,style):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setObjectName(style)
        self.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        bar.addWidget(self,1)

    def paintEvent(self,event):
        p=QPainter(self)
        p.setPen(self.palette().color(QPalette.WindowText))
        text=self.fontMetrics().elidedText(self.text(),Qt.ElideRight,self.width())
        p.drawText(self.rect(),Qt.AlignVCenter|Qt.AlignLeft,text)
        p.end()


class LocationField(QLineEdit):
    """Elide at rest without changing the address used for selection or copying."""
    def __init__(self,elide=Qt.ElideMiddle):
        super().__init__()
        self.setReadOnly(True)
        self.elide=elide
        self.textChanged.connect(self.setToolTip)

    def paintEvent(self,event):
        if self.hasFocus() or self.hasSelectedText():
            return super().paintEvent(event)
        option=QStyleOptionFrame()
        self.initStyleOption(option)
        rect=self.style().subElementRect(QStyle.SE_LineEditContents,option,self).adjusted(2,0,-2,0)
        text=self.fontMetrics().elidedText(self.text(),self.elide,rect.width())
        if text==self.text():
            return super().paintEvent(event)
        p=QPainter(self)
        self.style().drawPrimitive(QStyle.PE_PanelLineEdit,option,p,self)
        p.setPen(self.palette().color(QPalette.Text))
        p.drawText(rect,Qt.AlignLeft|Qt.AlignVCenter,text)
        p.end()


class HintBadge(QLabel):
    """Keep the original plain text accessible, painting only a small seal."""
    def __init__(self,bar,text='',kind='aiNotice'):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setObjectName(kind)
        self.setText(text)
        self.setCursor(Qt.WhatsThisCursor)
        self.setFixedSize(28,28)
        self.setFocusPolicy(Qt.StrongFocus)
        bar.addWidget(self)

    def setText(self,text):
        super().setText(text)
        self.setToolTip(text)
        self.update()
        self.setAccessibleName('AI 提示' if self.objectName() in ('aiNotice','aiControl') else '操作说明')
        self.setAccessibleDescription(text)

    def focusInEvent(self,event):
        super().focusInEvent(event)
        if event.reason() in (Qt.TabFocusReason,Qt.BacktabFocusReason):
            self.show_tip()

    def focusOutEvent(self,event):
        QToolTip.hideText()
        super().focusOutEvent(event)

    def show_tip(self):
        # Break at Chinese punctuation so counts and English names stay together.
        lines=[]
        for line in re.split(r'(?<=[。！？]) *(?=\S)|\n',self.text()):
            if self.fontMetrics().horizontalAdvance(line)>360:
                line=re.sub(r'(?<=，) *(?=\S)','\n',line)
            lines.append(line)
        QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()),'\n'.join(lines),self,self.rect(),18000)

    def event(self,event):
        if event.type() in (QEvent.Enter,QEvent.Leave):
            self.update()
        if event.type()==QEvent.ToolTip:
            self.show_tip()
            return True
        return super().event(event)

    def paintEvent(self,event):
        ai=self.objectName() in ('aiNotice','aiControl')
        strong=self.underMouse() or self.hasFocus()
        ink,edge,fill=(('#215e50','#87b2a5','#edf7f3') if ai else ('#597067','#c1cfc8','#fafbfa'))
        if self.property('warning'):
            ink,edge,fill='#9e3424','#d88170','#fff0e9'
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        side=24 if ai else 19
        rect=QRectF((28-side)/2,(28-side)/2,side,side)
        p.setPen(QPen(QColor(ink if strong else edge),1.2))
        p.setBrush(QColor(ink if strong else fill))
        p.drawEllipse(rect)
        p.setPen(QColor('#ffffff' if strong else ink))
        f=QFont('Segoe UI')
        f.setPixelSize(12)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        p.drawText(rect,Qt.AlignCenter,'AI' if ai else 'i')
        p.end()


class PageStack(QStackedWidget):
    """Crossfade from a snapshot. The new page stays responsive throughout."""
    def __init__(self):
        super().__init__()
        self.animate=True
        self.cover=QLabel(self)
        self.cover.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.cover.hide()
        self.fade=QVariantAnimation(self)
        self.fade.setStartValue(1.)
        self.fade.setEndValue(0.)
        self.fade.setDuration(185)
        self.fade.setEasingCurve(QEasingCurve.OutCubic)
        self.effect=QGraphicsOpacityEffect(self.cover)
        self.cover.setGraphicsEffect(self.effect)
        self.fade.valueChanged.connect(self.effect.setOpacity)
        self.fade.finished.connect(self.finish_transition)

    def finish_transition(self):
        self.fade.stop()
        self.cover.hide()
        self.cover.clear()

    def resizeEvent(self,event):
        self.finish_transition()
        super().resizeEvent(event)

    def setCurrentIndex(self,index):
        if not self.animate or not self.isVisible() or self.currentIndex()==index or not self.widget(index):
            return super().setCurrentIndex(index)
        old=self.grab()
        self.finish_transition()
        super().setCurrentIndex(index)
        self.cover.setGeometry(self.rect())
        self.cover.setPixmap(old)
        self.cover.raise_()
        self.effect.setOpacity(1.)
        self.cover.show()
        self.fade.start()


class EasterStroke(QWidget):
    """Draw a greeting stroke by stroke from the local practice paths."""
    def __init__(self,parent):
        super().__init__(parent)
        import gzip,json
        with gzip.open(ASSETS/'medians.json.gz','rt',encoding='utf8') as f:
            paths=json.load(f)['paths']
        self.strokes=[]
        for index,char in enumerate('见字如面'):
            for points in paths[char]:
                path=QPainterPath()
                for n,(x,y) in enumerate(points):
                    point=QPointF(index*83+x*.076,84-(y+124)*.076)
                    if n:
                        path.lineTo(point)
                    else:
                        path.moveTo(point)
                self.strokes.append(path)
        self.setFixedSize(360,100)
        self.setAccessibleName('见字如面')
        self.pen=QVariantAnimation(self)
        self.pen.setDuration(2900)
        self.pen.setStartValue(0.)
        self.pen.setEndValue(float(len(self.strokes)+2))
        self.pen.valueChanged.connect(self.update)
        self.pen.start()

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor('#e6d7bd'),1))
        p.drawLine(0,92,360,92)
        pos=self.pen.currentValue()
        for i,path in enumerate(self.strokes):
            if pos<=i:
                break
            p.setPen(QPen(QColor('#203831'),4.6,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
            p.drawPath(path if pos>=i+1 else path.trimmed(0,pos-i))
        if pos>len(self.strokes):
            p.setOpacity(min(1.,(pos-len(self.strokes))/2))
            p.setPen(QPen(QColor('#b64a3a'),1.6))
            p.drawRoundedRect(QRectF(335,52,22,33),3,3)
            f=QFont('Ma Shan Zheng')
            f.setPixelSize(15)
            p.setFont(f)
            p.drawText(QRectF(335,52,22,33),Qt.AlignCenter,'纸\n上')
        p.end()


class ActivityIndicator(QWidget):
    """Animate a nib on an ink line only while the worker is active."""
    def __init__(self):
        super().__init__()
        self.animate=True
        self.setAccessibleName('任务状态')
        self.stroke=QPainterPath(QPointF(3,15))
        self.stroke.cubicTo(20,11,20,2,13,9)
        self.stroke.cubicTo(2,23,30,7,23,13)
        self.stroke.cubicTo(18,18,35,11,41,13)
        self.phase=QVariantAnimation(self)
        self.phase.setStartValue(0.)
        self.phase.setEndValue(1.)
        self.phase.setDuration(1450)
        self.phase.setLoopCount(-1)
        self.phase.valueChanged.connect(self.update)
        self.setActive(False)

    def setActive(self,active):
        self.active=active
        self.setFixedSize(59 if active else 14,23)
        if active and self.animate:
            self.phase.start()
        else:
            self.phase.stop()
            if active:
                self.phase.setCurrentTime(1050)
        self.setToolTip('任务进行中' if active else '就绪')
        self.update()

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.active:
            t=self.phase.currentValue()
            p.setOpacity(min(1.,(1-t)*6))
            p.setPen(QPen(QColor('#287464'),2.,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
            part=self.stroke.trimmed(0,min(1.,t*1.24))
            p.drawPath(part)
            end=part.currentPosition() if not part.isEmpty() else self.stroke.pointAtPercent(0)
            p.translate(end)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor('#b8533e'))
            nib=QPainterPath()
            nib.moveTo(0,0)
            for x,y in ((1,-4),(7,-10),(10,-7),(4,-1)):
                nib.lineTo(x,y)
            nib.closeSubpath()
            p.drawPath(nib)
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor('#498575'))
            p.drawEllipse(QRectF(3,7.5,8,8))
        p.end()


class Drop(QFrame):
    dropped=Signal(list)
    clicked=Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName('drop')
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName('选择训练图片')
        box=layout(self,pad=10,gap=5)
        box.addStretch()
        img=label(box)
        img.setPixmap(icon('upload','#397363',28).pixmap(28,28))
        img.setAlignment(Qt.AlignCenter)
        label(box,'点击选择或拖入采集表、日常笔记').setAlignment(Qt.AlignCenter)
        label(box,'JPG、PNG、WebP、BMP 或 TIFF，支持多选','small').setAlignment(Qt.AlignCenter)
        box.addStretch()
        self.setMinimumHeight(106)

    def keyPressEvent(self,ev):
        if ev.key() in (Qt.Key_Space,Qt.Key_Return,Qt.Key_Enter):
            self.clicked.emit()
        else:
            super().keyPressEvent(ev)

    def mouseReleaseEvent(self,ev):
        if ev.button()==Qt.LeftButton:
            self.clicked.emit()

    def set_dragging(self,dragging):
        self.setProperty('dragging',dragging)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def dragEnterEvent(self,ev):
        if any(url.isLocalFile() for url in ev.mimeData().urls()):
            self.set_dragging(True)
            ev.acceptProposedAction()

    def dragLeaveEvent(self,ev):
        self.set_dragging(False)
        ev.accept()

    def dropEvent(self,ev):
        self.set_dragging(False)
        ev.acceptProposedAction()
        self.dropped.emit([url.toLocalFile() for url in ev.mimeData().urls() if url.isLocalFile()])


class Landscape(QFrame):
    """Paper letterhead with space at the left for the profile."""
    def __init__(self):
        super().__init__()
        self.wash=QPixmap(str(ASSETS/'ink-hills.jpg'))

    def paintEvent(self,ev):
        p=QPainter(self)
        p.setRenderHints(QPainter.Antialiasing|QPainter.SmoothPixmapTransform)
        clip=QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()),14,14)
        p.setClipPath(clip)
        p.fillRect(self.rect(),QColor('#f3efe5'))
        if not self.wash.isNull():
            width=max(self.width(),min(self.height()*3.75,self.width()*1.15))
            height=max(self.height(),min(width/3.89,self.height()*1.1))
            p.drawPixmap(QRectF(0,self.height()-height,width,height),self.wash,QRectF(self.wash.rect()))
        p.end()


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
        p.setBrush(QColor('#edf0ed'))
        p.drawRoundedRect(self.rect(),12,12)
        if self.pix:
            rect=self.image_rect()
            for dy,alpha in ((4,7),(2,10),(1,14)):
                p.setBrush(QColor(22,44,39,alpha))
                p.drawRect(rect.adjusted(-dy,0,dy,2*dy))
            p.setBrush(Qt.NoBrush)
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


class _AnswerImage(QWidget):
    """Fit to the final available area, including when a long answer wraps."""
    def __init__(self,parent,stretch):
        super().__init__()
        parent.addWidget(self,stretch)
        self.image=QPixmap()

    def show_bytes(self,data):
        self.image=QPixmap()
        if data:
            self.image.loadFromData(data,'PNG')
        self.update()

    def paintEvent(self,event):
        if not self.image.isNull():
            painter=QPainter(self)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            size=self.image.size().scaled(self.size(),Qt.KeepAspectRatio)
            painter.drawPixmap((self.width()-size.width())//2,(self.height()-size.height())//2,
                               size.width(),size.height(),self.image)
            painter.end()


class AnswerDialog(QDialog):
    """A draft's photographic context remains local, independent of the optional blind read."""
    READ=2

    def __init__(self,parent,items,name,can_read,*,show_differences=False):
        super().__init__(parent)
        self.items=items
        self.setWindowTitle('逐空核对 · '+name)
        self.resize(784,560)
        stack=layout(self,pad=16,gap=9)
        head=row(stack)
        label(head,'逐空核对','heading')
        self.filter=QComboBox()
        self.filter.setAccessibleName('筛选空位')
        for i,(title,count) in enumerate((
                ('全部空位',len(items)),
                ('有提示',sum(e.needs_review for e in items)),
                ('盲读分歧',sum(e.differs for e in items)),
                ('未填写',sum(not e.text for e in items)))):
            self.filter.addItem(f'{title}  {count}')
            self.filter.model().item(i).setEnabled(bool(count))
        head.addWidget(self.filter)
        self.pick=QComboBox()
        self.pick.setAccessibleName('选择纸面位置')
        head.addWidget(self.pick,1)
        self.previous=button(head,'上一空',lambda:self.move_by(-1))
        self.following=button(head,'下一空',lambda:self.move_by(1))
        panel=card(stack,1,pad=14,gap=7)
        self.meta=label(panel,'','muted')
        self.photo=_AnswerImage(panel,1)
        self.photo.setMinimumSize(480,156)
        self.ink=_AnswerImage(panel,0)
        self.ink.setFixedHeight(72)
        self.target=label(panel,'','heading',True)
        self.observed=label(panel,'','',True)
        for item in (self.target,self.observed):
            item.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.hint=label(panel,'','muted',True)
        pending=sum(bool(e.ink) and not e.read for e in items)
        if not pending or not can_read:
            text=('盲读仅比较手写字样，忽略空格。大小写、标点和形近字请结合照片判断。'
                  if not pending else '当前可在本地逐空查看。独立盲读需要先验证 DeepSeek 官方 Flash。')
            label(stack,text,'muted',True)
        foot=row(stack)
        self.count=label(foot,'','small',stretch=1)
        if pending and can_read:
            HintBadge(foot,f'点击盲读会把本作品剩余 {pending} 处新增墨迹打乱后发送到 DeepSeek 官方。'
                      '只上传白底字样，每次最多 20 处，可能产生费用。盲读不会改动作品。')
        self.read=button(foot,'盲读剩余字样' if any(e.read for e in items) else '让 Flash 盲读',
                         lambda:self.done(self.READ),style='primary')
        self.read.setVisible(bool(pending and can_read))
        self.read.setAutoDefault(False)
        button(foot,'关闭',self.reject).setDefault(True)
        if show_differences and any(e.differs for e in items):
            self.filter.setCurrentIndex(2)
        self.filter.currentIndexChanged.connect(self.subset)
        self.pick.currentIndexChanged.connect(self.show_item)
        self.subset()

    def subset(self):
        f=self.filter.currentIndex()
        self.pick.blockSignals(True)
        self.pick.clear()
        for index,e in enumerate(self.items):
            if not (True,e.needs_review,e.differs,not e.text)[f]:
                continue
            number=f'印刷号 {e.number}' if e.number is not None else '按位置'
            self.pick.addItem(f'第 {e.output_page} 页   ·   {number}   ·   L{e.line}',index)
        self.pick.blockSignals(False)
        self.show_item()

    def move_by(self,offset):
        self.pick.setCurrentIndex(self.pick.currentIndex()+offset)

    def show_item(self):
        if self.pick.currentData() is None:
            return
        e=self.items[self.pick.currentData()]
        i,n=self.pick.currentIndex(),self.pick.count()
        self.previous.setEnabled(i>0)
        self.following.setEnabled(i+1<n)
        self.count.setText(f'{i+1} / {n}   ·   上图为导出前局部，下图只显示新增墨迹')
        source=f'原附件 {e.source}  第 {e.page} 页' if e.source else '新建纸张'
        self.meta.setText(source+(f'     字高 {e.height:g} 像素     倾角 {e.angle:+g}°' if e.text else ''))
        self.target.setText('排版文字　'+(e.text or '未填写'))
        observed=e.read or ('未能读清' if e.read is not None else '尚未盲读')
        self.observed.setText('独立盲读　'+observed if e.ink else '')
        self.observed.setStyleSheet('color:#a84e1d;font-weight:600' if e.differs else 'color:#23675b')
        self.hint.setText(' · '.join(s for s in (e.hint,'读法有分歧，请看图确认' if e.differs else '') if s))
        self.hint.setVisible(bool(e.needs_review))
        self.photo.show_bytes(e.context)
        self.ink.show_bytes(e.ink)


class RecutDialog(QDialog):
    """Preview edits on original, contiguous ink before touching the review batch."""
    def __init__(self,parent,notes,index):
        super().__init__(parent)
        from handwriting.capture.note_recut import adjacent,merge_start
        self.group=notes[index:index+2]
        g=self.group[0]
        self.setWindowTitle('调整笔记字界')
        stack=layout(self,pad=18)
        label(stack,f'第 {g.line+1} 行 · 从「{g.label}」开始调整','heading')
        self.mode=QComboBox()
        if len(self.group)==2 and adjacent(*self.group):
            following=self.group[1].label
            self.mode.addItem(f'调整「{g.label}」「{following}」之间的切线',1)
            self.mode.addItem(f'将「{g.label}」「{following}」合为一字',2)
        self.mode.addItem(f'将「{g.label}」拆为两字',0)
        self.merge=g.merge_hint if merge_start(notes,index)==index else ''
        if self.merge:
            self.mode.setCurrentIndex(self.mode.findData(2))
        elif g.split_hint:
            self.mode.setCurrentIndex(self.mode.findData(0))
        stack.addWidget(self.mode)
        self.preview=label(stack)
        self.preview.setFixedSize(444,146)
        self.preview.setAlignment(Qt.AlignCenter)
        self.slider=QSlider(Qt.Horizontal)
        self.slider.setAccessibleName('切线位置')
        stack.addWidget(self.slider)
        self.chars=QLineEdit()
        self.chars.setAccessibleName('调整后的字符')
        stack.addWidget(self.chars)
        pictures=row(stack)
        self.samples=[label(pictures),label(pictures)]
        for sample in self.samples:
            sample.setFixedHeight(108)
            sample.setAlignment(Qt.AlignCenter)
        self.hint=label(stack,'','muted',True)
        actions=row(stack)
        button(actions,'取消',self.reject)
        self.save=button(actions,'应用并选中',self.accept,'check','primary')
        self.mode.currentIndexChanged.connect(self.reset)
        self.chars.textChanged.connect(self.refresh)
        self.slider.valueChanged.connect(self.refresh)
        self.reset()

    def reset(self,*_):
        from handwriting.capture import note_recut
        mode=self.mode.currentData()
        self.count=1 if mode==0 else 2
        self.source,_=note_recut.window(self.group[:self.count])
        self.slider.setVisible(mode!=2)
        self.slider.setRange(1,max(1,self.source.width-1))
        self.slider.setValue(self.group[1].origin-self.group[0].origin if mode==1 else self.source.width//2)
        self.chars.setPlaceholderText('输入合并后的一个字' if mode==2 else '按从左到右输入两个字')
        self.chars.setText(''.join(g.label for g in self.group) if mode==1 else
                           self.merge if mode==2 else self.group[0].split_hint)
        self.refresh()

    def refresh(self,*_):
        from handwriting.capture.note_recut import correct
        from handwriting.capture.note_extract import supported
        mode=self.mode.currentData()
        shown=pixmap(self.source).scaled(444,146,Qt.KeepAspectRatio,Qt.SmoothTransformation)
        if mode!=2:
            x=round(self.slider.value()*shown.width()/self.source.width)
            painter=QPainter(shown)
            painter.setPen(QPen(QColor('#d14a36'),2))
            painter.drawLine(x,0,x,shown.height())
            painter.end()
        self.preview.setPixmap(shown)
        self.samples[1].setVisible(mode!=2)
        value=self.chars.text()
        size=1 if mode==2 else 2
        try:
            examples=correct(self.group[:self.count],'字'*size,self.slider.value())
            for sample,g in zip(self.samples,examples):
                sample.setPixmap(pixmap(ImageOps.invert(g.tile)).scaled(106,106,Qt.KeepAspectRatio,Qt.SmoothTransformation))
            if len(value)!=size or not all(map(supported,value)):
                self.hint.setText(f'请填写 {size} 个汉字、数字或英文字母。')
                self.save.setEnabled(False)
                return
        except ValueError as exc:
            self.hint.setText(str(exc))
            for sample in self.samples:
                sample.clear()
            self.save.setEnabled(False)
            return
        self.hint.setText('仅修改本页待核对字样。确认导入后才会写入笔迹库。')
        self.save.setEnabled(True)


class ReviewDialog(QDialog):
    LATER=2
    def __init__(self,parent,batch,name):
        super().__init__(parent)
        self.setWindowTitle('核对训练样本 · '+name)
        self.word_review=getattr(batch,'word',False)
        height=294+115*((len(batch.tiles)+9)//10) if self.word_review else 820
        self.resize(min(1080,parent.width()),min(height,parent.height()))
        stack=layout(self,pad=18)
        special=batch.page==code_sheet.ID
        from handwriting.capture import latin_sheet
        connected=batch.page==latin_sheet.ID
        labels=['汉字表 '+str(i+1) for i in range(5)]+['英数补写 '+str(i+1) for i in range(3)]+['英数专项表','英数连写','笔记']
        label(stack,labels[batch.page]+'   /   '+name,'heading')
        self.tip=label(stack,batch.tip,'muted',True)
        self.batch=batch
        if batch.notes:
            if self.word_review:
                label(stack,'按顺序核对每格的笔迹和大小写。点击选用清晰的字样，绿色表示选中。','small',True)
            else:
                label(stack,'绿色选中，红色跳过。右键查看原图、改字或调整字界。分数用于筛选，不代表准确率。组号仅区分本页笔迹，请核对书写者。','small',True)
                label(stack,'字母和数字需手动选中。确认导入后，汉字存入笔记库，英数计入训练样本。注意 0/O、1/l/I 和大小写。','small',True)
            if any(g.label=='□' for g in batch.notes):
                label(stack,'□ 保留了未认出的笔迹。请右键填写正确的字，改字后才能导入。','warning',True)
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
            self.filter.addItem('只看英数','latin')
            tools.addWidget(self.filter)
            tools.addStretch()
            if self.word_review:
                self.groups.hide()
                self.filter.hide()
                button(tools,'选中当前英数',self.select_letters)
            else:
                button(tools,'选中本组推荐',self.select_recommended)
            button(tools,'清空全部',lambda:self.mark(set()))
        else:
            label(stack,'绿色为选中，红色为跳过。点击可切换，空白不可选。'+
                ('' if connected else ' 右键放大单字，可将写错格的笔迹调回对应位置。')+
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
        for i,(c,tile,flag) in enumerate(batch.tiles):
            word=special and i>=104
            opt=QToolButton()
            opt.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            opt.setText(('? ' if i in batch.suspect else '')+c.replace('&','&&')+flag)
            if batch.notes:
                self.bind_note(opt,batch.notes[i])
            opt.setIcon(QIcon(pixmap(ImageOps.invert(tile.convert('L')))))
            opt.setIconSize(QSize(265 if word else 230 if connected else 46,46))
            opt.setCheckable(not batch.notes or c!='□')
            opt.setStyleSheet('padding:3px;font-size:12px;min-height:'+('90px;' if batch.notes else '72px;'))
            opt.setEnabled(flag in ('','越界','浅墨','待核'))
            if flag in ('越界','浅墨'):
                opt.setToolTip('请核对笔画是否完整，确认无邻格或框线后可手动选入')
            if not batch.notes and not connected and not word:
                opt.setContextMenuPolicy(Qt.CustomContextMenu)
                opt.customContextMenuRequested.connect(lambda _,idx=i:self.review_cell(idx))
                opt.setToolTip((opt.toolTip()+'\n' if opt.toolTip() else '')+
                               f'第 {i+1} 格 · 右键放大核对或调换笔迹')
            opt.setChecked(not flag and i not in batch.suspect)
            opt.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
            opt.toggled.connect(self.update_count)
            if word:
                grid.addWidget(opt,8+(i-104)//2,0 if i%2==0 else 6,1,6 if i%2==0 else 7)
            else:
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

    def bind_note(self,opt,g):
        if self.word_review:
            opt.setText(g.label)
        else:
            opt.setText(f'{g.label}  {g.score}分\n组{g.writer or "?"} · '+('推荐' if g.recommended else '待核'))
        opt.setToolTip(f'第 {g.line+1} 行第 {g.position+1} 字 · '+(g.reason or '复核一致')+
                       (' · 已重切' if g.retried else '')+'\n右键查看原图、更正标签或调整字界')
        opt.setContextMenuPolicy(Qt.CustomContextMenu)
        opt.customContextMenuRequested.connect(lambda _,b=opt:self.edit_note(self.tiles.index(b)))

    def recut(self,i):
        from handwriting.capture.note_recut import apply
        edit=RecutDialog(self,self.batch.notes,i)
        if edit.exec() and edit.save.isEnabled():
            labels=edit.chars.text()
            selected=apply(self.batch,i,edit.count,labels,edit.slider.value(),self.selected())
            for old in self.tiles[i:i+edit.count]:
                self.grid.removeWidget(old)
                old.hide()
                old.deleteLater()
            changed=[]
            for g in self.batch.notes[i:i+len(labels)]:
                opt=QToolButton(self.grid.parentWidget())
                self.bind_note(opt,g)
                opt.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                opt.setText(g.label+'\n人工核对')
                opt.setIcon(QIcon(pixmap(ImageOps.invert(g.tile))))
                opt.setIconSize(QSize(46,46))
                opt.setCheckable(True)
                opt.setStyleSheet('padding:3px;font-size:12px;min-height:90px;')
                opt.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
                opt.toggled.connect(self.update_count)
                changed.append(opt)
            self.tiles[i:i+edit.count]=changed
            for g,opt in zip(self.batch.notes[i+len(labels):],self.tiles[i+len(labels):]):
                if g.line!=self.batch.notes[i].line:
                    break
                opt.setToolTip(f'第 {g.line+1} 行第 {g.position+1} 字 · '+(g.reason or '复核一致'))
            self.mark(selected)
            self.show_subset()
            self.tip.setText('调整字界后共 '+str(len(self.tiles))+' 个候选。初次识别结果如下。\n'+self.batch.tip)
        edit.deleteLater()

    def show_subset(self):
        group=self.groups.currentData()
        mode=self.filter.currentIndex()
        visible=0
        for i,opt in enumerate(self.tiles):
            g=self.batch.notes[i]
            match=(g.label.isascii() and g.label.isalnum() if self.filter.currentData()=='latin'
                   else (True,not g.recommended,g.recommended,g.retried,g.label=='□')[mode])
            show=(group is None or g.writer==group) and match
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

    def select_letters(self):
        self.mark(self.selected()|{i for i,t in enumerate(self.tiles) if not t.isHidden() and
                  self.batch.notes[i].label.isascii() and self.batch.notes[i].label.isalnum()})

    def select_recommended(self):
        group=self.groups.currentData()
        if group is None and len({g.writer for g in self.batch.notes})>1:
            QMessageBox.information(self,'选择笔迹组','请先选择与当前档案相符的一组笔迹。')
            return
        self.mark({i for i in self.selected() if self.batch.notes[i].label.isascii()}|
                  {i for i,g in enumerate(self.batch.notes)
                   if g.recommended and (group is None or group==g.writer)})

    def review_cell(self,i):
        """Only the current import is editable. Templates keep their fixed label order."""
        view=QDialog(self)
        view.setWindowTitle('核对模板单字')
        stack=layout(view,pad=18)
        entries=self.batch.tiles
        c,tile,_=entries[i]
        label(stack,f'第 {i+1} 格 · 目标「{c}」','heading')
        label(stack,'如果写到了别的格子，选择本格实写的字。两格笔迹将互换，空白也会随之移动。','muted',True)
        choices=QComboBox()
        choices.addItem('保留当前位置',i)
        ids=[j for j,(text,_,_) in enumerate(entries) if len(text)==1 and j!=i]
        for j in sorted(ids,key=lambda n:n not in self.batch.suspect):
            text,_,flag=entries[j]
            tip=flag or ('待核对' if j in self.batch.suspect else '')
            choices.addItem(f'第 {j+1} 格   {text}   {tip}',j)
        stack.addWidget(choices)
        preview=row(stack)
        a,b=layout(),layout()
        preview.addLayout(a)
        preview.addLayout(b)
        first,second=label(a),label(b)
        left,right=label(a),label(b)
        def show(widget,img):
            widget.setPixmap(pixmap(ImageOps.invert(img.convert('L'))).scaled(
                192,192,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        show(left,tile)
        label(stack,'预览调换后的对应关系。应用后请勾选确认无误的字格。','small')
        actions=row(stack)
        button(actions,'关闭',view.reject)
        save=button(actions,'应用调换',view.accept,'check','primary')
        def update(*_):
            j=choices.currentData()
            first.setText(f'「{entries[j][0]}」')
            second.setVisible(i!=j)
            right.setVisible(i!=j)
            save.setEnabled(i!=j)
            if i!=j:
                second.setText(f'「{c}」')
                show(right,entries[j][1])
        choices.currentIndexChanged.connect(update)
        update()
        if view.exec():
            self.swap_cells(i,choices.currentData())
        view.deleteLater()

    def swap_cells(self,i,j):
        entries=self.batch.tiles
        if self.batch.notes or i==j or any(len(entries[k][0])!=1 for k in (i,j)):
            raise ValueError('只支持同页单字格之间调换')
        a,left,flag_a=entries[i]
        b,right,flag_b=entries[j]
        entries[i],entries[j]=(a,right,flag_b),(b,left,flag_a)
        self.batch.suspect.update((i,j))
        for k in (i,j):
            c,im,flag=entries[k]
            opt=self.tiles[k]
            opt.setChecked(False)
            opt.setEnabled(flag!='空白')
            opt.setIcon(QIcon(pixmap(ImageOps.invert(im.convert('L')))))
            opt.setText('? '+c.replace('&','&&')+flag)
            opt.setToolTip(f'第 {k+1} 格 · 已调换，请核对后手动勾选。右键可再次调换。')
        self.update_count()

    def edit_note(self,i):
        from handwriting.capture.note_recut import merge_start
        from handwriting.capture.note_extract import supported
        g=self.batch.notes[i]
        view=QDialog(self)
        view.setWindowTitle('核对单字')
        stack=layout(view,pad=18)
        status=g.reason or ('复核一致' if g.verified else '待核对')
        label(stack,f'第 {g.line+1} 行第 {g.position+1} 字 · '+status,'heading',True)
        bar=row(stack)
        for title,im in [('原图局部',g.source),('提取结果',ImageOps.invert(g.tile))]:
            col=layout()
            bar.addLayout(col)
            label(col,title,'muted')
            label(col).setPixmap(pixmap(im).scaled(158,158,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        # Reuse the saved crops. A pending review never needs the whole page
        # or a second upload just to see what a neighboring glyph looked like.
        notes=self.batch.notes
        lo=hi=i
        while lo>max(0,i-3) and (notes[lo-1].line,notes[lo-1].writer)==(g.line,g.writer):
            lo-=1
        while hi<min(len(notes)-1,i+3) and (notes[hi+1].line,notes[hi+1].writer)==(g.line,g.writer):
            hi+=1
        if hi>lo:
            label(stack,'同行字样 · 绿色框为当前字，省略标点','small')
            strip=row(stack,gap=5)
            strip.addStretch()
            for j in range(lo,hi+1):
                item=notes[j]
                col=layout(gap=2)
                strip.addLayout(col)
                preview=label(col)
                preview.setAlignment(Qt.AlignCenter)
                preview.setFixedSize(60,68)
                preview.setStyleSheet('border:2px solid #17775f;border-radius:5px;background:#e7f6f0'
                                      if j==i else 'background:#f1f3f3;border-radius:5px')
                preview.setPixmap(pixmap(item.source).scaled(54,62,Qt.KeepAspectRatio,Qt.SmoothTransformation))
                caption=label(col,item.label,'small')
                caption.setAlignment(Qt.AlignCenter)
                if j==i:
                    caption.setStyleSheet('color:#12654f;font-weight:700')
            strip.addStretch()
        text=QLineEdit(g.label)
        stack.addWidget(text)
        choices=[c for c in dict.fromkeys(g.alternatives) if c!=g.label and supported(c)]
        if choices and not g.recommended and not g.merge_hint:
            candidates=row(stack)
            label(candidates,'其他读法','muted')
            for c in choices[:4]:
                button(candidates,c,lambda c=c:text.setText(c)).setAutoDefault(False)
            candidates.addStretch()
        label(stack,'更正后仍需在本页点击确认导入。','small')
        actions=row(stack)
        button(actions,'取消',view.reject)
        pair=merge_start(self.batch.notes,i)
        if g.ink is not None and g.ink.width>=2:
            title=f'预览合为「{g.merge_hint}」' if pair is not None else '调整字界'
            button(actions,title,lambda:view.done(2),'pen')
        save=button(actions,'采用并选中',view.accept,'check','primary')
        save.setEnabled(len(g.label)==1 and supported(g.label))
        text.textChanged.connect(lambda t:save.setEnabled(len(t)==1 and supported(t)))
        choice=view.exec()
        if choice==2:
            self.recut(i if pair is None else pair)
        elif choice:
            c=text.text()
            if len(c)==1 and supported(c):
                if c!=g.label:
                    g.alternatives=g.label+g.alternatives
                    g.merge_hint=g.split_hint=''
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
        selected=self.selected()
        count=len(selected)
        letters=sum(self.batch.tiles[i][0].isascii() for i in selected) if self.batch.notes else 0
        self.confirm.setText(f'确认导入 {count} 个字样'+(f' · 英数 {letters}' if 0<letters<count else ''))
        self.confirm.setMinimumWidth(self.confirm.sizeHint().width())
        self.confirm.setEnabled(count>0)
