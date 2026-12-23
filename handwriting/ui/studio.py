# SPDX-License-Identifier: AGPL-3.0-only
"""纸上 · 多人手写工作室"""
from datetime import datetime
import html
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from dataclasses import replace

from PIL import Image,ImageDraw,ImageOps,ImageColor
from PySide6.QtCore import Qt,Signal,QObject,QTimer,QSize,QUrl,QSaveFile,QIODevice,QSettings
from PySide6.QtGui import QDesktopServices,QFont,QTextCursor,QKeySequence,QShortcut,QTextDocument,QTextCharFormat,QColor
from PySide6.QtWidgets import (QApplication,QWidget,QMainWindow,QFrame,QStackedWidget,
    QComboBox,QLineEdit,QTextBrowser,QTextEdit,QPlainTextEdit,QSlider,QProgressBar,QScrollArea,QGridLayout,
    QInputDialog,QMessageBox,QFileDialog,QDialog,QCheckBox,QSpinBox,QColorDialog,QSizePolicy,QLabel)
from handwriting import profiles
from handwriting.render import ink_modes
from handwriting.render import ink_preload
from handwriting.render import ink_release
from handwriting.assistant import ink_ai as ai
from handwriting.assistant import ink_access as access
from handwriting.assistant import ink_tools as tools
from handwriting.training import ink_training as training
from handwriting.ui.ink_labels import MODEL_NAME, MODEL_NAME_EN, model_label, training_message
from handwriting.ui.ink_tablet import TabletPanel
from handwriting.capture import sheets, code_sheet
from handwriting.ui.ink_widgets import (layout,label,row,button,card,icon,STYLE,Landscape,Drop,Picture,ReviewDialog,pixmap,GuideGlow)


class Events(QObject):
    permission=Signal(object)
    progress=Signal(str)
    finished=Signal(object,object)


class Stopped(Exception):
    pass


MODEL_GUIDE=profiles.BASE/'模型说明.md'
GUIDE_PAGE=4

TITLES=[
    ('训练笔迹','推荐使用 '+model_label(training.TARGETS['inkr4-ipad']),'train'),
    ('展示与测试','试写一段文字，调整笔触、间距和纸张。','view'),
    ('运用字体','描述需求，交给 AI 读取资料、排版和导出。','ai'),
    ('AI 设置','连接支持图片理解的 OpenAI 兼容模型。','settings'),
    ('模型说明','编辑本地 Markdown 文件后，点击「刷新」即可查看更新。','file')]

RECOMMENDED=[
    'GPT-6 Astra', 'GPT-6.1 Terra', 'GPT-6.2 Sol', 'GPT-6.2 Astra', 'GPT-6.3 Astra',
    'Gemini 4 Argon', 'Gemini 4 Carbon', 'Gemini 4 Neon', 'Gemini 4 Hydrogen',
    'Claude Opus 5.5', 'Claude Fable 5.2', 'Qwen4 Max', 'Qwen3.8 Max',
    'Kimi K3.1 Pro', 'DeepSeek V4.1 Flash', 'GLM-5.4', 'MiniMax M3.1 Flash']


class Studio(QMainWindow):
    MAX_TEST_CHARS=10000
    CHAR_SIZE=QTextCharFormat.UserProperty+1
    CHAR_WEIGHT=QTextCharFormat.UserProperty+2
    CHAR_SPACE=QTextCharFormat.UserProperty+3
    CHAR_TILT=QTextCharFormat.UserProperty+4

    def __init__(self):
        super().__init__()
        self.setWindowIcon(icon('pen',size=48))
        self.setMinimumSize(1040,700)
        bounds=QApplication.primaryScreen().availableGeometry()
        self.resize(min(1320,bounds.width()-44),min(874,bounds.height()-64))
        self.events=Events()
        self.full_access=False
        self.events.permission.connect(self.confirm_path)
        self.events.progress.connect(self.record)
        self.events.finished.connect(self.finished)
        self.running=False
        self.stop_event=threading.Event()
        self.preview_image=None
        self.preview_pages=[]
        self.preview_page_index=0
        self.preview_orientation=0
        self.preview_has_math=False
        self.preview_math_source=None
        self.preview_mask=None
        self.source_image=None
        self.source_region=None
        self.ink='#000000'
        self.seed=78
        self.paths=[]
        self.history=[]
        self.locked=[]
        self.training_queue=[]
        self.logs=[]
        self.active_page=None
        self.config_error=''
        try:
            self.config=ai.Config.load()
        except Exception as exc:
            self.config=ai.Config()
            self.config_error='无法读取本机配置，请重新设置。'+str(exc)
        root=QWidget()
        self.setCentralWidget(root)
        shell=layout(root,True,gap=0)
        rail=card(shell,kind='rail',pad=12,gap=9)
        rail.parentWidget().setFixedWidth(216)
        rail.addSpacing(9)
        brand=row(rail)
        logo=label(brand)
        logo.setPixmap(icon('pen','#f6ddae',35).pixmap(35,35))
        label(brand,'纸上','white',stretch=1).setStyleSheet('font-size:26px;letter-spacing:4px;')
        label(rail,'手 写 工 作 室','caption')
        rail.addSpacing(28)
        self.nav=[]
        for i,(name,_,key) in enumerate(TITLES):
            b=button(rail,'  '+name,lambda i=i:self.select(i),key,'nav')
            b.setCheckable(True)
            self.nav.append(b)
        rail.addStretch()
        label(rail,'当前笔迹档案','caption')
        self.writer=QComboBox()
        self.writer.setObjectName('writer')
        self.writer.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.writer.setMinimumContentsLength(6)
        self.writer.activated.connect(self.switch)
        rail.addWidget(self.writer)
        self.locked.append(self.writer)
        self.ink_caption=label(rail,'汉字模型','caption')
        self.ink_source=QComboBox()
        self.ink_source.setObjectName('writer')
        self.ink_source.setStyleSheet('font-size:13px;')
        self.ink_source.activated.connect(self.switch_ink)
        rail.addWidget(self.ink_source)
        self.locked.append(self.ink_source)
        self.locked.append(button(rail,'新建档案',self.create,'add','dark'))
        rail.addSpacing(6)
        main=layout(pad=0,gap=0)
        shell.addLayout(main,1)
        header=row(main)
        header.setContentsMargins(30,18,30,17)
        titles=layout(gap=4)
        header.addLayout(titles,1)
        self.heading=label(titles,'','title')
        self.subtitle=label(titles,'','muted')
        self.online=button(header,'',lambda:self.select(3),'ai','link')
        self.mode_indicator=button(header,access.WORKSPACE,self.show_permissions)
        button(header,'作品文件夹',self.open_folder,'folder')
        self.pages=QStackedWidget()
        main.addWidget(self.pages,1)
        for build in (self.train_page,self.gallery_page,self.agent_page,self.settings_page,self.guide_page):
            page=QWidget()
            page.setObjectName('base')
            scroll=QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
            body=layout(page,h=build!=self.settings_page,gap=16)
            body.setContentsMargins(28,0,28,12)
            build(body)
        status=row(main)
        status.setContentsMargins(30,0,30,12)
        self.dot=label(status,'●','tag')
        self.elapsed=QTimer(self)
        self.elapsed.timeout.connect(self.tick)
        self.status=label(status,'','muted',stretch=1)
        self.status.setMinimumWidth(50)
        self.status.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        self.r4_device=label(status,'','tag')
        self.r4_timer=QTimer(self)
        self.r4_timer.timeout.connect(self.update_r4_device)
        if ink_preload.backend_status()['requested']=='cuda':
            self.r4_timer.start(1000)
        self.stop=button(status,'停止',self.cancel,'stop','link')
        self.stop.hide()
        button(status,'任务记录',self.show_log,'log','link')
        self.load_config()
        self.refresh()
        self.select(0)
        if self.config_error:
            self.record(self.config_error)
        try:
            ink_release.register()
        except (OSError, ValueError) as exc:
            self.record('墨忆 R4 暂不可用，请查看「模型说明」。'+str(exc))
        else:
            self.record(f'已就绪  ·  墨忆 {ink_release.DISPLAY} 在本机运行')

    def select(self,index):
        for i,b in enumerate(self.nav):
            b.setChecked(i==index)
        self.heading.setText(TITLES[index][0])
        self.subtitle.setText(TITLES[index][1])
        self.pages.setCurrentIndex(index)
        if index==1 and not self.running and self.preview_image is None:
            self.preview()
        elif index==GUIDE_PAGE:
            self.refresh_guide()

    def guide_page(self,body):
        self.guide_settings=QSettings(str(ai.SETTINGS.with_name('handwriting-ui.ini')),QSettings.IniFormat,self)
        self.guide_loaded=False
        panel=card(body,1,pad=18)
        bar=row(panel)
        path=label(bar,str(MODEL_GUIDE),'muted',True,stretch=1)
        path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        button(bar,'定位文件',self.locate_guide,'folder')
        button(bar,'刷新',self.refresh_guide,'refresh','link')
        rule=QFrame()
        rule.setObjectName('rule')
        rule.setFixedHeight(1)
        panel.addWidget(rule)
        self.guide=QTextBrowser()
        self.guide.setStyleSheet('border:0;background:white;font-size:16px;padding:8px;')
        self.guide.setOpenLinks(False)
        self.guide.anchorClicked.connect(self.open_guide_link)
        self.guide.document().setBaseUrl(QUrl.fromLocalFile(str(MODEL_GUIDE)))
        self.guide.setPlaceholderText('点击「定位文件」，打开「模型说明.md」开始编写。')
        panel.addWidget(self.guide,1)

    def open_guide_link(self,url):
        base=QUrl.fromLocalFile(str(MODEL_GUIDE))
        if base.resolved(url)==base.resolved(QUrl('pencil/devices.html')):
            self.tablet.open_devices()
        elif url.scheme()=='https':
            QDesktopServices.openUrl(url)

    def update_guide_button(self):
        key='modelGuideSeen/'+profiles.current.id
        seen=self.guide_settings.value(key,False,type=bool)
        if not seen and self.pages.currentIndex()==GUIDE_PAGE and self.guide_loaded:
            self.guide_settings.setValue(key,True)
            self.guide_settings.sync()
            seen=True
        nav=self.nav[GUIDE_PAGE]
        if seen and nav.graphicsEffect() is not None:
            nav.setGraphicsEffect(None)
            nav.setStyleSheet('')
            nav.setToolTip('')
        elif not seen and nav.graphicsEffect() is None:
            nav.setToolTip('查看模型说明')
            nav.setStyleSheet('QPushButton#nav {color:white;font-weight:600;background:#19383b;}'
                              'QPushButton#nav:hover {background:#285451;}')
            nav.setGraphicsEffect(GuideGlow(nav))

    def refresh_guide(self):
        self.guide_loaded=False
        try:
            content=MODEL_GUIDE.read_text(encoding='utf-8-sig')
        except FileNotFoundError:
            self.guide.setPlainText('未找到模型说明.md。请在项目目录中创建该文件，然后刷新。')
        except UnicodeDecodeError:
            self.guide.setPlainText('无法读取模型说明.md。请将文件保存为 UTF-8 编码，然后刷新。')
        except OSError as exc:
            self.guide.setPlainText(f'无法读取模型说明.md。{exc}')
        else:
            self.guide.setMarkdown(content)
            self.guide_loaded=True
        self.update_guide_button()

    def locate_guide(self):
        try:
            if MODEL_GUIDE.is_file():
                subprocess.Popen(['explorer.exe','/select,',str(MODEL_GUIDE)])
            else:
                os.startfile(MODEL_GUIDE.parent)
        except OSError as exc:
            QMessageBox.warning(self,'无法定位文件',str(exc))

    def launch(self,title,job,done=None,onerror=None):
        if self.running:
            return
        self.running=True
        self.active_page=self.pages.currentIndex()
        self.stop_event.clear()
        self.callback=done
        self.on_error=onerror
        self.stop.show()
        self.started=time.monotonic()
        self.tick()
        self.elapsed.start(1000)
        for widget in self.locked:
            widget.setEnabled(False)
        self.record(title)
        def run():
            try:
                result=job(self.events.progress.emit,self.check_stop)
            except Exception as exc:
                self.events.finished.emit(None,exc)
            else:
                self.events.finished.emit(result,None)
        self.worker=threading.Thread(target=run,daemon=True)
        self.worker.start()

    def check_stop(self):
        if self.stop_event.is_set():
            raise Stopped('任务已停止')

    def tick(self):
        minutes,seconds=divmod(int(time.monotonic()-self.started),60)
        self.dot.setText(f'进行中  {minutes:02d}:{seconds:02d}')

    def cancel(self):
        self.stop_event.set()
        self.record('正在停止，等待当前请求或训练步骤结束')

    def finished(self,result,err):
        self.running=False
        self.elapsed.stop()
        self.stop.hide()
        for widget in self.locked:
            widget.setEnabled(True)
        self.dot.setText('●')
        self.refresh()
        if err is not None:
            msg=str(err) or type(err).__name__
            self.record('任务停止' if isinstance(err,Stopped) else '未完成  ·  '+msg)
            if self.on_error:
                self.on_error(msg)
            stopped=isinstance(err,(Stopped,access.AccessDenied))
            if not stopped:
                QMessageBox.warning(self,'任务未完成',msg[:700])
            if self.training_queue and not stopped:
                self.next_image()
            else:
                self.training_queue.clear()
            return
        if self.callback:
            self.callback(result)
        else:
            self.record('已完成')

    def record(self,text):
        s=' '.join(str(text).split())
        if self.active_page==0:
            s=training_message(s)
        if self.config.key:
            s=s.replace(self.config.key,'***')
        self.status.setText(s)
        self.status.setToolTip(s)
        line=datetime.now().strftime('%H:%M:%S')+'   '+s
        self.logs=(self.logs+[line])[-500:]
        self.live.setPlainText('\n'.join(self.logs[-8:]))
        self.live.moveCursor(QTextCursor.End)
        if self.active_page==2:
            self.tool_state.setText(s[:90])
        if self.active_page==1 and self.running:
            self.gallery_hint.setText(s[:100])

    def show_log(self):
        dialog=QDialog(self)
        dialog.setWindowTitle('任务记录 · '+profiles.current.name)
        dialog.resize(720,460)
        box=layout(dialog,pad=14)
        view=QPlainTextEdit()
        view.setReadOnly(True)
        box.addWidget(view)
        def update():
            if view.toPlainText()!='\n'.join(self.logs):
                view.setPlainText('\n'.join(self.logs))
                view.moveCursor(QTextCursor.End)
        timer=QTimer(dialog)
        timer.timeout.connect(update)
        timer.start(500)
        update()
        dialog.exec()
        timer.stop()
        dialog.deleteLater()

    def closeEvent(self,event):
        if self.running:
            event.ignore()
            self.record('有任务正在进行，请先停止或等待完成')
        else:
            if self.gallery_dirty:
                self.save_gallery_settings()
            self.tablet.close_all()
            event.accept()

    def update_r4_device(self):
        visible=self.ink_source.currentData() in ink_release.OFFICIAL
        self.r4_device.setVisible(visible)
        if not visible:
            return
        info=ink_preload.backend_status()
        if info['reason']:
            text,tip='已回退到 CPU',info['reason']
        elif info['active']=='pending':
            text,tip='GPU 待就绪','将在加载个人参考时检查 CUDA 设备'
        elif info['active']=='cuda':
            calls=info['calls']
            text='GPU 混合推理' if calls.get('joins') else 'GPU 已就绪'
            tip=f"{info['name']}\nGPU 加速候选评分和成图，CPU 负责其余步骤。"
        else:
            launcher='start_ink_r4_mini_gpu.bat' if ink_release.MINI else 'start_gpu.bat'
            text,tip='CPU 推理',f'使用 {launcher} 可尝试 GPU 混合推理'
        self.r4_device.setText(ink_release.DISPLAY+' · '+text)
        self.r4_device.setToolTip(tip)

    def refresh(self):
        p=profiles.current
        self.update_guide_button()
        self.tablet.bind(p)
        self.setWindowTitle('纸上 · 手写工作室   /   '+p.name)
        self.writer.clear()
        for key,name in profiles.registry.read()['names'].items():
            self.writer.addItem(name,key)
        self.writer.setCurrentIndex(self.writer.findData(p.id))
        self.writer.setToolTip(p.name)
        source=ink_modes.current(p)
        self.ink_source.clear()
        choices=ink_modes.choices(p)
        for key,name in choices.items():
            self.ink_source.addItem(model_label(name,compact=True),key)
            self.ink_source.setItemData(self.ink_source.count()-1,model_label(name),Qt.ToolTipRole)
        current=model_label(choices.get(source,''))
        self.ink_caption.setText('汉字模型  /  '+MODEL_NAME_EN if current.startswith(MODEL_NAME) else '汉字模型')
        self.ink_source.setToolTip(current+'\n切换当前档案的参考笔迹，英数沿用原模型'+
                                   ('\n训练数据来自中科院自动化所 CASIA-OLHWDB、CASIA-HWDB'
                                    if source in ink_release.OFFICIAL else ''))
        self.ink_caption.setVisible(source is not None)
        self.ink_source.setVisible(source is not None)
        self.ink_source.setCurrentIndex(self.ink_source.findData(source))
        self.update_r4_device()
        inv=training.inventory()
        ready=tools.info()
        trained=[k for k,v in ready.items() if v['ready']]
        self.model_state.setText('、'.join(trained)+'已训练' if trained else '等待首次训练')
        self.banner_name.setText(p.name[:17])
        self.banner_name.setToolTip(p.name)
        self.banner_desc.setText(f"汉字表 {sum(inv['counts'][:5])} 个   ·   英数符号 {inv['latin_samples']} 个   ·   笔记 {inv['notes']+inv['extra']} 个")
        self.gallery_name.setText(p.name[:16]+'  /  '+self.model_state.text())
        self.progress.setValue(sum(inv['counts']))
        self.total.setText(str(sum(inv['counts']))+' / 600')
        count=len(training.pending())
        self.pending_button.setText(f'待核对 · {count}')
        self.pending_button.setVisible(count>0)
        for i,(count,(symbol,num)) in enumerate(zip(inv['counts'],self.indicators)):
            symbol.setText('✓' if count>=100 else str(i+1))
            symbol.setStyleSheet('background:#e2f4ed;color:#157865;border-radius:12px;font-weight:600;' if count>=100 else 'background:#edf1f0;color:#7a918d;border-radius:12px;')
            num.setText(f'{count} / 100')
        self.missing.setText(('英数缺少 '+inv['missing'][:40]) if inv['missing'] and inv['latin_samples'] else '按已覆盖字符统计，重复写法不重复计数。')
        self.missing.setToolTip(inv['missing'])
        from handwriting.capture import latin_sheet
        pr,ph,ir,ih,ig=latin_sheet.coverage(p)
        self.flow_coverage.setText(f'英数连写（参考 / 留出）   纸笔 {pr} / {ph}   ·   平板 {ir} / {ih}   ·   单字 {ig}')
        self.online.setText('AI 已验证' if self.config.vision else '配置 AI')
        assisted=self.config.assist
        self.export_button.setText('导出模型 · AI 写说明' if assisted else '本地导出模型')
        self.update_note_mode()
        self.notice(self.export_notice,assisted,'AI 辅助导出  ·  发送指标生成说明，权重在本机打包。',
                    '本地导出  ·  打包权重、指标和说明，不调用 AI。')
        if source:
            self.export_notice.setText(self.export_notice.text()+' 包内含个人笔迹数据，需搭配本机共享模型。')
        self.training_mode_changed()
        self.show_scope()

    def update_note_mode(self,*_):
        self.note_mode.setEnabled(self.config.assist and not self.running)
        if self.note_mode.currentData():
            from handwriting.capture.note_fine import MAX_CALLS
            tip=f'精细识别  ·  AI 会接收整页、局部原图、切分图和单字图。普通笔记每页最多请求 {MAX_CALLS} 次，耗时和费用会增加。'
        else:
            tip='快速识别  ·  将整页图片发送给 AI。普通笔记还会分块发送局部图和单字图，多轮复核可能产生费用。'
        self.notice(self.assist_state,self.config.assist,tip,
                    '本地切分  ·  图片不上传。可在 AI 设置开启笔记识别。')

    def selected_models(self):
        return tuple(key for key,box in self.model_checks.items() if box.isChecked())

    def training_mode_changed(self,*_):
        mode=self.mode.currentData()
        multi=mode=='selected'
        chosen=self.selected_models()
        self.options.setVisible(multi)
        self.custom_source.setVisible(multi and any(k!='英数' for k in chosen))
        self.train_button.setEnabled(not self.running and (not multi or bool(chosen)))
        if multi:
            self.train_button.setText(f'开始训练  ·  已选 {len(chosen)} 项' if chosen else '请勾选模型')
            self.notice(self.train_notice,self.config.assist and '英数' in chosen,
                        '汉字在本机训练。英数会向 AI 发送统计和指标，用于建议参数与解读结果。',
                        f'本地训练  ·  {MODEL_NAME} 至少需 4 个不同的汉字。英数需集齐 100 个字符。')
        else:
            self.train_button.setText('开始留出验证' if mode=='验证' else '开始旧版训练')
            self.notice(self.train_notice,self.config.assist,
                        'AI 辅助训练  ·  发送样本统计和指标，用于建议参数和解读结果。',
                        '本地训练  ·  由本机 GPU 执行。')
            if mode=='全部':
                self.train_notice.setText(self.train_notice.text()+' 旧版训练会替换 writer.pt，并在字表齐全时更新英数。')

    def switch_ink(self,index):
        if self.running:
            return
        mode=self.ink_source.itemData(index)
        try:
            name=ink_modes.select(mode)
        except (OSError,ValueError) as exc:
            self.refresh()
            QMessageBox.warning(self,'汉字模型',str(exc))
            return
        self.preview_image=self.preview_mask=None
        self.preview_pages=[]
        self.picture.show_image(None)
        self.refresh()
        self.record('汉字模型  ·  '+profiles.current.name+'  /  '+model_label(name))
        if self.pages.currentIndex()==1:
            self.preview()

    def change(self,action):
        if self.running:
            return
        try:
            profiles.activate(action())
        except Exception as exc:
            self.refresh()
            QMessageBox.warning(self,'档案',str(exc))
            return
        self.preview_image=self.preview_mask=None
        self.preview_pages=[]
        self.full_access=False
        self.set_math_reference(None)
        self.picture.show_image(None)
        self.training_queue.clear()
        self.logs.clear()
        self.active_page=None
        self.clear_chat()
        self.test_text.setPlainText(self.sample())
        self.refresh()
        self.record('已切换到 '+profiles.current.name)
        if self.pages.currentIndex()==1:
            self.preview()

    def switch(self,index):
        key=self.writer.itemData(index)
        if key!=profiles.current.id:
            self.change(lambda:profiles.registry.select(key))

    def create(self):
        name,ok=QInputDialog.getText(self,'新建笔迹档案','输入昵称，新档案的样本和模型从空白开始')
        if ok:
            self.change(lambda:profiles.registry.create(name))

    def action(self,parent,title,slot,key='',style='',stretch=0):
        b=button(parent,title,slot,key,style,stretch)
        self.locked.append(b)
        return b

    def train_page(self,body):
        left=layout(gap=12)
        body.addLayout(left,6)
        hero=Landscape()
        hero.setMinimumHeight(118)
        hero.setMaximumHeight(145)
        left.addWidget(hero,2)
        box=layout(hero,pad=16,gap=4)
        box.addStretch()
        self.model_state=label(box,'','muted')
        self.banner_name=label(box,'','title')
        self.banner_desc=label(box,'','muted')
        box.addStretch()
        self.tablet=TabletPanel()
        self.tablet.received.connect(self.refresh)
        left.addWidget(self.tablet)
        uploads=card(left,3,pad=15,gap=8)
        head=row(uploads,gap=5)
        label(head,'导入训练图片','heading',stretch=1)
        self.pending_button=self.action(head,'待核对',self.resume_review,'check','link')
        self.action(head,'手动框选笔记',lambda:self.legacy(True),'pen','link')
        mode_bar=row(uploads,gap=8)
        self.note_mode=QComboBox()
        self.note_mode.addItem('快速识别',False)
        self.note_mode.addItem('精细识别',True)
        self.note_mode.setAccessibleName('普通笔记识别模式')
        self.note_mode.setToolTip('仅用于开启 AI 辅助后的普通笔记。精细识别会分区查漏，放大原行核对切线，再复查疑难字。标准表格不受影响。')
        self.note_mode.currentIndexChanged.connect(self.update_note_mode)
        mode_bar.addWidget(self.note_mode)
        self.locked.append(self.note_mode)
        self.assist_state=label(mode_bar,'','aiNotice',True,stretch=1)
        self.drop=Drop()
        uploads.addWidget(self.drop,1)
        self.drop.clicked.connect(self.pick_images)
        self.drop.dropped.connect(self.enqueue)
        self.locked.append(self.drop)
        links=row(uploads,gap=6)
        from handwriting.capture import latin_sheet
        for name,path in [('汉字表',sheets.PDF),('英数表',code_sheet.PDF),('英数连写',latin_sheet.PDF),('补写纸',sheets.LATIN_PDF)]:
            link=button(links,name,lambda p=path:self.open_file(p),'file',stretch=1)
            link.setStyleSheet('padding:7px 4px;')
        right=card(body,4,gap=8,pad=16)
        head=row(right)
        label(head,'样本覆盖','heading',stretch=1)
        self.total=label(head,'','tag')
        self.progress=QProgressBar()
        self.progress.setRange(0,600)
        self.progress.setTextVisible(False)
        right.addWidget(self.progress)
        self.indicators=[]
        coverage=QGridLayout()
        coverage.setHorizontalSpacing(16)
        coverage.setVerticalSpacing(7)
        right.addLayout(coverage)
        for i in range(6):
            bar=layout(h=True,gap=6)
            coverage.addLayout(bar,i//2,i%2)
            symbol=label(bar)
            symbol.setFixedSize(24,24)
            symbol.setAlignment(Qt.AlignCenter)
            label(bar,'汉字表 '+str(i+1) if i<5 else '英数符号',stretch=1)
            num=label(bar,'','muted')
            self.indicators.append((symbol,num))
        self.missing=label(right,'','small',True)
        self.flow_coverage=label(right,'','small',True)
        rule=QFrame()
        rule.setFixedHeight(1)
        rule.setObjectName('rule')
        right.addWidget(rule)
        head=row(right)
        label(head,'训练与导出','heading',stretch=1)
        self.mode=QComboBox()
        for name,key in [('模型多选','selected'),('留出 50 字验证','验证'),('旧版 · 全部训练','全部')]:
            self.mode.addItem(name,key)
        head.addWidget(self.mode)
        self.locked.append(self.mode)
        self.options=QWidget()
        self.options.setStyleSheet('QCheckBox {font-size:13px;spacing:5px;}')
        grid=QGridLayout(self.options)
        grid.setContentsMargins(0,4,0,2)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self.model_checks={}
        for i,(key,name) in enumerate(training.TARGETS.items()):
            box=QCheckBox(model_label(name,compact=True))
            box.setAccessibleName(model_label(name))
            if key=='inkr4-ipad':
                box.setStyleSheet('QCheckBox:enabled {color:#116f62;font-weight:600;}')
            hint=('使用英数表或平板单字图片' if key=='英数' else
                  '使用平板单字和已复核整句的轨迹与压感' if key.endswith('ipad') else
                  '使用单字照片和静态参考，只有平板样本时使用笔迹图片')
            box.setToolTip(model_label(name)+'\n'+hint)
            box.setChecked(key in training.DEFAULT_TARGETS)
            box.toggled.connect(self.training_mode_changed)
            self.model_checks[key]=box
            if key=='英数':
                grid.addWidget(box,1,0,1,2)
            else:
                grid.addWidget(box,0,i)
        right.addWidget(self.options)
        self.locked.append(self.options)
        self.custom_source=QCheckBox('另选汉字照片目录或平板单字清单')
        right.addWidget(self.custom_source)
        self.locked.append(self.custom_source)
        self.mode.currentIndexChanged.connect(self.training_mode_changed)
        self.train_notice=label(right,'','aiNotice',True)
        self.train_button=self.action(right,'开始训练',self.start_training,'play','primary')
        self.train_button.setMinimumHeight(42)
        self.export_notice=label(right,'','aiNotice',True)
        bar=row(right)
        self.export_button=self.action(bar,'导出模型',lambda:self.launch('准备导出模型',lambda p,c:training.export_model(self.config,p,c),self.saved),'save',stretch=1)
        button(bar,'验证对比',lambda:self.open_file(profiles.current.models/'comparison.png'),'eye')
        head=row(right)
        label(head,'运行进度','heading',stretch=1)
        button(head,'查看记录',self.show_log,'log','link')
        self.live=QPlainTextEdit()
        self.live.setReadOnly(True)
        self.live.setMinimumHeight(44)
        self.live.setMaximumHeight(76)
        self.live.setStyleSheet('border:0;border-radius:8px;background:#f4f7f6;color:#385b54;font-size:12px;padding:5px;')
        right.addWidget(self.live,1)

    def open_file(self,path):
        from handwriting.capture import latin_sheet
        if path in (sheets.PDF,sheets.LATIN_PDF,code_sheet.PDF,latin_sheet.PDF):
            try:
                sheets.ensure_template(path)
            except Exception as exc:
                QMessageBox.warning(self,'无法生成采集表',str(exc))
                return
        if not path.is_file():
            QMessageBox.information(self,'暂不可用','请先生成对应文件。')
        else:
            os.startfile(path)

    def legacy(self,notes=False):
        args=[sys.executable,str(profiles.BASE/'main.py'),'--notes' if notes else '--classic']
        process=subprocess.Popen(args,cwd=profiles.BASE,env=profiles.current.environment(),creationflags=subprocess.CREATE_NO_WINDOW)
        timer=QTimer(self)
        def check():
            if process.poll() is not None:
                timer.stop()
                timer.deleteLater()
                self.refresh()
        timer.timeout.connect(check)
        timer.start(800)

    def pick_images(self):
        files,_=QFileDialog.getOpenFileNames(self,'选择训练图片','','图片 (*.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp)')
        self.enqueue(files)

    def enqueue(self,files):
        if self.running or not files:
            return
        self.training_queue=list(files)
        self.next_image()

    def resume_review(self):
        paths=training.pending()
        names=[path.name for path in paths]
        if not names:
            self.refresh()
            return
        name,ok=QInputDialog.getItem(self,'待核对笔记','选择本地暂存页，不会再次调用 AI',names,0,False)
        if ok:
            path=paths[names.index(name)]
            try:
                self.review_samples(training.load_review(path),name,path)
            except Exception as exc:
                QMessageBox.warning(self,'无法打开待核对页',str(exc))

    def review_samples(self,batch,name,saved=None):
        dialog=ReviewDialog(self,batch,name)
        result=dialog.exec()
        try:
            if result==QDialog.Accepted:
                training.approve(batch,dialog.selected())
                self.record(f'已保存 {len(dialog.selected())} 个样本  ·  '+name)
            elif result==ReviewDialog.LATER:
                training.save_review(batch,saved.stem.rsplit('-',1)[0]+'.jpg' if saved else name,dialog.selected())
                self.record('已暂存到当前档案，尚未导入  ·  '+name)
            else:
                return
            if saved:
                saved.unlink(missing_ok=True)
        except Exception as exc:
            QMessageBox.warning(self,'笔记保存未完成',str(exc))
        finally:
            dialog.deleteLater()
            self.refresh()

    def next_image(self):
        if not self.training_queue:
            self.record('本批图片核对完毕')
            return
        path=Path(self.training_queue.pop(0))
        def review(batch):
            self.record('已切分，等待核对  ·  '+path.name)
            self.review_samples(batch,path.name)
            self.next_image()
        scope=self.task_access()
        fine=self.config.assist and self.note_mode.currentData()
        self.launch('读取 '+path.name,lambda p,c:training.analyse(path,self.config,p,c,access=scope,fine=fine),review)

    def start_training(self):
        mode=self.mode.currentData()
        chosen=self.selected_models()
        if self.running or (mode=='selected' and not chosen):
            return
        sources={}
        if mode=='selected' and self.custom_source.isChecked():
            for kind in ('photo','ipad'):
                if any(k.endswith(kind) for k in chosen):
                    path=(QFileDialog.getExistingDirectory(self,'选择标注单字的 PNG 目录') if kind=='photo'
                          else QFileDialog.getOpenFileName(self,'选择平板单字清单','','JSON (*.json)')[0])
                    if not path:
                        return
                    sources[kind]=path
        sample=self.sample()
        def ready(result):
            self.preview_image=self.preview_mask=None
            self.preview_pages=[]
            self.picture.show_image(None)
            if mode=='selected':
                done,failed=result
                msg='已完成 '+ '、'.join(model_label(training.TARGETS[k]) for k in done) if done else '没有模型更新'
                if self.test_text.toPlainText()==sample:
                    self.test_text.setPlainText(self.sample())
                if failed:
                    msg+=f'  ·  {len(failed)} 项未完成'
                    QMessageBox.warning(self,'训练结果',msg+'\n\n'+training_message('\n'.join(failed)))
                self.record(msg)
                if done and self.pages.currentIndex()==1:
                    self.preview()
            else:
                self.record(result)
            if mode=='验证':
                self.open_file(profiles.current.models/'comparison.png')
        def run(progress,cancel):
            if mode=='selected':
                return training.train_selected(self.config,chosen,progress,cancel,sources=sources)
            return training.train(self.config,mode,progress,cancel)
        self.launch('准备训练  ·  '+profiles.current.name,run,ready)

    def saved(self,path):
        self.record('已导出  ·  '+path.name)
        if QMessageBox.question(self,'导出完成',f'已保存到 {path}\n打开所在文件夹？')==QMessageBox.Yes:
            os.startfile(path.parent)


    def sample(self):
        state=tools.info()
        if not state['汉字']['ready']:
            return 'Hello, Paper!\nAa Bb Cc   0123456789'
        return '山高水长，来日方长。\n把今天写成一封信。\nHello, Paper!  2026' if state['英数']['ready'] else '山高水长\n把今天写成一封信'

    def gallery_page(self,body):
        left=card(body,6,pad=17)
        head=row(left)
        self.gallery_name=label(head,'','heading',stretch=1)
        self.action(head,'换一种写法',lambda:self.preview(True),'refresh','link')
        self.action(head,'导出 A4 PDF',self.save_pdf,'file','primary')
        self.picture=Picture()
        self.picture.regionSelected.connect(self.set_source_region)
        left.addWidget(self.picture,1)
        self.gallery_hint=label(left,'','muted',True)
        bar=row(left)
        self.action(bar,'选择图片区域',self.select_background,'upload')
        self.clear_bg_btn=self.action(bar,'清除底图',self.clear_background,'refresh')
        self.action(bar,'手动标注图片',self.legacy,'pen')
        bar=row(left)
        self.page_indicator=label(bar,'','small')
        self.action(bar,'上一页',lambda:self.change_preview_page(-1),'check')
        self.action(bar,'下一页',lambda:self.change_preview_page(1),'play')
        bar.addStretch()
        self.action(bar,'保存图片',self.save_preview,'save','primary')
        right=card(body,4,gap=6,pad=17)
        content_head=row(right)
        label(content_head,'试写内容','heading',stretch=1)
        self.margin_label=label(content_head,'页边距','muted')
        self.page_margin=QSpinBox()
        self.page_margin.setRange(0,50)
        self.page_margin.setValue(12)
        self.page_margin.setSuffix(' mm')
        self.page_margin.setToolTip('设置 A4 页面四周的统一边距')
        content_head.addWidget(self.page_margin)
        self.locked.append(self.page_margin)
        self.test_text=QTextEdit()
        self.test_text.setToolTip(r'用 $…$ 插入单行公式，例如 $x^2+\frac{1}{2}$。公式可与正文混排。')
        self.test_text.setPlainText(self.sample())
        self.test_text.setMinimumHeight(98)
        self.test_text.setMaximumHeight(150)
        right.addWidget(self.test_text,1)
        self.locked.append(self.test_text)
        counts=row(right)
        self.test_count=label(counts,'','small',stretch=1)
        self.author_lines=QCheckBox('作者行模式')
        self.author_lines.setToolTip('用当前档案已复核的整句学习连续汉字的字距、相对大小和起伏。缺少样本时沿用原排版，不添加模拟连笔。')
        counts.addWidget(self.author_lines)
        self.locked.append(self.author_lines)
        self.gallery_status=label(counts,'参数自动保存','small')
        self.gallery_status.setToolTip('在本机记住排版和纸张参数，不保存试写文字或图片。')
        self.test_text.textChanged.connect(self.update_test_count)
        self.update_test_count()
        selection=QGridLayout()
        selection.setHorizontalSpacing(8)
        selection.setVerticalSpacing(3)
        right.addLayout(selection)
        self.char_controls=[]
        for column,(title,minimum,maximum,value,step) in enumerate((
                ('字号 %',20,300,100,5),('粗细 %',-200,300,0,5),
                ('字距 %',10,400,100,5),('倾斜 °',-80,80,0,1))):
            item=QLabel(title)
            item.setObjectName('small')
            selection.addWidget(item,0,column)
            control=QSpinBox()
            control.setRange(minimum,maximum)
            control.setSingleStep(step)
            control.setValue(value)
            selection.addWidget(control,1,column)
            self.char_controls.append(control)
        selection_bar=row(right)
        self.action(selection_bar,'应用到选区',self.apply_char_style,'check','link')
        self.action(selection_bar,'清除选区样式',self.clear_char_style,style='link')
        self.math_reference=None
        self.math_reference_tag=None
        self.math_ref_button=self.action(selection_bar,'公式参考图',self.pick_math_reference,style='link')
        self.math_ref_button.setToolTip('临时参考一张中英文手稿，只改变本地预览中的公式。无需标注，不保存原图，不改动档案。')
        samples=row(right)
        self.action(samples,'公式',lambda: self.test_text.setPlainText(
            r'$x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}$'+'\n'+r'$\int_0^1 x^2 dx=\frac{1}{3}$'),
            style='link',stretch=1)
        for name,value in [('中文','明月松间照\n清泉石上流'),('笔迹对照','在学习和生活中\n我认真对待每一件事'),('英文','The quick brown fox\njumps over the lazy dog'),('数字','0123456789\n1 + 2 = 3'),('混排',None)]:
            self.action(samples,name,lambda t=value:self.test_text.setPlainText(t or self.sample()),style='link',stretch=1)
        self.sliders=[]
        self.slider_counts=[]
        for name,lo,hi,val in [('字号',8,240,45),('笔画粗细',-300,400,0),('字间距',10,500,114),('行间距',0,400,120),('整行倾斜',-12,12,0),('自然起伏',0,300,150)]:
            line=row(right)
            label(line,name,'muted',stretch=1)
            count=label(line)
            self.slider_counts.append(count)
            slider=QSlider(Qt.Horizontal)
            slider.setRange(lo,hi)
            def value_changed(v,lbl=count,title=name):
                unit=' px' if title=='字号' else '°' if title=='整行倾斜' else '%'
                lbl.setText(str(v)+unit)
            slider.valueChanged.connect(value_changed)
            slider.setValue(val)
            value_changed(val)
            right.addWidget(slider)
            self.sliders.append(slider)
            self.locked.append(slider)
        bar=row(right)
        self.paper=QComboBox()
        self.paper.addItems(['米色横线纸','纯白纸','透明背景','方格纸'])
        self.paper.setCurrentIndex(1)
        bar.addWidget(self.paper,1)
        self.orientation=QComboBox()
        self.orientation.addItems(['A4 竖向','A4 横向'])
        bar.addWidget(self.orientation)
        self.locked.append(self.orientation)
        self.locked.append(self.paper)
        self.color_btn=self.action(bar,'墨色',self.choose_color)
        self.update_color()
        self.init_gallery_settings()
        self.action(right,'生成本地预览',self.preview,'pen','primary').setMinimumHeight(42)
        label(right,'AI 评估  ·  确认后上传试写图，检查字距、基线和重叠。生成预览只用本机模型。','aiNotice',True)
        self.action(right,'AI 评估当前字样',self.critique,'ai')

    def init_gallery_settings(self):
        self.gallery_path=ai.SETTINGS.with_name('handwriting-gallery.json')
        self.gallery_dirty=False
        self.gallery_timer=QTimer(self)
        self.gallery_timer.setSingleShot(True)
        self.gallery_timer.setInterval(300)
        self.gallery_timer.timeout.connect(self.save_gallery_settings)
        self.gallery_values={
            **dict(zip(('size','weight','spacing','leading','line_tilt','jitter'),self.sliders)),
            **dict(zip(('char_size','char_weight','char_spacing','char_tilt'),self.char_controls)),
            'margin_mm':self.page_margin,
        }
        try:
            data=json.loads(self.gallery_path.read_text('utf8'))
            if not isinstance(data,dict):
                raise ValueError('无效的设置格式')
        except FileNotFoundError:
            data={}
        except (OSError,ValueError) as exc:
            data={}
            self.gallery_status.setText('读取失败，已用默认值')
            self.gallery_status.setToolTip(str(exc))
        for key,control in self.gallery_values.items():
            value=data.get(key)
            if type(value) is int and control.minimum()<=value<=control.maximum():
                control.setValue(value)
        ink=data.get('ink')
        if isinstance(ink,str) and len(ink)==7 and ink.startswith('#') and QColor(ink).isValid():
            self.ink=QColor(ink).name()
            self.update_color()
        seed=data.get('seed')
        if type(seed) is int and 0<=seed<2**31:
            self.seed=seed
        self.author_lines.setChecked(data.get('author_lines') is True)
        for name,combo in (('orientation',self.orientation),('paper',self.paper)):
            index=data.get(name)
            if type(index) is int and 0<=index<combo.count():
                combo.setCurrentIndex(index)
        # Connect only after all controls have been restored.
        for control in self.gallery_values.values():
            control.valueChanged.connect(self.queue_gallery_save)
        self.orientation.currentIndexChanged.connect(self.queue_gallery_save)
        self.paper.currentIndexChanged.connect(self.queue_gallery_save)
        self.author_lines.toggled.connect(self.queue_gallery_save)

    def queue_gallery_save(self):
        self.gallery_dirty=True
        self.gallery_status.setText('正在保存参数…')
        self.gallery_timer.start()

    def save_gallery_settings(self):
        self.gallery_timer.stop()
        data={name:control.value() for name,control in self.gallery_values.items()}
        data.update(ink=self.ink,seed=self.seed,paper=self.paper.currentIndex(),
                    orientation=self.orientation.currentIndex(),author_lines=self.author_lines.isChecked())
        try:
            self.gallery_path.parent.mkdir(parents=True,exist_ok=True)
            output=QSaveFile(str(self.gallery_path))
            payload=json.dumps(data,indent=2).encode('utf8')
            if (not output.open(QIODevice.WriteOnly) or output.write(payload)!=len(payload)
                    or not output.commit()):
                raise OSError(output.errorString())
        except OSError as exc:
            self.gallery_status.setText('参数保存失败')
            self.gallery_status.setToolTip(str(exc))
            self.record('无法保存试写参数 · '+str(exc))
            return
        self.gallery_dirty=False
        self.gallery_status.setText('参数已保存')
        self.gallery_status.setToolTip('仅在本机保存试写参数 · '+str(self.gallery_path))

    def select_background(self):
        path,_=QFileDialog.getOpenFileName(self,'选择要手写的图片','','图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)')
        if not path:
            return
        try:
            with Image.open(path) as source:
                image=ImageOps.exif_transpose(source).convert('RGB')
            if image.width*image.height>32000000:
                raise ValueError('图片超过 3200 万像素，请先缩小')
            self.source_image=image
            self.source_region=None
            self.picture.selectable=True
            self.picture.setCursor(Qt.CrossCursor)
            self.picture.show_image(image)
            self.preview_image=None
            self.preview_pages=[]
            self.page_indicator.setText('拖动框选书写区域')
            self.gallery_hint.setText('在图片上拖动选择写字范围。生成时文字会自动缩放到选区。')
        except Exception as exc:
            QMessageBox.warning(self,'无法选择图片',str(exc))

    def set_source_region(self,region):
        if not self.source_image:
            return
        x0,y0,x1,y1=region
        left,top=round(x0*self.source_image.width),round(y0*self.source_image.height)
        right,bottom=round(x1*self.source_image.width),round(y1*self.source_image.height)
        if right-left<24 or bottom-top<24:
            self.source_region=None
            self.gallery_hint.setText('选区太小，请拖动选择更大的书写范围。')
            return
        self.source_region=(left,top,right,bottom)
        self.page_indicator.setText('已选图片区域')
        self.gallery_hint.setText(f'已选择 {right-left} × {bottom-top} 像素的书写区域。')

    def clear_background(self):
        self.source_image=None
        self.source_region=None
        self.picture.selectable=False
        self.picture.setCursor(Qt.ArrowCursor)
        self.picture.show_image(None)
        self.preview_image=None
        self.preview_pages=[]
        self.page_indicator.setText('')
        self.gallery_hint.setText('已清除图片底图。预览将使用 A4 纸张。')

    def apply_char_style(self):
        cursor=self.test_text.textCursor()
        if not cursor.hasSelection():
            self.gallery_hint.setText('先在试写内容中拖动选中要调整的字符。')
            return
        size,weight,space,tilt=[control.value() for control in self.char_controls]
        start,end=cursor.selectionStart(),cursor.selectionEnd()
        for position in range(start,end):
            char_cursor=QTextCursor(self.test_text.document())
            char_cursor.setPosition(position)
            char_cursor.movePosition(QTextCursor.MoveOperation.NextCharacter,QTextCursor.MoveMode.KeepAnchor)
            fmt=char_cursor.charFormat()
            fmt.setProperty(self.CHAR_SIZE,size/100)
            fmt.setProperty(self.CHAR_WEIGHT,weight/100)
            fmt.setProperty(self.CHAR_SPACE,space/100)
            fmt.setProperty(self.CHAR_TILT,tilt)
            char_cursor.setCharFormat(fmt)
        self.test_text.setTextCursor(cursor)
        self.gallery_hint.setText(f'已调整选区 {end-start} 个字符。生成预览查看效果。')

    def clear_char_style(self):
        cursor=self.test_text.textCursor()
        if not cursor.hasSelection():
            self.gallery_hint.setText('先在试写内容中拖动选中要清除样式的字符。')
            return
        start,end=cursor.selectionStart(),cursor.selectionEnd()
        for position in range(start,end):
            char_cursor=QTextCursor(self.test_text.document())
            char_cursor.setPosition(position)
            char_cursor.movePosition(QTextCursor.MoveOperation.NextCharacter,QTextCursor.MoveMode.KeepAnchor)
            fmt=char_cursor.charFormat()
            for prop in (self.CHAR_SIZE,self.CHAR_WEIGHT,self.CHAR_SPACE,self.CHAR_TILT):
                fmt.clearProperty(prop)
            char_cursor.setCharFormat(fmt)
        self.test_text.setTextCursor(cursor)
        self.gallery_hint.setText(f'已清除选区 {end-start} 个字符的局部样式。')

    def selected_char_styles(self,text):
        document=self.test_text.document()
        result=[]
        position=0
        for char in text:
            cursor=QTextCursor(document)
            cursor.setPosition(position)
            cursor.movePosition(QTextCursor.MoveOperation.NextCharacter,QTextCursor.MoveMode.KeepAnchor)
            fmt=cursor.charFormat()
            result.append({
                'size':float(fmt.property(self.CHAR_SIZE) or 1),
                'weight':float(fmt.property(self.CHAR_WEIGHT) or 0),
                'space':float(fmt.property(self.CHAR_SPACE) or 1),
                'tilt':float(fmt.property(self.CHAR_TILT) or 0),
            })
            position+=2 if ord(char)>0xffff else 1
        return result

    def update_test_count(self):
        count=len(self.test_text.toPlainText())
        self.test_count.setText(f'{count:,} / {self.MAX_TEST_CHARS:,} 字符')
        self.test_count.setStyleSheet('color:#ad3026;' if count>self.MAX_TEST_CHARS else '')

    def choose_color(self):
        color=QColorDialog.getColor(QColor(self.ink),self)
        if color.isValid():
            self.ink=color.name()
            self.update_color()
            self.queue_gallery_save()

    def update_color(self):
        self.color_btn.setText('●  '+self.ink)
        self.color_btn.setStyleSheet('color:'+self.ink+';background:#f4f6f5;')

    def a4_pixels(self,orientation):
        return (1754,1240) if orientation else (1240,1754)

    def page_margin_pixels(self,margin_mm,orientation):
        page_w,page_h=self.a4_pixels(orientation)
        return round(max(0,margin_mm)*min(page_w,page_h)/210)

    def a4_target(self,orientation,source,region,margin_mm):
        page_w,page_h=self.a4_pixels(orientation)
        margin=self.page_margin_pixels(margin_mm,orientation)
        if source is not None and region is not None:
            image_scale=min((page_w-2*margin)/source.width,(page_h-2*margin)/source.height)
            bg_size=(max(1,round(source.width*image_scale)),max(1,round(source.height*image_scale)))
            bg_origin=((page_w-bg_size[0])//2,(page_h-bg_size[1])//2)
            source_box=(
                bg_origin[0]+round(region[0]*image_scale),
                bg_origin[1]+round(region[1]*image_scale),
                bg_origin[0]+round(region[2]*image_scale),
                bg_origin[1]+round(region[3]*image_scale),
            )
            return source_box,bg_size,bg_origin
        return (margin,margin,page_w-margin,page_h-margin),None,None

    def make_a4_pages(self,mask,size,leading,paper,color,orientation,source=None,region=None,margin_mm=12):
        page=self.build_a4_page(mask,size,leading,paper,color,orientation,source,region,margin_mm)
        return [page.raster()]

    def build_a4_page(self,mask,size,leading,paper,color,orientation,source=None,region=None,margin_mm=12,scale=1):
        from handwriting.render.ink_contours import InkPage,outline
        page_w,page_h=self.a4_pixels(orientation)
        target,bg_size,bg_origin=self.a4_target(orientation,source,region,margin_mm)
        path=outline(mask,target,scale)
        page=None
        if source is not None and region is not None:
            page=Image.new('RGB',(page_w,page_h),'white')
            fitted=source.resize(bg_size,Image.Resampling.LANCZOS)
            page.paste(fitted,bg_origin)
        elif paper in (0,3):
            page=Image.new('RGB',(page_w,page_h),'#fffcf4' if paper==0 else 'white')
            draw=ImageDraw.Draw(page)
            if paper==0:
                step=max(8,round(size*123/112*leading/100))
                for y in range(target[1]%step,page_h,step):
                    draw.line((0,y,page_w,y),fill='#c7dcdf',width=2)
                draw.line((target[0]-24,0,target[0]-24,page_h),fill='#eed1c8',width=2)
            elif paper==3:
                for y in range(0,page_h,32):
                    draw.line((0,y,page_w,y),fill='#dceae4')
                for x in range(0,page_w,32):
                    draw.line((x,0,x,page_h),fill='#dceae4')
        return InkPage((page_w,page_h),path,color,page,paper==2 and page is None)

    def show_preview_page(self):
        page=self.preview_pages[self.preview_page_index]
        self.preview_image=page.raster()
        self.picture.show_image(self.preview_image,page)
        self.update_preview_source()

    def update_preview_source(self):
        if not self.preview_pages:
            return
        text=f'A4  {self.preview_page_index+1} / {len(self.preview_pages)} 页'
        if self.preview_has_math:
            if self.preview_math_source is not self.math_reference_tag:
                text+='  ·  参考已变，请重新生成'
            elif self.preview_math_source is not None:
                text+='  ·  临时参考图'
        self.page_indicator.setText(text)

    def preview_save_title(self,title):
        if self.preview_has_math and self.preview_math_source is not self.math_reference_tag:
            return title+'（当前预览仍使用上一次的公式参考）'
        return title

    def set_math_reference(self,features):
        self.math_reference=features
        # Track the displayed preview without keeping cleared features alive.
        self.math_reference_tag=object() if features is not None else None
        self.math_ref_button.setText('清除参考图' if features else '公式参考图')
        self.math_ref_button.setToolTip(
            '公式正使用临时参考图。点击清除后重新生成，恢复当前档案笔迹。' if features else
            '临时参考一张中英文手稿，只改变本地预览中的公式。无需标注，不保存原图，不改动档案。')
        if features:
            msg=f'已估计 {features.components} 处笔迹，只用于公式。请点「公式」或输入 $…$，重新生成本地预览。'
        else:
            msg='已清除临时参考，重新生成时公式会随当前档案书写。'
        self.update_preview_source()
        self.gallery_hint.setText(msg)

    def pick_math_reference(self):
        if self.math_reference is not None:
            self.set_math_reference(None)
            return
        path,_=QFileDialog.getOpenFileName(self,'选择手稿图片 · 只在本机估计公式笔迹','','图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tiff *.tif)')
        if not path:
            return
        def read(progress,check):
            from handwriting.formula import math_page
            progress('在本机分析手稿的倾斜、笔宽和字形比例')
            features=math_page.measure(math_page.decode(path))
            check()
            math_page.writer(features)
            return features
        self.launch('读取公式参考图',read,self.set_math_reference,self.gallery_hint.setText)

    def preview(self,vary=False):
        original_text=self.test_text.toPlainText()
        from handwriting.formula.ink_math import INLINE,page_reference
        temporary=self.math_reference if INLINE.search(original_text) else None
        reference_tag=self.math_reference_tag if temporary is not None else None
        formula_only=bool(INLINE.search(original_text)) and not INLINE.sub('',original_text).strip()
        if not formula_only and not any(v['ready'] for v in tools.info().values()):
            self.gallery_hint.setText('当前档案暂无模型，请先在训练页导入手写样本。')
            return
        if vary:
            self.seed+=1
            self.queue_gallery_save()
        if len(original_text)>self.MAX_TEST_CHARS:
            self.gallery_hint.setText(f'内容超过 {self.MAX_TEST_CHARS:,} 字符上限，请分段试写。')
            return
        size,weight,space,leading,line_tilt,jitter=[s.value() for s in self.sliders]
        paper=self.paper.currentIndex()
        orientation=self.orientation.currentIndex()
        margin_mm=self.page_margin.value()
        color=self.ink
        seed=self.seed
        source=self.source_image.copy() if self.source_image is not None else None
        region=self.source_region
        if source is not None and region is None:
            self.gallery_hint.setText('请先在图片上拖动框选书写区域。')
            self.picture.selectable=True
            return
        target,_,_=self.a4_target(orientation,source,region,margin_mm)
        width=max(1,(target[2]-target[0])*112//size)
        height=max(1,(target[3]-target[1])*112//size)
        char_styles=self.selected_char_styles(original_text)
        author_lines=self.author_lines.isChecked()
        profile=profiles.current
        self.gallery_hint.setText('正在调用本地模型生成字样…')
        def render_pages(p,c):
            p('调用当前笔迹模型  ·  生成笔画与排版')
            pages=[]
            for mask in tools.handwriting_pages(original_text,seed,width,height,space/100,leading/100,
                                                jitter/100,weight/100,char_styles,line_tilt):
                c()
                pages.append(self.build_a4_page(mask,size,leading,paper,color,orientation,
                                                source,region,margin_mm,scale=size/112))
            return pages
        def render(p,c):
            with page_reference(temporary):
                return render_with_lines(p,c)
        def render_with_lines(p,c):
            if not author_lines:
                return render_pages(p,c),''
            from handwriting.render import ink_lines
            import re
            if not re.search(r'[\u3400-\u9fff]{2}',original_text):
                return render_pages(p,c),'无连续汉字，沿用原排版'
            p('读取已复核的整句  ·  学习字距、字幅和起伏')
            model,skipped=ink_lines.fit(profile,c)
            for reason in skipped:
                p('跳过整句  ·  '+reason)
            if model:
                note=f'作者行模式 · {len(model.rows)} 句 · 跨字连笔标注 {model.joins}/{model.boundaries}'
            else:
                note='暂无可用整句，沿用原排版。请在平板录入中复核整句'
            if skipped:
                note+=f' · 跳过 {len(skipped)} 句'
            p(note)
            with ink_lines.use(model):
                return render_pages(p,c),note
        def display(result):
            pages,note=result
            self.preview_pages=pages
            self.preview_page_index=0
            self.preview_orientation=orientation
            self.preview_has_math=bool(INLINE.search(original_text))
            self.preview_math_source=reference_tag
            self.picture.selectable=False
            self.picture.setCursor(Qt.ArrowCursor)
            self.show_preview_page()
            self.update_r4_device()
            direction='竖向' if orientation==0 else '横向'
            self.gallery_hint.setText(f'A4 {direction}预览   ·   {len(original_text)} 个字符   ·   共 {len(pages)} 页   ·   按住左键拖动可放大查看笔画')
            if temporary is not None:
                self.gallery_hint.setText(self.gallery_hint.text()+'  ·  公式使用临时参考图')
            if note:
                self.gallery_hint.setText(self.gallery_hint.text()+'\n'+note)
            self.record('试写完成')
        self.launch('加载笔迹',render,display,self.gallery_hint.setText)

    def change_preview_page(self,delta):
        if not self.preview_pages:
            return
        self.preview_page_index=max(0,min(len(self.preview_pages)-1,self.preview_page_index+delta))
        self.show_preview_page()

    def save_preview(self):
        if self.preview_image is None:
            QMessageBox.information(self,'预览','请先生成预览')
            return
        try:
            dest,_=QFileDialog.getSaveFileName(self,self.preview_save_title('保存当前预览'),str(tools.destination('试写','png')),'PNG 图片 (*.png)')
            if dest:
                self.preview_pages[self.preview_page_index].save_png(dest)
                self.record('预览已保存  ·  '+Path(dest).name)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,'无法保存预览',str(exc))

    def save_pdf(self):
        if not self.preview_pages:
            QMessageBox.information(self,'A4 PDF','请先生成预览')
            return
        dest,_=QFileDialog.getSaveFileName(self,self.preview_save_title('导出 A4 PDF'),str(tools.destination('试写','pdf')),'PDF 文件 (*.pdf)')
        if not dest:
            return
        if not dest.lower().endswith('.pdf'):
            dest+='.pdf'
        try:
            from reportlab.lib.pagesizes import A4,landscape
            from reportlab.pdfgen import canvas
            page_size=landscape(A4) if self.preview_orientation else A4
            document=canvas.Canvas(dest,pagesize=page_size)
            for page in self.preview_pages:
                page.draw_pdf(document,page_size)
                document.showPage()
            document.save()
            self.record(f'已导出 A4 PDF  ·  {len(self.preview_pages)} 页  ·  {Path(dest).name}')
        except Exception as exc:
            QMessageBox.warning(self,'无法导出 A4 PDF',str(exc))

    def critique(self):
        if not self.ready() or not self.preview_image:
            return
        if QMessageBox.question(self,'AI 评估','将当前试写预览发送到已配置端点进行排版检查？')!=QMessageBox.Yes:
            return
        def job(p,c):
            p('AI 正在检查字距、基线和字迹清晰度')
            im=self.preview_image
            if im.mode=='RGBA':
                bg=Image.new('RGB',im.size,'white')
                bg.paste(im,mask=im.getchannel('A'))
                im=bg
            return ai.ask(self.config,[ai.message('仅检查试写图的字距、基线、断笔和重叠。用中文给出80字内的具体调节建议，不猜测与原作相似度。',[im])],1536)
        def done(s):
            self.gallery_hint.setText(s[:220])
            self.record('AI 检查完成')
        self.launch('检查预览',job,done)

    def agent_page(self,body):
        left=card(body,7,pad=17,gap=10)
        header=row(left)
        label(header,'手写助手','heading',stretch=1)
        self.action(header,'清空对话',self.clear_chat,style='link')
        self.chat_notice=label(left,'','aiNotice',True)
        self.chat=QTextBrowser()
        self.chat.setStyleSheet('border:0;background:#ffffff;padding:6px;')
        self.chat.setOpenLinks(False)
        self.chat.anchorClicked.connect(self.open_output)
        left.addWidget(self.chat,1)
        self.tool_state=label(left,'','muted',True)
        self.tool_state.setStyleSheet('background:#eff7f4;padding:8px 10px;border-radius:8px;color:#186d60;')
        self.files_text=label(left,'','small',True)
        label(left,'给 AI 一个字号参照，例如“字高约为旁边正文的 90%”或“占横线行距的 70%”。','muted',True)
        self.request=QPlainTextEdit()
        self.request.setPlaceholderText('例如：把附件中的短文写进横线纸，使用蓝黑墨水，导出 PDF。')
        self.request.setFixedHeight(100)
        self.locked.append(self.request)
        left.addWidget(self.request)
        shortcut=QShortcut(QKeySequence('Ctrl+Return'),self.request)
        shortcut.activated.connect(self.send)
        bar=row(left)
        self.action(bar,'添加附件',self.attach,'attach')
        self.action(bar,'移除全部',self.clear_files,style='link')
        bar.addStretch()
        self.action(bar,'发送给 AI',self.send,'send','primary')
        label(left,'Ctrl + Enter 发送给 AI  ·  AI 按需读取文件并排版，作品另存到工作目录。','small',True)
        right=card(body,4,pad=18,gap=7)
        label(right,'书写偏好','heading')
        label(right,'可多选，选中的提示会附加到每次请求。','muted',True)
        self.presets={}
        for title,desc in tools.PRESETS.items():
            b=button(right,title,None,style='preset')
            b.setCheckable(True)
            b.setToolTip(desc)
            b.toggled.connect(lambda checked,t=title:self.preset_changed(t,checked))
            self.presets[title]=b
            self.locked.append(b)
        self.preset_help=label(right,tools.PRESETS['原图融合'],'muted',True)
        right.addStretch()
        button(right,'查看内置工具',self.tool_help,'log','link')
        self.clear_chat()

    def tool_help(self):
        QMessageBox.information(self,'内置工具','列目录  ·  查看指定目录中的名称\n读取文件  ·  图片、PDF、文本、DOCX\n查看模型  ·  查询当前档案的可用笔迹\n定位横线  ·  标记横线并核对印刷序号\n逐空填写  ·  依纸面弧度、倾角与明暗落笔\n手写排版  ·  在白纸或原图上分块填写\n视觉复核  ·  将草稿返回给 AI 检查\n导出作品  ·  PNG、JPG、多页 PDF 或 TXT\n\n权限范围见 AI 设置底部。只在工作目录新建作品。')

    def preset_changed(self,title,checked):
        self.presets[title].setText(('✓   ' if checked else '')+title)
        self.preset_help.setText(tools.PRESETS[title])

    def bubble(self,who,text):
        content=html.escape(str(text)).replace('\n','<br>')
        self.chat.append(f'<p style="color:#157569;font-weight:bold">{who}</p><p style="color:#24433f">{content}</p>')
        self.chat.moveCursor(QTextCursor.End)

    def clear_files(self):
        self.paths=[]
        self.files_text.setText('可添加图片、PDF、TXT、MD 或 DOCX')
        self.files_text.setToolTip('')

    def clear_chat(self):
        self.clear_files()
        self.request.clear()
        self.history=[]
        self.outputs=[]
        self.tool_state.setText('可用工具  ·  列目录、读文件、查看模型、手写排版、视觉复核、导出文件')
        self.chat.clear()
        self.bubble('纸上助手','告诉我想写什么、写在哪里，以及需要的文件格式。\n\n你可以上传一张纸的照片，或让我在空白纸上书写。')
        for b in self.presets.values():
            b.setChecked(False)

    def attach(self):
        paths,_=QFileDialog.getOpenFileNames(self,'添加附件','','图片与文档 (*.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp *.pdf *.txt *.md *.docx)')
        self.paths=list(dict.fromkeys(self.paths+list(map(Path,paths))))
        if self.paths:
            names='、'.join(p.name for p in self.paths)
            self.files_text.setText(f'已选 {len(self.paths)} 个附件  ·  '+names[:80])
            self.files_text.setToolTip(names)

    def open_output(self,url):
        if url.scheme()=='result' and url.path().isdigit():
            index=int(url.path())
            if index<len(self.outputs):
                self.open_file(self.outputs[index])

    def ready(self):
        if not self.config.vision or not self.config.key:
            self.select(3)
            self.config_status.setText('请先通过视觉验证并保存。')
            return False
        return True

    def send(self):
        if self.running or not self.ready():
            return
        text=self.request.toPlainText().strip()
        if not text:
            self.request.setFocus()
            return
        selected=[k for k,b in self.presets.items() if b.isChecked()]
        prompt=text+'\n'+'\n'.join(tools.PRESETS[k] for k in selected)
        paths=self.paths.copy()
        summary='\n'.join(filter(None,[text,'  ·  '.join(selected),'、'.join(p.name for p in paths)]))
        self.bubble('我',summary)
        self.request.clear()
        scope=self.task_access()
        def execute(p,c):
            return tools.agent(self.config,prompt,paths,self.history,p,c,access=scope)
        def done(result):
            answer,outputs,plans=result
            self.history.extend([ai.message(prompt),{'role':'assistant','content':answer+
                '\n之前使用的排版参数：'+str(plans[-1:])[:8000]}])
            self.bubble('纸上助手',answer)
            for path in outputs:
                if path.suffix in ('.png','.jpg','.pdf'):
                    try:
                        im,_=tools.page_image(path)
                        im.thumbnail((min(450,max(200,self.chat.width()-60)),265))
                        name='thumb:'+str(len(self.outputs))
                        self.chat.document().addResource(QTextDocument.ImageResource,QUrl(name),pixmap(im).toImage())
                        self.chat.append(f'<a href="result:{len(self.outputs)}"><img src="{name}"></a>')
                    except Exception:
                        self.record('预览未加载，可点击文件名查看')
                self.chat.append(f'<a href="result:{len(self.outputs)}">打开 {html.escape(path.name)}</a>')
                self.outputs.append(path)
            self.record('已完成  ·  '+str(len(outputs))+' 个新文件')
        def fail(msg):
            self.request.setPlainText(text)
            self.bubble('任务提示',msg)
        self.launch('AI 正在理解需求',execute,done,fail)


    def settings_page(self,stack):
        stack.setSpacing(12)
        body=row(stack,16)
        left=card(body,6,pad=16,gap=5)
        label(left,'视觉模型连接','heading')
        label(left,'使用 OpenAI 兼容的 Chat Completions 接口。','muted',True)
        label(left,'服务端点')
        self.endpoint=QLineEdit()
        self.endpoint.setPlaceholderText('https://example.com/v1')
        left.addWidget(self.endpoint)
        label(left,'API Key')
        bar=row(left)
        self.key=QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setMaxLength(2048)
        bar.addWidget(self.key,1)
        self.action(bar,'清除',self.remove_key,style='link')
        label(left,'模型名称  /  服务商提供的模型 ID')
        self.model=QLineEdit()
        left.addWidget(self.model)
        label(left,'上下文窗口  ·  tokens')
        self.context=QSpinBox()
        self.context.setRange(4096,4000000)
        self.context.setSingleStep(1000)
        left.addWidget(self.context)
        self.assist=QCheckBox('在图片导入、训练与模型导出时启用 AI 辅助')
        left.addWidget(self.assist)
        self.locked.extend([self.assist,self.model,self.key,self.endpoint,self.context])
        label(left,'发送整页、笔记分块及单字图做多轮识别和复核，可能产生费用。训练建议和生成说明只发送统计与指标。关闭后仍可单独调用 AI 评估和对话。','muted',True)
        self.config_status=label(left,'','muted',True)
        left.addStretch()
        label(left,'AI 视觉验证  ·  发送随机数字图片，检查模型能否读图。不会上传个人笔迹。','aiNotice',True)
        bar=row(left)
        self.action(bar,'保存设置',self.save_config,'save')
        self.action(bar,'验证视觉并保存',self.test_config,'eye','primary',1)
        right=card(body,4,gap=6,pad=16)
        label(right,'推荐 AI 型号','heading')
        label(right,'以下为候选名称。请按服务商实际提供的 ID 填写，并验证图片理解能力。','muted',True)
        grid=QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        right.addLayout(grid)
        from PySide6.QtWidgets import QLabel
        for i,name in enumerate(RECOMMENDED):
            tag=QLabel(name)
            tag.setTextInteractionFlags(Qt.TextSelectableByMouse)
            tag.setStyleSheet('font-family:"Segoe UI";font-size:13px;color:#215b50;background:#edf6f2;border-radius:6px;padding:4px 7px;')
            grid.addWidget(tag,i//2,i%2)
        right.addSpacing(3)
        label(right,'字号参考','heading')
        label(right,'告诉 AI 参照哪一行、哪个字和比例。例如“参照题目正文，答案字高取九成，随纸张透视变化”。','muted',True)
        label(right,'数据与权限','heading')
        for title,desc in [
            ('密钥保存','按 Windows 账户加密，更换端点须重新填写。'),
            ('工具范围','只在工作目录新建作品。读取权限见下方。')]:
            label(right,title+'  ·  '+desc,'muted',True)
        right.addStretch()
        self.action(right,'重新载入已保存的设置',self.load_config,'refresh','link')
        self.scope_panel(stack)

    def notice(self,widget,enabled,on,off):
        widget.setText(on if enabled else off)
        widget.setObjectName('aiNotice' if enabled else 'offline')
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def open_folder(self):
        try:
            os.startfile(tools.folder())
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,'无法打开工作目录',str(exc))

    def scope_panel(self,stack):
        box=card(stack,pad=14,gap=6)
        self.scope_frame=box.parentWidget()
        bar=row(box)
        label(bar,'AI 文件沙箱','heading')
        self.scope_badge=label(bar,'','tag')
        bar.addStretch()
        self.action(bar,'恢复默认目录',self.reset_workspace,style='link')
        self.action(bar,'选择工作目录',self.choose_workspace,'folder')
        self.model_dir=label(box,'','muted')
        self.work_dir=label(box,'','muted')
        for item in (self.model_dir,self.work_dir):
            item.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
            item.setTextInteractionFlags(Qt.TextSelectableByMouse)
        footer=row(box)
        self.scope_detail=label(footer,'','muted',True,1)
        self.full_button=self.action(footer,'开启完全访问权限',self.toggle_access,style='danger')

    def show_permissions(self):
        self.select(3)
        scroll=self.pages.currentWidget()
        QTimer.singleShot(0,lambda:scroll.ensureWidgetVisible(self.full_button,20,20))

    def show_scope(self):
        full=self.full_access
        mode=access.FULL if full else access.WORKSPACE
        warn='color:#9b251d;background:#ffdfd7;font-weight:700;border:1px solid #dc7566;border-radius:9px;padding:7px;'
        for item in (self.mode_indicator,self.scope_badge):
            item.setText(mode)
            item.setStyleSheet(warn if full else '')
        self.model_dir.setText('模型目录  ·  '+str(profiles.current.models))
        self.work_dir.setText('工作目录  ·  '+str(access.workdir()))
        for item in (self.model_dir,self.work_dir):
            item.setToolTip(item.text())
        self.full_button.setText('恢复工作区内权限' if full else '开启完全访问权限')
        self.scope_detail.setText('高风险：AI 可免确认浏览和读取本机磁盘文件，内容可能发送给服务商。仅本窗口有效。'
                                  if full else '工作区内可列目录和读取文件。外部访问逐项询问，仅本次任务有效。作品仅在工作目录新建。')
        self.scope_detail.setStyleSheet('color:#ab3026;font-weight:600;' if full else '')
        self.chat_notice.setText(('完全访问权限  ·  AI 可免确认读取本机磁盘文件。' if full else
            'AI 助手  ·  AI 可读取工作区，区外需确认。')+
            '请求、近期对话、文件名、所读内容和草稿会按需发给 AI，用于理解需求、调用本地笔迹模型排版、复核和导出。')
        self.chat_notice.setStyleSheet(warn if full else '')
        self.mode_indicator.setToolTip('查看 AI 设置中的文件沙箱')

    def choose_workspace(self):
        selected=QFileDialog.getExistingDirectory(self,'选择本档案的 AI 工作目录',str(access.workdir()))
        if not selected:
            return
        try:
            path=access.choose_work(selected)
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,'无法选择目录',str(exc))
            return
        if path==access.workdir():
            return
        if not self.access_dialog('将此文件夹设为工作目录？',
                'AI 可直接浏览和读取该目录及其子目录，文件内容可能发送至服务商。作品也会保存到这里。切换目录会清除当前对话和附件。',
                str(path),'使用此目录'):
            return
        self.set_workspace(path)

    def reset_workspace(self):
        if profiles.current.work and self.access_dialog('恢复本档案的默认工作目录？',
                '将清空当前对话和附件并恢复工作区内权限。原目录中的文件会保留。',
                str(access.default_work(profiles.current)),'恢复默认目录'):
            self.set_workspace(None)

    def set_workspace(self,path):
        if self.running or profiles.current.work==path:
            return
        try:
            profiles.activate(profiles.registry.set_workdir(profiles.current.id,path))
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,'无法保存工作目录',str(exc))
            return
        self.full_access=False
        self.clear_chat()
        self.show_scope()
        self.record('工作目录已更新，当前为工作区内权限')

    def access_dialog(self,title,description,detail,accept,high=False):
        dialog=QDialog(self)
        dialog.setWindowTitle('AI 文件访问确认')
        dialog.setMinimumWidth(540)
        dialog.setMaximumWidth(670)
        stack=layout(dialog,pad=22,gap=14)
        warning=label(stack,title,'heading',True)
        warning.setStyleSheet('background:#a2241c;color:white;padding:16px;font-size:19px;font-weight:bold;border-radius:10px;'
                              if high else 'color:#9a451b;background:#fff0d8;padding:14px;border-radius:10px;')
        label(stack,description,'',True)
        if len(detail)>160:
            details=QPlainTextEdit()
            details.setReadOnly(True)
            details.setPlainText(detail)
            details.setFixedHeight(122)
            stack.addWidget(details)
        else:
            details=label(stack,detail,'',True)
            details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        details.setStyleSheet('background:white;border:1px solid #d6dedb;padding:12px;border-radius:8px;')
        label(stack,'当前档案  ·  '+profiles.current.name+'\nAI 端点  ·  '+self.config.endpoint,'muted',True)
        check=None
        if high:
            check=QCheckBox('我已了解风险，允许 AI 在本窗口免确认读取磁盘文件')
            stack.addWidget(check)
        buttons=row(stack)
        buttons.addStretch()
        deny=button(buttons,'取消' if high else '拒绝',dialog.reject)
        allow=button(buttons,accept,dialog.accept,style='danger' if high else 'primary')
        deny.setDefault(True)
        deny.setFocus()
        allow.setAutoDefault(False)
        if check:
            allow.setEnabled(False)
            check.toggled.connect(allow.setEnabled)
        ok=dialog.exec()==QDialog.Accepted and (check is None or check.isChecked())
        dialog.deleteLater()
        return ok

    def toggle_access(self):
        if self.running:
            return
        if not self.full_access and not self.access_dialog(
                '高风险警告  ·  开启完全访问权限？',
                '开启后，AI 可以不经询问浏览目录、读取当前 Windows 账户有权访问的本机文件，包括私人照片、其他档案和机密文档。文件内容可能发送至下方的远程 AI 服务。',
                '恶意文档可能诱导 AI 读取无关文件。已发送的数据无法撤回。仅当前窗口有效，切换档案、工作目录或连接后自动恢复工作区内权限。应用密钥目录仍受保护。AI 无权删除、覆盖文件或执行程序。',
                '确认开启完全访问权限',True):
            return
        self.full_access=not self.full_access
        if not self.full_access:
            self.history=[]
        self.show_scope()
        self.record('已开启完全访问权限，请留意磁盘数据风险' if self.full_access else '已恢复工作区内权限，并清除 AI 上下文')

    def task_access(self):
        return access.Access(full=self.full_access,prompt=self.request_path)

    def request_path(self,path,operation):
        self.check_stop()
        event=threading.Event()
        req={'path':path,'operation':operation,'allow':False,'event':event}
        self.events.permission.emit(req)
        while not event.wait(.2):
            self.check_stop()
        self.check_stop()
        return req['allow']

    def confirm_path(self,req):
        try:
            if self.stop_event.is_set() or not self.running:
                return
            op=req['operation']
            self.record('正在等待工作区外访问授权  ·  '+op)
            req['allow']=self.access_dialog('AI 请求访问工作区外的'+('目录' if op=='列出目录' else '文件'),
                '操作：'+op+'。'+('目录内的名称可能发送到端点。读取其中的文件仍会单独询问。' if op=='列出目录'
                else '文件名和内容可能发送至 AI 端点。')+'本次决定仅对当前任务的此项操作和路径生效。',
                str(req['path']),'仅本次任务允许')
            self.record(('已允许' if req['allow'] else '已拒绝')+'  ·  '+op+'  ·  '+req['path'].name)
        finally:
            req['event'].set()

    def load_config(self):
        c=self.config
        self.endpoint.setText(c.endpoint)
        self.key.clear()
        self.key.setPlaceholderText('已加密保存 · 留空沿用当前密钥' if c.key else '输入 API Key')
        self.model.setText(c.model)
        self.context.setValue(c.context)
        self.assist.setChecked(c.assist)
        self.config_status.setText('视觉验证已通过' if c.vision else '尚未验证图片理解能力')

    def draft(self):
        endpoint=self.endpoint.text().strip().rstrip('/')
        typed=self.key.text().strip()
        if endpoint!=self.config.endpoint and not typed and self.config.key:
            raise ValueError('端点已更改，请为新地址重新填写密钥')
        key=typed or self.config.key
        model=self.model.text().strip()
        verified=(endpoint,model,key)==(self.config.endpoint,self.config.model,self.config.key) and self.config.vision
        c=ai.Config(endpoint,model,self.context.value(),key,verified,self.assist.isChecked())
        c.url()
        if not c.model:
            raise ValueError('请输入模型名称')
        return c

    def commit_config(self,c):
        try:
            c.save()
        except Exception as exc:
            self.config_status.setText('保存失败，'+str(exc))
            return
        if (c.endpoint,c.model,c.key)!=(self.config.endpoint,self.config.model,self.config.key):
            self.full_access=False
            self.clear_chat()
        self.config=c
        self.load_config()
        self.refresh()
        self.record('AI 设置已保存')

    def save_config(self):
        try:
            c=self.draft()
            if c.assist and not c.vision:
                raise ValueError('请点击「验证视觉并保存」后开启 AI 辅助')
            self.commit_config(c)
        except ValueError as exc:
            self.config_status.setText(str(exc))

    def test_config(self):
        try:
            c=self.draft()
        except ValueError as exc:
            self.config_status.setText(str(exc))
            return
        self.config_status.setText('正在测试随机数字图片…')
        def done(s):
            self.commit_config(replace(c,vision=True))
            self.record(s)
        self.launch('正在验证图片理解能力',lambda p,k:ai.vision_test(c),done,self.config_status.setText)

    def remove_key(self):
        if QMessageBox.question(self,'清除密钥','从本机配置中移除密钥并关闭 AI 辅助？')==QMessageBox.Yes:
            self.commit_config(replace(self.config,key='',vision=False,assist=False))


def run():
    app=QApplication.instance() or QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    window=Studio()
    window.show()
    return app.exec()


if __name__=='__main__':
    sys.exit(run())
