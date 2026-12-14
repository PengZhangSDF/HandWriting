# SPDX-License-Identifier: AGPL-3.0-only
"""纸上 · 多人手写工作室"""
from datetime import datetime
import html
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from dataclasses import replace

from PIL import Image,ImageDraw,ImageOps,ImageColor
from PySide6.QtCore import Qt,Signal,QObject,QTimer,QSize,QUrl
from PySide6.QtGui import QFont,QTextCursor,QKeySequence,QShortcut,QTextDocument
from PySide6.QtWidgets import (QApplication,QWidget,QMainWindow,QFrame,QStackedWidget,
    QComboBox,QLineEdit,QTextBrowser,QPlainTextEdit,QSlider,QProgressBar,QScrollArea,QGridLayout,
    QInputDialog,QMessageBox,QFileDialog,QDialog,QCheckBox,QSpinBox,QColorDialog,QSizePolicy)
import profiles
import ink_ai as ai
import ink_access as access
import ink_tools as tools
import ink_training as training
import sheets,code_sheet
from ink_widgets import (layout,label,row,button,card,icon,STYLE,Landscape,Drop,Picture,ReviewDialog,pixmap)


class Events(QObject):
    permission=Signal(object)
    progress=Signal(str)
    finished=Signal(object,object)


class Stopped(Exception):
    pass


TITLES=[
    ('训练笔迹','导入书写样本，训练属于你的笔迹模型。','train'),
    ('展示与测试','试写一段文字，调整笔触、间距和纸张。','view'),
    ('运用字体','描述需求，交给 AI 读取资料、排版和导出。','ai'),
    ('AI 设置','连接支持图片理解的 OpenAI 兼容模型。','settings')]

RECOMMENDED=[
    'GPT-6 Astra', 'GPT-6.1 Terra', 'GPT-6.2 Sol', 'GPT-6.2 Astra', 'GPT-6.3 Astra',
    'Gemini 4 Argon', 'Gemini 4 Carbon', 'Gemini 4 Neon', 'Gemini 4 Hydrogen',
    'Claude Opus 5.5', 'Claude Fable 5.2', 'Qwen4 Max', 'Qwen3.8 Max',
    'Kimi K3.1 Pro', 'DeepSeek V4.1 Flash', 'GLM-5.4', 'MiniMax M3.1 Flash']


class Studio(QMainWindow):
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
        self.preview_mask=None
        self.ink='#233d52'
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
        rail=card(shell,kind='rail',pad=17,gap=9)
        rail.parentWidget().setFixedWidth(198)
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
        for build in (self.train_page,self.gallery_page,self.agent_page,self.settings_page):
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
        self.stop=button(status,'停止',self.cancel,'stop','link')
        self.stop.hide()
        button(status,'任务记录',self.show_log,'log','link')
        self.load_config()
        self.refresh()
        self.select(0)
        self.record(self.config_error or '已就绪  ·  个人模型在本机运行')

    def select(self,index):
        for i,b in enumerate(self.nav):
            b.setChecked(i==index)
        self.heading.setText(TITLES[index][0])
        self.subtitle.setText(TITLES[index][1])
        self.pages.setCurrentIndex(index)
        if index==1 and not self.running and self.preview_image is None:
            self.preview()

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
            event.accept()

    def refresh(self):
        p=profiles.current
        self.setWindowTitle('纸上 · 手写工作室   /   '+p.name)
        self.writer.clear()
        for key,name in profiles.registry.read()['names'].items():
            self.writer.addItem(name,key)
        self.writer.setCurrentIndex(self.writer.findData(p.id))
        self.writer.setToolTip(p.name)
        inv=training.inventory()
        ready=tools.info()
        trained=[k for k,v in ready.items() if v['ready']]
        self.model_state.setText('、'.join(trained)+'已训练' if trained else '等待首次训练')
        self.banner_name.setText(p.name[:17])
        self.banner_name.setToolTip(p.name)
        self.banner_desc.setText(f"汉字 {sum(inv['counts'][:5])} 个   ·   英数符号 {inv['latin_samples']} 个   ·   笔记 {inv['notes']+inv['extra']} 个")
        self.gallery_name.setText(p.name[:16]+'  /  '+self.model_state.text())
        self.progress.setValue(sum(inv['counts']))
        self.total.setText(str(sum(inv['counts']))+' / 600')
        for i,(count,(symbol,num)) in enumerate(zip(inv['counts'],self.indicators)):
            symbol.setText('✓' if count>=100 else str(i+1))
            symbol.setStyleSheet('background:#e2f4ed;color:#157865;border-radius:12px;font-weight:600;' if count>=100 else 'background:#edf1f0;color:#7a918d;border-radius:12px;')
            num.setText(f'{count} / 100')
        self.missing.setText(('英数缺少 '+inv['missing'][:40]) if inv['missing'] and inv['latin_samples'] else '按已覆盖字符统计，重复写法不重复计数。')
        self.missing.setToolTip(inv['missing'])
        self.online.setText('AI 已验证' if self.config.vision else '配置 AI')
        assisted=self.config.assist
        self.train_button.setText('开始训练 · AI 建议参数' if assisted else '开始本地训练')
        self.export_button.setText('导出模型 · AI 写说明' if assisted else '本地导出模型')
        self.notice(self.assist_state,assisted,'AI 识图  ·  将整页图片发送给 AI，检查错格、定位笔记行并识别文字。',
                    '本地切分  ·  图片不上传。可在 AI 设置开启笔记识别。')
        self.notice(self.train_notice,assisted,'AI 辅助训练  ·  发送样本统计和指标，用于建议参数和解读结果。训练由本地 GPU 执行。',
                    '本地训练  ·  由本机 GPU 执行，不发送训练数据。')
        self.notice(self.export_notice,assisted,'AI 辅助导出  ·  发送指标生成说明，权重在本机打包。',
                    '本地导出  ·  打包权重、指标和说明，不调用 AI。')
        self.show_scope()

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
        self.full_access=False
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
        left=layout(gap=15)
        body.addLayout(left,6)
        hero=Landscape()
        hero.setMinimumHeight(143)
        hero.setMaximumHeight(193)
        left.addWidget(hero,2)
        box=layout(hero,pad=21,gap=6)
        box.addStretch()
        self.model_state=label(box,'','muted')
        self.banner_name=label(box,'','title')
        self.banner_desc=label(box,'','muted')
        box.addStretch()
        uploads=card(left,3,pad=18,gap=10)
        head=row(uploads)
        label(head,'导入训练图片','heading',stretch=1)
        self.action(head,'手动框选笔记',lambda:self.legacy(True),'pen','link')
        self.assist_state=label(uploads,'','aiNotice',True)
        self.drop=Drop()
        uploads.addWidget(self.drop,1)
        self.drop.clicked.connect(self.pick_images)
        self.drop.dropped.connect(self.enqueue)
        self.locked.append(self.drop)
        links=row(uploads,gap=6)
        for name,path in [('汉字表 · 5 页',sheets.PDF),('英数表 · 1 页',code_sheet.PDF),('补写纸',sheets.LATIN_PDF)]:
            button(links,name,lambda p=path:self.open_file(p),'file',stretch=1)
        log=card(left,1,pad=15,gap=5)
        head=row(log)
        label(head,'运行进度','heading',stretch=1)
        button(head,'查看记录',self.show_log,'log','link')
        self.live=QPlainTextEdit()
        self.live.setReadOnly(True)
        self.live.setMinimumHeight(60)
        self.live.setMaximumHeight(110)
        self.live.setStyleSheet('border:0;background:white;color:#506c66;font-size:12px;padding:2px;')
        log.addWidget(self.live,1)
        right=card(body,4,gap=8,pad=18)
        head=row(right)
        label(head,'样本覆盖','heading',stretch=1)
        self.total=label(head,'','tag')
        self.progress=QProgressBar()
        self.progress.setRange(0,600)
        self.progress.setTextVisible(False)
        right.addWidget(self.progress)
        self.indicators=[]
        for i in range(6):
            bar=row(right)
            symbol=label(bar)
            symbol.setFixedSize(24,24)
            symbol.setAlignment(Qt.AlignCenter)
            label(bar,'汉字采集表  '+str(i+1).zfill(2) if i<5 else '英文、数字与符号',stretch=1)
            num=label(bar,'','muted')
            self.indicators.append((symbol,num))
        self.missing=label(right,'','small',True)
        right.addStretch()
        rule=QFrame()
        rule.setFixedHeight(1)
        rule.setObjectName('rule')
        right.addWidget(rule)
        label(right,'训练与导出','heading')
        self.mode=QComboBox()
        self.mode.addItems(['更新全部模型','只训练英文、数字与符号','留出 50 个汉字验证'])
        right.addWidget(self.mode)
        self.locked.append(self.mode)
        self.train_notice=label(right,'','aiNotice',True)
        self.train_button=self.action(right,'开始训练',self.start_training,'play','primary')
        self.train_button.setMinimumHeight(42)
        self.export_notice=label(right,'','aiNotice',True)
        bar=row(right)
        self.export_button=self.action(bar,'导出模型',lambda:self.launch('准备导出模型',lambda p,c:training.export_model(self.config,p,c),self.saved),'save',stretch=1)
        button(bar,'验证对比',lambda:self.open_file(profiles.current.models/'comparison.png'),'eye')

    def open_file(self,path):
        if path in (sheets.PDF,sheets.LATIN_PDF,code_sheet.PDF):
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

    def next_image(self):
        if not self.training_queue:
            self.record('本批图片核对完毕')
            return
        path=Path(self.training_queue.pop(0))
        def review(batch):
            self.record('已切分，等待核对  ·  '+path.name)
            dialog=ReviewDialog(self,batch,path.name)
            if dialog.exec():
                try:
                    training.approve(batch,dialog.selected())
                    self.record(f'已保存 {len(dialog.selected())} 个样本  ·  '+path.name)
                    self.refresh()
                except Exception as exc:
                    QMessageBox.warning(self,'导入失败',str(exc))
            dialog.deleteLater()
            self.next_image()
        scope=self.task_access()
        self.launch('读取 '+path.name,lambda p,c:training.analyse(path,self.config,p,c,access=scope),review)

    def start_training(self):
        mode=['全部','英数','验证'][self.mode.currentIndex()]
        def ready(msg):
            self.record(msg)
            self.preview_image=self.preview_mask=None
            self.picture.show_image(None)
            if mode=='验证':
                self.open_file(profiles.current.models/'comparison.png')
        self.launch('准备训练  ·  '+profiles.current.name,lambda p,c:training.train(self.config,mode,p,c),ready)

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
        self.picture=Picture()
        left.addWidget(self.picture,1)
        self.gallery_hint=label(left,'','muted',True)
        bar=row(left)
        self.action(bar,'手动标注图片',self.legacy,'pen')
        bar.addStretch()
        self.action(bar,'保存图片',self.save_preview,'save','primary')
        right=card(body,4,gap=6,pad=17)
        label(right,'试写内容','heading')
        self.test_text=QPlainTextEdit(self.sample())
        self.test_text.setMinimumHeight(88)
        self.test_text.setMaximumHeight(136)
        right.addWidget(self.test_text,1)
        self.locked.append(self.test_text)
        samples=row(right)
        for name,value in [('中文','明月松间照\n清泉石上流'),('英文','The quick brown fox\njumps over the lazy dog'),('数字','0123456789\n1 + 2 = 3'),('混排',None)]:
            self.action(samples,name,lambda t=value:self.test_text.setPlainText(t or self.sample()),style='link',stretch=1)
        self.sliders=[]
        for name,lo,hi,val in [('字号',24,120,70),('笔画粗细',-70,100,0),('字间距',40,300,100),('行间距',85,210,120),('自然起伏',0,200,100)]:
            line=row(right)
            label(line,name,'muted',stretch=1)
            count=label(line)
            slider=QSlider(Qt.Horizontal)
            slider.setRange(lo,hi)
            def value_changed(v,lbl=count,title=name):
                lbl.setText(str(v)+(' px' if title=='字号' else '%'))
            slider.valueChanged.connect(value_changed)
            slider.setValue(val)
            value_changed(val)
            right.addWidget(slider)
            self.sliders.append(slider)
            self.locked.append(slider)
        bar=row(right)
        self.paper=QComboBox()
        self.paper.addItems(['米色横线纸','纯白纸','透明背景','方格纸'])
        bar.addWidget(self.paper,1)
        self.locked.append(self.paper)
        self.color_btn=self.action(bar,'墨色',self.choose_color)
        self.update_color()
        self.action(right,'生成本地预览',self.preview,'pen','primary').setMinimumHeight(42)
        label(right,'AI 评估  ·  确认后上传试写图，检查字距、基线和重叠。生成预览只用本机模型。','aiNotice',True)
        self.action(right,'AI 评估当前字样',self.critique,'ai')

    def choose_color(self):
        from PySide6.QtGui import QColor
        color=QColorDialog.getColor(QColor(self.ink),self)
        if color.isValid():
            self.ink=color.name()
            self.update_color()

    def update_color(self):
        self.color_btn.setText('●  '+self.ink)
        self.color_btn.setStyleSheet('color:'+self.ink+';background:#f4f6f5;')

    def preview(self,vary=False):
        if not any(v['ready'] for v in tools.info().values()):
            self.gallery_hint.setText('当前档案暂无模型，请先在训练页导入手写样本。')
            return
        if vary:
            self.seed+=1
        text=self.test_text.toPlainText()
        size,weight,space,leading,jitter=[s.value() for s in self.sliders]
        paper=self.paper.currentIndex()
        color=self.ink
        seed=self.seed
        self.gallery_hint.setText('正在调用本地模型生成字样…')
        def render(p,c):
            p('调用当前笔迹模型  ·  生成笔画与排版')
            mask=tools.handwriting(text,seed,space/100,leading/100,jitter/100,weight/100)
            c()
            mask=mask.resize(tuple(max(1,round(v*size/112)) for v in mask.size),Image.Resampling.LANCZOS)
            if paper==2:
                image=Image.new('RGBA',mask.size,color)
                image.putalpha(mask)
                return image
            w=max(mask.width+128,840)
            h=max(mask.height+160,540)
            image=Image.new('RGB',(w,h),'#fffcf4' if paper==0 else 'white')
            x,y=(w-mask.width)//2,(h-mask.height)//2
            draw=ImageDraw.Draw(image)
            if paper==0:
                step=max(8,round(size*123/112*leading/100))
                for pos in range((y+round(size*.97))%step,h,step):
                    draw.line((0,pos,w,pos),fill='#c7dcdf',width=2)
                draw.line((42,0,42,h),fill='#eed1c8',width=2)
            elif paper==3:
                for pos in range(0,h,32):
                    draw.line((0,pos,w,pos),fill='#dceae4')
                for pos in range(0,w,32):
                    draw.line((pos,0,pos,h),fill='#dceae4')
            image.paste(color,(x,y,x+mask.width,y+mask.height),mask)
            return image
        def display(im):
            self.preview_image=im
            self.picture.show_image(im)
            self.gallery_hint.setText(f'{im.width} × {im.height} px   ·   {len(text.strip())} 个字符   ·   由本地模型生成')
            self.record('试写完成')
        self.launch('加载笔迹',render,display,self.gallery_hint.setText)

    def save_preview(self):
        if self.preview_image is None:
            QMessageBox.information(self,'预览','请先生成预览')
            return
        try:
            dest,_=QFileDialog.getSaveFileName(self,'保存当前预览',str(tools.destination('试写','png')),'PNG 图片 (*.png)')
            if dest:
                self.preview_image.save(dest,'PNG')
                self.record('预览已保存  ·  '+Path(dest).name)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,'无法保存预览',str(exc))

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
        label(left,'AI 为可选模块。请自行连接兼容 OpenAI Chat Completions 的视觉服务。','muted',True)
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
        self.model.setPlaceholderText('填写服务商提供的视觉模型 ID')
        left.addWidget(self.model)
        label(left,'上下文窗口  ·  tokens')
        self.context=QSpinBox()
        self.context.setRange(4096,4000000)
        self.context.setSingleStep(1000)
        left.addWidget(self.context)
        self.assist=QCheckBox('在图片导入、训练与模型导出时启用 AI 辅助')
        left.addWidget(self.assist)
        self.locked.extend([self.assist,self.model,self.key,self.endpoint,self.context])
        label(left,'发送整页图片做识别，发送统计与指标获取训练建议、生成说明。关闭后仍可单独调用 AI 评估和对话。','muted',True)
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
