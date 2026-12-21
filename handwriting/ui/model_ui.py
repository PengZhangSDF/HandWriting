# SPDX-License-Identifier: AGPL-3.0-only
"""Local model management and sheet review window."""
import os
import json
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image,ImageTk,ImageOps
from handwriting.capture import sheets
from handwriting.capture import code_sheet
from handwriting import profiles


class ModelWindow(tk.Toplevel):
    def __init__(self,editor):
        super().__init__(editor)
        self.profile=profiles.current
        self.title('模板与训练 · '+self.profile.name)
        self.transient(editor)
        self.grab_set()
        panel=ttk.Frame(self,padding=15)
        panel.pack(fill='both',expand=True)
        ttk.Label(panel,text=self.profile.name,font=('Microsoft YaHei',13,'bold')).pack(anchor='w')
        self.status=ttk.Label(panel,wraplength=460)
        self.status.pack(anchor='w',pady=8)
        self.buttons=[]
        for label,cmd in [('打开汉字模板（5 页）',lambda:os.startfile(sheets.ensure_template(sheets.PDF))),
                          ('打开数字、英文与符号专项表（1 页）',lambda:os.startfile(sheets.ensure_template(code_sheet.PDF))),
                          ('打开可选英数补写纸（3 页）',lambda:os.startfile(sheets.ensure_template(sheets.LATIN_PDF))),
                          ('导入已写好的整页照片',self.select),
                          ('仅训练数字、英文与符号',lambda:self.train(True,True)),
                          ('更新英文词级连接模型',self.train_words),
                          ('留出 50 个字训练并验证',lambda:self.train(False)),
                          ('查看最近一次验证对比图',self.compare),
                          ('使用全部样本更新编辑器模型',lambda:self.train(True))]:
            b=ttk.Button(panel,text=label,command=cmd)
            b.pack(fill='x',pady=3)
            self.buttons.append(b)
        sample=self.profile.models/'pen_validation'/'report.html'
        if sample.is_file():
            ttk.Button(panel,text='查看 500 字历史对照报告',command=lambda:os.startfile(sample)).pack(fill='x',pady=3)
        ttk.Label(panel,text='拍全四角，逐页导入。5 页汉字和 1 页英数即可训练，无需笔记。\n验证不替换正式模型。样本、模型和日志按档案保存在本机。').pack(pady=10)
        self.refresh()

    def refresh(self):
        files=list((sheets.HOME/'approved').glob('*/*.png'))
        extra=len(list((sheets.HOME/'notes').glob('*.png')))
        index=self.profile.notes/'index.json'
        notes=sum(map(len,json.loads(index.read_text('utf8')).values())) if index.exists() else 0
        latin=sum(int(f.parent.name)>5 for f in files if f.parent.name.isnumeric())
        special=sum(1 for f in (sheets.HOME/'code').glob('*/*-*.png') if not f.name.startswith('word-'))
        try:
            from handwriting.training import latin_word_model
            words=len(latin_word_model.collect())
        except (ImportError, OSError, ValueError):
            words=0
        missing=sheets.missing_latin()
        info=f'汉字表 {len(files)-latin} / 500，笔记原字 {notes} 个，补录 {extra} 个。\n英数与符号 {100-len(missing)} / 100 种，专项 {special} 个样本，补写 {latin} 个。\n英文连续词样本 {words} 个。'
        if missing and (special or latin):
            info+='\n待补写 '+missing
        self.status.config(text=info)

    def compare(self):
        path=self.profile.models/'comparison.png'
        if path.exists():
            os.startfile(path)
        else:
            self.status.config(text='请先完成留出验证')

    def select(self):
        path=filedialog.askopenfilename(parent=self,filetypes=[('照片','*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp')])
        if not path:
            return
        try:
            with Image.open(path) as im:
                idx,tiles=sheets.read_sheet(im,include_code=True)
            from handwriting.capture import latin_sheet
            if idx == latin_sheet.ID:
                raise ValueError("请在工作室的训练页导入英数连写表。")
            Review(self,idx,tiles)
        except Exception as exc:
            messagebox.showerror('导入失败',str(exc),parent=self)

    def train(self,final,latin=False):
        missing=sheets.missing_latin()
        if latin and missing:
            self.status.config(text='请先导入英数专项表或补写缺少的字符。\n'+missing)
            return
        args=[sys.executable,'-u','-m', 'handwriting.training.latin_model' if latin else 'handwriting.training.train_writer']
        if final and not latin:
            args.append('--final')
        log=self.profile.root/'training.log'
        with log.open('wb') as file:
            self.process=subprocess.Popen(args,stdout=file,stderr=subprocess.STDOUT,
                cwd=sheets.BASE,creationflags=subprocess.CREATE_NO_WINDOW,
                env=self.profile.environment())
        for b in self.buttons:
            b.state(['disabled'])
        self.protocol('WM_DELETE_WINDOW',lambda:self.bell())
        def poll():
            result=self.process.poll()
            lines=log.read_text('utf8',errors='replace').splitlines()
            if result is None:
                self.status.config(text='训练中，请稍候… '+(lines[-1] if lines else ''))
                self.after(700,poll)
                return
            self.protocol('WM_DELETE_WINDOW',self.close)
            for b in self.buttons:
                b.state(['!disabled'])
            if result:
                self.status.config(text='训练失败，详见 training.log。'+(lines[-1] if lines else ''))
            elif any('保留原汉字模型' in line for line in lines):
                self.status.config(text='此次没有通过复核的改进，已保留原汉字模型。')
            elif final:
                self.master.use_model()
                self.status.config(text='汉字已更新。英数样本不全，未更新英数模型。' if missing else
                                   '已更新模型，关闭窗口即可预览。')
            else:
                self.status.config(text='验证完成。请查看对比图，满意后再用全部样本训练。')
        poll()

    def train_words(self):
        """Fit the continuous-writing adapter without replacing Latin cells."""
        args=[sys.executable,'-u','-m', 'handwriting.training.latin_word_model']
        log=self.profile.root/'training.log'
        with log.open('wb') as file:
            self.process=subprocess.Popen(args,stdout=file,stderr=subprocess.STDOUT,
                cwd=sheets.BASE,creationflags=subprocess.CREATE_NO_WINDOW,
                env=self.profile.environment())
        for b in self.buttons:
            b.state(['disabled'])
        self.protocol('WM_DELETE_WINDOW',lambda:self.bell())
        def poll():
            result=self.process.poll()
            lines=log.read_text('utf8',errors='replace').splitlines()
            if result is None:
                self.status.config(text='词级模型训练中，请稍候… '+(lines[-1] if lines else ''))
                self.after(700,poll)
                return
            self.protocol('WM_DELETE_WINDOW',self.close)
            for b in self.buttons:
                b.state(['!disabled'])
            self.status.config(text=('英文词级模型已更新。' if result==0 else
                                     '词级模型训练失败，详见 training.log。')+
                               (lines[-1] if lines and result else ''))
        poll()

    def close(self):
        self.destroy()


class Review(tk.Toplevel):
    def __init__(self,parent,page,tiles):
        super().__init__(parent)
        special=page==code_sheet.ID
        label='英数专项表' if special else f'补写第 {page-4} 页' if page>=5 else f'第 {page+1} 页'
        self.title(profiles.current.name+' · '+label+' · 单击选择或跳过')
        shown=tiles[:len(code_sheet.CHARS)] if special else tiles
        self.transient(parent)
        self.grab_set()
        self.protocol('WM_DELETE_WINDOW',self.close)
        self.selected={i for i,(_,_,flag) in enumerate(shown) if not flag}
        self.icons=[]
        cols,rows=(13,8) if special else (10,10)
        side=min(74,(self.winfo_screenwidth()-60)//cols,max(32,(self.winfo_screenheight()-175)//rows-17))
        if special:
            ttk.Label(self,text='仅训练选中的单字格。越界但笔画完整的格子可单击选入。连写行单独存档。').pack(pady=4)
        canvas=tk.Canvas(self,width=side*cols,height=(side+17)*rows,highlightthickness=0)
        canvas.pack()
        def update(i):
            color='#dbefea' if i in self.selected else '#ffd8ce' if tiles[i][2] else '#aaaaaa'
            canvas.itemconfigure(f'cell{i}',fill=color)
            button.config(text=f'确认本页 {len(self.selected)} 个样本')
        def toggle(i):
            if not tiles[i][2] or (special and tiles[i][2]=='越界'):
                self.selected.symmetric_difference_update({i})
                update(i)
        def save():
            dest=code_sheet.ROOT/'sheet' if special else sheets.HOME/'approved'/f'{page+1:02}'
            if dest.exists() and not messagebox.askyesno('已导入过本页','用本次选择替换该页训练样本？旧版会在本地备份。',parent=self):
                return
            try:
                if special:
                    code_sheet.save_review(tiles,self.selected)
                else:
                    sheets.approve(page,tiles,self.selected)
                parent.refresh()
                self.close()
            except Exception as exc:
                messagebox.showerror('保存失败',str(exc),parent=self)
        button=ttk.Button(self,command=save)
        button.pack(fill='x',pady=6)
        for i,(c,tile,flag) in enumerate(shown):
            x=i%cols*side
            y=i//cols*(side+17)
            tag=f'item{i}'
            canvas.create_rectangle(x,y,x+side,y+side+17,tags=(tag,f'cell{i}'),outline='white')
            self.icons.append(ImageTk.PhotoImage(ImageOps.invert(tile).resize((side-4,side-4))))
            canvas.create_image(x+2,y+2,anchor='nw',image=self.icons[-1],tags=tag)
            canvas.create_text(x+side//2,y+side+7,text=c+flag,tags=tag,font=('Microsoft YaHei',8))
            canvas.tag_bind(tag,'<Button-1>',lambda e,k=i:toggle(k))
            update(i)

    def close(self):
        self.master.grab_set()
        self.destroy()
