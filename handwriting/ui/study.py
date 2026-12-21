# SPDX-License-Identifier: AGPL-3.0-only
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageOps, ImageTk
from handwriting.render import writing
from handwriting import profiles


class Study(tk.Toplevel):
    def __init__(self, editor, path, font):
        with Image.open(path) as src:
            original = ImageOps.exif_transpose(src).convert("RGB")
        super().__init__(editor)
        self.title("录入笔记 · " + profiles.current.name)
        self.font = font
        self.original = original
        self.transient(editor)
        self.grab_set()
        self.box = None
        panel = ttk.Frame(self, padding=14)
        panel.pack(side="right", fill="y")
        ttk.Label(panel,text="① 左侧拖框选择一个字或一小行\n② 按顺序输入对应文字，核对切分").pack()
        self.label = ttk.Entry(panel, width=34)
        self.label.pack(pady=10)
        self.label.bind("<KeyRelease>", self.preview)
        ttk.Label(panel, text="去除纸张底色 · 浅色笔迹向左调").pack()
        self.threshold = tk.Scale(panel, from_=10, to=150, orient="horizontal",
                                  length=240, command=self.preview)
        self.threshold.set(42)
        self.threshold.pack()
        self.result = ttk.Label(panel, text="等待框选", wraplength=280)
        self.result.pack(pady=8)
        ttk.Button(panel, text="确认学习并预览", command=self.submit).pack(fill="x")
        self.scale = min((self.winfo_screenheight()-160)/original.height,
                         (self.winfo_screenwidth()-400)/original.width,1)
        dims = tuple(round(n*self.scale) for n in original.size)
        self.photo = ImageTk.PhotoImage(original.resize(dims,Image.Resampling.LANCZOS))
        self.canvas = tk.Canvas(self,width=dims[0],height=dims[1],highlightthickness=0,cursor="crosshair")
        self.canvas.pack()
        self.canvas.create_image(0,0,image=self.photo,anchor="nw")
        self.canvas.bind("<Button-1>",self.begin)
        self.canvas.bind("<B1-Motion>",self.drag)
        self.canvas.bind("<ButtonRelease-1>",self.finish)

    def begin(self,e):
        self.start=(e.x,e.y)
        self.box=None
        self.canvas.delete("selection")

    def drag(self,e):
        self.canvas.delete("selection")
        self.canvas.create_rectangle(*self.start,e.x,e.y,outline="#0089ff",width=2,tags="selection")

    def finish(self,e):
        self.drag(e)
        x,y=self.start
        self.box=tuple(round(n/self.scale) for n in
            (max(0,min(x,e.x)),max(0,min(y,e.y)),min(self.photo.width(),max(x,e.x)),
             min(self.photo.height(),max(y,e.y))))
        self.label.focus_set()
        self.preview()

    def extract(self):
        if not self.box:
            raise ValueError("请先在照片上框选文字")
        return writing.split_line(self.original.crop(self.box),self.label.get(),self.threshold.get())

    def preview(self,*_):
        if not self.box:
            return
        try:
            samples=self.extract()
            grid=Image.new("L",(280,56*((len(samples)+4)//5)),215)
            for i,(_,tile) in enumerate(samples):
                grid.paste(ImageOps.invert(tile).resize((54,54)),(i%5*56,i//5*56))
            self.grid_image=ImageTk.PhotoImage(grid)
            self.result.config(image=self.grid_image,text="")
        except ValueError as exc:
            self.result.config(image="",text=str(exc))

    def submit(self):
        try:
            samples=self.extract()
            count=writing.learn(samples,self.font)
            self.master.learned("".join(c for c,_ in samples))
            messagebox.showinfo("学习完成",f"本次录入 {len(samples)} 个样本，现有 {count} 种字符",parent=self)
            self.destroy()
        except Exception as exc:
            messagebox.showerror("无法录入",str(exc),parent=self)
