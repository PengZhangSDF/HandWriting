# SPDX-License-Identifier: AGPL-3.0-only
"""Local Chinese handwriting overlay editor."""
import math
from handwriting.render import writing
from handwriting import profiles
from handwriting.render import ink_modes
from handwriting.render import ink_release
from handwriting.ui.ink_labels import model_label
import tkinter as tk
from functools import lru_cache
from pathlib import Path
from tkinter import ttk, filedialog, colorchooser, messagebox, simpledialog

from PIL import Image, ImageFont, ImageOps, ImageFilter, ImageTk
from handright import Template, handwrite


FONTS = Path("C:/Windows/Fonts")
DEFAULT = next((str(FONTS / f) for f in ("STXINGKA.TTF", "simkai.ttf", "msyh.ttc")
                if (FONTS / f).exists()), "")
EM = 128


@lru_cache(maxsize=2)
def handwriting(text, font, seed):
    if font in ("@model","@old-model"):
        try:
            from handwriting.render import neural
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"模型依赖无法加载，请检查 CUDA 版 PyTorch。{exc}") from exc
        if font=="@model" and ink_modes.current() in ink_release.OFFICIAL:
            from handwriting.render import ink_personal
            return ink_personal.generate(text,seed)
        return neural.generate(text,seed,use_pen=font=="@model")
    if font in ("@mine", "@estimate"):
        return writing.personal(text, seed, font == "@estimate")
    # Render at a fixed resolution so edits preserve individual stroke variations.
    rows = text.expandtabs(4).split("\n")
    width = int((max(map(len, rows)) * 1.4 + 4) * EM)
    height = (len(rows) * 180 + 2 * EM)
    if width >= 32767 or height >= 32767 or width * height > 16000000:
        raise ValueError("文字过长，请分段插入")
    template = Template(
        background=Image.new("L", (width, height)),
        font=ImageFont.truetype(font, EM), fill=255,
        left_margin=EM, top_margin=EM, line_spacing=180,
        line_spacing_sigma=4, font_size_sigma=5, word_spacing_sigma=4,
        perturb_x_sigma=1.1, perturb_y_sigma=1.1, perturb_theta_sigma=0.035)
    pages = iter(handwrite(text.expandtabs(4), template, seed=seed))
    mask = next(pages)
    if next(pages, None) is not None:
        raise ValueError("文字超宽，请换行")
    box = mask.getbbox()
    if not box:
        raise ValueError("请输入文字或更换字体")
    return ImageOps.expand(mask.crop(box), 18)


@lru_cache(maxsize=2)
def weighted(text, font, seed, weight):
    mask = handwriting(text, font, seed)
    # Interpolate adjacent morphology radii for fractional stroke changes.
    radius = abs(weight) * EM / 100
    op = ImageFilter.MaxFilter if weight >= 0 else ImageFilter.MinFilter
    for _ in range(int(radius)):
        mask = mask.filter(op(3))
    fraction = radius % 1
    if fraction:
        mask = Image.blend(mask, mask.filter(op(3)), fraction)
    if not mask.getbbox():
        raise ValueError("笔画太细，请增加粗细")
    return mask


@profiles.bind
def _clear_ink(profile):
    handwriting.cache_clear()
    weighted.cache_clear()


def layer(text, font=DEFAULT, size=72, angle=0, weight=0, color="#000000", seed=42):
    if not (1 <= size <= 4096 and -3 <= weight <= 12 and math.isfinite(angle)):
        raise ValueError("字号 1–4096，粗细 -3 至 12，角度可任意输入")
    mask = weighted(text, font, seed, weight)
    dims = tuple(max(1, round(n * size / EM)) for n in mask.size)
    degrees = angle % 360
    a = math.radians(degrees)
    w, h = dims
    if w*h + (w*w+h*h)*abs(math.sin(a)*math.cos(a)) > 32000000:
        raise ValueError("文字图层过大，请减小字号或分段插入")
    mask = mask.resize(dims, Image.Resampling.LANCZOS)
    mask = mask.rotate(degrees, Image.Resampling.BICUBIC, expand=True)
    result = Image.new("RGBA", mask.size, color)
    result.putalpha(mask)
    return result


def compose(base, ink, x, y):
    out = base.copy()
    if ink is not None:
        out.alpha_composite(ink, (round(x-ink.width/2), round(y-ink.height/2)))
    return out


class Editor(tk.Tk):
    def __init__(self):
        super().__init__()
        ink_modes.restore()
        self.title("纸上 · 手写标注")
        self.geometry("1080x700")
        self.minsize(760, 670)
        self.base = Image.new("RGBA", (1200, 800), "#fffdf6")
        self.x, self.y = 600, 400
        self.font, self.color, self.seed = DEFAULT, "#000000", 42
        self.history = []
        self.pending = None
        self.source = None
        panel = ttk.Frame(self, padding=18)
        panel.pack(side="left", fill="y")
        def button(label, command):
            ttk.Button(panel, text=label, command=command).pack(fill="x", pady=3)
        button("打开底图…", self.open_image)
        ttk.Label(panel, text="手写内容", font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", pady=8)
        self.entry = tk.Text(panel, width=26, height=3, undo=True, font=("Microsoft YaHei", 11))
        self.entry.pack(fill="x")
        self.entry.insert("1.0", "Hello 2026" if self.latin_only() else "计算机存储器")
        self.entry.bind("<<Modified>>", self.changed)
        self.values = []
        for label, val, low, high, step in [
                ("字号 (px)", 72, 1, 4096, 1), ("角度 (°) 逆时针", 0, -360, 360, 1),
                ("粗细 (% 字号)", 0, -3, 12, 0.1)]:
            row = ttk.Frame(panel)
            row.pack(fill="x", pady=5)
            ttk.Label(row, text=label).pack(side="left")
            var = tk.StringVar(value=str(val))
            ttk.Spinbox(row, from_=low, to=high, increment=step, width=10,
                        textvariable=var).pack(side="right")
            var.trace_add("write", self.schedule)
            self.values.append(var)
        self.mode = tk.StringVar(value=self.default_mode())
        ttk.Combobox(panel, state="readonly", textvariable=self.mode,
                     values=("模型生成", "旧模型 · 字形变换", "个人笔迹 · 仅原字", "个人笔迹 · 估算缺字", "普通字体")).pack(fill="x")
        self.mode.trace_add("write", self.schedule)
        tools = ttk.Frame(panel)
        tools.pack(fill="x", pady=3)
        ttk.Button(tools, text="模板与训练…", command=self.model_window).pack(side="left",expand=True,fill="x")
        ttk.Button(tools, text="录入笔记…", command=self.study).pack(side="left",expand=True,fill="x")
        button("选择普通字体…", self.choose_font)
        button("墨水颜色…", self.choose_color)
        button("换一种写法", self.vary)
        button("固定当前文字，继续添加", self.commit)
        button("撤销上一次固定", self.undo)
        button("另存图片…", self.save)
        bar = ttk.Frame(self, padding=(4, 12, 14, 10))
        bar.pack(side="top", fill="x")
        ttk.Label(bar, text="笔迹档案", font=("Microsoft YaHei", 10, "bold")).pack(side="left")
        self.profile_box = ttk.Combobox(bar, state="readonly", width=18, postcommand=self.refresh_profiles)
        self.profile_box.pack(side="left", padx=8)
        self.profile_box.bind("<<ComboboxSelected>>", self.select_profile)
        ttk.Button(bar, text="新建档案…", command=self.create_profile).pack(side="left")
        self.ink_source = ttk.Combobox(bar, state="readonly", width=34)
        self.ink_source.bind("<<ComboboxSelected>>", self.select_ink)
        self.profile_hint = ttk.Label(bar)
        self.profile_hint.pack(side="left", padx=10)
        self.refresh_profiles()
        self.status = ttk.Label(self, padding=8)
        self.status.pack(side="bottom", fill="x")
        self.canvas = tk.Canvas(self, bg="#dce3e7", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(expand=True, fill="both")
        self.canvas.bind("<Configure>", self.schedule)
        self.canvas.bind("<Button-1>", self.move)
        self.canvas.bind("<B1-Motion>", self.move)
        self.schedule()

    @staticmethod
    def latin_only():
        models = profiles.current.models
        return (models / 'latin.pt').is_file() and not (models / 'writer.pt').is_file() and not ink_modes.current()

    @staticmethod
    def default_mode():
        if ink_modes.current() or (profiles.current.models / 'writer.pt').is_file() or Editor.latin_only():
            return '模型生成'
        if (profiles.current.notes / 'model.json').is_file():
            return '个人笔迹 · 仅原字'
        return '普通字体'

    def refresh_profiles(self):
        ink_modes.restore()
        names = profiles.registry.read()['names']
        self.profile_ids = list(names)
        self.profile_box.configure(values=list(names.values()))
        self.profile_box.current(self.profile_ids.index(profiles.current.id))
        self.title(f'纸上 · 手写标注  |  {profiles.current.name}')
        models = profiles.current.models
        trained = [kind for kind, file in [('汉字', 'writer.pt'), ('英数', 'latin.pt')]
                   if (models / file).is_file()]
        source = ink_modes.current()
        if source and '汉字' not in trained:
            trained.insert(0,'汉字')
        self.profile_hint.config(text='、'.join(trained)+'已训练' if trained else '待训练 · 请导入表格')
        self.ink_choices = {(variant,key):name for variant,error in ink_modes.available().items()
                            if not error for key,name in ink_modes.choices(variant=variant).items()}
        self.ink_source.configure(values=tuple(model_label(name) for name in self.ink_choices.values()))
        if source is None and not self.ink_choices:
            self.ink_source.pack_forget()
        else:
            self.ink_source.pack(side="left", padx=6, before=self.profile_hint)
            self.ink_source.set(model_label(self.ink_choices.get((ink_release.VARIANT,source), "缺少模型或个人参考，请重新选择")))

    def select_ink(self, event=None):
        try:
            variant,mode=tuple(self.ink_choices)[self.ink_source.current()]
            ink_modes.select(mode,variant=variant)
            ink_modes.restore()
            _clear_ink(profiles.current)
            self.mode.set("模型生成")
            self.schedule()
        except (OSError, ValueError) as exc:
            self.refresh_profiles()
            messagebox.showerror("无法切换汉字模型", str(exc), parent=self)

    def create_profile(self):
        name = simpledialog.askstring('新建笔迹档案', '输入昵称。新档案的样本和模型从空白开始。', parent=self)
        if name is not None:
            self.change_profile(lambda: profiles.registry.create(name))

    def select_profile(self, event=None):
        key = self.profile_ids[self.profile_box.current()]
        if key != profiles.current.id:
            self.change_profile(lambda: profiles.registry.select(key))

    def change_profile(self, action):
        try:
            profiles.activate(action())
            ink_modes.restore()
            # Keep the open document and committed layers. Re-render only editable text.
            self.mode.set(self.default_mode())
            self.schedule()
        except (OSError, ValueError) as exc:
            messagebox.showerror('无法切换笔迹档案', str(exc), parent=self)
        finally:
            self.refresh_profiles()

    def changed(self, event):
        if self.entry.edit_modified():
            self.entry.edit_modified(False)
            self.schedule()

    def schedule(self, *_):
        if self.pending:
            self.after_cancel(self.pending)
        self.pending = self.after(140, self.render)

    def current(self):
        text = self.entry.get("1.0", "end-1c")
        if not text.strip():
            return None
        font = {"模型生成": "@model", "旧模型 · 字形变换": "@old-model",
                "个人笔迹 · 仅原字": "@mine", "个人笔迹 · 估算缺字": "@estimate"}.get(self.mode.get(), self.font)
        return layer(text, font, *(float(v.get()) for v in self.values),
                     self.color, self.seed)

    def output(self):
        out = self.base.copy()
        for ink, x, y in self.history:
            out.alpha_composite(ink, (round(x-ink.width/2), round(y-ink.height/2)))
        return compose(out, self.current(), self.x, self.y)

    def render(self):
        self.pending = None
        try:
            out = self.output()
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            self.scale = min(w/out.width, h/out.height)
            dims = tuple(max(1, round(n*self.scale)) for n in out.size)
            self.left, self.top = (w-dims[0])//2, (h-dims[1])//2
            self.preview = ImageTk.PhotoImage(out.resize(dims, Image.Resampling.LANCZOS))
            self.canvas.delete("all")
            self.canvas.create_image(self.left, self.top, anchor="nw", image=self.preview)
            label = Path(self.font).name if self.mode.get()=="普通字体" else self.mode.get()
            if label.endswith("估算缺字"):
                label += "  估算字：" + (writing.missing(self.entry.get("1.0","end")) or "无")
            self.status.config(text=f"{out.width} × {out.height}    中心 ({self.x}, {self.y})    {label}    {self.color}")
        except Exception as exc:
            self.canvas.delete("all")
            self.canvas.create_text(24, 24, anchor="nw", text=str(exc), width=420)
            self.status.config(text=str(exc))

    def move(self, e):
        if hasattr(self, "scale"):
            self.x = max(0, min(self.base.width, round((e.x-self.left)/self.scale)))
            self.y = max(0, min(self.base.height, round((e.y-self.top)/self.scale)))
            if self.pending:
                self.after_cancel(self.pending)
            self.pending = self.after_idle(self.render)

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff")])
        if not path or (self.history and not messagebox.askyesno("更换底图", "清除已固定的文字？")):
            return
        try:
            with Image.open(path) as im:
                self.base = ImageOps.exif_transpose(im).convert("RGBA")
            self.source = Path(path).resolve()
            self.history.clear()
            self.x, self.y = self.base.width//2, self.base.height//2
            self.schedule()
        except Exception as exc:
            messagebox.showerror("无法打开图片", str(exc))

    def use_model(self):
        handwriting.cache_clear()
        weighted.cache_clear()
        self.refresh_profiles()
        self.mode.set("模型生成")
        self.schedule()

    def model_window(self):
        try:
            from handwriting.ui.model_ui import ModelWindow
        except (ImportError, OSError) as exc:
            messagebox.showerror("无法打开模板与训练", f"请检查模板文件及 requirements-model.txt 中的依赖。\n{exc}")
            return
        ModelWindow(self)

    def study(self):
        from handwriting.ui.study import Study
        path = filedialog.askopenfilename(filetypes=[("笔记照片", "*.png *.jpg *.jpeg *.bmp *.webp")])
        if path:
            try:
                Study(self, path, DEFAULT)
            except Exception as exc:
                messagebox.showerror("无法学习", str(exc))

    def learned(self, text):
        handwriting.cache_clear()
        weighted.cache_clear()
        self.mode.set("个人笔迹 · 仅原字")
        self.entry.delete("1.0", "end")
        self.entry.insert("1.0", text)
        self.schedule()

    def choose_font(self):
        path = filedialog.askopenfilename(filetypes=[("字体", "*.ttf *.otf *.ttc")])
        if path:
            self.font = path
            self.mode.set("普通字体")
            self.schedule()

    def choose_color(self):
        self.color = colorchooser.askcolor(self.color)[1] or self.color
        self.schedule()

    def vary(self):
        self.seed += 1
        self.schedule()

    def commit(self):
        try:
            ink = self.current()
            if ink is not None:
                self.history.append((ink, self.x, self.y))
                self.entry.delete("1.0", "end")
                self.vary()
        except Exception as exc:
            messagebox.showerror("无法固定", str(exc))

    def undo(self):
        if self.history:
            self.history.pop()
            self.schedule()

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")])
        if not path:
            return
        try:
            if Path(path).resolve() == self.source:
                raise ValueError("请使用新文件名，保留底图")
            out = self.output()
            if Path(path).suffix.lower() in (".jpg", ".jpeg"):
                white = Image.new("RGB", out.size, "white")
                white.paste(out, mask=out.getchannel("A"))
                white.save(path, quality=96)
            else:
                out.save(path)
            self.status.config(text=f"已保存到 {path}")
        except Exception as exc:
            messagebox.showerror("无法保存", str(exc))


def run(notes=False):
    editor = Editor()
    if notes:
        editor.after(150, editor.study)
    editor.mainloop()
