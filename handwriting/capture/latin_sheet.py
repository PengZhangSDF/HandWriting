# SPDX-License-Identifier: AGPL-3.0-only
"""One A4 page of connected samples. No crop is an isolated letter."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from handwriting import profiles
from handwriting.capture import sheets
from pencil.latin_plan import LINES

ID = 9
PDF = sheets.PDF.with_name('latin-flow-A4.pdf')


def coverage(profile):
    root = profile.root / 'pencil' / 'recordings' / 'latin-v1'
    photos = profile.practice / 'latin-v1'
    def count(folders):
        labels = set()
        for folder in folders:
            path = folder / 'manifest.json'
            if not path.exists():
                continue
            try:
                for row in json.loads(path.read_text('utf8')):
                    if row['writer']==profile.id and (folder/row['path']).is_file():
                        labels.add(row['text'])
            except (OSError,ValueError,TypeError,KeyError):
                return '?'
        return len(labels)
    return (count(photos.glob('?'*32+'/reference')),count(photos.glob('?'*32+'/holdout')),
            count([root/'reference']),count([root/'holdout']),count([root/'glyphs']))


def box(i):
    return 14 + i % 3 * 62, 35 + (i // 3) * 14.8, 58, 9.5


def create():
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.utils import ImageReader
    PDF.parent.mkdir(parents=True, exist_ok=True)
    for name, font in [('Han', 'msyh.ttc'), ('Bold', 'msyhbd.ttc'), ('Mono', 'consola.ttf')]:
        pdfmetrics.registerFont(TTFont(name, 'C:/Windows/Fonts/' + font, subfontIndex=0))
    c = Canvas(str(PDF), pagesize=A4)
    c.setTitle('英数连写补采 | 纸上')
    green = '#106253'

    def label(x, y, text, size, face='Han', color='#20383b'):
        c.setFont(face, size)
        c.setFillColor(color)
        c.drawString(x*mm, (297-y)*mm, text)

    for i, (x, y) in enumerate(sheets.MARKERS):
        marker = cv2.aruco.generateImageMarker(sheets.ARUCO, ID*4+i, 300)
        c.drawImage(ImageReader(Image.fromarray(marker)), (x-6)*mm, (297-y-6)*mm, 12*mm, 12*mm)
    label(27, 15, '英数连写补采', 16, 'Bold')
    label(143, 15, '纸上     /     48 组     A4', 10, 'Bold', green)
    label(27, 21.6, '每格照写上方内容，保留大小写、空格和符号。按平时习惯连写，无须模仿印刷体。', 9)
    c.setStrokeColor(green)
    c.line(14*mm, 271*mm, 196*mm, 271*mm)
    for i, (split, text) in enumerate(LINES):
        x, y, w, h = box(i)
        color = green if split == 'reference' else '#97502f'
        label(x+.4, y-1.3, f'{i+1:02}', 8, 'Bold', color)
        label(x+7, y-1.3, text, 11, 'Mono')
        if text == 'ID: O0Il1':
            label(x+30, y-1.4, '大写 O、零、大写 I、小写 l、一', 5.5, 'Han', green)
        c.setLineWidth(.48)
        c.setStrokeColor('#a9b5b4')
        c.rect(x*mm, (297-y-h)*mm, w*mm, h*mm)
    label(27, 277, '01–36  参考样本', 9, 'Bold', green)
    label(62, 277, '37–48  留出对照', 9, 'Bold', '#97502f')
    label(100, 277, '请用深色笔，尽量不碰框。写错可留空或在导入时取消勾选。', 8)
    label(27, 284, '按实际大小打印。拍照时展平纸面，保留四角标记。请在工作室确认本人档案后导入。', 8.5)
    c.save()


def read(gray, marks):
    from handwriting.assistant import ink_grid
    src, dst = [], []
    for i, (x, y) in enumerate(sheets.MARKERS):
        if ID*4+i in marks:
            src.extend(marks[ID*4+i])
            dst.extend([(x+dx, y+dy) for dx, dy in [(-6,-6),(6,-6),(6,6),(-6,6)]])
    src, dst = np.float32(src), np.float32(dst)*10
    mat, _ = cv2.findHomography(src, dst, 0)
    if mat is None:
        raise ValueError('纸面弯曲或定位误差过大，请展平重拍')
    page = cv2.warpPerspective(gray, mat, (2100,2970), borderValue=255)
    frames = ink_grid.frame_grid(page,16,3,(430,397.5),(620,148),(580,95))
    if len(frames)<44 and np.linalg.norm(cv2.perspectiveTransform(src[None], mat)[0]-dst, axis=1).max()>14:
        raise ValueError('纸面弯曲或定位误差过大，请展平重拍')
    frames = ink_grid.interpolate(frames,16,3)
    tiles = []
    for i, (_, text) in enumerate(LINES):
        x, y, w, h = [round(v*10) for v in box(i)]
        if i in frames:
            dest = np.float32([[0,0],[w,0],[w,h],[0,h]])
            a = cv2.warpPerspective(page,cv2.getPerspectiveTransform(frames[i],dest),(w,h))
        else:
            a = page[y:y+h, x:x+w]
        diff = cv2.GaussianBlur(a, (0,0), 9).astype('float32') - a
        ink = np.clip((diff-29)*4.8, 0, 255).astype('uint8')
        ink[:6] = ink[-6:] = ink[:,:6] = ink[:,-6:] = 0
        _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink > 40))
        keep = stats[:,4] >= 6
        keep[0] = False
        ink[~keep[cc]] = 0
        black = ink > 90
        edge = black.sum() - black[9:-9,9:-9].sum()
        if black.sum()<45:
            ink,flag = ink_grid.recover_faint(a,ink,45,9)
        else:
            flag = '越界' if edge > 8 else ''
        tiles.append((text, Image.fromarray(ink), flag))
    return tiles


def approve(tiles, selected):
    if (not selected or [t[0] for t in tiles] != [text for _, text in LINES]
            or any(i not in range(len(LINES)) or tiles[i][2] == '空白' for i in selected)):
        raise ValueError('核对连写表后请选择有效样本')
    profile = profiles.current
    root = profile.practice / 'latin-v1'
    root.mkdir(exist_ok=True, parents=True)
    # A new page is a new take. Keep reference and held-out manifests separate.
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / 'page'
        for split in ('reference', 'holdout'):
            rows = []
            folder = stage / split
            folder.mkdir(parents=True)
            for i in sorted(selected):
                if LINES[i][0] != split:
                    continue
                text, tile, _ = tiles[i]
                path = folder / f'{i+1:04}.png'
                tile.save(path)
                rows.append(dict(text=text, path=path.name, writer=profile.id,
                                 sha256=sha256(path.read_bytes()).hexdigest()))
            (folder/'manifest.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), 'utf8')
        return stage.rename(root / uuid4().hex)


if __name__ == '__main__':
    create()
