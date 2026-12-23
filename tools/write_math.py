# SPDX-License-Identifier: AGPL-3.0-only
"""Try the shared math model with independent, labelled reference crops.

No studio profile, training cache, personal network, CUDA or PyTorch required.
The API accepts single-glyph crops, white ink on a black background. The CLI
also accepts dark-on-light files and uses their borders to determine polarity.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageOps

from handwriting.formula.math_fit import write
from handwriting.formula.math_ink import Pen
from handwriting.formula.math_transfer import apply,describe,summarize


def allowed(c):
    return len(c)==1 and ('一'<=c<='鿿' or (c.isascii() and c.isalnum()))


def from_references(refs,seed=42):
    """Use only the supplied hand. Mathematical signs are ignored.
    refs can be a mapping or an iterable of (label, uint8 ink mask) pairs.
    """
    han=[]
    letters={}
    refs=refs.items() if hasattr(refs,'items') else refs
    for label,mask in refs:
        if not allowed(label):continue
        a=np.asarray(mask)
        if a.ndim!=2 or a.dtype!=np.uint8 or not a.size or max(a.shape)>4096:
            raise ValueError('参考字需要二维 uint8 灰度图，单边不超过 4096 像素')
        f=describe(a)
        if f is None:continue
        if label.isascii():
            letters.setdefault(label,[]).append(f)
        else:han.append(f)
    if not han and not letters:raise ValueError('没有可用参考，请提供单个汉字、英文字母或数字')
    # Only descriptors are used here, including when a requested letter also
    # occurs in the references. The CLI never reproduces a reference bitmap.
    return apply(Pen(seed),summarize(han),{c:summarize(v) for c,v in letters.items()})


def crops(folder):
    """File stems can be literal characters or 4-digit Unicode hex codes."""
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'):continue
        label=path.stem.split('-')[0]
        if len(label)==4 and all(c in '0123456789abcdefABCDEF' for c in label):
            label=chr(int(label,16))
        if not allowed(label):continue
        with Image.open(path) as src:
            if max(src.size)>4096:raise ValueError('参考图太大，请先裁成单字')
            im=ImageOps.exif_transpose(src)
            if 'A' in im.getbands() or 'transparency' in im.info:
                # Transparent PNG crops often have black RGB values in
                # every pixel. Composite before measuring the contrast.
                rgba=im.convert('RGBA')
                overlay=Image.new('RGBA',im.size,'white')
                overlay.alpha_composite(rgba)
                im=overlay
            a=np.asarray(im.convert('L'))
        bg=np.median(np.r_[a[0],a[-1],a[:,0],a[:,-1]])
        ink=np.float32(a)-bg
        if bg>128:ink=-ink
        peak=np.percentile(ink,99.5)
        if peak<32:continue
        yield label,np.clip(ink*255/peak,0,255).astype(np.uint8)


def render(expr,refs=None,seed=42,*,page=None):
    """Render from labelled crops or a single unlabelled manuscript image."""
    if page is not None:
        if refs is not None:raise ValueError('单字目录与整页手稿只能选一种')
        from handwriting.formula import math_page
        if isinstance(page,(str,Path)):page=math_page.decode(page)
        if not isinstance(page,math_page.PageFeatures):page=math_page.measure(page)
        pen=math_page.writer(page,seed)
    else:
        pen=Pen(seed) if refs is None else from_references(refs,seed)
    result=write(expr,pen)
    return Image.fromarray(255-np.pad(result.a,24))


def main():
    parser=argparse.ArgumentParser(description='使用共享公式模型试写一行公式，无需切换工作室档案')
    parser.add_argument('expression',help='LaTeX 公式内容，无需美元符号')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--refs',type=Path,help='单字参考图目录，可以只有汉字或英数')
    source.add_argument('--page',type=Path,help='一张普通手稿图片，自动测量笔迹，无需标注或建档')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--out',type=Path,required=True,help='新 PNG 文件')
    args=parser.parse_args()
    if args.out.suffix.lower()!='.png':parser.error('输出文件请用 .png 后缀')
    if args.refs and not args.refs.is_dir():parser.error('参考目录不存在')
    if args.page and not args.page.is_file():parser.error('手稿图片不存在')
    if args.out.exists():parser.error('文件已存在，请换一个输出文件名')
    try:
        im=render(args.expression,crops(args.refs) if args.refs else None,args.seed,page=args.page)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('xb') as f:im.save(f,format='PNG')


if __name__=='__main__':main()
