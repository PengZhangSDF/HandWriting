# SPDX-License-Identifier: AGPL-3.0-only
"""Offline notebook import. Reuse the mobile line reader and keep the original crops."""
from handwriting import PROJECT_ROOT
import numpy as np
from PIL import Image

from handwriting.capture.note_align import _tile
from handwriting.capture.note_extract import Glyph, han

WORK=PROJECT_ROOT/'shared_models'/'note-ocr'
MODELS=WORK/'download'


def _runtime():
    try:
        import onnxruntime
        return onnxruntime
    except (ImportError,OSError) as exc:
        raise ValueError('未安装本机笔记识别组件，请用手动框选或开启 AI 辅助。') from exc


def _crop(ink):
    tile=_tile(ink)
    if tile is None or np.count_nonzero(ink>76)<3:
        return None
    return np.asarray(tile.resize((96,96),Image.Resampling.LANCZOS))


def extract(image,progress,cancel):
    from handwriting.capture.ocr.ai_scan import Scan, is_alnum
    if not all(f.is_file() for f in (MODELS/'ppocrv5_dict.txt', MODELS/'ch_PP-OCRv5_det_mobile.onnx',
                  MODELS/'ch_PP-OCRv5_rec_mobile.onnx', WORK/'recognizer.txt', WORK/'recognizer.onnx')):
        raise ValueError('未找到本机笔记识别模型，请用手动框选或开启 AI 辅助。')
    _runtime()
    progress('本机识别笔记中的汉字、英文字母和数字，照片不上传')
    image=image.convert('L')
    image.thumbnail((2304,2304),Image.Resampling.LANCZOS)
    # Use the same label range as the desktop review and correction dialog.
    alphabet=set(map(chr,range(0x3400,0xa000)))
    scan=Scan(np.asarray(image),MODELS,alphabet)
    cancel()
    data=scan.run(tile_fn=_crop,cancel=cancel)
    items=[]
    for item in data['items']:
        n,left,ink=scan.fragments[item['id']]
        source=scan.strips[n][:,left:left+ink.shape[1]]
        c=item['char'] or '□'
        verified=bool(item['verified'] and han(c))
        reason=item['flag'] or ('' if verified else '请对照原图核对')
        tile=_tile(ink)
        if tile is None:continue
        items.append(Glyph(c,tile,Image.fromarray(source),float(item['score']),1,n,item['position'],
                           reason=reason,verified=verified,ink=Image.fromarray(ink),origin=int(left),
                           alternatives=item['choices']))
    if not items:
        raise ValueError('没有切出清晰字样。请裁剪到横向书写的笔记区域，或用「手动框选笔记」。')
    count=sum(is_alnum(g.label) for g in items)
    tip=f'本机识别 · {len(items)} 个字样，含 {count} 个英数。请逐字核对，并确认来自同一人。'
    if data['capped']:tip+=' 单页达到识别上限，请分区导入余下内容。'
    return items,tip,False


def read_word(image):
    from handwriting.capture.ocr import ai_scan, word_scan
    if not all(f.is_file() for f in (MODELS/'ppocrv5_dict.txt',MODELS/'ch_PP-OCRv5_rec_mobile.onnx',
                                     WORK/'recognizer.txt')):
        raise ValueError('未找到本机单词识别模型，请检查本机笔记识别组件。')
    _runtime()
    gray=np.asarray(image.convert('L'))
    net=ai_scan.Network(MODELS)
    return gray,word_scan.read(gray,net)


def word_batch(gray,tokens,text):
    from handwriting.capture.ocr import word_scan
    from handwriting.training.ink_training import Batch
    items=[]
    for i,(c,x,ink,seam) in enumerate(word_scan.split(gray,tokens,text)):
        tile=_tile(ink)
        if tile is None:raise ValueError(f'第 {i+1} 个字母没有可用墨迹')
        source=Image.fromarray(gray[:,x:x+ink.shape[1]])
        items.append(Glyph(c,tile,source,.69,1,0,i,'请核对实写字母和边界',ink=Image.fromarray(ink),
                           origin=int(x),alternatives=c.swapcase(),retried=bool(seam)))
    return Batch(-1,[(g.label,g.tile,'') for g in items],
                 f'AI 单词拆字 · {text} · {len(items)} 个字样。右键可调整字界。',set(range(len(items))),items,word=True)
