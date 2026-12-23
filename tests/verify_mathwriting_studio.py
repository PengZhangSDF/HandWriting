# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the local formula controls using only a disposable profile and synthetic ink."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


def check_button():
    from PySide6.QtWidgets import QApplication, QPushButton, QFileDialog
    from handwriting.assistant import ink_ai
    from handwriting.ui import studio
    from handwriting.render import ink_release
    from handwriting import profiles
    from PIL import Image, ImageDraw

    app = QApplication.instance() or QApplication([])
    with TemporaryDirectory() as tmp, patch.object(ink_ai, 'SETTINGS', Path(tmp)/'cfg'/'ai.json'), \
            patch.object(profiles, 'registry', profiles.Registry(Path(tmp))), \
            patch('handwriting.render.ink_preload.selection'):
        registry = profiles.registry
        original_profile = profiles.current
        profiles.activate(registry.get())
        w = studio.Studio()
        try:
            buttons = [b for b in w.findChildren(QPushButton) if b.text() == '公式']
            if len(buttons) != 1:
                raise AssertionError('无法找到公式按钮')
            buttons[0].click()
            def launch(title, job, done=None, onerror=None):
                result = job(lambda *args: None, lambda: None)
                if done:
                    done(result)
            w.launch = launch
            w.preview()
            if not (w.preview_pages and w.preview_image):
                raise AssertionError('公式示例预览失败')
            sample_pages = len(w.preview_pages)
            w.test_text.setPlainText(r'$3x-1<5$')
            w.preview()
            if not w.preview_pages or w.preview_pages[0].path.isEmpty():
                raise AssertionError('单行预览失败')
            count=len(w.preview_pages)
            original=w.preview_image.tobytes()
            path=Path(tmp)/'临时手稿.png'
            im=Image.new('L',(630,300),255)
            d=ImageDraw.Draw(im)
            for i in range(24):
                x,y=20+(i%8)*76,12+94*(i//8)
                d.line([(x+20,y),(x,y+65),(x+50,y+57)],fill=0,width=4)
                d.line([(x+7,y+24),(x+44,y+30)],fill=0,width=4)
            im.save(path)
            before=path.read_bytes()
            with patch.object(QFileDialog,'getOpenFileName',return_value=(str(path),'')):
                w.math_ref_button.click()
            if w.math_reference is None or '清除' not in w.math_ref_button.text():
                raise AssertionError('未加载临时参考')
            if '参考已变' not in w.page_indicator.text() or '上一次' not in w.preview_save_title('保存'):
                raise AssertionError('更新参考后应提示预览仍未刷新')
            with patch('handwriting.formula.ink_math.writer',side_effect=AssertionError('临时试写不应读取档案字形')):
                w.preview()
            if w.preview_image.tobytes()==original or '临时参考' not in w.gallery_hint.text():
                raise AssertionError('临时参考未参与生成')
            if '临时参考图' not in w.page_indicator.text() or w.preview_save_title('保存')!='保存':
                raise AssertionError('预览未显示已使用临时参考')
            w.math_ref_button.click()
            if w.math_reference is not None or '参考已变' not in w.page_indicator.text():
                raise AssertionError('清除参考后应提示重新生成')
            with patch.object(QFileDialog,'getSaveFileName',return_value=('','')) as save:
                w.save_preview()
                w.save_pdf()
                if save.call_count!=2 or not all('上一次' in c.args[1] for c in save.call_args_list):
                    raise AssertionError('导出应明确仍在使用原预览')
            w.preview()
            if (w.math_reference is not None or w.preview_image.tobytes()!=original or path.read_bytes()!=before
                    or '参考已变' in w.page_indicator.text() or w.preview_save_title('保存')!='保存'):
                raise AssertionError('清除参考后应恢复原预览，且不能写入原图')
            w.test_text.setPlainText('$x²+y²=z²$')
            w.preview()
            if not w.preview_pages or w.preview_pages[0].path.isEmpty():
                raise AssertionError('Unicode 预览失败')
            for method, suffix in ((w.save_preview, 'png'), (w.save_pdf, 'pdf')):
                target=Path(tmp)/('formula.'+suffix)
                with patch.object(QFileDialog,'getSaveFileName',return_value=(str(target),'')):
                    method()
                assert target.read_bytes().startswith(b'%PDF' if suffix=='pdf' else b'\x89PNG')
            return dict(variant=ink_release.VARIANT, button=True, sample_pages=sample_pages,
                        single_line_pages=count, temporary_reference=True, cleared=True, unicode=True,
                        changed_reference_hint=True)
        finally:
            w.close()
            app.processEvents()
            profiles.activate(original_profile)


if __name__ == '__main__':
    print(check_button())
