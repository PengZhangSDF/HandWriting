# SPDX-License-Identifier: AGPL-3.0-only
"""Offline integration checks. Leave personal weights and settings untouched."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import time
import zipfile

from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
import ink_ai as ai
from ink_access import Access
from dataclasses import replace
import ink_blanks
import ink_tools as tools
import ink_training as training
import profiles
import studio
from ink_widgets import ReviewDialog


def check_tools(root):
    image=root/'back.png'
    im=Image.new('RGB',(900,620),'#fffefa')
    ImageDraw.Draw(im).rectangle((20,40,870,590),outline='#573a32')
    im.save(image)
    original=image.read_bytes()
    rules=Image.new('RGB',(1000,500),'#efeee7')
    for y,slope in ((95,-12),(250,0),(360,26)):
        ImageDraw.Draw(rules).line((250,y,345,y+slope),fill='#414141',width=2)
    curves=ink_blanks.detect(rules)
    assert len(curves)==3
    written,metrics=ink_blanks.fill(rules,curves,
        [{'line':1,'text':'2e'},{'line':2,'text':'n(n-1)/2'},{'line':3,'text':'O(n²)'}],{},77)
    assert written.tobytes()!=rules.tobytes()
    assert metrics[0]['angle']>3 and metrics[-1]['angle']<-10
    note=root/'example.txt'
    note.write_text('春风 2026',encoding='utf8')
    doc=root/'test.docx'
    with zipfile.ZipFile(doc,'w') as z:
        z.writestr('word/document.xml','<document xmlns:w="word"><w:p><w:t>正文</w:t></w:p></document>')
    assert tools.text_file(doc)=='正文'
    access=Access(replace(profiles.current,work=root))
    box=tools.Toolbox([image,note],access)
    assert box.call('read_file',{'file':1})[1][0].size==im.size
    assert '春风' in box.call('read_file',{'file':2})[0]
    for index in (0,-1,3,'C:/unknown.txt'):
        try:
            box.call('read_file',{'file':index})
        except ValueError:
            pass
        else:
            raise AssertionError('file scope')
    with patch.object(profiles,'current',access.profile):
        blocks=[{'text':'Hello 2026','x':100,'y':200,'w':700,'h':450,'size':88,'shadow':.13,'angle':-2}]
        box.call('render',{'file':1,'blocks':blocks})
        assert box.pages[0].tobytes()!=im.tobytes()
        box.call('render',{'file':0,'blocks':blocks})
        box.call('export_file',{'format':'pdf','pages':[1,2]})
        assert tools.page_image(box.outputs[0],2)[1]==2
        for ext in ('png','jpg'):
            box.call('export_file',{'format':ext,'pages':[1]})
            with Image.open(box.outputs[-1]) as saved:
                assert saved.size==im.size
        assert image.read_bytes()==original
        box.call('export_file',{'format':'txt','text':'测试'})
        assert box.outputs[-1].read_text('utf8')=='测试'
        output=training.export_model(ai.Config(),lambda s:None,lambda:None)
        with zipfile.ZipFile(output) as z:
            assert set(z.namelist()) <= {'writer.pt','latin.pt','writer.json','latin.json','使用说明.txt'}
            assert z.testzip() is None
        responses=iter([{'tool':'read_file','args':{'file':1}},
                        {'tool':'render','args':{'file':1,'blocks':blocks}},
                        {'tool':'export_file','args':{'format':'png'}},
                        {'tool':'finish','args':{'answer':'完成'}}])
        with patch.object(tools,'ask',side_effect=lambda *a:json.dumps(next(responses))):
            response,files,_=tools.agent(ai.Config(),'测试',[image],[],lambda s:None,lambda:None,access=access)
            assert response=='完成' and files[0].exists()


def verify():
    app=QApplication.instance() or QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet(studio.STYLE)
    orig=profiles.current
    with TemporaryDirectory() as tmp,patch.object(ai,'SETTINGS',Path(tmp)/'settings'/'ai.json'):
        root=Path(tmp)
        cfg=ai.Config(endpoint='https://example.invalid',model='mock-vision',key='dummy-local-value',vision=True)
        cfg.save()
        assert ai.Config.load()==cfg and cfg.key not in ai.SETTINGS.read_text('utf8')
        try:
            if tools.info()['英数']['ready']:
                check_tools(root)
            window=studio.Studio()
            assert len(studio.RECOMMENDED)==len(set(studio.RECOMMENDED))==17
            assert '逐空填写' in window.presets
            window.setAttribute(Qt.WA_DontShowOnScreen)
            window.resize(1220,818)
            window.show()
            window.endpoint.setText('https://example.org')
            try:
                window.draft()
            except ValueError:
                pass
            else:
                raise AssertionError('credentials reused')
            for index in (0,2,3):
                window.select(index)
                app.processEvents()
                assert window.pages.currentIndex()==index
            batch=training.Batch(8,[(c,Image.new('L',(96,96)),'') for c in training.code_sheet.CHARS],'',set())
            review=ReviewDialog(window,batch,'test')
            assert len(review.selected())==104
            review.tiles[0].click()
            assert 0 not in review.selected()
            review.close()
            if tools.info()['英数']['ready'] and tools.info()['汉字']['ready']:
                window.select(1)
                while window.running:
                    app.processEvents()
                    time.sleep(.02)
                assert window.preview_image is not None
            with patch.object(profiles,'registry',profiles.Registry(root)):
                window.history=[{'role':'user','content':'private'}]
                window.paths=[root/'test.txt']
                window.change(lambda:profiles.registry.create('测试档案'))
                assert not window.history and not window.paths and not window.preview_image
                assert training.inventory()['counts']==[0]*6
                assert not any(v['ready'] for v in tools.info().values())
            window.close()
        finally:
            profiles.activate(orig)
    print('Studio checks passed')


if __name__=='__main__':
    verify()
