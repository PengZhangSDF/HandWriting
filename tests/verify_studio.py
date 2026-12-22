# SPDX-License-Identifier: AGPL-3.0-only
"""Offline integration checks. Leave personal weights and settings untouched."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import random
import time
import zipfile

from PIL import Image, ImageDraw, ImageOps
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from handwriting.assistant import ink_ai as ai
from handwriting.assistant.ink_access import Access
from dataclasses import replace
from handwriting.assistant import ink_blanks
from handwriting.assistant import ink_tools as tools
from handwriting.training import ink_training as training
from handwriting.render import hand_layout
from handwriting import profiles
from handwriting.ui import studio
from handwriting.ui.ink_widgets import ReviewDialog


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
            modes=studio.ink_release.STEMS.values()
            expected={mode+suffix for mode in modes for suffix in ('.npz','.json')}
            assert set(z.namelist()) <= {'writer.pt','latin.pt','writer.json','latin.json',
                                        'latin-words.pt','latin-words.json','使用说明.txt'} | expected
            for mode in modes:
                if (profiles.current.models/(mode+'.npz')).is_file():
                    assert {mode+'.npz',mode+'.json'} <= set(z.namelist())
            assert z.testzip() is None
        responses=iter([{'tool':'read_file','args':{'file':1}},
                        {'tool':'render','args':{'file':1,'blocks':blocks}},
                        {'tool':'export_file','args':{'format':'png'}},
                        {'tool':'finish','args':{'answer':'完成'}}])
        with patch.object(tools,'ask',side_effect=lambda *a:json.dumps(next(responses))):
            response,files,_=tools.agent(ai.Config(),'测试',[image],[],lambda s:None,lambda:None,access=access)
            assert response=='完成' and files[0].exists()


def check_ink(window,root):
    from pypdf import PdfReader
    from reportlab.lib.pagesizes import A4
    from PIL import ImageFilter

    assert window.paper.currentIndex()==1 and window.ink=='#000000'
    ring=Image.new('L',(200,200))
    ImageDraw.Draw(ring).ellipse((10,10,189,189),outline=230,width=18)
    ring=ring.filter(ImageFilter.GaussianBlur(2))
    assert len(ring.getcolors())>2
    page=window.build_a4_page(ring,49,100,1,window.ink,0,margin_mm=0,scale=.5)
    for size in (page.size,(389,551)):
        sample=page.raster(size)
        assert {c for _,c in sample.getcolors(2)}=={(0,0,0),(255,255,255)}
        assert sample.getpixel((round(45*size[0]/1240),round(45*size[0]/1240)))==(255,255,255)
    transparent=window.build_a4_page(ring,49,100,2,window.ink,0)
    assert {c for _,c in transparent.raster().getcolors(2)}=={(0,0,0,0),(0,0,0,255)}
    source=Image.new('RGB',(1240,1754),(210,173,136))
    region=(12,30,72,100)
    overlay=window.build_a4_page(ring,49,100,1,'#112233',0,source,region,0)
    paper=overlay.raster()
    assert {c for _,c in paper.getcolors(2)}=={(210,173,136),(17,34,51)}
    assert paper.crop(region).getcolors(2) and len(paper.crop(region).getcolors())==2
    dest=root/'curves.pdf'
    with patch.object(window,'preview_pages',[page,transparent,overlay]), \
            patch.object(studio.QFileDialog,'getSaveFileName',return_value=(str(dest),'PDF')):
        window.save_pdf()
    pdf=PdfReader(dest)
    assert len(pdf.pages)==3
    for i,p in enumerate(pdf.pages):
        assert abs(float(p.mediabox.width)-A4[0])<.01
        assert abs(float(p.mediabox.height)-A4[1])<.01
        assert len(p.images)==int(i==2)
        data=p.get_contents().get_data()
        assert b' c ' in data and b'f*' in data
        if i<2:
            assert b'0 0 0 rg' in data


def check_gallery_settings(root):
    from PySide6.QtTest import QTest
    from PySide6.QtGui import QColor
    with patch.object(ai,'SETTINGS',root/'restart'/'ai.json'):
        window=studio.Studio()
        path=window.gallery_path
        assert not path.exists()
        window.test_text.setPlainText('private sample')
        values=[36,-20,108,0,-8,240]
        local=[120,-10,126,9]
        for box,value in zip(window.sliders+window.char_controls,values+local):
            box.setValue(value)
        window.page_margin.setValue(0)
        window.orientation.setCurrentIndex(1)
        with patch.object(studio.QColorDialog,'getColor',return_value=QColor('#123456')):
            window.choose_color()
        window.paper.setCurrentIndex(0)
        QTest.qWait(500)
        assert not window.gallery_dirty and path.exists()
        assert 'private sample' not in path.read_text('utf8')
        assert json.loads(path.read_text('utf8'))['orientation']==1
        # A final change immediately before close must still reach disk.
        values[0]=37
        window.sliders[0].setValue(37)
        assert window.close() and not window.gallery_dirty
        restored=studio.Studio()
        assert [s.value() for s in restored.sliders+restored.char_controls]==values+local
        assert restored.ink=='#123456' and restored.page_margin.value()==0
        assert restored.paper.currentIndex()==0 and not restored.gallery_dirty
        restored.paper.setCurrentIndex(3)
        assert restored.orientation.currentIndex()==1 and restored.sliders[3].isEnabled()
        assert restored.close()
        ordinary=studio.Studio()
        assert ordinary.paper.currentIndex()==3 and ordinary.orientation.currentIndex()==1
        assert ordinary.close()
        path.write_text('{"size":42,"ink":"bad","weight":999,"paper":false}',encoding='utf8')
        partial=studio.Studio()
        assert [s.value() for s in partial.sliders[:2]]==[42,0]
        assert partial.ink=='#000000' and partial.paper.currentIndex()==1
        assert partial.close()
        path.write_text('{',encoding='utf8')
        fallback=studio.Studio()
        assert [s.value() for s in fallback.sliders]==[45,0,114,120,0,150]
        assert fallback.close() and path.read_text('utf8')=='{'


def verify():
    app=QApplication.instance() or QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet(studio.STYLE)
    orig=profiles.current
    with TemporaryDirectory() as tmp,patch.object(ai,'SETTINGS',Path(tmp)/'settings'/'ai.json'):
        root=Path(tmp)
        cfg=ai.Config(endpoint='https://test.example',model='demo',key='dummy-local-value',vision=True)
        cfg.save()
        assert ai.Config.load()==cfg and cfg.key not in ai.SETTINGS.read_text('utf8')
        try:
            check_gallery_settings(root)
            if tools.info()['英数']['ready']:
                check_tools(root)
            window=studio.Studio()
            check_ink(window,root)
            assert len(studio.RECOMMENDED)==len(set(studio.RECOMMENDED))==17
            assert '逐空填写' in window.presets
            # Native scale is decided before any random baseline motion. It
            # should be retained across line jitter and user font size.
            masks=[np.zeros((96,96),np.uint8) for _ in range(3)]
            for a,w in zip(masks,(60,36,54)):
                a[47:50,48-w//2:49+w//2]=255
            scale={'native_extent':{'一':.58,'二':.68,'三':.76}}
            expected=[a.shape for _,_,_,a in hand_layout.glyphs(
                '一二三',iter(masks),random.Random(4),1,0,scale,None,0)]
            repeat=[a.shape for _,_,_,a in hand_layout.glyphs(
                '一二三',iter(masks),random.Random(81),1,1.5,scale,None,0)]
            assert repeat==expected
            actual=[a.shape for _,_,_,a in hand_layout.glyphs(
                '一二三',iter(masks),random.Random(81),1,1.5,scale,
                [{'size':1.25},{'size':1.25},{'size':1.25}],0)]
            for (_,w),(_,ww),extent in zip(expected,actual,scale['native_extent'].values()):
                assert abs(w-84.7*extent)<3 and abs(ww-1.25*84.7*extent)<3
            # Automatic sizing should soften oversized observations without
            # flattening the ordinary range or swallowing manual emphasis.
            from inkmotion import studio_scale
            # Use deterministic size statistics on a clean checkout as well.
            ratios = dict(zip(map(str, range(100)), np.linspace(.7, 1.15, 100)))
            ratios["outlier"] = 1.4
            originals={'一':.58,'山':1.,'中':3.,'水':1.6}
            with patch.object(studio_scale, "population", return_value=ratios):
                bounded=studio_scale.layout(None,originals)
            studio_scale._size_limits.cache_clear()
            studio_scale._public_sizes.cache_clear()
            sizes=bounded['native_extent']
            assert originals['中']==3. and sizes['一']==.58 and sizes['山']==1.
            assert 1.1<sizes['水']<sizes['中']<1.25
            assert max(sizes.values())<1.25<max(ratios.values())
            for shape in (masks[0].T,masks[0]):
                normal=hand_layout.row('中',iter([shape]),random.Random(7),style=bounded)[0]
                enlarged=hand_layout.row('中',iter([shape]),random.Random(7),style=bounded,
                                          char_styles=[{'size':2.5}])[0]
                assert abs(max(normal.shape)-84.7*sizes['中'])<3
                assert abs(max(enlarged.shape)-2.5*84.7*sizes['中'])<4
            with patch.object(hand_layout,'row',side_effect=lambda *args:(np.full((30,20),255,np.uint8),0)):
                normal=hand_layout.compose(['a','b','c'],[],random.Random(1),jitter=0,leading=1.2)
                loose=hand_layout.compose(['a','b','c'],[],random.Random(1),jitter=0,leading=.75)
                tight=hand_layout.compose(['a','b','c'],[],random.Random(1),jitter=0,leading=.25)
                assert tight.height<loose.height<normal.height
                assert normal.height>250
            mask=ImageOps.expand(Image.new('L',(20,20),255),18)
            for orientation in (0,1):
                for mm in (0,12,24,50):
                    page=window.make_a4_pages(mask,70,120,1,'#000000',orientation,margin_mm=mm)[0]
                    assert page.size==window.a4_pixels(orientation)
                    pos=round(mm*1240/210)
                    assert ImageOps.invert(page).getbbox()==(pos,pos,pos+20,pos+20)
            sample="China’s goals for near-Earth research.\n\nUAVs and safety-management systems."
            for width in (.5,4,10,80):
                wrapped=tools.wrap_text(sample,width)
                assert wrapped.split()==sample.split() and '\n\n' in wrapped
            assert len(tools.wrap_text('明月松间照',2).splitlines())==3
            rows=[(np.full((25,100),255,np.uint8),y) for y in (0,30,60)]
            assert [m.height-36 for m in hand_layout.page_masks(rows,55)]==[55,25]
            if tools.info()['英数']['ready']:
                # Check actual measured breaks, including apostrophes and long words.
                words=[]
                ranges=hand_layout.line_ranges
                def trace(line,positions,width):
                    positions=list(positions)
                    for first,end in ranges(line,positions,width):
                        words.extend(line[positions[first][0]:positions[end-1][0]+1].split())
                        yield first,end
                with patch.object(hand_layout,'line_ranges',trace):
                    masks=list(tools.handwriting_pages(sample,78,370,360,1,1.2,1,0,None,1))
                assert len(masks)>1 and words==sample.split()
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
