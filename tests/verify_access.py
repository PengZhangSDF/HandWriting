# SPDX-License-Identifier: AGPL-3.0-only
"""Offline permission and disclosure checks. Use only synthetic files and a private Qt window."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch, Mock

from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QMessageBox, QPushButton

from handwriting.assistant import ink_ai as ai
from handwriting.assistant import ink_access as access
from handwriting.training import ink_training as training
from handwriting.assistant import ink_tools as tools
from handwriting import profiles
from handwriting.ui import studio


def noop(*args):
    pass


def denied(action):
    try:
        action()
    except access.AccessDenied:
        return
    raise AssertionError('Unapproved access succeeded')


def exercise(root):
    reg=profiles.registry
    writer=reg.create('模拟档案')
    profiles.activate(writer)
    scope=access.Access()
    assert scope.directory('.')=={'names':[], 'truncated':False}
    folder=root/'作品'
    folder.mkdir()
    doc=folder/'练习.txt'
    doc.write_text('工作目录内',encoding='utf8')
    (writer.models/'demo.txt').write_text('模型目录内',encoding='utf8')
    writer=reg.set_workdir(writer.id,access.choose_work(folder))
    profiles.activate(writer)
    assert profiles.Registry(root).get()==writer and reg.get('original').work is None
    outside=root/'资料'
    outside.mkdir()
    note=outside/'另一个文件.txt'
    note.write_text('选中后读取',encoding='utf8')
    img=outside/'图.png'
    Image.new('RGB',(80,60),'white').save(img)
    pdf=folder/'试题.pdf'
    Image.new('RGB',(80,60),'white').save(pdf)
    cfg=ai.Config(endpoint='https://example.invalid',model='mock-vision',vision=True,assist=True)
    cfg.save()
    allow=Mock(return_value=True)
    box=tools.Toolbox([],access.Access(prompt=allow))
    assert '工作目录内' in box.call('read_file',{'path':doc.name})[0]
    assert '模型目录内' in box.call('read_file',{'path':'demo.txt','root':'models'})[0]
    assert 'demo.txt' in box.call('list_files',{'root':'models','path':'.'})[0]
    assert box.call('read_file',{'path':pdf.name})[1][0].width>0
    assert '英数' in box.call('model_info',{})[0]
    allow.assert_not_called()
    for _ in range(2):
        assert note.name in box.call('list_files',{'path':str(outside)})[0]
        assert '选中后读取' in box.call('read_file',{'path':str(note)})[0]
    assert [c.args for c in allow.call_args_list]==[(outside,'列出目录'),(note,'读取文件')]
    access.Access(prompt=allow).authorize(note)
    assert allow.call_count==3
    restricted=tools.Toolbox([img])
    denied(lambda:restricted.call('list_files',{'path':str(outside)}))
    denied(lambda:restricted.call('read_file',{'path':str(Path('..')/outside.name/note.name)}))
    for name in ('read_file','render','find_blanks','fill_blanks'):
        denied(lambda:restricted.call(name,{'file':1}))
    with patch.object(tools,'ask') as remote:
        denied(lambda:tools.agent(cfg,'测试',[note],[],noop,noop))
        remote.assert_not_called()
        remote.return_value=json.dumps({'tool':'read_file','args':{'path':str(note)}})
        denied(lambda:tools.agent(cfg,'测试',[],[],noop,noop))
        assert remote.call_count==1
    with patch.object(training,'ask') as remote, patch.object(training.Image,'open') as image_open:
        denied(lambda:training.analyse(img,cfg,noop,noop))
        image_open.assert_not_called()
        remote.assert_not_called()
    full=tools.Toolbox([],access.Access(full=True))
    assert '选中后读取' in full.call('read_file',{'path':str(note)})[0]
    denied(lambda:full.call('read_file',{'path':str(ai.SETTINGS)}))
    denied(lambda:full.call('list_files',{'path':str(ai.SETTINGS.parent)}))
    denied(lambda:full.access.new_file(outside/'new.txt').__enter__())
    assert not (outside/'new.txt').exists()
    full.call('export_file',{'format':'txt','text':'测试','path':str(note)})
    assert full.outputs[-1].parent==folder and note.read_text('utf8')=='选中后读取'
    try:
        with full.access.new_file(doc):
            raise AssertionError('Replaced an existing file')
    except FileExistsError:
        assert doc.read_text('utf8')=='工作目录内'
    other=reg.create('另一档案')
    denied(lambda:access.Access(other).authorize(doc))
    denied(lambda:access.Access(other).authorize(writer.models/'demo.txt'))
    profiles.activate(reg.select(writer.id))
    return note,img,other


def gui(app,note,img,other):
    w=studio.Studio()
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    app.processEvents()
    assert w.mode_indicator.text()==access.WORKSPACE and not w.task_access().full
    assert len(w.findChildren(QLabel,'aiNotice'))==6
    assert '整页' in w.assist_state.text() and '训练' in w.train_notice.text()
    assert '生成说明' in w.export_notice.text() and '复核' in w.chat_notice.text()
    w.commit_config(replace(w.config,assist=False))
    assert len(w.findChildren(QLabel,'offline'))==3
    assert all('本地' in item.text() for item in w.findChildren(QLabel,'offline'))
    w.commit_config(replace(w.config,assist=True))

    seen=[]
    def answer(accept,high=False):
        d=app.activeModalWidget()
        if d is None:
            if w.running:
                QTimer.singleShot(10,lambda:answer(accept,high))
            return
        d.setAttribute(Qt.WA_DontShowOnScreen)
        buttons={b.text():b for b in d.findChildren(QPushButton)}
        cancel=buttons['取消' if high else '拒绝']
        ok=buttons['确认开启完全访问权限' if high else '仅本次任务允许']
        seen.append((high,cancel.isDefault(),ok.isEnabled()))
        if high and accept:
            d.findChild(QCheckBox).click()
        (ok if accept else cancel).click()

    def wait():
        timeout=time.monotonic()+8
        while w.running and time.monotonic()<timeout:
            app.processEvents()
            time.sleep(.01)
        assert not w.running,'permission request did not finish'

    for allow in (False,True):
        scope=w.task_access()
        result=[]
        def read(*_):
            with scope.reader(note) as stream:
                return stream.read().decode('utf8')
        QTimer.singleShot(10,lambda:answer(allow))
        w.launch('测试文件读取',read,result.append)
        wait()
        assert result==(['选中后读取'] if allow else [])
    assert seen==[(False,True,True)]*2
    with patch.object(training,'ask') as remote:
        QTimer.singleShot(10,lambda:answer(False))
        w.enqueue([str(img),str(img)])
        wait()
        assert not w.training_queue and len(seen)==3
        remote.assert_not_called()
    w.show_permissions()
    for allow in (False,True):
        QTimer.singleShot(10,lambda:answer(allow,True))
        w.toggle_access()
        assert seen[-1]==(True,True,False)
        assert w.full_access is allow
    assert w.mode_indicator.text()==access.FULL and w.task_access().full
    w.history=['previous']
    w.toggle_access()
    assert not w.history and not w.full_access
    with patch.object(w,'access_dialog',return_value=True):
        w.toggle_access()
        w.reset_workspace()
        assert not w.full_access and profiles.current.work is None
        w.toggle_access()
        w.commit_config(replace(w.config,model='offline-test'))
        assert not w.full_access
        w.toggle_access()
        w.change(lambda:profiles.registry.select(other.id))
        assert not w.full_access and w.mode_indicator.text()==access.WORKSPACE
    w.close()


def verify():
    app=QApplication.instance() or QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet(studio.STYLE)
    previous=profiles.current
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        with (patch.object(profiles,'registry',profiles.Registry(root)),
              patch.object(ai,'SETTINGS',root/'settings'/'ai.json'),
              patch.object(QMessageBox,'warning') as warning,
              patch.object(ai.request,'build_opener',side_effect=AssertionError('Network disabled')) as network):
            try:
                gui(app,*exercise(root))
                warning.assert_not_called()
                network.assert_not_called()
            finally:
                profiles.activate(previous)
    print('Access and AI disclosure checks passed')


if __name__=='__main__':
    verify()
