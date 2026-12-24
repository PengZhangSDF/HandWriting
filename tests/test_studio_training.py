# SPDX-License-Identifier: AGPL-3.0-only
"""Regression checks for training selection, per-mode updates and tablet sessions."""
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, call
from urllib.parse import urlsplit

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")

from handwriting.assistant import ink_ai
from handwriting.render import ink_modes
from handwriting.capture import ink_recorder
from handwriting.render import ink_release
from handwriting.training import ink_training
from handwriting import profiles
from handwriting.ui import studio


def sentence_example(task):
    strokes=[]
    for i in range(len(task["text"])):
        points=[dict(x=30+90*i+10*j,y=65+12*j,t=100*i+15*j,rawTime=100*i+15*j,
                     phase=phase,width=3,pressure=pressure)
                for j,(phase,pressure) in enumerate([("down",.15),("move",.4),("up",0)])]
        strokes.append(dict(tool="pen",points=points))
    return dict(schema="paperink/1",source="webkit-pointer",canvas=dict(width=1000,height=200,unit="css-px"),
                strokes=strokes,label=task["text"],sentence=task)


class StudioTrainingTests(unittest.TestCase):
    def setUp(self):
        from tests.r4_samples import synthetic_alphabet
        synthetic_alphabet(self)
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.registry=profiles.Registry(self.root)
        self.enterContext(patch.object(profiles,"registry",self.registry))
        self.addCleanup(profiles.activate,profiles.current)
        self.p=self.registry.create("新笔迹")
        profiles.activate(self.p)
        self.config=ink_ai.Config(assist=False)
        self.enterContext(patch("handwriting.render.ink_preload.selection"))

    def test_selective_install(self):
        stage=self.root/"stage"
        stage.mkdir()
        import numpy as np
        from handwriting.render import ink_r4_refs
        mode="inkr4-ipad"
        target=ink_release.reference_path(self.p, mode, writing=True)
        def install(x):
            refs={c:np.float32([[0,0,1,.1],[x,2,-1,.2]]) for c in "山水日月人天"}
            ink_r4_refs.save(stage,mode,refs,"测试")
            ink_training.install_reference(self.p,mode,stage)
            return (stage/target.name).read_bytes()
        first=install(1)
        self.assertEqual(list(ink_modes.choices()),[mode])
        self.assertEqual(studio.tools.info()["汉字"]["samples"],6)
        sentinel=self.p.models/"writer.pt"
        sentinel.write_bytes(b"untouched")
        second=install(2)
        self.assertEqual(sentinel.read_bytes(),b"untouched")
        self.assertEqual(target.read_bytes(),second)
        self.assertEqual(next((self.p.models/"legacy").glob("*/inkr4-ipad.npz")).read_bytes(),first)
        (stage/target.name).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            ink_training.install_reference(self.p,mode,stage)
        self.assertEqual(target.read_bytes(),second)

    def test_queue(self):
        with patch.object(ink_training,"train",side_effect=[ValueError("缺样本"),"ok","ok"]) as run, \
                patch.object(ink_modes,"select") as select:
            modes=["inkr4-photo","inkr4-ipad","英数","英数"]
            log=[]
            cancel=lambda:None
            done,errors=ink_training.train_selected(self.config,modes,log.append,cancel,
                                                   sources={"photo":"photos","ipad":"paths"})
            self.assertEqual(done,["inkr4-ipad","英数"])
            self.assertEqual(len(errors),1)
            select.assert_called_once_with("inkr4-ipad")
            self.assertEqual(run.call_args_list,[
                call(self.config,key,log.append,cancel,source=source)
                for key,source in zip(modes,["photos","paths",None])])
        with self.assertRaises(ValueError):
            ink_training.train_selected(self.config,[],log.append,cancel)
        with patch.object(ink_training,"train",side_effect=studio.Stopped) as run:
            with self.assertRaises(studio.Stopped):
                ink_training.train_selected(self.config,modes,log.append,cancel)
            self.assertEqual(run.call_count,1)

    def test_https_recording(self):
        ip=ink_recorder.LOCAL
        for value in ("http://bad.example","https://bad.example/a","https://user@bad.example",
                      "https://bad.example:65536","https://bad.example:abc","https://bad example",""):
            with self.assertRaises(ValueError):
                ink_recorder.https_origin(value)
        self.assertEqual(ink_recorder.https_origin(" https://Ink.Example:443/ "),"https://ink.example")
        with socket.socket() as sock:
            sock.bind((ip,0))
            port=sock.getsockname()[1]
            sock.listen()
            with self.assertRaises(OSError):
                ink_recorder.Session(self.p,ip,public_origin="https://ink.example",port=port)

        origin="https://ink.example:8443"
        session=ink_recorder.Session(self.p,ip,public_origin=origin+"/",port=port)
        self.addCleanup(session.close)
        self.assertEqual(session.url,origin+session.server.prefix)
        self.assertEqual(session.local_url,f"http://{ip}:{port}"+session.server.prefix)
        def request(route,doc=None,host="ink.example:8443",source=origin):
            conn=HTTPConnection(ip,port,timeout=3)
            try:
                body=json.dumps(doc).encode() if doc else None
                conn.request("POST" if doc else "GET",session.server.prefix+route,body,
                             {"Host":host,"Origin":source,"Content-Type":"application/json"})
                response=conn.getresponse()
                return response.status,response.read()
            finally:
                conn.close()
        self.assertEqual(request("progress",host="other.example")[0],404)
        self.assertEqual(request("api/lines")[0],404)
        status,body=request("progress")
        self.assertEqual(status,200)
        data=json.loads(body)
        self.assertEqual((data["mode"],data["total"],data["studio"]),("sentence",40,True))
        task={k:data[k] for k in ("text","split","index","total","profile")}
        doc=sentence_example(task)
        self.assertEqual(request("sentence",doc,source="https://other.example")[0],403)
        self.assertEqual(request("sentence2",doc)[0],403)
        task["profile"]="another"
        self.assertEqual(request("sentence",doc)[0],400)
        task["profile"]=self.p.id
        self.assertEqual(request("sentence",doc)[0],201)
        # A reverse proxy may rewrite Host to the local target.
        self.assertEqual(request("sentence",doc,host=session.server.host)[0],201)
        self.assertEqual(json.loads(request("sentence-progress")[1])["index"],1)
        for mode,expected in (("han",250),("symbols",100)):
            progress=json.loads(request(mode+"-progress")[1])
            self.assertEqual((progress["index"],progress["total"]),(0,expected))
        self.assertEqual(ink_recorder.sentence_progress(self.p)["index"],1)
        self.assertEqual(ink_recorder.sentence_progress(self.registry.create("另一个人"))["index"],0)

    def test_training_requires_review_and_matching_profile(self):
        from pencil.collection import commit
        from pencil.sentence_alignment import save_alignment
        from handwriting.training.ink_r4_train import collect as load_examples
        task=dict(ink_recorder.sentence_progress(self.p),profile=self.p.id)
        folder=self.p.root/"pencil"/"recordings"
        commit(folder,sentence_example(task),sentences="sentence",profile=self.p.id)
        name="line-0001.json"
        cuts=[dict(stroke_index=i,point_index=0) for i in range(1,len(task["text"]))]
        save_alignment(name,cuts,root=self.p.root)
        with self.assertRaisesRegex(ValueError,"复核整句"):
            load_examples(self.p,"inkr4-ipad")
        save_alignment(name,cuts,root=self.p.root,reviewed=True,overwrite=True)
        for mode in ("inkr4-ipad","inkr4-photo"):
            refs,_=load_examples(self.p,mode)
            self.assertEqual(set(refs),set(task["text"]))
            self.assertTrue(all((e.shape[1]==4)==mode.endswith("ipad") for e in refs.values()))
        foreign=profiles.Profile("foreign","另一份",self.p.root)
        with self.assertRaisesRegex(ValueError,"复核整句"):
            load_examples(foreign,"inkr4-ipad")
        path=folder/"sentences"/name
        path.write_bytes(path.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"复核整句"):
            load_examples(self.p,"inkr4-ipad")

    def test_existing_sentence_batch(self):
        from pencil.collection import commit
        from pencil.sentence_alignment import records,save_alignment
        from handwriting.training.ink_r4_train import collect as load_examples
        folder=self.p.root/"pencil"/"recordings"
        task=ink_recorder.sentence_progress(self.p)
        commit(folder,sentence_example(task),sentences=True)
        self.assertEqual(ink_recorder.sentence_progress(self.p)["index"],1)
        cuts=[dict(stroke_index=i,point_index=0) for i in range(1,len(task["text"]))]
        save_alignment("line-0001.json",cuts,root=self.p.root,reviewed=True)
        self.assertEqual(set(load_examples(self.p,"inkr4-ipad")[0]),set(task["text"]))
        # A later batch shares this directory but must not affect the first 40.
        (folder/"sentences"/"line-0041.json").write_text("{}")
        self.assertEqual(len(records(root=self.p.root,limit=40)),1)
        self.assertEqual(ink_recorder.sentence_progress(self.p)["index"],1)

    def test_network_modes_without_wifi(self):
        app=studio.QApplication.instance() or studio.QApplication([])
        self.enterContext(patch.object(ink_recorder,"addresses",return_value=[]))
        panel=studio.TabletPanel()
        self.addCleanup(panel.close_all)
        with patch("handwriting.ui.ink_tablet.QDesktopServices.openUrl", return_value=True) as opened:
            panel.devices.click()
            path=Path(opened.call_args.args[0].toLocalFile())
            self.assertEqual(path.name,"devices.html")
            self.assertTrue(path.is_file())
            self.assertIsNone(panel.session)
        panel.bind(self.p)
        self.assertIn("整句 0/40",panel.counts.text())
        self.assertEqual(panel.network.currentData(),"127.0.0.1")
        self.assertIn("仅限本机",panel.hint.text())
        self.assertTrue(panel.session.url.startswith("http://127.0.0.1:"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            panel.port.setValue(sock.getsockname()[1])
        panel.network.setCurrentIndex(panel.network.findData("https"))
        panel.public.setText("https://ink.example:8443/")
        panel.connect_address()
        url=panel.session.url
        self.assertTrue(url.startswith("https://ink.example:8443/"))
        self.assertIn(panel.session.server.host,panel.hint.text())
        self.assertFalse(panel.code.pixmap().isNull())
        panel.toggle_session()
        self.assertFalse(panel.address.text())
        panel.toggle_session()
        self.assertEqual(panel.network.currentData(),"https")
        self.assertNotEqual(panel.session.url,url)
        panel.public.setText("http://test.example")
        panel.connect_address()
        self.assertIsNone(panel.session)
        self.assertFalse(panel.copy.isEnabled())
        self.assertIn("HTTPS",panel.hint.text())
        panel.close()
        app.processEvents()

    def test_default_is_local_even_with_network_adapters(self):
        app=studio.QApplication.instance() or studio.QApplication([])
        with (patch.object(ink_recorder, "addresses", return_value=[("192.0.2.3", "LAN")]),
              patch.dict(os.environ, {"PENCIL_PUBLIC_ORIGIN": ""})):
            panel=studio.TabletPanel()
            self.addCleanup(panel.close_all)
            panel.bind(self.p)
            self.assertEqual(panel.network.currentData(), "127.0.0.1")
            self.assertEqual(panel.session.server.server_address[0], "127.0.0.1")
            self.assertEqual(panel.public.text(), "")
            panel.close()
            app.processEvents()

    def test_no_shared_models_still_allows_capture(self):
        app = studio.QApplication.instance() or studio.QApplication([])
        with (patch.object(ink_ai, "SETTINGS", self.root / "settings.json"),
              patch.object(ink_release, "STORE", self.root / "missing"),
              patch.dict(os.environ, {"PENCIL_PUBLIC_ORIGIN": ""})):
            win = studio.Studio()
            try:
                self.assertTrue(any("墨忆 R4 暂不可用" in line for line in win.logs))
                self.assertEqual(win.tablet.session.server.server_address[0], "127.0.0.1")
                with self.assertRaisesRegex(ValueError, "请先.*安装"):
                    ink_training.train_reference(self.p, "inkr4-photo", print, lambda: None)
            finally:
                win.close()
                app.processEvents()

    def test_controls_and_session(self):
        app=studio.QApplication.instance() or studio.QApplication([])
        self.enterContext(patch.object(ink_ai,"SETTINGS",self.root/"settings.json"))
        self.enterContext(patch.object(ink_recorder,"addresses",return_value=[("127.0.0.1","测试")]))
        self.enterContext(patch.object(ink_release, "check_variant"))
        win=studio.Studio()
        self.addCleanup(win.close)
        self.assertEqual(win.selected_models(),("inkr4-ipad","英数"))
        self.assertEqual(win.model_checks["inkr4-ipad"].text(), f"{ink_release.DISPLAY} · 动态")
        self.assertIn("Ink Memory", win.model_checks["inkr4-ipad"].accessibleName())
        with patch.object(win.tablet, "open_devices") as devices:
            win.guide.anchorClicked.emit(studio.QUrl("pencil/devices.html"))
            win.guide.anchorClicked.emit(studio.QUrl("other.html"))
            devices.assert_called_once_with()
        self.assertEqual(set(win.model_checks),{"inkr4-ipad","inkr4-photo","英数"})
        for box in win.model_checks.values():
            box.setChecked(False)
        self.assertFalse(win.train_button.isEnabled())
        win.model_checks["inkr4-photo"].setChecked(True)
        self.assertTrue(win.train_button.isEnabled())
        self.assertEqual(win.selected_models(),("inkr4-photo",))
        self.assertFalse(win.custom_source.isHidden())
        win.model_checks["英数"].setChecked(True)
        win.model_checks["inkr4-photo"].setChecked(False)
        self.assertTrue(win.custom_source.isHidden())
        first=win.tablet.session
        def status(session):
            addr=urlsplit(session.url)
            conn=HTTPConnection(addr.hostname,addr.port,timeout=3)
            try:
                conn.request("GET",addr.path+"progress")
                response=conn.getresponse()
                self.assertEqual(response.status,200)
                return json.loads(response.read())
            finally:
                conn.close()
        self.assertEqual(status(first)["profile"],self.p.id)
        from pencil.collection import commit
        task=dict(ink_recorder.sentence_progress(self.p),profile=self.p.id)
        commit(self.p.root/"pencil"/"recordings",sentence_example(task),sentences="sentence",profile=self.p.id)
        win.tablet.check_progress()
        self.assertIn("整句 1/40",win.tablet.counts.text())
        self.assertFalse(win.tablet.review_button.isHidden())
        with patch("handwriting.ui.ink_tablet.QDesktopServices.openUrl",return_value=True):
            win.tablet.open_review()
        review=win.tablet.review
        self.assertEqual(review.server.root,self.p.root)
        self.assertEqual(review.server.server_address[0],"127.0.0.1")
        other=ink_recorder.Session(self.p,"127.0.0.1")
        try:
            self.assertNotEqual(first.server.server_port,other.server.server_port)
            info=status(other)
            self.assertEqual(info["profile"],self.p.id)
            self.assertEqual(info["index"],1)
        finally:
            other.close()
        win.change(lambda:self.registry.create("另一份"))
        next_session=win.tablet.session
        self.assertFalse(first.thread.is_alive())
        self.assertFalse(review.thread.is_alive())
        self.assertTrue(win.tablet.review_button.isHidden())
        self.assertNotEqual(first.url,next_session.url)
        self.assertEqual(status(next_session)["profile"],profiles.current.id)
        self.assertEqual(status(next_session)["index"],0)
        win.close()
        app.processEvents()
        self.assertFalse(next_session.thread.is_alive())


if __name__=="__main__":
    unittest.main()
