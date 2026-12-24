# SPDX-License-Identifier: AGPL-3.0-only
"""Local interaction checks for the studio. No live tablet or AI connection."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtCore import Qt,QEvent,QAbstractAnimation,QTimer
from PySide6.QtGui import QHelpEvent,QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QToolTip

from handwriting.assistant import ink_ai
from handwriting.render import ink_preload
from handwriting.ui import ink_widgets
from handwriting.ui import studio


class StudioInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.app.setStyle('Fusion')

    def setUp(self):
        root=Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(ink_ai,'SETTINGS',root/'ai.json'))
        self.enterContext(patch.object(ink_preload,'selection'))
        self.enterContext(patch.object(studio.TabletPanel,'bind',lambda *args:None))
        self.enterContext(patch.object(ink_ai.Config,'load',return_value=ink_ai.Config(ink_ai.DEEPSEEK,ink_ai.FLASH,assist=True,vision=True)))
        self.enterContext(patch.object(studio.Studio,'preview',lambda *args:None))
        self.enterContext(patch.object(studio.ink_modes,'available',
                          return_value={name:'' for name in studio.ink_release.variants()}))
        self.win=studio.Studio()
        self.addCleanup(self.win.close)
        self.win.setAttribute(Qt.WA_DontShowOnScreen)
        self.win.setStyleSheet(studio.STYLE)
        self.win.show()
        self.app.processEvents()

    def test_badges_hover_and_local_mode(self):
        w=self.win
        notices=(w.assist_state,w.train_notice,w.export_notice,w.chat_notice,
                 w.critique_notice,w.verify_notice,w.assist_info)
        for badge in notices:
            self.assertIsInstance(badge,ink_widgets.HintBadge)
            self.assertEqual(badge.width(),badge.height())
            self.assertTrue(badge.text())
            self.assertEqual(badge.text(),badge.toolTip())
            self.assertEqual(badge.text(),badge.accessibleDescription())
        badge=w.assist_state
        point=badge.rect().center()
        with patch.object(QToolTip,'showText') as tip:
            self.app.sendEvent(badge,QHelpEvent(QEvent.ToolTip,point,badge.mapToGlobal(point)))
            self.assertIn('整页',tip.call_args.args[1])
            self.assertRegex(tip.call_args.args[1],r'每页最多请求 \d+ 次。')
            self.assertEqual(''.join(tip.call_args.args[1].split()),''.join(badge.text().split()))
            self.win.writer.setFocus()
            badge.setFocus(Qt.TabFocusReason)
            if badge.hasFocus():
                self.assertGreaterEqual(tip.call_count,2)
        w.note_mode.setCurrentIndex(0)
        self.assertIn('快速识别',badge.toolTip())
        w.model_checks['英数'].setChecked(False)
        self.assertEqual(w.train_notice.objectName(),'offline')
        w.config=ink_ai.Config()
        w.refresh()
        for badge in notices[:3]:
            self.assertEqual(badge.objectName(),'offline')
            self.assertIn('本地',badge.toolTip())
        w.mode.setCurrentIndex(w.mode.findData('全部'))
        self.assertTrue(w.train_caution.isVisible())

    def test_transitions_and_selection(self):
        w=self.win
        w.resize(1040,700)
        for i in (1,2,4,3,2,0,1):
            w.nav[i].click()
            self.app.processEvents()
            self.assertEqual(w.pages.currentIndex(),i)
            self.assertEqual(w.pages.currentWidget().horizontalScrollBar().maximum(),0)
        w.test_text.setPlainText('山水')
        cursor=w.test_text.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(1,QTextCursor.KeepAnchor)
        w.test_text.setTextCursor(cursor)
        w.format_group.button(1).click()
        w.char_controls[0].setValue(140)
        w.apply_char_style()
        w.format_group.button(0).click()
        QTest.qWait(260)
        for stack in (w.pages,w.format_pages):
            self.assertTrue(stack.cover.isHidden())
            self.assertTrue(stack.cover.pixmap().isNull())
        self.assertEqual([s['size'] for s in w.selected_char_styles('山水')],[1.4,1.0])
        self.assertFalse(w.save_pdf_btn.isEnabled())

    def test_draft_and_badge_on_permission_change(self):
        w=self.win
        w.select(2)
        with patch.object(studio.tools,'agent') as remote:
            w.starters[0].click()
            self.assertIn('横线纸',w.request.toPlainText())
            self.assertEqual(w.chat_stack.currentIndex(),0)
            w.presets['逐空填写'].click()
            self.assertIn('1',w.preset_count.text())
            w.bubble('我','<文本>')
            self.assertIn('<文本>',w.chat.toPlainText())
            self.assertEqual(w.chat_stack.currentIndex(),1)
            w.clear_chat()
            self.assertFalse(w.request.toPlainText())
            self.assertEqual(w.chat_stack.currentIndex(),0)
            w.full_access=True
            w.show_scope()
            self.assertTrue(w.chat_warning.isVisible())
            self.assertIn('免确认',w.chat_notice.toolTip())
            remote.assert_not_called()

    def test_task_animation_stops_and_controls_recover(self):
        w=self.win
        wait=threading.Event()
        w.launch('测试',lambda p,c:wait.wait(2))
        try:
            self.assertTrue(w.runtime.isVisible())
            self.assertEqual(w.dot.phase.state(),QAbstractAnimation.Running)
            self.assertFalse(w.writer.isEnabled())
            QTest.qWait(65)
            self.assertFalse(w.dot.grab().isNull())
        finally:
            wait.set()
        end=time.monotonic()+5
        while w.running and time.monotonic()<end:
            QTest.qWait(10)
        self.assertFalse(w.running)
        self.assertEqual(w.dot.phase.state(),QAbstractAnimation.Stopped)
        self.assertFalse(w.runtime.isVisible())
        self.assertTrue(w.writer.isEnabled())
        self.assertFalse(w.save_image_btn.isEnabled())

    def test_reduce_motion_persists_without_saving_ai(self):
        w=self.win
        w.select(2)
        w.reduced_motion.click()
        w.select(0)
        self.assertTrue(w.pages.cover.isHidden())
        self.assertEqual(w.pages.fade.state(),QAbstractAnimation.Stopped)
        self.assertTrue(w.ui_settings.value('reducedMotion',False,type=bool))
        self.assertFalse(ink_ai.SETTINGS.exists())
        w.reduced_motion.click()
        self.assertTrue(w.pages.animate)

    def test_long_locations_keep_the_full_selection(self):
        w=self.win
        w.resize(1040,700)
        for page,field,value in (
            (0,w.tablet.address,'http://192.0.2.1:2368/handwriting/'+'sample'*20),
            (3,w.work_dir,'D:/'+('档案/'*24)+'工作室'),
        ):
            w.select(page)
            field.setText(value)
            field.clearFocus()
            self.app.processEvents()
            self.assertFalse(field.grab().isNull())
            self.assertTrue(field.isReadOnly())
            self.assertEqual(field.toolTip(),value)
            field.selectAll()
            self.assertEqual(field.selectedText(),value)
            self.assertEqual(w.pages.currentWidget().horizontalScrollBar().maximum(),0)

    def test_seal_opens_only_after_five_clicks(self):
        w=self.win
        for _ in range(4):
            w.brand_mark.click()
        self.assertIsNone(self.app.activeModalWidget())
        observed=[]
        def check_note():
            note=self.app.activeModalWidget()
            if not note:
                return
            try:
                mark=note.findChild(ink_widgets.EasterStroke)
                mark.pen.setCurrentTime(mark.pen.duration())
                observed.append((mark.accessibleName(),mark.grab().isNull()))
            finally:
                note.reject()
        QTimer.singleShot(20,check_note)
        w.brand_mark.click()
        self.assertEqual(observed,[('见字如面',False)])
        self.assertEqual(w.pages.currentIndex(),0)


if __name__=='__main__':
    unittest.main()
