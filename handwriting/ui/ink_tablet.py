# SPDX-License-Identifier: AGPL-3.0-only
"""Recorder address, live progress and QR code for the training page."""
import os
from handwriting import PROJECT_ROOT

import cv2
from PIL import Image, ImageOps
from PySide6.QtCore import QTimer, Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QComboBox, QFrame, QLineEdit, QSizePolicy, QSpinBox, QWidget

from handwriting.capture import ink_recorder
from handwriting.ui.ink_widgets import LocationField, button, label, layout, pixmap, row


class TabletPanel(QFrame):
    received = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.session = None
        self.review = None
        self.profile = None
        self.stamps = None
        panel = layout(self, gap=7, pad=14)
        body = row(panel, gap=12)
        connection = layout(gap=1)
        body.addLayout(connection)
        self.code = label(connection,"平板","muted")
        self.code.setFixedSize(116,116)
        self.code.setAlignment(Qt.AlignCenter)
        self.review_button = button(connection,"复核整句",self.open_review,style="link")
        self.review_button.setToolTip("在本机核对整句中的字与字之间的分界，复核完成后可用于训练。")
        self.review_button.hide()
        details = layout(gap=5)
        body.addLayout(details,1)
        title = row(details,gap=9)
        label(title,"平板录入","heading",stretch=1)
        self.devices = button(title,"试笔与支持列表",self.open_devices,style="link")
        self.devices.setToolTip("查看手写笔与平板组合。在录入设备上打开同名链接测试压感。")
        self.counts = label(details,"","small",True)
        self.hint = label(details,"","small",True)
        address = row(details,gap=4)
        self.address = LocationField(Qt.ElideRight)
        self.address.setAccessibleName("平板录入地址")
        self.address.setStyleSheet("font-size:12px;padding:5px 7px;")
        address.addWidget(self.address,1)
        self.copy = button(address,"复制",self.copy_address,"copy","link")
        self.tunnel = QWidget()
        panel.addWidget(self.tunnel)
        settings = layout(self.tunnel,h=True,gap=4)
        self.public = QLineEdit(os.getenv("PENCIL_PUBLIC_ORIGIN") or ink_recorder.DEFAULT_ORIGIN)
        self.public.setPlaceholderText("https://域名:外网端口")
        self.public.setAccessibleName("HTTPS 穿透地址")
        self.public.setToolTip("输入穿透域名，可含外网端口。随机路径由工作室生成。")
        self.public.setStyleSheet("font-size:12px;padding:5px 7px;")
        settings.addWidget(self.public,1)
        self.port = QSpinBox()
        self.port.setRange(1,65535)
        self.port.setValue(ink_recorder.LOCAL_PORT)
        self.port.setPrefix("本地 ")
        self.port.setButtonSymbols(QSpinBox.NoButtons)
        self.port.setFixedWidth(85)
        self.port.setToolTip("穿透客户端连接的本机 HTTP 端口")
        self.port.setStyleSheet("font-size:12px;padding:5px;")
        settings.addWidget(self.port)
        button(settings,"应用",self.connect_address,style="link")
        self.public.returnPressed.connect(self.connect_address)
        self.public.textEdited.connect(self.pending_settings)
        self.port.valueChanged.connect(self.pending_settings)
        self.tunnel.hide()
        controls = row(details,gap=5)
        self.network = QComboBox()
        self.network.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
        self.network.setAccessibleName("平板连接方式")
        self.network.setStyleSheet("font-size:12px;padding:5px 24px 5px 7px;")
        self.network.activated.connect(self.connect_address)
        controls.addWidget(self.network,1)
        button(controls,"刷新",self.refresh_network,"refresh","link")
        self.toggle = button(controls,"停止",self.toggle_session,style="link")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.check_progress)
        self.timer.start(1200)

    def bind(self,profile):
        if self.profile and (self.profile.id,self.profile.root) == (profile.id,profile.root):
            return
        self.close_all()
        self.profile = profile
        self.stamps = None
        self.check_progress()
        self.refresh_network()

    def refresh_network(self):
        previous = self.network.currentData()
        self.network.clear()
        self.network.addItem("本机  ·  127.0.0.1",ink_recorder.LOCAL)
        for ip, name in ink_recorder.addresses():
            if ip != ink_recorder.LOCAL:
                self.network.addItem(f"{name}  ·  {ip}",ip)
        self.network.addItem("HTTPS 穿透","https")
        index = self.network.findData(previous)
        if index >= 0:
            self.network.setCurrentIndex(index)
        self.public.setCursorPosition(0)
        self.connect_address()

    def pending_settings(self):
        self.hint.setText("修改后点「应用」生成新链接，原链接随即失效。")

    def connect_address(self):
        self.stop()
        mode = self.network.currentData()
        tunnel = mode == "https"
        self.tunnel.setVisible(tunnel)
        port = self.port.value()
        try:
            if tunnel:
                self.session = ink_recorder.Session(self.profile,ink_recorder.LOCAL,
                    public_origin=self.public.text(),port=port)
            else:
                self.session = ink_recorder.Session(self.profile,mode)
        except ValueError as exc:
            self.hint.setText(str(exc))
            return
        except OSError as exc:
            self.hint.setText(f"本机端口 {port} 被占用或不可用，请检查穿透目标或更换端口。" if tunnel
                              else "启动失败，请更换网络或刷新。")
            self.hint.setToolTip(str(exc))
            return
        url = self.session.url
        if tunnel:
            self.hint.setText(f"隧道转发至 http://{self.session.server.host}")
            self.hint.setToolTip("需启动穿透客户端并使用可信证书。本机测试地址为 " + self.session.local_url)
        elif mode == ink_recorder.LOCAL:
            self.hint.setText("仅限本机打开。其他设备请选择局域网或 HTTPS 穿透。")
        else:
            self.hint.setText("平板连接同一可信 Wi-Fi 后扫码录入。")
            self.hint.setToolTip("局域网 HTTP 未加密。刷新、停止或切换档案后旧地址失效。")
        self.address.setText(url)
        self.address.setCursorPosition(0)
        self.copy.setEnabled(True)
        self.copy.setText("复制")
        self.toggle.setText("停止")
        if mode == ink_recorder.LOCAL:
            self.code.setText("仅本机\n127.0.0.1")
            return
        try:
            ink = cv2.QRCodeEncoder_create().encode(url)
            qr = ImageOps.expand(Image.fromarray(ink),2,fill=255)
            size = max(1,self.code.width() // qr.width) * qr.width
            self.code.setPixmap(pixmap(qr.resize((size,size),Image.Resampling.NEAREST)))
        except (AttributeError,cv2.error):
            self.code.setText("请复制地址")

    def copy_address(self):
        QApplication.clipboard().setText(self.address.text())
        self.copy.setText("已复制")
        QTimer.singleShot(1600, self.copy, lambda:self.copy.setText("复制"))

    def open_devices(self):
        path = PROJECT_ROOT / "pencil" / "devices.html"
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.hint.setText("请在平板录入页点「试笔与支持列表」。")

    def open_review(self):
        try:
            if self.review is None:
                self.review = ink_recorder.Review(self.profile)
            if not QDesktopServices.openUrl(QUrl(self.review.url)):
                self.hint.setText("请在本机浏览器打开 " + self.review.url)
        except OSError as exc:
            self.hint.setText("无法启动本机复核页，请稍后重试。")
            self.hint.setToolTip(str(exc))

    def close_all(self):
        self.stop()
        if self.review:
            self.review.close()
            self.review = None

    def toggle_session(self):
        if self.session:
            self.stop()
        else:
            self.refresh_network()

    def stop(self):
        if self.session:
            self.session.close()
            self.session = None
        self.code.setText("平板")
        self.address.clear()
        self.copy.setEnabled(False)
        self.toggle.setText("启动")
        self.hint.setToolTip("")
        self.hint.setText("已停止接收，已保存的笔迹仍在当前档案。")

    def check_progress(self):
        if self.profile is None:
            return
        try:
            stamps = []
            for key in ("sentence",*ink_recorder.STUDIO):
                path = ink_recorder.manifest(self.profile,key)
                stamps.append(path.stat().st_mtime_ns if path.exists() else None)
            if stamps == self.stamps:
                return
            counts = [f"{len(ink_recorder.records(self.profile,key))}/{len(plan)}"
                      for key,plan in ink_recorder.STUDIO.items()]
            lines = ink_recorder.sentence_progress(self.profile)
            self.review_button.setVisible(lines["index"] > 0)
            self.counts.setText(f"整句 {lines['index']}/{lines['total']}  汉字 {counts[0]}  英数 {counts[1]}")
            changed = self.stamps is not None
            self.stamps = stamps
            if changed:
                self.received.emit()
        except (OSError,ValueError):
            self.counts.setText("无法读取笔迹清单")
