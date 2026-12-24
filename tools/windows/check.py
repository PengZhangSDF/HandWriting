# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the portable Python, Qt, Tk and inference dependencies without personal data."""
import tempfile
import tkinter
from pathlib import Path
from unittest.mock import patch

import onnxruntime
import torch
from PySide6.QtCore import QTimer
from handwriting import profiles
from handwriting.assistant import ink_ai
from handwriting.ui import studio


def check():
    if 'CPUExecutionProvider' not in onnxruntime.get_available_providers():
        raise RuntimeError('CPU OCR unavailable')
    if torch.version.cuda:
        raise RuntimeError('Expected CPU PyTorch')
    window = tkinter.Tk()
    window.withdraw()
    window.destroy()
    app = studio.QApplication.instance() or studio.QApplication([])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        with (patch.object(profiles, 'registry', profiles.Registry(root)),
              patch.object(ink_ai, 'SETTINGS', root / 'settings' / 'ai.json'),
              patch.object(ink_ai.Config, 'load', return_value=ink_ai.Config())):
            profiles.activate(profiles.registry.get())
            ui = studio.Studio()
            ui.show()
            ui.test_text.setPlainText(r'$$\frac{a+b}{2}$$')
            if len(ui.math_reading.spans) != 1 or ui.paper.count() != 4:
                raise RuntimeError('Studio self-check failed')
            QTimer.singleShot(300, ui.close)
            QTimer.singleShot(2000, app.quit)
            return app.exec()


if __name__ == '__main__':
    raise SystemExit(check())
