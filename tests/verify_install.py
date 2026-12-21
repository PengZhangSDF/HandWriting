# SPDX-License-Identifier: AGPL-3.0-only
"""Smoke-test an offline first run without connecting to an AI endpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PySide6.QtWidgets import QApplication
from pypdf import PdfReader

from handwriting.capture import code_sheet
from handwriting.assistant import ink_ai
from handwriting.training import ink_training
from handwriting.capture import latin_sheet
from handwriting.render import neural
from handwriting.pen import pen_model
from handwriting import profiles
from handwriting.capture import sheets
from handwriting.ui import studio


def verify():
    app = QApplication.instance() or QApplication([])
    original = profiles.current
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        templates = [root / name for name in ('han.pdf', 'latin.pdf', 'extra.pdf', 'flow.pdf')]
        with (patch.object(profiles, 'registry', profiles.Registry(root)),
              patch.object(ink_ai, 'SETTINGS', root / 'settings' / 'ai.json'),
              patch.object(ink_ai.request, 'build_opener', side_effect=AssertionError('Network disabled')) as network,
              patch.object(sheets, 'PDF', templates[0]),
              patch.object(code_sheet, 'PDF', templates[1]),
              patch.object(sheets, 'LATIN_PDF', templates[2]),
              patch.object(latin_sheet, 'PDF', templates[3]),
              patch.object(studio.QMessageBox, 'warning', side_effect=AssertionError('Template creation failed')),
              patch.object(studio.QMessageBox, 'information', side_effect=AssertionError('Missing template'))):
            try:
                profiles.activate(profiles.registry.get())
                window = studio.Studio()
                assert window.paper.count() == 4
                assert window.tablet.session.server.server_address[0] == '127.0.0.1'
                cfg = window.config
                assert not any((cfg.endpoint, cfg.model, cfg.key, cfg.assist, cfg.vision))
                assert ink_training.inventory()['counts'] == [0] * 6
                with patch.object(studio.os, 'startfile') as opened:
                    for path, pages in zip(templates, (5, 1, 3, 1)):
                        window.open_file(path)
                        opened.assert_called_with(path)
                        assert len(PdfReader(path).pages) == pages
                assert all(neural.charset(p) for p in [*neural.FONTS, neural.LATIN])
                assert set(''.join(sheets.PAGES)).issubset(pen_model.medians())
                assert not network.called
                window.close()
            finally:
                profiles.activate(original)
    print('Offline installation and blank template checks passed')


if __name__ == '__main__':
    verify()
