# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise writer switches, blank profiles, reviewed sheets and editor caches in isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from tkinter import ttk

from PIL import Image, ImageDraw
from handwriting.capture import code_sheet
from handwriting.training import latin_model
from handwriting.ui import classic
from handwriting.ui import model_ui
from handwriting.render import neural
from handwriting import profiles
from handwriting.capture import sheets
from handwriting.training import train_writer
from handwriting.training import train_pen
from handwriting.render import writing


def verify():
    previous = profiles.current
    with TemporaryDirectory() as tmp, patch.object(profiles, 'registry', profiles.Registry(Path(tmp))):
        try:
            check(profiles.registry)
        finally:
            profiles.activate(previous)
    print('Profile checks passed')


def check(registry):
    original = registry.get()
    assert original.name == '默认档案'
    profiles.activate(original)
    editor = classic.Editor()
    editor.withdraw()
    try:
        with patch.object(classic.simpledialog, 'askstring', return_value='甲'):
            editor.create_profile()
        first = profiles.current
        assert first.name == '甲' and editor.profile_box.get() == '甲'
        assert editor.mode.get() == '普通字体'
        assert not train_writer.collect()[0]
        assert train_pen.corpus({}, set(), [])[0] == []
        assert not (first.notes/'model.json').exists()
        for name in (' ', ' 甲 ', '默认档案', 'a\nb'):
            try:
                registry.create(name)
            except ValueError:
                pass
            else:
                raise AssertionError('invalid or duplicate name')
        sample = Image.new('L', (128, 128))
        ImageDraw.Draw(sample).line((22, 25, 95, 103), 255, 6)
        writing.learn([('甲', sample)], classic.DEFAULT)
        assert classic.layer('甲', '@mine').getbbox()
        assert writing.ROOT == first.notes
        assert neural.OUT == first.models and latin_model.CHECKPOINT.parent == first.models
        assert sheets.HOME == first.practice and code_sheet.ROOT == first.practice/'code'
        sheets.approve(0, [(c, sample, '') for c in sheets.PAGES[0]], {0, 1})
        window = model_ui.ModelWindow(editor)
        assert first.name in window.title()
        tiles = [(c, sample, '') for c in list(code_sheet.CHARS) + list(code_sheet.WORDS)]
        review = model_ui.Review(window, code_sheet.ID, tiles)
        assert len(review.selected) == 104
        next(child for child in review.winfo_children() if isinstance(child, ttk.Button)).invoke()
        assert len(list(sheets.latin_files())) == 104 and not sheets.missing_latin()
        assert len(latin_model.collect()) == 100
        assert len(list((code_sheet.ROOT/'sheet').glob('word-*.png'))) == 10
        code_sheet.save_review(tiles, {0})
        assert len(list(sheets.latin_files())) == 1 and len(sheets.missing_latin()) == 99
        window.close()
        with patch.object(classic.simpledialog, 'askstring', return_value='乙'):
            editor.create_profile()
        second = profiles.current
        assert second.name == '乙' and second.root != first.root
        assert profiles.Registry(registry.base).get() == second
        assert registry.get(first.environment()[profiles.ENV]) == first
        assert not train_writer.collect()[0] and not list(sheets.latin_files())
        assert not neural.CHECKPOINT.exists() and not latin_model.CHECKPOINT.exists()
        assert not writing.ROOT.joinpath('index.json').exists()
        assert not classic.handwriting.cache_info().currsize and not classic.weighted.cache_info().currsize
        for label, mode in [('甲', '@mine'), ('甲', '@model'), ('F', '@model')]:
            try:
                classic.layer(label, mode)
            except (FileNotFoundError, ValueError):
                pass
            else:
                raise AssertionError('borrowed another writer')
        editor.profile_box.current(editor.profile_ids.index(first.id))
        editor.select_profile()
        assert profiles.current == first and classic.layer('甲', '@mine').getbbox()
        assert len(list(sheets.latin_files())) == 1
        assert len(list((sheets.HOME/'approved').glob('*/*.png'))) == 2
        assert not (original.root/'models').exists()
    finally:
        if editor.pending:
            editor.after_cancel(editor.pending)
        editor.destroy()


if __name__ == '__main__':
    verify()
