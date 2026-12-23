# SPDX-License-Identifier: AGPL-3.0-only
"""Check the public launcher and package paths without starting an event loop."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import main
from handwriting import PROJECT_ROOT, profiles
from handwriting.capture import sheets
from handwriting.render import ink_preview, ink_release
from handwriting.ui import classic, studio


class EntryPointTests(unittest.TestCase):
    def test_default_opens_studio(self):
        with patch.object(sys, "argv", ["main.py"]), patch.object(studio, "run", return_value=0) as run:
            self.assertEqual(main.main(), 0)
            run.assert_called_once_with()

    def test_classic_and_notes(self):
        for arg, notes in [("--classic", False), ("--notes", True)]:
            with (self.subTest(arg=arg), patch.object(sys, "argv", ["main.py", arg]),
                  patch.object(classic, "Editor") as editor):
                main.main()
                editor.return_value.mainloop.assert_called_once_with()
                if notes:
                    editor.return_value.after.assert_called_once_with(150, editor.return_value.study)
                else:
                    editor.return_value.after.assert_not_called()

    def test_data_paths_stay_at_the_project_root(self):
        root = Path(main.__file__).resolve().parent
        self.assertEqual(PROJECT_ROOT, root)
        self.assertEqual(profiles.BASE, root)
        self.assertEqual(sheets.BASE, root)
        self.assertEqual(ink_release.STORE, root / "shared_models" / ink_release.RELEASE)
        self.assertEqual(studio.MODEL_GUIDE, root / "模型说明.md")
        self.assertTrue(Path(ink_preview.__file__).with_suffix(".cu").is_file())
