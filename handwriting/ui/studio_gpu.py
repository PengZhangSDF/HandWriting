# SPDX-License-Identifier: AGPL-3.0-only
"""R4 studio with optional CUDA trajectory scoring, glyphs and page filtering."""
import sys


def activate():
    from handwriting.render import ink_preload
    from handwriting.assistant import ink_tools
    from handwriting.render import ink_preview
    ink_preload.configure('cuda')
    ink_tools.apply_weight = ink_preview.apply_weight


if __name__ == '__main__':
    from handwriting.ui.studio import QApplication, run
    activate()
    app = QApplication.instance() or QApplication(sys.argv)
    from handwriting.render import ink_release
    app.setApplicationDisplayName(f'墨忆 {ink_release.DISPLAY} · GPU 混合推理')
    sys.exit(run())
