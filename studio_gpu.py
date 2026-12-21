# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in accelerated studio. Use main.py to run the unmodified studio."""
import logging
import sys


def activate():
    import ink_release
    if not ink_release.register():
        raise RuntimeError('请先启用已安装的第 27 版汉字模型')
    import ink_tools
    import ink_preview

    def render(decoder, chars, mode, observe=None):
        import torch
        if not getattr(decoder, 'gpu_unavailable', False):
            try:
                from ink_gpu_inference import generate_tiles
                return generate_tiles(decoder, chars, mode, observe)
            except (ImportError, torch.cuda.OutOfMemoryError) as exc:
                logging.getLogger(__name__).warning('GPU 加速不可用，恢复原模型推理。%s', exc)
                decoder.gpu_session = None
                decoder.gpu_unavailable = True
            torch.cuda.empty_cache()
        return ink_release.render(decoder, chars, mode, observe)

    ink_release.generate_tiles = render
    ink_tools.apply_weight = ink_preview.apply_weight


if __name__ == '__main__':
    from studio import QApplication, run
    activate()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationDisplayName('GPU 试用版')
    sys.exit(run())
