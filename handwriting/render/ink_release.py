# SPDX-License-Identifier: AGPL-3.0-only
"""Single production engine. No selection or import of research decoders."""
from functools import lru_cache
from hashlib import sha256
import json
from handwriting import profiles

VERSION = 'fa0731626eae22aaf335e55b35b76e8b7d480be3012a23d87167f3e11df4246f'
RELEASE = 'IM-S1-R4'
BASE = profiles.BASE
STORE = BASE / 'shared_models' / RELEASE
ACTIVE = STORE.parent / 'active-ink.json'
OFFICIAL = {'inkr4-ipad': 'R4 · 动态', 'inkr4-photo': 'R4 · 静态'}
STEMS = {mode:mode for mode in OFFICIAL}
PERSONAL = 'studio/ink-memory-reference/1'
CONFIG = dict(schema='studio/shared-release/2', revision=RELEASE, version=VERSION,
              root='shared_models/' + RELEASE, private_parameters=0)


def local_file(path):
    return path.resolve() == path and path.is_file()


def personal_file(profile, mode):
    if mode in OFFICIAL:
        path = profile.models / (mode + '.npz')
        if local_file(path) and local_file(path.with_suffix('.json')):
            return path
    return None


def require_personal(profile, mode):
    path = personal_file(profile, mode)
    if path is None:
        raise ValueError('缺少墨忆 R4 个人参考，请在当前档案重新录入或恢复对应的 NPZ 和 JSON')
    return path


@lru_cache(1)
def _manifest(path, stamp, size):
    data = path.read_bytes()
    if sha256(data).hexdigest() != VERSION:
        raise ValueError('墨忆 R4 文件清单校验失败')
    release = json.loads(data)
    if release['version'] != RELEASE or len(release['files']) != 14060:
        raise ValueError('墨忆 R4 文件清单版本不匹配')
    return release['files']


def manifest():
    path = STORE / 'files.json'
    if not local_file(ACTIVE) or not local_file(path):
        raise ValueError('请先按「模型说明」安装墨忆 R4 的 shared_models 文件夹。旧版模型包无法使用。')
    if json.loads(ACTIVE.read_bytes()) != CONFIG:
        raise ValueError('墨忆 R4 版本配置有误，请恢复 shared_models/active-ink.json')
    stat = path.stat()
    return _manifest(path, stat.st_mtime_ns, stat.st_size)


def checked_renderer():
    files = manifest()
    for name in ('runtime/python.exe', 'runtime/python313._pth', 'lab/engine.py',
                 'models/settings.json', 'models/atlas/model.json', 'models/temporal.npz'):
        path = STORE / name
        if not local_file(path) or sha256(path.read_bytes()).hexdigest() != files[name]:
            raise ValueError('墨忆 R4 文件损坏或缺失，请恢复 ' + name)
    return STORE


def register():
    manifest()
    return True
