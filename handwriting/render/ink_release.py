# SPDX-License-Identifier: AGPL-3.0-only
"""Resolve only pinned local IM-S1-R4 installations, one per studio process."""
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from handwriting import profiles

from handwriting.model_catalog import RELEASES, ORIGINAL, detect

# The installed engine can change without invalidating local personal references.
VERSION = ORIGINAL.digest
BASE = profiles.BASE
VARIANT = os.environ.get('INK_R4_VARIANT') or detect(BASE / 'shared_models')
if VARIANT not in RELEASES:
    raise ValueError('请选择墨忆 R4 或 Mini')
MINI = VARIANT == 'mini'
PACKAGE = RELEASES[VARIANT]
RELEASE, PACKAGE_VERSION, FILE_COUNT = PACKAGE.name, PACKAGE.digest, PACKAGE.count
DISPLAY = PACKAGE.label
STORE = BASE / 'shared_models' / RELEASE
ACTIVE = STORE.parent / PACKAGE.active
OFFICIAL = {'inkr4-ipad': 'R4 · 动态', 'inkr4-photo': 'R4 · 静态'}
STEMS = {mode:mode for mode in OFFICIAL}
PERSONAL = 'studio/ink-memory-reference/1'
CONFIG = dict(schema='studio/shared-release/2', revision=RELEASE, version=PACKAGE_VERSION,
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
    if sha256(data).hexdigest() != PACKAGE_VERSION:
        raise ValueError('墨忆 R4 文件清单校验失败')
    release = json.loads(data)
    if release['version'] != RELEASE or len(release['files']) != FILE_COUNT:
        raise ValueError('墨忆 R4 文件清单版本不匹配')
    return release['files']


def manifest():
    path = STORE / 'files.json'
    if not local_file(ACTIVE) or not local_file(path):
        raise ValueError(f'请先按「模型说明」安装墨忆 {DISPLAY} 的 shared_models 文件夹。')
    if json.loads(ACTIVE.read_bytes()) != CONFIG:
        raise ValueError('墨忆版本配置有误，请恢复 shared_models/' + ACTIVE.name)
    stat = path.stat()
    return _manifest(path, stat.st_mtime_ns, stat.st_size)


def checked_renderer():
    files = manifest()
    names = ('runtime/python.exe', 'runtime/python313._pth', 'lab/engine.py',
             'models/settings.json', 'models/atlas/model.json', 'models/temporal.npz')
    if MINI:
        # The parameter stream is checked per record on every load. Verify
        # all executable code, small weights and the pinned index up front.
        names = [name for name in files if name.startswith(('lab/','runtime/','models/'))
                 and name != 'models/atlas/parameters.r4']
        if not local_file(STORE/'models/atlas/parameters.r4'):
            raise ValueError(f'墨忆 {DISPLAY} 参数流缺失')
    for name in names:
        path = STORE / name
        if not local_file(path):
            raise ValueError('墨忆 R4 文件损坏或缺失，请恢复 ' + name)
        with path.open('rb') as stream:
            digest = file_digest(stream,'sha256').hexdigest()
        if digest != files[name]:
            raise ValueError('墨忆 R4 文件损坏或缺失，请恢复 ' + name)
    return STORE


def register():
    manifest()
    return True
