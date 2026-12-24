# SPDX-License-Identifier: AGPL-3.0-only
"""Resolve trusted local IM-S1-R4 installations, one active renderer at a time."""
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from handwriting import profiles

from handwriting.model_catalog import RELEASES, ORIGINAL, detect

# Both engines can read the original personal-reference schema.
VERSION = ORIGINAL.digest
PACKAGES = {key:(p.name,p.digest,p.count,p.label) for key,p in RELEASES.items()}
BASE = profiles.BASE
MINI_FOLDER = 'r4-mini'
PINNED = os.environ.get('INK_R4_VARIANT') or None
DEFAULT = detect(BASE/'shared_models')
VARIANT = PINNED or DEFAULT
if VARIANT not in PACKAGES:
    raise ValueError('请选择墨忆 R4 或 Mini')
OFFICIAL = {'inkr4-ipad': 'R4 · 动态', 'inkr4-photo': 'R4 · 静态'}
STEMS = {mode:mode for mode in OFFICIAL}
PERSONAL = 'studio/ink-memory-reference/1'


def _locations(variant):
    entry = RELEASES[variant]
    name,version = entry.name,entry.digest
    root = BASE/'shared_models'/name
    active = root.parent/entry.active
    return root,active,dict(schema='studio/shared-release/2',revision=name,version=version,
                            root='shared_models/'+name,private_parameters=0)


def _activate(variant):
    """Called at import, or by ink_preload after draining the previous worker."""
    global VARIANT,MINI,PACKAGE,RELEASE,PACKAGE_VERSION,FILE_COUNT,DISPLAY,STORE,ACTIVE,CONFIG
    PACKAGE = RELEASES[variant]
    VARIANT = variant
    MINI = variant=='mini'
    RELEASE,PACKAGE_VERSION,FILE_COUNT,DISPLAY = PACKAGES[variant]
    STORE,ACTIVE,CONFIG = _locations(variant)


_activate(VARIANT)


def local_file(path):
    return path.resolve() == path and path.is_file()


def reference_path(profile, mode, *, variant=None, writing=False):
    """A new Mini fit cannot replace the regular reference. Unfitted modes can reuse it."""
    variant = VARIANT if variant is None else variant
    if mode not in OFFICIAL or variant not in PACKAGES:
        raise ValueError('未知的墨忆版本或输入类型')
    path = profile.models/(mode+'.npz')
    if variant=='mini':
        mini = profile.models/MINI_FOLDER/path.name
        # Never silently substitute a different handwriting sample for an
        # incomplete or redirected Mini pair.
        if writing or any(os.path.lexists(p) for p in (mini,mini.with_suffix('.json'))):
            return mini
    return path


def personal_file(profile, mode, *, variant=None):
    if mode in OFFICIAL:
        path = reference_path(profile,mode,variant=variant)
        if local_file(path) and local_file(path.with_suffix('.json')):
            return path
    return None


def require_personal(profile, mode):
    path = personal_file(profile, mode)
    if path is None:
        raise ValueError('缺少墨忆 R4 个人参考，请在当前档案重新录入或恢复对应的 NPZ 和 JSON')
    return path


@lru_cache(3)
def _manifest(path, stamp, size, variant):
    name,version,count,_ = PACKAGES[variant]
    data = path.read_bytes()
    if sha256(data).hexdigest() != version:
        raise ValueError('墨忆 R4 文件清单校验失败')
    release = json.loads(data)
    if release['version'] != name or len(release['files']) != count:
        raise ValueError('墨忆 R4 文件清单版本不匹配')
    return release['files']


def manifest(variant=None):
    variant = VARIANT if variant is None else variant
    if variant not in PACKAGES:
        raise ValueError('未知的墨忆 R4 版本')
    store,active,config = (STORE,ACTIVE,CONFIG) if variant==VARIANT else _locations(variant)
    path = store / 'files.json'
    if not local_file(active) or not local_file(path):
        raise ValueError(f'请先按「模型说明」安装墨忆 {PACKAGES[variant][3]} 的 shared_models 文件夹。')
    if json.loads(active.read_bytes()) != config:
        raise ValueError('墨忆 R4 版本配置有误，请恢复 shared_models/' + active.name)
    stat = path.stat()
    return _manifest(path, stat.st_mtime_ns, stat.st_size, variant)


def variants():
    return (PINNED,) if PINNED else ('mini','original')


def store_for(variant=None):
    if variant is None or variant==VARIANT:
        return STORE
    if variant not in PACKAGES:
        raise ValueError('未知的墨忆 R4 版本')
    return _locations(variant)[0]


def check_variant(variant):
    """Validate a training/preview choice without replacing the active worker."""
    if variant not in variants():
        raise ValueError('此入口不支持所选模型，请使用工作室的常规入口')
    manifest(variant)
    store = store_for(variant)
    names = ['runtime/python.exe','models/atlas/model.json','lab/engine.py']
    if variant!='original':
        names.append('models/atlas/parameters.r4')
    if not all(local_file(store/name) for name in names):
        raise ValueError(f'{PACKAGES[variant][3]} 安装不完整，请恢复 shared_models/{store.name}')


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


def register_studio():
    """Allow a working edition to be selected even if the other package is missing."""
    try:
        return register()
    except (ValueError,OSError):
        if PINNED is not None:
            raise
        other='mini' if VARIANT=='original' else 'original'
        check_variant(other)
        # Keep the selected edition visible so the user can choose the other one.
        return True
