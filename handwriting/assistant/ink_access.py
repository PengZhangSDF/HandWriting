# SPDX-License-Identifier: AGPL-3.0-only
"""Per-task local file permissions for AI tools. No shell; no model-supplied writes."""
from contextlib import contextmanager
from itertools import islice
import os
from pathlib import Path
import stat
import unicodedata

from handwriting.assistant import ink_ai
from handwriting import profiles

WORKSPACE = '工作区内权限'
FULL = '完全访问权限'


class AccessDenied(PermissionError):
    pass


def default_work(profile):
    return profile.root / 'output' / '工作室'


def workdir(profile=None):
    profile = profile or profiles.current
    return profile.work or default_work(profile)


def local_path(value, base=None):
    """Reject device paths, shares and ambiguous Windows names before doing I/O."""
    if not isinstance(value, (Path, str)) or not str(value):
        raise ValueError('请输入本地文件路径')
    if any(unicodedata.category(ch) in ('Cc','Cf') for ch in str(value)):
        raise ValueError('路径含不可见控制字符')
    p = Path(value)
    if os.name == 'nt':
        if (p.drive and (len(p.drive) != 2 or not p.is_absolute())) or (p.root and not p.drive):
            raise AccessDenied('仅支持本机磁盘路径')
        if os.path.isreserved(p):
            raise AccessDenied('不允许设备名或特殊路径')
    if not p.is_absolute():
        if base is None:
            raise ValueError('请选择绝对路径')
        p = base / p
    return Path(os.path.normpath(p))


def choose_work(value):
    p = local_path(local_path(value).resolve(strict=True))
    if not p.is_dir() or p == Path(p.anchor):
        raise ValueError('请选择一个具体的工作文件夹，不能将整块磁盘作为工作目录')
    if p.is_relative_to(ink_ai.SETTINGS.parent.resolve()):
        raise ValueError('不能把程序密钥配置目录设为工作目录')
    return p


def _actual_file(stream):
    """Validate the Windows handle before passing any bytes to a decoder."""
    if os.name == 'nt':
        import ctypes as ct
        import msvcrt
        handle = ct.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
        buf = ct.create_unicode_buffer(32768)
        n = ct.windll.kernel32.GetFinalPathNameByHandleW(handle, buf, len(buf), 0)
        if not 0 < n < len(buf):
            raise AccessDenied('系统无法核验文件位置')
        name = buf.value.removeprefix('\\\\?\\')
        if name.startswith('UNC\\'):
            raise AccessDenied('不允许网络文件')
        return local_path(name)
    return Path(stream.name).resolve(strict=True)


class Access:
    """One invocation owns its own decisions. No implicit grant if the GUI is absent."""
    def __init__(self, profile=None, *, full=False, prompt=None):
        self.profile = profile or profiles.current
        self.work = local_path(workdir(self.profile))
        self.models = local_path(self.profile.models)
        self.full = full
        self.prompt = prompt
        self.decisions = {}
        self.private = ink_ai.SETTINGS.parent.resolve()

    def _check(self, path, operation):
        if path.is_relative_to(self.private):
            raise AccessDenied('AI 无权读取应用密钥配置目录')
        if path.is_relative_to(self.work) or path.is_relative_to(self.models) or self.full:
            return
        key = operation, path
        if key not in self.decisions:
            self.decisions[key] = bool(self.prompt and self.prompt(path, operation))
        if not self.decisions[key]:
            raise AccessDenied('未授权此项工作区外访问，操作已停止')

    def authorize(self, value, operation='读取文件'):
        path = local_path(value, self.work)
        self._check(path, operation)
        real = local_path(path.resolve(strict=True))
        if real != path:
            self._check(real, operation)
        return real

    @contextmanager
    def reader(self, value, operation='读取文件'):
        path = self.authorize(value, operation)
        if not path.is_file():
            raise ValueError('请选择普通文件')
        with path.open('rb') as stream:
            stats = os.fstat(stream.fileno())
            if not stat.S_ISREG(stats.st_mode) or _actual_file(stream) != path:
                raise AccessDenied('文件位置已变化，请重新选择')
            if stats.st_size > 100_000_000:
                raise ValueError('单个文件最多 100 MB，请分段提供')
            yield stream

    def directory(self, value):
        if local_path(value, self.work) == self.work and self.work == default_work(self.profile):
            self.prepare_output()
        root = self.authorize(value, '列出目录')
        with os.scandir(root) as entries:
            names = [e.name for e in islice(entries, 201)]
        return {'names': names[:200], 'truncated': len(names)>200}

    def model_file(self, name):
        """Fixed model artifacts are never followed through redirects."""
        path = self.models / name
        if path.parent != self.models or path.resolve() != path:
            raise AccessDenied('模型文件位置发生重定向，请检查当前档案的模型目录')
        self._check(path, '读取文件')
        return path

    def r4_pair(self, mode):
        """Only the named edition and its validated, fixed profile locations."""
        from handwriting.render import ink_release
        path = ink_release.reference_path(self.profile, mode)
        pair = path, path.with_suffix('.json')
        for item in pair:
            if item.parent not in (self.models,self.models/ink_release.MINI_FOLDER) or item.resolve()!=item:
                raise AccessDenied('个人笔迹位置发生重定向，请检查当前档案的模型目录')
            self._check(item,'读取文件')
        return pair

    def prepare_output(self):
        if self.work == Path(self.work.anchor) or self.work.is_relative_to(self.private):
            raise AccessDenied('工作目录无效，请在 AI 设置中重新选择')
        if self.work.resolve() != self.work:
            raise AccessDenied('工作目录发生重定向，请重新选择工作目录')
        if self.work == default_work(self.profile):
            self.work.mkdir(parents=True,exist_ok=True)
        if not self.work.is_dir() or self.work.resolve(strict=True) != self.work:
            raise AccessDenied('工作目录不存在或已变更，请在 AI 设置中重新选择')
        return self.work

    @contextmanager
    def new_file(self, path):
        if path.parent != self.prepare_output() or path.resolve() != path:
            raise AccessDenied('仅能在当前工作目录新建作品')
        with path.open('xb') as stream:
            if _actual_file(stream) != path:
                raise AccessDenied('输出位置已改变')
            yield stream
