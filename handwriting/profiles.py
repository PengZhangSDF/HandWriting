# SPDX-License-Identifier: AGPL-3.0-only
"""Writer profiles. Only the original writer owns the pre-profile project paths."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
from handwriting import PROJECT_ROOT
import re
import unicodedata
from uuid import uuid4

BASE = PROJECT_ROOT
ENV = 'HANDWRITING_PROFILE'


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    root: Path
    work: Path | None = None

    @property
    def models(self):
        return self.root / 'models'

    @property
    def practice(self):
        return self.root / 'practice'

    @property
    def notes(self):
        return self.root / 'my_writing'

    def environment(self):
        return dict(os.environ, HANDWRITING_PROFILE=self.id, PYTHONIOENCODING='utf-8')


class Registry:
    def __init__(self, base):
        self.base = base
        self.folder = base / 'profiles'
        self.folder.mkdir(exist_ok=True)
        self.path = self.folder / 'index.json'
        if not self.path.exists():
            with self.lock():
                if not self.path.exists():
                    self.write({'active': 'original', 'names': {'original': '默认档案'}})

    @contextmanager
    def lock(self):
        # Serialize read-modify-write when two editor windows are open.
        with (self.folder / 'index.lock').open('a+b') as file:
            file.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX)
            yield  # closing the file releases the lock

    def write(self, data):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), 'utf8')
        tmp.replace(self.path)

    def read(self):
        return json.loads(self.path.read_text('utf8'))

    def get(self, key=None, data=None):
        data = self.read() if data is None else data
        key = data['active'] if key is None else key
        if key not in data['names'] or not re.fullmatch(r'original|[0-9a-f]{32}', key):
            raise ValueError('笔迹档案不存在，请重新选择')
        root = self.base if key == 'original' else self.folder / key
        if not root.is_dir():
            raise FileNotFoundError('找不到档案目录 ' + str(root))
        work = data.get('workdirs', {}).get(key)
        return Profile(key, data['names'][key], root, Path(work) if work else None)

    def set_workdir(self, key, path):
        with self.lock():
            data = self.read()
            self.get(key, data)
            folders = data.setdefault('workdirs', {})
            if path is None:
                folders.pop(key, None)
            else:
                folders[key] = str(path)
            self.write(data)
            return self.get(key, data)

    def select(self, key):
        with self.lock():
            data = self.read()
            profile = self.get(key, data)
            data['active'] = key
            self.write(data)
            return profile

    def create(self, name):
        name = unicodedata.normalize('NFKC', name).strip()
        if not 1 <= len(name) <= 32 or not name.isprintable():
            raise ValueError('请输入 1 至 32 个可显示字符作为昵称')
        with self.lock():
            data = self.read()
            if name.casefold() in (v.casefold() for v in data['names'].values()):
                raise ValueError('已有同名档案，请选择已有昵称或换一个昵称')
            key = uuid4().hex
            root = self.folder / key
            root.mkdir()
            for sub in ('practice', 'models', 'my_writing'):
                (root / sub).mkdir()
            data['names'][key] = name
            data['active'] = key
            self.write(data)
            return self.get(key, data)


registry = Registry(BASE)
current = registry.get(os.environ.get(ENV))
_listeners = []


def bind(callback):
    """Bind module paths and invalidate in-memory data on each editor switch."""
    callback(current)
    _listeners.append(callback)
    return callback


def activate(profile):
    global current
    current = profile
    for callback in _listeners:
        callback(profile)


if __name__ == '__main__':
    print(current.id)
