# SPDX-License-Identifier: AGPL-3.0-only
"""Read only the online training split supplied by SDT. Use requires a separate data license.

The index contains LMDB row numbers, not handwriting. Fitting uses an explicit
allow-list. At prediction, external strokes (never a user's held-out images)
can be used in the same role as a script copybook, including for unfamiliar
content. Neither a pressure channel nor a clock is present in these records.
"""
import io
from pathlib import Path
import pickle
import lmdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/'tmp'/'penlab'
DB = ROOT/'shared_models'/'ink24'/'casia'/'train'
INDEX = DB.parent/'record-index.npz'


class _ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'numpy' and name in ('ndarray','dtype'):
            return getattr(np, name)
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name == '_reconstruct':
            return np._core.multiarray._reconstruct
        raise pickle.UnpicklingError('unsupported coordinate type')


def unpack(b):
    return _ArrayReader(io.BytesIO(b)).load()


class Copybook:
    def __init__(self, *, folder=None):
        index = INDEX if folder is None else folder/'record-index.npz'
        db = DB if folder is None else folder/'train'
        with np.load(index,allow_pickle=False) as data:
            self.ids, self.writers = data['ids'], data['writers']
            self.spans = {chr(int(c)):slice(int(x),int(y)) for c,x,y in
                       zip(data['keys'],data['offsets'],data['offsets'][1:]) if c>0}
        self.env = lmdb.open(str(db),readonly=True,lock=False,readahead=False,meminit=False)
        self.txn = self.env.begin()

    def close(self):
        self.txn.abort()
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def ids_for(self,c):
        return self.ids[self.spans.get(c,slice(0,0))]

    def read(self,i,c=None):
        record = unpack(self.txn.get(str(i).encode()))
        if c is not None and record['tag_char']!=c:
            raise ValueError('copybook character mismatch')
        a = record['coordinates']
        if a.ndim!=2 or a.shape[1]!=5 or len(a)<2 or not np.isfinite(a).all():
            raise ValueError('invalid trajectory')
        result = a[:,:4].astype('f4',copy=True)
        result[-1,2:]=[0.,1.]
        return result, int(record['fname'].split('.')[0])


def normalize(a,extent=72.):
    a = a.copy()
    pos = a[:,:2]
    lo,hi = pos.min(0),pos.max(0)
    pos -= (lo+hi)/2
    pos *= extent/max(float((hi-lo).max()),1.)
    return a
