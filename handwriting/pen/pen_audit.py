# SPDX-License-Identifier: AGPL-3.0-only
"""Optional local recognizer for notebook alignment."""
import hashlib
import json
from handwriting import PROJECT_ROOT
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

from handwriting.render import neural

ASSETS = PROJECT_ROOT/'models'/'handwriting_audit'
DIGESTS = {
    'recognizer.pt': '151f32b03c49dbed77f3b8076035d28ce050d70a1a102e12581274a44cb10460',
    'charset.json': '31f5700027c8692122cec5281d12c6382506b36d56075331cd73718f624d4ed2',
}


def _conv(cin, cout, kernel=3, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel//2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU6())


class InvertedBlock(nn.Module):
    def __init__(self, cin, cout, expand, stride):
        super().__init__()
        mid = cin*expand
        prefix = [] if expand == 1 else [_conv(cin, mid, 1)]
        self.conv = nn.Sequential(*prefix, _conv(mid, mid, 3, stride, mid),
                                  nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = cin == cout and stride == 1

    def forward(self, x):
        z = self.conv(x)
        return z+x if self.skip else z


class Recognizer(nn.Module):
    """MobileNetV2 layout for the frozen Ismantic/Handwritten HWDB1.1 weights."""
    def __init__(self):
        super().__init__()
        blocks = [_conv(1, 32, 3, 2)]
        cin = 32
        for cout, count, stride in [(16,1,1),(24,2,2),(32,3,2),(64,4,2),
                                    (96,3,1),(160,3,2),(320,1,1)]:
            for j in range(count):
                blocks.append(InvertedBlock(cin, cout, 1 if cout == 16 else 6, stride if j == 0 else 1))
                cin = cout
        self.features = nn.Sequential(*blocks, _conv(320, 576, 1))
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(576, 3755))

    def forward(self, x):
        z = self.features(x).mean((-1,-2))
        return self.classifier(z), z


@lru_cache(2)
def recognizer(device=None):
    for file, digest in DIGESTS.items():
        if hashlib.sha256((ASSETS/file).read_bytes()).hexdigest() != digest:
            raise ValueError('识别模型或标签表校验失败 ' + file)
    state = torch.load(ASSETS/'recognizer.pt', map_location='cpu', weights_only=True)
    net = Recognizer()
    net.load_state_dict(state['model'])
    table = json.loads((ASSETS/'charset.json').read_text('utf8'))['char_to_idx']
    labels = ''.join(sorted(table, key=table.get))
    if len(labels) != 3755 or list(sorted(table.values())) != list(range(3755)):
        raise ValueError('识字标签表不完整')
    return net.eval().requires_grad_(False).to(device or neural.device()), labels


def crop(a):
    x, y, w, h = cv2.boundingRect(np.uint8(a > 35))
    out = np.zeros((64,64),np.uint8)
    if not w:
        return out
    rw, rh = [max(1, round(size*56/max(w,h))) for size in (w,h)]
    im = Image.fromarray(a[y:y+h,x:x+w]).resize((rw,rh), Image.Resampling.BILINEAR)
    left, top = (64-rw)//2, (64-rh)//2
    out[top:top+rh,left:left+rw] = im
    return out
