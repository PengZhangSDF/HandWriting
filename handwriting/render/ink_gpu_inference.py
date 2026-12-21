# SPDX-License-Identifier: AGPL-3.0-only
"""Optional R27 inference for the studio. The installed weights are read only."""
from copy import copy, deepcopy
from collections import OrderedDict
import logging

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from handwriting.render import ink_release
from handwriting.render import ink_preview
from handwriting.pen import pen_model
from inkmotion import decode27 as decode
from inkmotion import drawing27 as drawing
from inkmotion import preview_ink27 as renderer
from inkmotion import transfer27
from inkmotion.reader27 import baseline


class _Constants(torch.overrides.TorchFunctionMode):
    """Cache the fixed splat offsets and score weights before stream capture."""
    def __init__(self):
        super().__init__()
        self.values = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.new_tensor and isinstance(args[1], list) and not kwargs:
            key = repr(args[1])
            if key not in self.values:
                self.values[key] = func(*args, **(kwargs or {}))
            return self.values[key]
        return func(*args, **(kwargs or {}))


class _CaptureOps(TorchDispatchMode):
    # PyTorch 2.9 on Windows uses a synchronizing autograd fast path without
    # dispatch. Only the warmup and capture need operator-level dispatch.
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class Trajectory:
    """Capture one differentiable displacement step, then replay on new coordinates."""
    def __init__(self, path, goal, params):
        self.path = path.clone()
        self.goal = goal.clone()
        self.params = tuple(x.clone() for x in params)
        self.delta = torch.zeros_like(path[:, :, :2])
        self.previous = torch.zeros_like(self.delta)
        self.gains = path.new_tensor([.87*(1.-.78*i/6) for i in range(7)])
        self.factor = self.gains[0].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        self.constants = _Constants()
        with torch.cuda.stream(stream), self.constants, _CaptureOps():
            for _ in range(2):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), self.constants, _CaptureOps():
            self.step()

    def step(self):
        inverse, ok, length, u, v = self.params
        move = self.delta.detach().requires_grad_(True)
        out = drawing.centered(torch.cat([self.path[:,:,:2]+move, self.path[:,:,2:]], 2))
        contour = drawing.metric(drawing.maps(out), self.goal)
        count = ok.sum(1).clamp_min(1.)
        amp = move.square().sum((1,2))/count
        energy = contour-.52*drawing.elastic(out,ok,length,u,v)-amp*.00056
        gradient, = torch.autograd.grad(energy.sum(), (move,))
        smooth = inverse@gradient
        norm = (smooth.square().sum((1,2))/count).sqrt()
        step = smooth/(norm[:,None,None]+.00041)
        step = step/(1.+step.norm(dim=2,keepdim=True)*.21)
        change = step*.77*self.factor+.24*self.previous
        self.previous.copy_(change)
        delta = move.detach()+change
        delta = .84*delta+.16*(inverse@delta)
        self.delta.copy_(delta*(6.7/delta.norm(dim=2,keepdim=True).clamp_min(6.7))*ok[...,None])

    def run(self, path, goal, params):
        self.path.copy_(path)
        self.goal.copy_(goal)
        for dst, src in zip(self.params, params, strict=True):
            dst.copy_(src)
        self.previous.zero_()
        self.delta.zero_()
        for gain in self.gains:
            self.factor.copy_(gain)
            self.graph.replay()
        return drawing.centered(torch.cat([path[:,:,:2]+self.delta, path[:,:,2:]], 2))


@torch.inference_mode(False)
@torch.enable_grad()
def displace(state, path, goal):
    if not getattr(state, 'graph_disabled', False):
        try:
            params = drawing.regularity(path)
            if state.graph is None or state.graph.path.shape != path.shape:
                state.graph = Trajectory(path, goal, params)
            result = state.graph.run(path, goal, params)
        except (RuntimeError, AttributeError) as exc:
            state.graph = None
            state.graph_disabled = True
            logging.getLogger(__name__).warning('无法使用 CUDA Graph，恢复原轨迹修正。%s', exc)
    if getattr(state, 'graph_disabled', False):
        return drawing.drift(path.cpu(), goal.cpu(), steps=7, amplitude=.87).to(path.device)
    if not torch.isfinite(result).all() or not torch.equal(result[:,:,2], path[:,:,2]):
        raise ValueError('轨迹修正结果无效')
    return result


def _reuse_references(samples, style, model, book, pool):
    """Keep independent per-letter observations inside this decoder and fold."""
    if not style.online or style is samples.full:
        return  # Photos are normalized jointly. Full groups already cache themselves.
    group = tuple(transfer27.cohort(pool.bank['writer']))
    if not hasattr(samples, 'observations'):
        samples.observations = {}
    known = samples.observations.setdefault(group, {})
    missing = tuple(e for e in style.examples if e.label not in known)
    if missing:
        subset = copy(style)
        subset.examples = missing
        subset.labels = tuple(e.label for e in missing)
        fresh = transfer27.population_input(model, book, [subset], group)
        for c in subset.labels:
            known[c] = (fresh[c][0], fresh[c][1][0].clone()) if c in fresh else None
    style.transfer27 = {group: {c: known[c] for c in style.labels if known[c] is not None}}


def _predict(state, model, style, pool, book):
    """R27 single-query ranking, retaining the winning coordinates on CUDA."""
    c = pool.char
    decode.validate(c, [style])
    if np.isin(pool.bank['writer'], model.exclude).any():
        raise ValueError('候选轨迹来自留出的作者')
    online = style.online
    if not any(t in model.map_stats and (not online or
               (t in model.table27 and t in model.habit_stats)) for t in style.labels):
        return decode.generate(model, [style], pool, book)[0]
    prior = baseline(model, [style], pool)
    # The original baseline measures final rises in NumPy. From here on all
    # consumers of the candidate bank accept CUDA tensors directly.
    for key in ('points', 'images'):
        pool.bank[key] = decode.tensor(pool.bank[key])
    prep = decode.guides(model, [style], pool, prior, book)
    data, desc = prep['data'], prep['desc']
    if not online:
        desc = decode.guess(model, book, [style], pool, prep['weight'])
    scores, candidates = decode.options(model, style, pool, prep, 0)
    if online:
        links = decode.effects(c, style, model.table27, desc)
        marks = decode.suggestions(c, style, model.table27, desc)
        rank = decode.tablet(scores, candidates, prep, 0, links, c)
        events = decode.event_scores(model.conditional, desc, decode.segments(c, candidates), 0)
        hit, common, angle, out, shape, prior_shape = events.T
        rank += .79*(1.36*hit+.46*common+1.03*angle+.31*out+1.03*shape+.42*prior_shape)
    else:
        rank = decode.optical(scores, candidates, dict(prep, desc=desc), 0, c)
    if not torch.isfinite(rank).all():
        raise ValueError('候选轨迹得分无效')
    path = candidates.index_select(0, rank.argmax().reshape(1))
    q = decode.parts(c, path, desc, data, .86, 1.70 if online else 1.53)
    moved = displace(state, q, prep['forecast'])
    moved = decode.tips(moved, data, .12 if online else .10, 1.17)
    if online and desc is not None:
        if marks:
            moved = decode.tracing(c, moved, [marks], .52, marks=2.52)
        if links:
            moved = decode.imitate(c, moved, [links], .46)
        moved = decode.proportion(c, moved, model.conditional, desc, .75, 1.60)
    moved = decode.extent(moved, data, .30, 1.30)
    if not decode.valid_shapes(moved).all() or not torch.equal(path[:,:,2], moved[:,:,2]):
        raise ValueError('轨迹修正改变了提落笔状态')
    lines = decode.appearance(c, [style], moved, axes=.86)[0]
    return decode.flourish(c, style, lines)


class Session:
    def __init__(self, version, pen):
        self.version = version
        self.graph = None
        self.samples = {}
        self.cache = OrderedDict()
        # GeneralModel.render samples pressure on host arrays at both ends.
        # Move just the shared network without changing the installed instance.
        network = deepcopy(pen.pen).cuda().eval()
        self.brush = copy(pen)
        self.brush.pen = lambda features: network(features.cuda()).cpu()

    def tile(self, decoder, mode, c, model, book):
        ep = decoder.style(mode, c)
        if c in ep['analogy'] or ep.get('pen') is not None:
            raise ValueError('试写只使用异字参考和共享模型')
        key = (mode, decoder.bundle['streams'][mode]['held'].get(c, 0))
        if key not in self.samples:
            self.samples[key] = renderer.Samples(model, ep, book)
        samples = self.samples[key]
        style = samples.evidence(c)
        if not set(style.labels) <= ep['analogy'].keys():
            raise ValueError('参考分组错误')
        pool = model.candidates(c, book)
        _reuse_references(samples, style, model, book, pool)
        seq = _predict(self, model, style, pool, book)
        rows = renderer.ink_rows(self.brush, ep, seq)
        if len(rows) != len(seq) or not np.isfinite(np.vstack(rows)).all():
            raise ValueError('笔画轨迹无效 '+c)
        im = ink_preview.model_mask(rows, renderer.geo.render)
        if im.shape != (96, 96) or not im.any():
            raise ValueError('未生成有效笔迹 '+c)
        nib = float(ep['width'])*(84.7/76. if ep['online'] else 1.)
        return renderer.StrokeTile(im, rows, nib)


@torch.inference_mode()
def generate_tiles(decoder, chars, mode, observe=None):
    if observe is not None or mode not in ('ipad', 'photo'):
        return ink_release.render(decoder, chars, mode, observe)
    ink_release.checked_renderer()
    from inkmotion.studio_ink import LOCK
    with LOCK:
        version = (renderer.DEST/'release.json').stat().st_mtime_ns
        state = getattr(decoder, 'gpu_session', None)
        unique = list(dict.fromkeys(chars))
        if state is None or state.version != version or any((mode,c) not in state.cache for c in unique):
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(3)
                data = decoder.bundle
                model, pen = renderer.engine(data['sha'], data['split_sha'], version)
                if state is None or state.version != version:
                    state = decoder.gpu_session = Session(version, pen)
                with renderer.Copybook(folder=renderer.RELEASE/'casia') as book:
                    for c in unique:
                        if (mode,c) not in state.cache and c in book.spans and c in pen_model.medians():
                            state.cache[mode,c] = state.tile(decoder, mode, c, model, book)
            finally:
                torch.set_num_threads(threads)
        output = {}
        for c in unique:
            if (mode,c) in state.cache:
                tile = state.cache[mode,c]
                if not isinstance(tile.path, ink_preview.PrintPath):
                    tile.path = ink_preview.PrintPath(tile.path)
                output[c] = tile.copy()
                state.cache.move_to_end((mode,c))
        while len(state.cache) > 1024:
            state.cache.popitem(last=False)
        return output
