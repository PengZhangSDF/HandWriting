# SPDX-License-Identifier: AGPL-3.0-only
"""Train portable SDT style memories using labeled photos or recorded strokes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
import torch
from handwriting import profiles
from . import geometry as geo
from . import studio_sdt as sdt
from .train_studio_ink import load_examples
from .studio_scale import measured
from .sdt_vendor.gmm import get_mixture_coef
from .sdt_vendor.loss import get_pen_loss


def style_image(e):
    if e.lines is None:
        plane = e.full_photo
    else:
        # SDT image evidence is separate from dynamics supervision.
        paths = geo.center(e.lines, 73.)
        plane = sdt.render(paths, 2.35)
    return cv2.resize(255-plane, (64,64), interpolation=cv2.INTER_AREA)


def encode_path(e):
    # Use recorded lifts only. Simplify within each contact. Preserve endpoints.
    lines = []
    for s in e.lines:
        p = cv2.approxPolyDP(np.ascontiguousarray(s[:, :2],dtype="f"), .69, False).reshape(-1,2)
        if len(p) == 1:
            p = s[[0,-1],:2]
        lines.append(p)
    if sum(map(len, lines)) > 119:
        if 2*len(lines)>119:
            return None
        room = 119-2*len(lines)
        extra = np.array([len(p)-2 for p in lines])
        take = 2+np.floor(room*extra/extra.sum()).astype(int)
        lines = [p[np.linspace(0,len(p)-1,k,dtype=int)] for p,k in zip(lines,take)]
    pts = np.vstack(lines).astype("f")
    pen = np.zeros(len(pts),dtype="f")
    pen[np.cumsum(list(map(len, lines)))-1] = 1
    # Arc-length weighted normalization, ignoring movement between strokes.
    speed = np.linalg.norm(np.diff(pts,axis=0),axis=1)*(1-pen[:-1])
    if speed.sum() < 1.e-5:
        return None
    weights = speed[:,None]/speed.sum()
    center = (weights*(pts[1:]+pts[:-1])*.5).sum(0)
    a, b = pts[:-1]-center, pts[1:]-center
    dev = np.sqrt((weights*(a*a+b*b+a*b)/3).sum(0))
    sigma = max(float(dev[0]), .2*float(dev[1]), .01)
    seq = np.zeros((len(pts),5),dtype="f")
    seq[:-1,:2] = np.diff(pts,axis=0)/sigma
    seq[:-1,2] = 1-pen[1:]
    seq[:-1,3] = pen[1:]
    seq[-1,4] = 1.
    return seq


def fit_images(pool, rng, steps=100):
    # Compress all observed examples to 15 SDT reference slots. Kernel mean
    # matching, conditioned on head and spatial position, is differentiable.
    n = len(pool)
    k = min(n, 15)
    selected = [int(rng.integers(n))]
    x = pool.flatten(1)
    with torch.no_grad():
        dist = torch.full((n,), float("inf"), device=x.device)
        while len(selected)<k:
            dist = torch.minimum(dist, (x-x[selected[-1]]).square().mean(1))
            dist[selected] = -1.
            selected.append(int(dist.argmax()))
    init = pool[selected].clone()
    tokens = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([tokens],lr=.006)
    view = lambda t:t.flatten(1)
    target = view(pool)
    # Use the observed feature scale rather than a fixed comparison width.
    scale = (target-target.mean(0)).square().sum(1).median().clamp_min(.001)
    def similarity(a,b):
        d = (a.square().sum(1)[:,None]+b.square().sum(1)[None]-2*a@b.T).clamp_min(0)/scale
        return .5*((-.5*d).exp()+(-1.5*d).exp()).mean()
    target_mean = target.mean(0)
    target_std = target.std(0, unbiased=False)
    constant = similarity(target,target)
    losses = []
    for step in range(steps):
        a = view(tokens)
        mmd = similarity(a,a) - 2*similarity(a, target) + constant
        loss = (mmd + .24*(a.mean(0)-target_mean).square().mean() +
                .12*(a.std(0,unbiased=False)-target_std).square().mean() +
                .075*(tokens-init).square().mean())
        if not torch.isfinite(loss):
            raise ValueError("静态分布拟合出现无效值")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return tokens.detach(), dict(steps=steps, first=losses[0], last=losses[-1],
                max_update=float((tokens.detach()-init).abs().max()), selected=selected)


def fit_paths(net, content, tokens, refs, rng):
    seqs = {c:x for c,e in refs.items() if (x:=encode_path(e)) is not None}
    if not seqs:
        raise ValueError("没有可用于训练的完整轨迹")
    # Optimize the same two SDT conditioning memories with teacher forcing.
    # All 67,824,635 shared parameters remain unchanged.
    tuned = tokens.clone().requires_grad_(True)
    opt = torch.optim.AdamW([tuned],lr=.003,weight_decay=0.)
    mask = sdt.generate_square_subsequent_mask(120).cuda()
    labels = list(seqs)
    losses = []
    for epoch in range(2):
        rng.shuffle(labels)
        for j in range(0,len(labels),8):
            group = labels[j:j+8]
            batch = [seqs[c] for c in group]
            length = max(map(len, batch))
            coords = np.zeros((len(batch),length,5), dtype="f")
            valid = np.zeros((len(batch),length),dtype=bool)
            for i, item in enumerate(batch):
                coords[i,:len(item)] = item
                valid[i,:len(item)] = True
            valid = torch.from_numpy(valid).cuda()
            goal = torch.from_numpy(coords).cuda()
            h = net.content_encoder(sdt.content_batch(content,group)).mean(0)
            inp = torch.cat([h[None],net.SeqtoEmb(goal[:,:-1]).transpose(0,1)],dim=0)
            result = sdt.decode(net,sdt.memory_bank(tuned,len(group)),net.add_position(inp),mask[:length,:length])
            gmm = net.EmbtoSeq(result.transpose(0,1))[valid]
            target = goal[valid]
            motion, pen = get_pen_loss(*get_mixture_coef(gmm),target[:,:1],target[:,1:2],target[:,2:])
            loss = motion.mean()+2.*pen+.75*(tuned-tokens).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("动态轨迹拟合出现无效值")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([tuned],1.)
            opt.step()
            losses.append(float(loss.detach()))
        print("真实轨迹监督",epoch+1,"/ 2",len(labels),"字",flush=True)
    return tuned.detach(),dict(steps=len(losses), observed=len(seqs), epochs=2,
           max_update=float((tuned.detach()-tokens).abs().max()),first=losses[0],last=losses[-1])


def train(profile, mode, dest, source=None):
    torch.set_num_threads(3)
    torch.manual_seed(4812)
    rng = np.random.default_rng(4812)
    data, origin = load_examples(profile, mode, source)
    net, content, checkpoint = sdt.base()
    refs = {c:e for c,e in sorted(data.items()) if c in content}
    if len(refs)<2:
        raise ValueError("至少需要两个 SDT 字库覆盖的标注单字")
    if any((e.lines is not None) != (mode=="sdt-ipad") for e in refs.values()):
        raise ValueError("静态和动态输入不能混用")
    print("SDT",mode,len(refs),"个不同单字，提取特征",flush=True)
    stack = np.stack([style_image(e) for e in refs.values()])
    images = torch.as_tensor(stack,device="cuda").float()[:,None]/255.
    with torch.no_grad():
        pool = torch.cat([sdt.encode_style(net,b) for b in images.split(64)])
    tokens, photo = fit_images(pool,rng)
    photo["seed_labels"] = "".join(list(refs)[i] for i in photo.pop("selected"))
    print("双分支风格分布拟合完成",photo["steps"],"步",flush=True)
    dynamic = None
    if mode=="sdt-ipad":
        tokens, dynamic = fit_paths(net, content, tokens, refs, rng)
    assert not any(p.requires_grad for p in net.parameters())
    bundle = dict(schema=sdt.SCHEMA, mode=mode, base_sha=checkpoint, origin=origin,
                  labels="".join(refs), samples=len(refs), image_fit=photo, path_fit=dynamic,
                  width=2.35, scale=measured(refs), network_updates=0,
                  tokens=tokens.cpu().contiguous(), seed=4812)
    # Verify usable autoregressive generation before writing any file.
    test = sdt.predict(net, content, tokens, "山高水长")
    assert all(sdt.render(lines, bundle["width"]).any() for lines in test)
    dest.mkdir(exist_ok=True,parents=True)
    file = dest/(mode+".pt")
    temp = dest/(uuid4().hex+".tmp")
    try:
        torch.save(bundle,temp)
        sdt.read_bundle(temp,mode)
        temp.replace(file)
    finally:
        temp.unlink(missing_ok=True)
    meta = {k:v for k,v in bundle.items() if k not in ("tokens","scale")}
    meta.update(sha256=sdt.sha(file),measurements=len(bundle["scale"]),memory_values=tokens.numel())
    log = file.with_suffix(".json")
    tmp = log.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta,ensure_ascii=False,indent=2),"utf8")
    tmp.replace(log)
    print("完成",mode,meta["sha256"][:12],flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",required=True,choices=["sdt-photo","sdt-ipad"])
    parser.add_argument("--source",type=Path)
    parser.add_argument("--dest",type=Path,required=True)
    args = parser.parse_args()
    train(profiles.current,args.mode,args.dest,args.source)
