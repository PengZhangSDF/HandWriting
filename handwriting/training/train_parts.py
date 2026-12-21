# SPDX-License-Identifier: AGPL-3.0-only
"""Train whole-stroke trajectories against photos, with separate component contexts."""
import time

import torch
from torch.nn import functional as F

from handwriting.render import neural
from handwriting.pen import pen_model as pm
from handwriting.pen import pen_structure as ps
from handwriting.training import train_pen
from handwriting.training.train_writer import dice


def raster(path, width, valid, samples=38, side=48):
    # Integrate along arc length. A separate radius per sample models pen
    # landing, direction changes and taper, including on a straight line.
    b,s = valid.shape
    p = F.interpolate(path.flatten(0,1).transpose(1,2),samples,mode='linear',align_corners=True)
    p = p.transpose(1,2)
    w = F.interpolate(width.flatten(0,1)[:,None],samples,mode='linear',align_corners=True)[:,0]
    step = torch.linalg.vector_norm(p.diff(dim=1),dim=2)
    mass = .5*(F.pad(step,(1,0),value=1.6)+F.pad(step,(0,1),value=1.6))
    sigma = (w.square()+.42).sqrt()
    opacity = mass*.91*(w/sigma)/sigma*valid.reshape(-1,1)
    axis = (torch.arange(side,device=p.device)+.5)*(96/side)-48
    d = (p.unsqueeze(-1)-axis)/sigma[:,:,None,None]
    a = torch.exp(-.5*d.square()).reshape(b,s*samples,2,side)
    v = a[:,:,1,:]*opacity.view(b,-1,1)
    return (1-torch.exp(-(v.transpose(1,2)@a[:,:,0,:]))).unsqueeze(1)


def loss_fn(model, inputs, target, warp):
    path,width,valid = model(inputs)
    source = inputs[0]
    local = path-source
    pred = raster((path.flatten(1,2)@warp).view_as(path),width,valid)
    inv = F.pad((2*torch.eye(2,device=path.device)[None]-warp).transpose(1,2),(0,1))
    y = F.grid_sample(target,F.affine_grid(inv,target.shape,align_corners=False),align_corners=False)
    loss = 0.
    for q,w in [(1,.12),(2,.46),(4,.86),(8,.48)]:
        loss = loss+w*(1-dice(F.avg_pool2d(pred,q),F.avg_pool2d(y,q))).mean()
    mass = lambda a:a.mean((1,2,3))
    loss = loss+1.65*(mass(pred)-mass(y)).abs().mean()
    avg = lambda a:(a*valid).sum()/valid.sum()
    length = torch.linalg.vector_norm(source.diff(dim=2),dim=3).sum(2)
    written = torch.linalg.vector_norm(path.diff(dim=2),dim=3).sum(2)
    loss = loss+.00125*avg(local.square().mean((2,3)))
    loss = loss+.010*avg(local.diff(dim=2).square().mean((2,3)))
    loss = loss+.035*avg(local.diff(n=2,dim=2).square().mean((2,3)))
    loss = loss+.20*avg(((written-length)/(length+7)).square())
    loss = loss+.065*avg((width-model.pressure).square().mean(2))
    loss = loss+.028*avg(width.diff(dim=2).square().mean(2))
    return loss


def train(inputs, y, n_clean, steps, batch, seed):
    torch.manual_seed(seed)
    model = ps.PartsNet().to(y.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.045)
    start = time.monotonic()
    eye = torch.eye(2,device=y.device)[None]
    for step in range(steps):
        if step == int(steps*.78):
            opt.param_groups[0]['lr'] *= .29
        n = n_clean if n_clean and step%4 else len(y)
        ids = torch.randint(n,(batch,),device=y.device)
        xs = tuple(v[ids] for v in inputs)
        warp = eye+.044*torch.randn((batch,2,2),device=y.device)
        loss = loss_fn(model,xs,y[ids],warp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%200 == 0 or step == steps-1:
            print(step,round(loss.item(),5),'部件网络',seed,round(time.monotonic()-start,1),flush=True)
    if not torch.isfinite(loss):
        raise ValueError('部件训练结果异常')
    return model.eval()


def build(pairs, new, hold, steps=1000, batch=32, seeds=(3147,6425)):
    data, n_clean = train_pen.corpus(pairs,new,hold)
    labels = [c for c,_ in data]
    if set(hold).intersection(labels) or not labels:
        raise ValueError('留出字泄漏或没有有效样本')
    dev = neural.device()
    inputs = ps.batch(labels,dev)
    y = F.avg_pool2d(neural.as_tensor([tile for _,tile in data],dev),2)
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        nets = [train(inputs,y,n_clean,steps,batch,seed) for seed in seeds]
    finally:
        torch.set_float32_matmul_precision(old)
    info = dict(samples=len(data), templates=n_clean, labels=''.join(sorted(set(labels))),
                steps=steps,seeds=list(seeds),parameters=sum(p.numel() for m in nets for p in m.parameters()))
    return nets, info


def package(nets, engine, info, pairs, new, hold):
    """Calibrate exclusively from the same training partition as the nets."""
    from handwriting.pen import pen_nib
    labels = sorted((set(new)-set(hold)) & pm.medians().keys())
    if not labels or not set(labels)<=set(info['labels']) or set(info['labels'])&set(hold):
        raise ValueError('部件训练标签与校准样本不一致')
    refs = [train_pen.balance(pairs[c][0]) for c in labels]
    style = pen_nib.estimate(nets,engine,labels,refs)
    state = dict(weights=[{k:v.detach().cpu() for k,v in m.state_dict().items()} for m in nets],
                 style=style)
    metrics = dict(networks=len(nets),parameters=info['parameters'],samples=info['samples'],
                   templates=len(labels),components=len(style['library']),seeds=info['seeds'],
                   steps=info['steps'],note_only=len(set(info['labels'])-set(labels)),
                   median_width=style['width'],aspect=style['aspect'])
    print('校准部件和笔锋',len(labels),'个模板字，',metrics['components'],'个可复用部件',flush=True)
    return state,metrics
