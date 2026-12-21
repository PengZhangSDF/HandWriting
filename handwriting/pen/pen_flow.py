# SPDX-License-Identifier: AGPL-3.0-only
"""Fit a writer on isolated reference paths, connected strokes and pen travel."""
import random
import cv2
import numpy as np
from PIL import Image

from handwriting.pen import pen_model as pm
from handwriting.pen import pen_style as ps
from handwriting.pen import pen_trace
from handwriting.pen import pen_transfer as travel
from handwriting import profiles
from handwriting.capture import sheets
from handwriting.training.train_pen import balance, ruled


def layout(labels, measured):
    # Notebook crops have been recentered and scaled. Only equal-size sheet
    # cells provide evidence of the original size relative to the line.
    extents = {}
    for path in sorted((profiles.current.practice/'approved').glob('*/*.png')):
        c = chr(int(path.stem.split('-')[0],16))
        if c not in labels:
            continue
        with Image.open(path) as src:
            mask = (np.asarray(src.convert('L'))>90).astype('uint8')
        _,_,w,h = cv2.boundingRect(mask)
        if max(w,h)>16:
            extents[c] = float(max(w,h)/max(mask.shape))
    if len(extents)<32:
        return {}
    typical = float(np.median(list(extents.values())))
    # Retain real extremes without allowing a stray pixel to dominate a line.
    sizes = {c:float(np.clip((v/typical)**.64,.78,1.22)) for c,v in extents.items()}
    scatter = float(np.std(list(sizes.values())))
    # A long sweep beyond the core ink is more diagnostic than the outer
    # bounding box alone, which is normalized to 76 pixels in training.
    return dict(sizes=sizes, scatter=scatter, reach=measured['reach'],
                median_cell=typical, connected=measured['connected'])


def pen_width(a):
    mask = (a>90).astype('uint8')
    dist = cv2.distanceTransform(mask,cv2.DIST_L2,5)
    ridge = (dist>0)&(dist>=cv2.dilate(dist,np.ones((3,3),'uint8')))
    return float(np.median(dist[ridge])*2) if ridge.any() else 0.


def representative(tiles, prior):
    # Use a real medoid. Pixel averaging would erase abbreviated strokes and
    # smear diagonals. Cap large sets of repeated function words.
    tiles = [a for a in tiles if not ruled(a) and (a>90).sum()>=26]
    if not tiles:
        return None
    if len(tiles)>36:
        tiles = [tiles[i] for i in np.linspace(0,len(tiles)-1,36,dtype=int)]
    x = ps.pooled(tiles,8)
    s = (x*x).sum(1)
    affinity = (2*x@x.T+.001)/(s[:,None]+s[None,:]+.001)
    match = ps.scores(tiles,[prior])[:,1]
    # Preference for legible edges is separate from similarity. A cropped
    # border or a patch of scanner noise can match a dense character too.
    def quality(a):
        mask = (a>90).astype('uint8')
        areas = cv2.connectedComponentsWithStats(mask)[2][1:,4]
        weak = ((a>36)&(a<185)).sum()/max(1,(a>36).sum())
        specks = np.count_nonzero(areas<22)
        return -.45*weak-.055*min(specks,5)-.008*max(0,pen_width(a)-7)
    rank = .72*affinity.mean(0)+.28*match+np.array([quality(a) for a in tiles])
    i = int(rank.argmax())
    if match[i]<.31 and (len(tiles)<3 or affinity[i].mean()<.63):
        return None
    a = balance(tiles[i])
    # Smooth paper grain while retaining small marks and genuine pen lifts.
    return cv2.GaussianBlur(a,(3,3),.68)


def safe(images):
    return all((im>90).sum()>=22 and max(im[0].max(),im[-1].max(),im[:,0].max(),im[:,-1].max())<90
               for im in images)


def variations(policy,c,base):
    return [ps.apply(policy,[c],[base],np.random.default_rng(seed) if seed else None,False)[0]
            for seed in (None,23,123,7301)]


def sequence(policy, chars, paths, seed, batch):
    rng = random.Random(seed)
    out = []
    size = 32 if batch else len(chars)
    for i in range(0,len(chars),size):
        noise = np.random.default_rng(rng.getrandbits(64) if batch else seed)
        group = chars[i:i+size]
        out.extend(ps.apply(policy,group,[paths[c] for c in group],noise,False))
    return out


def calibrate(engine, pairs, new, hold, incumbent, *, structured=False):
    if hold and incumbent is not None:
        raise ValueError('留出验证不能使用正式模型')
    labels = sorted(c for c,items in pairs.items() if items and c in pm.medians() and c not in hold)
    if not labels:
        raise ValueError('当前档案缺少支持的汉字笔画样本')
    clean = set(labels)&set(new)
    if structured:
        # Notes contribute to learning but may contain a rule, an incomplete
        # crop or an extreme shorthand. Only trace reviewed template cells.
        labels = sorted(clean)
    stable = sorted(clean) or [c for c in labels if not ruled(pairs[c][0])]
    if not stable:
        raise ValueError('未找到可用于笔迹校准的清晰字样')
    refs = [balance(pairs[c][0]) for c in stable]
    measured = travel.summary(travel.describe(refs))
    width = float(np.median([pen_width(a) for a in refs]))
    # Suppress exact training-context matches while calibrating transfer.
    # In validation mode the held-out labels are absent from every pass.
    if structured:
        params, transfer = None, dict(method='parts')
    else:
        raw = pm.predict(engine[0],None,stable,return_paths=True,unmodified=True)
        params, transfer = travel.estimate(raw,refs)
        print('按档案估计运笔、伸展与连接', measured, '复核',transfer['confirmed'],flush=True)
    use_fresh = structured or incumbent is None or params is not None
    previous = getattr((incumbent or engine)[0],'adaptive',dict(default=ps.DEFAULT,selected={}))
    base = dict(zip(labels,pm.predict(*(incumbent or engine),labels,return_paths=True,unmodified=True)))
    trained = dict(zip(labels,pm.predict(*engine,labels,return_paths=True,unmodified=True)))
    protected_before = set(previous.get('protected',()))
    policy = dict(default=previous['default'], selected={}, traces={}, consumes={},
                  protected=''.join(sorted(protected_before|set(labels))),
                  travel=params if use_fresh else previous.get('travel'),
                  layout=layout(clean, measured))
    # If the transfer check failed, leave the old generator and unseen
    # behavior intact. Also retain previously fitted entries across additions.
    for key in ('selected','traces','consumes'):
        policy[key].update(previous.get(key,{}))
    if structured:
        policy['protected'] = ''.join(labels)
        for key in ('selected','traces'):
            policy[key] = {c:value for c,value in policy[key].items() if c in clean}
    def restore(c):
        if previous.get('travel') and c not in protected_before:
            policy['selected'][c] = ps.pack(ps.resolve(previous,c,base[c]))
        elif c in previous['selected']:
            policy['selected'][c] = previous['selected'][c]
        else:
            # With the original network still active, let it evaluate the
            # same minibatch. Packing a result from a different batch can
            # change subpixel rounding on the legacy GPU path.
            policy['selected'].pop(c,None)
        if c in previous.get('traces',{}):
            policy['traces'][c] = previous['traces'][c]
        else:
            policy['traces'].pop(c,None)
    by_label = {}
    before, after = {},{}
    skipped = []
    for c in labels:
        prior = variations(previous,c,base[c])
        policy['consumes'][c] = previous.get('consumes',{}).get(c,len(base[c][0])-len(pm.omission(*base[c][:2])))
        restore(c)
        ref = pairs[c][0] if c in clean else representative(pairs[c],prior[0])
        if ref is None:
            skipped.append(c)
            continue
        by_label[c] = ref
        baseline = ps.scores(prior,[ref])
        target = balance(ref)
        best = baseline
        # Compensate for thickening by the photo extractor, based on the
        # writer's actual pen and this sample's thickness.
        scale = 1. if c in clean or not clean else float(np.clip(width/max(1,pen_width(target)),.35,1.05))
        trace = pen_trace.fit(target,scale)
        candidates = []
        if trace is not None:
            candidates.append((trace,None))
        # A dark stroke tip can mask poor exposure in the rest of a cell.
        # Refit the weaker ink at reduced pressure. Accept only if the
        # original photograph supports the extra segments at both scales.
        if c in clean:
            ink = ref[ref>36]
            if len(ink) and (ink<185).mean()>.52:
                supported = travel.traits(np.clip(ref.astype('float32')*1.8,0,255).astype('uint8'))
                old_shape = travel.traits(prior[0])
                for gain in (1.55,2.05):
                    boosted = np.clip(ref.astype('float32')*gain,0,255).astype('uint8')
                    fine = pen_trace.fit(boosted)
                    if fine is not None:
                        ratio = ref.sum()/max(1.,pen_trace.render(fine).sum())
                        fine[:,2] *= float(np.clip(ratio,.46,.9))
                        shape = travel.traits(pen_trace.render(fine))
                        if (shape[1]<=max(supported[1],old_shape[1]) and
                                shape[0]>=min(supported[0],old_shape[0])-.05):
                            candidates.append((fine,None))
        if incumbent is not None:
            candidates.append((None,ps.pack(ps.transform(trained[c],ps.DEFAULT))))
        choice = None
        for record,entry in candidates:
            if record is not None:
                policy['traces'][c] = record
            else:
                policy['traces'].pop(c,None)
                policy['selected'][c] = entry
            images = variations(policy,c,base[c])
            score = ps.scores(images,[ref])
            if (safe(images) and np.all(score>=baseline) and score[0,1]>baseline[0,1]+.0001
                    and score.mean()>best.mean()+.0001):
                best,choice = score,(record,entry)
        restore(c)
        if choice is not None:
            record,entry = choice
            if record is not None:
                policy['traces'][c] = record
            else:
                policy['traces'].pop(c,None)
                policy['selected'][c] = entry
        before[c],after[c] = baseline,best
    protected = [c for c in ''.join(sheets.PAGES) if c in clean]
    groups = [protected,sorted(by_label)]
    rejected = set()
    for group in groups:
        if not group:
            continue
        ys = [by_label[c] for c in group]
        for seed,batch in ((23,False),(123,False),(2026,False),(23,True),(123,True)):
            old = sequence(previous,group,base,seed,batch)
            candidate = sequence(policy,group,base,seed,batch)
            diff = ps.scores(candidate,ys)-ps.scores(old,ys)
            rejected.update(c for c,row in zip(group,diff) if np.any(row<0))
    for c in rejected:
        restore(c)
        after[c] = before[c]
    if not before:
        raise ValueError('没有可靠的笔迹可用于校准')
    ok = {c for c in before if after[c][0,1]>before[c][0,1]}
    def score_set(chars):
        a,b = [np.mean([series[c] for c in chars],axis=0) for series in (before,after)]
        return dict(tested=len(chars),accepted=len(set(chars)&ok),
                    fixed_dice8=[float(a[0,1]),float(b[0,1])], fixed_dice4=[float(a[0,0]),float(b[0,0])],
                    varied_dice8=[float(a[1:,1].mean()),float(b[1:,1].mean())])
    report = score_set(list(before))
    if clean:
        report['templates'] = score_set(sorted(clean))
    notes = sorted(set(before)-clean)
    if notes:
        report['notes'] = score_set(notes)
    report.update(measured={**ps.summary(refs),**measured},transfer=transfer,version=4 if structured else 3,
                  traces=len(policy['traces']),skipped_notes=len(skipped),
                  sequence_fallbacks=len(rejected),preserve_unverified=not use_fresh,
                  repeated_notes=sum(len(pairs[c])-1 for c in clean))
    print('复核',report['accepted'],'/',report['tested'],'连通笔迹',report['traces'],flush=True)
    return policy,report,use_fresh


def install_policy(state, weights, policy, use_fresh, parts=None):
    # Keep a single historical backbone for protected fallbacks. Replacing
    # only the transfer engine avoids building a chain of old checkpoints.
    if 'pen' not in state:
        state['pen'] = weights
    elif use_fresh:
        state['pen']['unseen'] = weights
    if parts is None:
        state['pen'].pop('parts',None)
        state['pen'].update(version=3,adaptive=policy)
    else:
        state['pen'].update(version=4,adaptive=policy,parts=parts)
