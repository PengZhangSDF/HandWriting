# SPDX-License-Identifier: AGPL-3.0-only
"""Single frozen encoder and pen prior, conditioned on anonymous ink examples.

There is no writer id, fitted adapter, studio checkpoint or mutable personal
cache. Reference tensors live only for the duration of a request.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from . import geometry as geo, parts, universal_dynamics as pace
from .corpus import public_bank, digest
from .universal_train import Universal, inputs, supervision
from .universal_sources import BASE
from .gesture_events import events, padded
from handwriting.pen import pencil_dynamics as pd
from handwriting.pen import pen_model as pm

WEIGHTS=BASE/'shared_models'/'ink24'/'universal.pt'


def tensor(a):
    return torch.as_tensor(a,device='cuda',dtype=torch.float32)


def trace_image(lines):
    img=np.zeros((96,96),'u1')
    for s in geo.center(lines,72.):
        p=np.rint((s+47.5)*8).astype('i')
        cv2.polylines(img,[p if len(p)>1 else p[[0,0]]],False,255,2,cv2.LINE_AA,shift=3)
    return cv2.resize(img,(48,48),interpolation=cv2.INTER_AREA)


@dataclass
class Example:
    label: str
    image: np.ndarray
    lines: list | None=None
    sensors: list | None=None
    full_photo: np.ndarray | None=None
    source_extent: np.ndarray | None=None
    source_group: str='default'
    # sensors, if present, are [pressure, speed] aligned to each contact.

    @classmethod
    def trace(cls,label,lines,sensors=None):
        lines=geo.center([s[:,:2] for s in lines],72.)
        return cls(label,trace_image(lines),lines,sensors)

    @classmethod
    def photo(cls,label,image):
        return cls(label,cv2.resize(image,(48,48),interpolation=cv2.INTER_AREA),
                   full_photo=cv2.resize(image,(96,96),interpolation=cv2.INTER_AREA))


def robust(a):
    return a.clamp(-2.8,2.8).mean(0)


def shape_stats(img):
    """Optical body width, projection and aspect, not pen dynamics."""
    # Position of the central two thirds and the extreme of the ink.
    val=img[:,0]
    desc=[]
    for mass in (val.sum(1),val.sum(2)):
        frac=mass.cumsum(1)/mass.sum(1,keepdim=True).clamp_min(.01)
        low,core0,core1,high=[(frac<k).sum(1).float() for k in (.006,.16,.84,.994)]
        desc.extend([core1-core0,core0-low,high-core1,high-low])
    v=torch.stack(desc,1)
    denom=(v[:,0]+v[:,4]).clamp_min(3.)*.5
    sides=v[:,[1,2,5,6]]/denom[:,None]
    return torch.cat([v[:,[0,4,3,7]]/36,sides,sides.amax(1,keepdim=True),sides.mean(1,keepdim=True)],1)


def contact_stats(p):
    xy,t=p[:,:,:2],p[:,:,2]
    d=xy.roll(-1,1)-xy
    seg=geo_torch(d)*(t>0)
    arc=seg.sum(1).clamp_min(1.)
    before=seg.cumsum(1)-seg
    start=(t!=0)&F.pad(t[:,:-1]<=0,(1,0),value=True)
    run=seg.cumsum(1)-(before*start).cummax(1).values
    n=(t<0).sum(1)
    angle=(1.-(F.normalize(d,dim=2)*F.normalize(d.roll(1,1),dim=2)).sum(2))
    turning=(angle*(t>0)*(t.roll(1,1)>0)).sum(1)
    return torch.stack([n.float(),arc,run.amax(1)/arc,turning/arc],1)


def geo_torch(x):
    return torch.linalg.vector_norm(x,dim=-1)


def robust_center(x,floor):
    return x.mean(0),x.std(0,unbiased=False).clamp_min(tensor(floor))


def public(c,book,allowed,excluded):
    if c not in book.spans:
        raise ValueError('No trajectory templates in the local copybook: '+c)
    bank=public_bank(c,book)
    keep=np.isin(bank['writer'],allowed)
    if not keep.any():
        # The level-two Chinese set has a separate group of writers. Only
        # consult these samples as geometry at inference. Validation authors
        # are excluded in either case.
        keep=~np.isin(bank['writer'],excluded)
    if not keep.any():
        raise ValueError('Character has no templates outside the holdout: '+c)
    return {k:v[keep] for k,v in bank.items()}


def graphic(img):
    return F.normalize(F.avg_pool2d(img,5,2,2).flatten(1),dim=1)


class GeneralModel:
    def __init__(self,path=WEIGHTS):
        self.sha=digest(path.read_bytes())
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['schema']!='anonymous-ink/1':
            raise ValueError('Unsupported shared model')
        self.net=Universal()
        self.net.load_state_dict(ck['encoder'])
        self.net=self.net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        self.pen=pace.network()
        self.pen.load_state_dict(ck['pace'])
        self.pen=self.pen.eval().requires_grad_(False)
        self.chars=set(ck['chars'])
        self.group=np.array(ck['public_trainers'])
        split=json.loads((path.parent/'public-split.json').read_text('utf8'))
        if split['train_writers']!=ck['public_trainers'] or set(split['unseen_writers'])&set(self.group):
            raise ValueError('Mismatched public split')
        self.excluded=np.array(split['unseen_writers'])
        self._cache={}
        self.motion=None
        if 'motion' in ck:
            from .universal_reader import MotionReader
            self.motion=MotionReader(ck['motion'])
        self.structure=None
        if 'structure' in ck:
            from .universal_structure import StructureReader
            self.structure=StructureReader(ck['structure'])
        self.relations=None
        if 'relations' in ck:
            from .universal_stroke import StrokeReader
            self.relations=StrokeReader(ck['relations'],events_only=self.motion is not None)
        self.layout=None
        if 'layout' in ck:
            from .universal_layout import LayoutReader
            self.layout=LayoutReader(ck['layout'],ck['public_context'],self.group)
        self.proportions=None
        if 'proportions' in ck:
            from .universal_proportions import ProportionReader
            self.proportions=ProportionReader(ck['proportions'])
        self.continuity=None
        if 'continuity' in ck:
            if self.motion is None or self.relations is None or self.structure is None:
                raise ValueError('Incomplete path decoder')
            from .universal_continuity_reader import ContinuityReader
            self.continuity=ContinuityReader(ck['continuity'])
        self.reach=None
        if 'reach' in ck:
            from .universal_reach_reader import ReachReader
            if self.motion is None or self.relations is None or self.proportions is not None:
                raise ValueError('Unsupported directional model')
            self.reach=ReachReader(ck['reach'])
        self.chains=None
        if 'chains' in ck:
            from .universal_chain_reader import ChainReader
            if self.continuity is None or self.motion is None:
                raise ValueError('Incomplete contact distribution bundle')
            self.chains=ChainReader(ck['chains'])
        self.extension=None
        self.analogy=None
        self.junctions=None
        self.landmark=None
        self.transitions=None
        self.photo_parts=ck.get('photo_parts',False)
        self.component_paths=ck.get('component_paths',False)
        self.envelope_paths=ck.get('envelope_paths',False)
        self.lifts=None
        self.links=None
        self.opening=ck.get('opening',False)
        self.enclosure=ck.get('enclosure',False)
        self.clearance=ck.get('clearance',False)
        self.spacing_prior=ck.get('spacing_prior')
        if self.clearance and self.spacing_prior is not None:
            raise ValueError('Choose only one spacing estimator')
        self.intervals=None
        if 'lengths' in ck:
            from .universal_interval_reader import ReachIntervals
            self.intervals=ReachIntervals(ck['lengths'])
        self.stroke_context=None
        if 'stroke_context' in ck:
            from .universal_stroke_context_reader import ContextReader
            self.stroke_context=ContextReader(ck['stroke_context'])
        if self.opening and not {'analogy','local_link','lifts'}<=ck.keys():
            raise ValueError('Incomplete opening-stroke model')
        if 'local_link' in ck:
            from .universal_link_reader import LinkReader
            self.links=LinkReader(ck['local_link'])
        if 'lifts' in ck:
            from .universal_lift_reader import LiftReader
            self.lifts=LiftReader(ck['lifts'])
        if 'transitions' in ck:
            from .universal_transition_reader import TransitionReader
            self.transitions=TransitionReader(ck['transitions'])
        if 'landmarks' in ck:
            from .universal_landmark_reader import LandmarkReader
            self.landmark=LandmarkReader(ck['chars'],ck['landmarks'])
        if 'junctions' in ck:
            from .universal_junction_reader import JunctionReader
            self.junctions=JunctionReader(ck['junctions'],ck['caps'])
        if 'analogy' in ck:
            from .universal_analogy_reader import AnalogyReader
            self.analogy=AnalogyReader(ck['chars'],ck['analogy'])
        if 'extension' in ck:
            from .universal_extension_reader import ExtensionReader
            if self.chains is None or self.reach is None:
                raise ValueError('Missing conditional path model')
            self.extension=ExtensionReader(ck['extension'])

    def bank(self,c,book):
        return public(c,book,self.group,self.excluded)

    @torch.inference_mode()
    def describe(self,examples,book,limit=96):
        if not examples:
            raise ValueError('Reference examples required')
        path_flags={e.lines is not None for e in examples}
        if len(path_flags)!=1:
            raise ValueError('Do not mix static and trajectory references in one request')
        online=path_flags.pop()
        memory=None
        if self.analogy is not None:
            memory=self.analogy.reference(examples)
            if len(examples)>limit:
                examples=[examples[j] for j in np.linspace(0,len(examples)-1,limit,dtype=int)]
        im=tensor(np.stack([r.image for r in examples]))[:,None]/255
        refs=[]
        norms=[]
        timing=[]
        widths=[]
        for r in examples:
            if r.label not in self._cache:
                b=self.bank(r.label,book)
                img=tensor(b['images'])[:,None]/255.
                metrics=torch.cat([shape_stats(img),contact_stats(tensor(b['points']))],1)
                mu,scale=robust_center(metrics,[.05]*10+[.7,12.,.05,.005])
                self._cache[r.label]=(img.mean(0),mu,scale)
            a,b,s=self._cache[r.label]
            refs.append(a)
            norms.append((b,s))
            if r.sensors is not None and self.motion is None:
                for (p,x),v,raw in zip(pace.features(r.lines),r.sensors,r.lines,strict=True):
                    d=pd.arc(raw)
                    if d[-1]<=1 or len(raw)<3:
                        continue
                    arc=np.linspace(0,d[-1],len(p))
                    keep=(arc<=d[-2])&(arc<d[-1])
                    if not keep.any():
                        continue
                    vals=np.column_stack([np.interp(arc[keep],d[:-1],z[:-1]) for z in v.T])
                    timing.append(np.column_stack([x[keep],vals]))
            elif not online:
                a=r.image.astype('f')/255
                bi=np.uint8(a>.25)
                perimeter=sum(cv2.arcLength(v,True) for v in cv2.findContours(bi,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
                widths.append(4*a.sum()/max(1.,perimeter))
        means,scales=[torch.stack(v) for v in zip(*norms,strict=True)]
        if online:
            p=padded([e.lines for e in examples])
            field=supervision(p)[1]
            contact=contact_stats(p)
        else:
            field=im.new_zeros(len(im),6,24,24)
        z,geometry,_=self.net(inputs(im,torch.stack(refs),field,
                            im.new_full((len(im),1,1,1),float(online))))
        if not online:
            contact=means[:,10:].clone()
            contact[:,0]=geometry[:,0]*4+6
            contact[:,1]=geometry[:,1]*160+380
        signature=torch.cat([shape_stats(im),contact],1)
        relative=((signature-means)/scales).clamp(-2.8,2.8)
        schema=dict(online=online,z=z,labels=[e.label for e in examples],
                    stats=relative,pen=None,width=2.05)
        if memory is not None:
            schema['analogy']=memory
            if self.intervals is not None and online:
                schema['intervals']=self.intervals.reference(memory.values())
            if self.links is not None and not online:
                schema['links']=self.links.observe(memory)
        if self.junctions is not None:
            schema['junctions']=self.junctions.reference(self,examples,book)
        if self.stroke_context is not None:
            schema['stroke_context']=self.stroke_context.reference(self,examples,book)
        if self.landmark is not None:
            schema['landmark']=self.landmark.reference(examples)
        if self.transitions is not None and (not online or not self.photo_parts):
            schema['transitions']=self.transitions.reference(self,examples,book)
            if self.photo_parts:
                from .universal_photo_parts import reference_level
                schema['crossing']=reference_level(examples)
                if self.component_paths:
                    from .universal_component_paths import terminal_preference
                    schema['terminal_preference']=terminal_preference(schema['analogy'])
                    if self.lifts is not None:
                        schema['photo_lifts']=self.lifts.reference(self,schema['analogy'],book)
        if self.relations is not None:
            schema['relations']=self.relations.context(examples,self,book)
        if self.layout is not None:
            schema['layout']=self.layout.reference(self,book,examples,schema)
        if self.motion is not None:
            schema['motion']=self.motion.reference(self,book,examples)
            from .universal_nib import memory
            schema['nib']=memory(examples,self,book)
        if self.structure is not None:
            schema['structure']=self.structure.reference(self,book,examples)
        if self.proportions is not None:
            schema['proportions']=self.proportions.reference(self,book,examples)
        if self.continuity is not None:
            schema['continuity']=self.continuity.reference(self,book,examples)
        if self.reach is not None:
            schema['reach']=self.reach.reference(self,book,examples)
        if self.chains is not None:
            schema['chains']=self.chains.reference(self,book,examples)
        if self.extension is not None:
            schema['extension']=self.extension.reference(self,book,examples,schema)
        if timing:
            # Fixed size, non-parametric support memory. No fitted weights.
            t=np.vstack(timing)
            ix=np.linspace(0,len(t)-1,min(len(t),6000),dtype=int)
            schema['pen']=tensor(t[ix])
        elif widths:
            schema['width']=float(np.clip(np.median(widths),1.15,3.3))
        return schema

    @torch.inference_mode()
    def encode_candidates(self,c,book):
        bank=self.bank(c,book)
        im=tensor(bank['images'])[:,None]/255.
        p=tensor(bank['points'])
        field=supervision(p)[1]
        ref=im.mean(0,keepdim=True).expand(len(im),-1,-1,-1)
        desc=[]
        for visibility in [0.,1.]:
            x=inputs(im,ref,field,im.new_full((len(p),1,1,1),visibility))
            z=torch.cat([self.net(part)[0] for part in x.split(160)])
            desc.append(z)
        stats=torch.cat([shape_stats(im),contact_stats(p)],1)
        mean,std=robust_center(stats,[.05]*10+[.7,12.,.05,.005])
        ref=graphic(im)
        typical=(ref@ref.mean(0))
        core=(typical-typical.mean())/typical.std().clamp_min(.005)
        options_structure=self.structure.candidates(c,bank) if self.structure is not None else None
        options_size=self.proportions.candidates(c,bank,options_structure) if self.proportions is not None else None
        opt=dict(bank=bank,z=desc,stats=stats,mu=mean,sd=std,legible=core,
                    structure=options_structure,proportions=options_size,
                    reach=self.reach.candidates(c,bank) if self.reach is not None else None,
                    chains=self.chains.candidates(c,bank) if self.chains is not None else None,
                    continuity=self.continuity.candidates(c,bank) if self.continuity is not None else None)
        if self.extension is not None:
            opt['extension']=self.extension.candidates(c,self,bank,opt['chains'],opt['reach'])
        if self.junctions is not None:
            opt['junctions']=self.junctions.candidates(c,bank)
        if self.stroke_context is not None:
            opt['stroke_context']=self.stroke_context.candidates(c,bank)
        if self.landmark is not None:
            opt['landmarks']=self.landmark.candidates(c,bank)
        if self.transitions is not None:
            opt['transitions']=self.transitions.candidates(c,bank)
        return opt

    @torch.inference_mode()
    def passage(self,episode,options):
        if (set(episode['labels'])|set(episode.get('analogy',{})))&set(options):
            raise ValueError('Passage overlaps reference')
        if self.chains is None:
            return episode
        return dict(episode,passage=self.chains.passage(episode['chains'],options))

    @torch.inference_mode()
    def choose(self,c,episode,options):
        if c in episode['labels'] or c in episode.get('analogy',{}):
            raise ValueError('Use examples with different labels from the query')
        # The same equations apply to every reference collection.
        affinity=[]
        for k in episode['labels']:
            related=parts.correspondence(c,k)
            affinity.append(max((v[0] for v in related.values()),default=0.))
        attn=tensor(affinity)
        same=attn>=2.5
        weight=attn.new_full(attn.shape,1/len(attn))
        if same.any():
            nearby=attn.clamp_max(9).square()*same
            weight=.72*weight+.28*nearby/nearby.sum()
        z=F.normalize(weight@episode['z'],dim=0)
        opt=options['z'][int(episode['online'])]
        sim=opt@z
        extra={}
        if self.motion is not None:
            err=self.relations.infer(c,episode['relations'],options,extra,events_only=True)
            if self.stroke_context is not None:
                err=err-self.stroke_context.score(c,episode['stroke_context'],options['stroke_context'],extra)
            if self.structure is not None:
                err=err-self.structure.infer(c,episode['structure'],options,extra)
            if self.proportions is not None:
                err=err-self.proportions.infer(c,episode['proportions'],options,extra)
            if self.continuity is not None:
                err=err-self.continuity.score(episode['continuity'],options,extra)
            if self.reach is not None:
                if self.chains is None:
                    err=err-self.reach.infer(c,episode['reach'],options,extra)
                else:
                    self.reach.extent(c,episode['reach'],extra)
            if self.chains is not None:
                hint=episode.get('passage',{}).get(c)
                err=err-self.chains.infer(c,episode['chains'],options,hint,extra)
            if self.extension is not None:
                err=err+self.extension.support(c,options,extra)
            if self.junctions is not None:
                pool=self.relations.population(c,options['bank'])['events']
                err=err-self.junctions.score(c,dict(episode,edge_pool=pool),options,extra)
                if self.landmark is not None:
                    first=self.motion.infer(c,episode,options,err,sim,extra)
                    if 'transitions' in episode:
                        err=err-self.transitions.rank(c,episode,options,extra)
                        extra['ordered_routes']['before']=int(options['junctions'][2][first,0])
                        valid=None
                        if self.photo_parts:
                            from .universal_photo_parts import admission
                            valid=self.landmark.feasible(c,options,episode,first,extra)
                            if 'photo_lifts' in episode:
                                from .universal_photo_peers import routes
                                valid=routes(c,episode['photo_lifts'],options,valid,extra)
                            if 'links' in episode:
                                from .universal_component_links import eligibility
                                valid=eligibility(c,episode['links'],pool,options['junctions'][2][:,0],valid,extra)
                            valid=admission(c,episode,options,valid,extra)
                    else:
                        valid=self.landmark.feasible(c,options,episode,first,extra)
                    err=err+self.landmark.cost(c,options,dict(episode,edge_pool=pool),extra)
                    if valid is not None:
                        err=err.masked_fill(~valid,1.e5)
            if 'spatial_bonus' in options:
                err=err-options['spatial_bonus']
            final_options=options
            if 'route_selector' in options:
                final_options=dict(options,route_score=options['route_selector'])
            ix=self.motion.infer(c,episode,final_options,err,sim,extra)
            if self.chains is not None:
                self.chains.explain(options,ix,extra)
            if self.continuity is not None:
                self.continuity.explain(options,ix,extra)
            bank=options['bank']
            raw=geo.strokes(bank['points'][ix])
            if self.extension is not None:
                lines=self.extension.placement(c,raw,options,episode['extension'],ix,extra)
            elif self.reach is not None:
                lines=self.reach.place(raw,extra)
            elif self.proportions is not None:
                lines=self.proportions.scale(raw,extra)
            else:
                lines=geo.center(raw,74.)
            if self.analogy is not None:
                lines=self.analogy.transfer(c,lines,episode['analogy'],extra)
                if self.junctions is not None:
                    lines=self.junctions.place(c,lines,episode['analogy'],extra)
                if self.landmark is not None:
                    lines=self.landmark.place(c,raw,lines,episode['analogy'],extra)
                if self.photo_parts and not episode['online']:
                    from .universal_photo_parts import position,lengthen
                    traced=None
                    if self.component_paths:
                        from .universal_component_paths import graph_prefix,diagonal_end
                        lines=diagonal_end(c,lines,episode['terminal_preference'],extra)
                        traced=graph_prefix(c,lines,episode['analogy'],extra)
                    lines=traced or position(c,lines,options['bank'],episode['analogy'],extra)
                    lines=lengthen(c,lines,episode['analogy'],extra)
                    if self.envelope_paths:
                        from .universal_envelope import frame,inset,paired_fall,terminal_body,vertical_exit
                        lines=frame(c,lines,episode['analogy'],extra)
                        lines=inset(c,lines,episode['analogy'],extra)
                        lines=paired_fall(c,lines,episode['analogy'],extra)
                        lines=terminal_body(c,lines,episode['analogy'],extra)
                        lines=vertical_exit(c,lines,episode['analogy'],extra)
                    extra.update(output_span=np.ptp(np.vstack(lines),axis=0).tolist(),retained_contacts=len(lines))
                if self.component_paths and episode['online']:
                    from .universal_component_paths import dynamic_span
                    lines=dynamic_span(c,lines,episode['analogy'],extra)
                    extra.update(output_span=np.ptp(np.vstack(lines),axis=0).tolist(),retained_contacts=len(lines))
                if self.lifts is not None:
                    from .universal_articulation import transfer
                    lines=transfer(c,lines,episode['analogy'],episode['online'],extra)
                    if self.links is not None:
                        from .universal_component_links import adapt
                        lines=adapt(c,lines,episode['analogy'],bank,episode.get('links',{}),episode['online'],extra)
                    if self.opening:
                        from .universal_opening import transfer as adjust_opening
                        lines=adjust_opening(c,lines,episode['analogy'],episode['online'],extra)
                    if self.intervals is not None and episode['online']:
                        lines=self.intervals.transfer(c,lines,episode.get('intervals'),extra)
                    if self.enclosure and episode['online']:
                        from .universal_enclosure import transfer as contour_transfer
                        lines=contour_transfer(c,lines,episode['analogy'],extra)
                    if self.clearance and episode['online']:
                        from .universal_clearance import position as position_insert
                        lines=position_insert(c,lines,episode['analogy'],extra)
                    if self.spacing_prior is not None and episode['online']:
                        from .universal_relative_spacing import position as relative_position
                        lines=relative_position(c,lines,episode['analogy'],self.spacing_prior,extra)
                    extra.update(output_span=np.ptp(np.vstack(lines),axis=0).tolist(),retained_contacts=len(lines))
                extra['unchanged_contact_topology']=len(lines)==len(raw)
            return lines,dict(**extra,public_template=int(bank['ids'][ix]),training_character=c in self.chars,
                              template_pool='public training writers' if bank['writer'][ix] in self.group
                              else 'additional inference-only public writers',
                              contact_count=len(lines),similar_components=[episode['labels'][j] for j in
                              torch.where(same)[0].cpu().tolist()])
        identity=((sim-sim.mean())/sim.std().clamp_min(.01)).clamp(-3.,3.)
        mu,sd=options['mu'],options['sd']
        target=robust(episode['stats'])
        expected=mu+sd*target
        diff=((options['stats']-expected)/sd).abs()
        # Measure shape and contact separately so a long flourish cannot
        # stand in for an overly long chain of connected strokes.
        body=diff[:,:4].mean(1)+.36*diff[:,4:8].mean(1)
        projection=.64*diff[:,8]+.36*diff[:,9]
        lift=diff[:,10]+.32*diff[:,11]
        chain=diff[:,12]+.30*diff[:,13]
        evidence=identity-.34*body-.28*projection-.55*lift-.22*chain
        if self.layout is None:
            evidence+=.52*options['legible'].clamp_max(1.35)
        extra={}
        if self.relations is not None:
            evidence-=self.relations.infer(c,episode['relations'],options,extra)
        if not torch.isfinite(evidence).all():
            raise ValueError('Non-finite inference evidence')
        if self.layout is None:
            ix=int(evidence.argmax())
        else:
            ix,flow,spatial=self.layout.infer(episode,options,weight,evidence)
            extra.update(field_extent=float(flow.abs().max()),layout_summary=spatial[0].tolist())
        bank=options['bank']
        raw=geo.strokes(bank['points'][ix])
        lines=geo.center([geo.smooth_line(v,.32,1.22) for v in raw],74.)
        if self.layout is not None:
            lines=self.layout.transform(lines,flow)
        return lines,dict(**extra,public_template=int(bank['ids'][ix]),training_character=c in self.chars,
                          template_pool='public training writers' if bank['writer'][ix] in self.group
                          else 'additional inference-only public writers',
                          contact_count=len(raw),expected_contacts=float(expected[10]),
                          similar_components=[episode['labels'][j] for j in
                          torch.where(same)[0].cpu().tolist()])

    @torch.inference_mode()
    def render(self,episode,lines):
        points,x=zip(*pace.features(lines),strict=True)
        features=torch.from_numpy(np.vstack(x))
        generic=self.pen(features).numpy()
        force=generic[:,0].clip(.04,1.)
        pressure=.24*force
        speed=np.expm1(generic[:,1].clip(0.,3.))
        static_width=None
        if episode.get('nib') is not None:
            from .universal_nib import sample
            params,confidence=sample(episode['nib'],lines)
            if episode['online']:
                pressure=(confidence*params[:,0]+(1-confidence)*pressure).clip(.01,1.)
                speed=confidence*params[:,1]+(1-confidence)*speed
            else:
                static_width=episode['nib']['width']*params[:,0]
        if episode['pen'] is not None:
            s=episode['pen']
            d,ix=torch.cdist(features.cuda(),s[:,:14]).topk(28,largest=False)
            values=((-.6*d).softmax(1)[:,:,None]*s[ix,14:]).sum(1).cpu().numpy()
            pressure=values[:,0].clip(.02,.8)*(.66+.44*force)
            speed=.85*values[:,1]+.15*speed
        rows=[]
        cuts=np.cumsum(list(map(len,points)))[:-1]
        for p,pr,v in zip(points,np.split(pressure,cuts),np.split(speed,cuts),strict=True):
            w=pd.width(pr,v,p)
            rows.append(np.column_stack([p,w,pr,v]))
        if not episode['online']:
            scale=episode['width']/max(.6,float(np.median(np.vstack(rows)[:,2])))
            rows=[np.column_stack([s[:,:2],(s[:,2]*scale).clip(.24,4.)]) for s in rows]
            if static_width is not None:
                w=np.vstack(rows)[:,2]
                blend=(w+confidence*(static_width-w)).clip(.24,4.5)
                if self.extension is not None or self.analogy is not None:
                    from .universal_nib import photo_accents
                    blend=photo_accents(episode['nib'],lines,blend)
                rows=[np.column_stack([s[:,:2],b]) for s,b in zip(rows,np.split(blend,cuts),strict=True)]
        return rows

    def write(self,c,episode,options):
        lines,details=self.choose(c,episode,options)
        s=self.render(episode,lines)
        img=geo.render([r[:,:2] for r in s],[r[:,2] for r in s],scale=8,softness=.16)
        n=len(pm.shape(c))
        vals=events(c,padded([lines])).cpu().numpy()[0]
        details.update(coverage=vals[:n].tolist(),connection=vals[n:2*n-1].tolist(),
                       skipped_connection=vals[2*n-1:].tolist())
        return img,details,s
