"""Recover from narrow forks by rejecting only locally dominant small cores."""
import numpy as np
import h13_neck as n

h=n.h
CONTROLS=("original","local","soft4","deep4","trim","long")
ARMS=("prune","only","low","high","close","far","small","grow","simple","deep")
METHODS=(*CONTROLS,*ARMS)


def step_distance(region,valid,radius):
    if region.shape!=valid.shape or valid.dtype!=bool or region.dtype!=bool or (region&~valid).any():
        raise ValueError("domain")
    if not 0<=radius<=64:
        raise ValueError("radius")
    dist=np.where(region,0,radius+1).astype(np.int16)
    known=region
    for i in range(1,radius+1):
        wave=h.fit.neighbors(known)&valid&~known
        if not wave.any():
            break
        dist[wave]=i
        known=known|wave
    return dist


def pruning(piece,valid,threshold=90,radius=6,minsize=1,inside=False):
    if piece.shape!=valid.shape or not np.isfinite(piece).all() or minsize<1 or threshold<minsize:
        raise ValueError("movement")
    core=n.remove_rim((piece!=0)&valid,2)
    labels=h.blend.components(core)
    keep=np.zeros_like(valid)
    reject=np.zeros_like(valid)
    if core.any():
        sizes=np.bincount(labels[core])
        keep[core]=(sizes[labels[core]]>=threshold)|(labels[core]==int(sizes.argmax()))
        reject[core]=(sizes[labels[core]]>=minsize)&~keep[core]
    good=step_distance(keep,valid,radius)
    bad=step_distance(reject,valid,radius)
    mask=(good<=radius) if inside and keep.any() else (bad>=good)
    soft=np.clip(h.blend.soft(mask.astype(float),valid),0.,1.)
    return soft,dict(core=int(core.sum()),keep=int(keep.sum()),reject=int(reject.sum()),
                      withdrawn=int((valid&~mask).sum()),taper=int((valid&(soft<1.)&(soft>0.)).sum()))


def save(f,base,weight):
    source=f.original[f.inside]
    if np.array_equal(weight[f.old],np.ones(f.old.sum())):
        return base,dict(status="no trimming",spill=0,spill_big=0)
    if not np.isfinite(weight).all() or weight.min()<0 or weight.max()>1:
        raise ValueError("bad taper")
    trial=f.original.copy()
    trial[f.inside]+=weight[...,None]*(base-source)
    moving=f.old&(source!=base).any(2)
    halo=np.zeros_like(f.valid)
    halo[f.inside]=moving&(weight>0.)
    out,report=n.d.c.r.protected(f,trial,halo,False)
    spill=f.old&(weight==1.)&(out!=base).any(2)
    return out,dict(status="trimmed",guard=report,spill=int(spill.sum()),
                    spill_big=int((spill&(h.fit.length(out-base)>2.)).sum()))


def test(f,piece,controls):
    outputs={k:controls[k] for k in CONTROLS}
    history={}
    weights={}
    configs=dict(only=dict(threshold=piece.size+1),low=dict(threshold=45),high=dict(threshold=179),
       close=dict(radius=4),far=dict(radius=8),small=dict(minsize=9),grow=dict(inside=True))
    for name in ARMS:
        base=controls[dict(simple="soft4",deep="deep4").get(name,"local")]
        params=configs.get(name,{})
        key=tuple(params.items())
        if key not in weights:
            weights[key]=pruning(piece,f.old,**params)
        w,scope=weights[key]
        outputs[name],info=save(f,base,w)
        history[name]=dict(**scope,**info)
    return outputs,history
