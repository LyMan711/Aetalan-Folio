"""Consume deeper observations only near an apparently clipped interior trace."""
import numpy as np
import h13_cavity as c
import h13_range as d

h=c.h
MODES=("original","soft4","far","deep4","local","wider","tiny","loose","holes","extended","raw","frame")


def grow(seed,valid,steps):
    if seed.dtype!=bool or valid.dtype!=bool or seed.shape!=valid.shape or (seed&~valid).any() or steps<0:
        raise ValueError("dilation")
    for _ in range(steps):
        seed=seed|(h.fit.neighbors(seed)&valid)
    return seed


def clusters(mask,size):
    labels=h.blend.components(mask)
    take=labels>=0
    out=np.zeros_like(mask)
    out[take]=np.bincount(labels[take])[labels[take]]>=size
    return out


def gates(valid,seen,piece,line,far,trace):
    hole=c.cavities(piece,valid&seen)
    missing=hole&~np.isfinite(line)
    outside=valid&np.isfinite(trace)&(abs(trace)>20.)
    linked=outside&(trace*far>0)&missing
    neighbor=(grow(valid&(piece>=16.),valid,4)&(trace>20.))|(
              grow(valid&(piece<=-16.),valid,4)&(trace< -20.))
    tiny=linked&neighbor
    strong=clusters(tiny,9)
    masks=dict(local=strong,wider=strong,tiny=tiny,loose=clusters(linked,9),
               holes=hole,extended=outside,raw=strong)
    return masks


def mixing(seed,valid,steps=4):
    spread=grow(seed,valid,steps).astype(float)
    for _ in range(2):
        spread=h.blend.soft(spread,valid)
    return np.clip(spread,0.,1.)


def combine(f,old,deep,weight):
    if old.shape!=deep.shape or old.shape!=f.xyz.shape or weight.shape!=f.old.shape:
        raise ValueError("shape")
    if not np.isfinite(weight).all() or weight.min()<0 or weight.max()>1:
        raise ValueError("weight")
    if not (weight>0).any():
        return old,dict(reason="no seed")
    valid=f.old
    base=f.original[f.inside]
    active=valid&((old!=base).any(2)|(deep!=base).any(2))
    data=f.original.copy()
    blend=old+(deep-old)*weight[...,None]
    data[f.inside][active]=blend[active]
    protected,report=h.guard.backoff(f.original,data,f.valid)
    out,final=c.r.ex.protect(f,protected[f.inside],require_mark=False)
    change=valid&(out!=base).any(2)
    if np.any(change&~active) or (h.fit.length(out[change]-base[change])>22.).any():
        raise ArithmeticError("edit domain")
    return out,dict(pre=report,guard=final)


def duo(f,z,visible):
    paths=d.travel(z,f)
    idx=paths.choices["support"]
    versions,notes=c.complete(f,paths,idx,visible,modes=("original","soft4"))
    return versions,paths.lines[idx],h.blend.biggest(paths.moves[idx]),notes


def predict(f,keys,reader):
    roots,visible,record=d.profiles(f,keys,reader)
    old,line,piece,m=duo(f,roots["regular"],visible)
    deep,trace,far,n=duo(f,roots["far"],visible)
    masks=gates(f.old,visible,piece,line,far,trace)
    results=dict(original=old["original"],soft4=old["soft4"],far=deep["original"],deep4=deep["soft4"])
    info=dict(profiles=record,old=m,deep=n,seed={k:int(z.sum()) for k,z in masks.items()},checks={},edits={})
    for tag,mask in masks.items():
        weight=mixing(mask,f.old,8 if tag=="wider" else 4)
        key="original" if tag=="raw" else "soft4"
        results[tag],info["checks"][tag]=combine(f,old[key],deep[key],weight)
    results["frame"]=results["deep4" if masks["local"].any() else "soft4"]
    for name,z in results.items():
        use=f.old&(z!=f.original[f.inside]).any(2)
        info["edits"][name]=dict(count=int(use.sum()),unmeasured=int((use&~visible).sum()),
                    old_untraced=int((use&~np.isfinite(line)).sum()),far_untraced=int((use&~np.isfinite(trace)).sum()),
                    both_traced=int((use&np.isfinite(line)&np.isfinite(trace)).sum()))
    if set(results)!=set(MODES):
        raise ValueError("policies")
    return results,info,dict(seed=masks["local"])
