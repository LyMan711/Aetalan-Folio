"""Delivery checks for old-only PHerc0358 proposals, both uniform diagonals.

Only local properties are tested. A perfectly regular patch may be on the
wrong sheet. A suggested edit always needs visual review against the scan.
"""
import numpy as np
import h13_guard as g
import h13_refine as f
import h13_repair as core
import h13_contact as c

LIMIT=np.array([7783.,7783.,14744.])


def grid(raw):
    """Canonicalize the only two supported hole encodings. Reject mixed axes."""
    if raw.ndim!=3 or raw.shape[2]!=3 or raw.dtype!=np.dtype("<f4") or raw.size>9_000_000:
        raise ValueError("expected XYZ float32 surface")
    old=np.isfinite(raw).all(2)&(raw>=0).all(2)&(raw<LIMIT).all(2)
    holes=np.isnan(raw).all(2)|(raw==-1.).all(2)
    if not old.any() or not (old|holes).all():
        raise ValueError("invalid XYZ or partial hole")
    out=raw.copy()
    out[holes]=np.nan
    return out,old


def checks(p,valid):
    """Diagnostics tied to the starting grid, computed at float64 precision."""
    if not np.isfinite(p[valid]).all():
        raise ValueError("invalid initial vertices")
    p=p.astype(float,copy=False)
    full=valid[:-1,:-1]&valid[:-1,1:]&valid[1:,1:]&valid[1:,:-1]
    def angles(v):
        q=(v[:-1,:-1],v[:-1,1:],v[1:,1:],v[1:,:-1])
        values=[]
        for k in range(4):
            u,w=q[(k+1)%4]-q[k],q[(k-1)%4]-q[k]
            values.append(f.length(np.cross(u,w))/np.maximum(f.length(u)*f.length(w),1e-12))
        return np.stack(values)
    skinny=np.minimum(angles(p),.2)
    init=[g.edges(a,a,m) for a,m in ((p,valid),(p[:,::-1],valid[:,::-1]))]
    low,high=[],[]
    for d in (0,1):
        base=f.length(np.diff(p,axis=d))
        low.append(np.minimum(base,2.))
        high.append(np.maximum(base,6.))
    def detect(z):
        z=z.astype(float,copy=False)
        if z.shape!=p.shape or not np.array_equal(np.isfinite(z).all(2),valid):
            raise ValueError("topology changed")
        outside=valid&((z<0)|(z>=LIMIT)).any(2)
        fail=g.unpack(g.new_defects(p,valid,z,init[0]),valid.shape)
        fail|=g.unpack(g.new_defects(p[:,::-1],valid[:,::-1],z[:,::-1],init[1]),valid.shape)[:,::-1]
        acute=full&(angles(z)<skinny).any(0)
        fail[:-1,:-1]|=acute
        fail[1:,:-1]|=acute
        fail[:-1,1:]|=acute
        fail[1:,1:]|=acute
        for d in (0,1):
            target=fail.swapaxes(0,d)
            mask=valid.swapaxes(0,d)
            dist=f.length(np.diff(z,axis=d))
            worse=mask[1:]&mask[:-1]&((dist<low[d])|(dist>high[d])).swapaxes(0,d)
            target[1:]|=worse
            target[:-1]|=worse
        return fail|outside
    return detect


def protect(f0,patch,*,require_mark=True):
    """A second, stricter backoff. Never clip out-of-volume coordinates."""
    full=f0.original
    valid=f0.valid
    before=full[f0.inside]
    delta=np.zeros_like(full)
    delta[f0.inside][f0.old]=(patch-before)[f0.old]
    moving=valid&(delta!=0).any(2)
    if not moving.any():
        return before.copy(),dict(warnings=0,rounds=0,near=False,reason="empty")
    detect=checks(full,valid)
    scale=moving.astype(float)
    for j in range(65):
        after=full.copy()
        after[moving]=(full[moving]+scale[moving,None]*delta[moving]).astype("<f4")
        bad=detect(after)
        if j==0:
            warnings=int(bad.sum())
        if not bad.any():
            out=after[f0.inside]
            large=f0.old&(f.length(out-before)>2.)
            near=g.reached(large,f0.mark)
            reason="review" if large.any() and (near or not require_mark) else "out_of_range"
            if reason!="review":
                out=before.copy()
            return out,dict(warnings=warnings,rounds=j,near=near,reason=reason)
        if j>=63:
            scale.fill(0.)
        else:
            region=bad.astype(float)
            for weight in (.825,.55,.30,.12):
                bad|=f.neighbors(bad)
                region=np.maximum(region,weight*bad)
            scale*=1.-.16*region
            scale[scale<.008]=0.
    raise ArithmeticError("rollback failed")


def candidate(frame,paths,index,require_mark=True):
    trial,first=core.correct(frame,paths,index,require_mark=require_mark)
    out,second=protect(frame,trial,require_mark=require_mark)
    return out,dict(first=first,second=second)


def center(xyz,n,select,keys,read):
    flags=np.zeros_like(select)
    rays=c.sampler.sample(xyz[select],n[select],np.arange(-4,5),keys,read,128)
    _,hits=c.crossing(rays)
    flags[select]=np.isfinite(hits)
    return flags


def evidence(f0,old,trial,line,keys,read):
    keys=tuple(keys)
    moved,route,full,edge=c.contexts(old,trial,f0.old,f0.normal,line,keys,read)
    single=center(trial,f0.normal,moved,keys,read)
    prev,hit=c.check(old[moved],f0.normal[moved],keys,read)
    available,prior=np.zeros_like(moved),np.zeros_like(moved)
    available[moved]=prev
    prior[moved]=np.isfinite(hit)
    prior&=center(old,f0.normal,moved,keys,read)
    touched=f0.old&(trial!=old).any(2)
    bits=(touched.astype("u1")+2*moved+4*route+8*full+16*edge+
          32*single+64*available+128*prior).astype("u1")
    return bits


def explain(flags):
    return dict(edited=int((flags!=0).sum()),large=int(((flags&2)!=0).sum()),
        unsupported=int(((flags&10)==2).sum()),trace=int(((flags&4)!=0).sum()),
        average=int(((flags&16)!=0).sum()),center=int(((flags&32)!=0).sum()),
        on_image=int(((flags&48)==48).sum()),route_and_image=int(((flags&52)==52).sum()),
        old_image=int(((flags&128)!=0).sum()))


def run(xyz,box,mark,keys,read,*,bridge=False):
    """Public entry. Raw sentinel values remain untouched even if the crop has gaps."""
    x,old=grid(xyz)
    keys=tuple(sorted(set(keys)))
    frame=core.frame(x,box,mark,bridge=bridge)
    paths=core.traces(frame,keys,read)
    idx=paths.choices["support"]
    trial,log=candidate(frame,paths,idx)
    flags=evidence(frame,frame.original[frame.inside],trial,paths.lines[idx],keys,read)
    i,j,k,l=box
    out=xyz[i:j,k:l].copy()
    out[frame.old]=trial[frame.old]
    if not np.array_equal(grid(out)[1],old[i:j,k:l]):
        raise ArithmeticError("changed input domain")
    info=dict(**log,**explain(flags),index=int(idx),starts=paths.pins,
              votes=paths.counts["votes"],old=int(frame.old.sum()),
              provisional=int((frame.good&~frame.old).sum()))
    return out,info,flags
