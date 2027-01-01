"""Depth extension. Existing roots have priority. No new coverage at the chart center."""
import numpy as np
import h13_sweep as a

h=a.h
RADII=("regular","far","both","middle","cut","full","mixed")


def add(z,smooth,spans,radius=28.):
    """Unchanged central candidates, then outer hits in distance order, capped at six."""
    if smooth.shape!=z.shape[:2]+(65,) or z.shape[2]!=6 or not 20<radius<=28:
        raise ValueError("extended profile")
    left,right=spans
    if not (left.shape==right.shape==z.shape[:2] and left.dtype==right.dtype==bool):
        raise ValueError("mask")
    current=z.copy()
    out=current.reshape(-1,6)
    extra=0
    clipped=0
    indices=np.r_[3:13,51:61]
    source=smooth.reshape(-1,65)
    for start in range(0,len(source),16384):
        v=source[start:start+16384]
        row,j=np.nonzero((v[:,indices]<100)&(v[:,indices+1]>=100))
        k=indices[j]
        low=np.minimum.reduce([v[row,k-i] for i in (0,1,2)])
        high=np.maximum.reduce([v[row,k+i] for i in (1,2,3)])
        depth=k+(100-v[row,k])/(v[row,k+1]-v[row,k])-32.
        allowed=np.where(depth<0,left.flat[row+start],right.flat[row+start])
        good=(abs(depth)>20)&(abs(depth)<=radius)&(low<=96)&(high>=104)&allowed
        rid,d=row[good]+start,depth[good]
        order=np.lexsort((d,abs(d),rid))
        rid,d=rid[order],d[order]
        # At each step handle at most one additional hit per ray.
        while len(rid):
            use=np.r_[True,rid[1:]!=rid[:-1]]
            chosen=rid[use]
            offsets=d[use]
            hits=out[chosen]
            agree=(~np.isfinite(hits)|(abs(hits-offsets[:,None])>=4.)).all(1)
            n=np.isfinite(hits).sum(1)
            insert=agree&(n<6)
            out[chosen[insert],n[insert]]=offsets[insert]
            extra+=int(insert.sum())
            clipped+=int((agree&~insert).sum())
            rid,d=rid[~use],d[~use]
    keep=np.isfinite(z)
    if not np.array_equal(z[keep],current[keep]) or (np.isfinite(current)&~keep & (abs(current)<20)).any():
        raise ArithmeticError("replaced inner candidate")
    return current,dict(added=extra,dropped=clipped)


def profiles(f,keys,reader):
    extended=h.dense.layers(f.xyz,f.normal,f.old,keys,reader,radius=32)
    inner=h.dense.layers(f.xyz,f.normal,f.old,keys,reader)
    if not np.array_equal(extended[:,:,8:57],inner,equal_nan=True):
        raise ValueError("changed inner samples")
    complete=np.isfinite(inner).all(2)
    left=complete&np.isfinite(extended[:,:,:8]).all(2)
    right=complete&np.isfinite(extended[:,:,57:]).all(2)
    pair=left&right
    original=h.roots(inner)
    extended[~complete]=np.nan
    extended[:,:,:8][~left]=np.nan
    extended[:,:,57:][~right]=np.nan
    smooth=h.dense.lateral(extended)
    if not np.array_equal(original,h.pick.c.entries(smooth[:,:,8:57],100),equal_nan=True):
        raise ArithmeticError("smoothing")
    info={"central":int(complete.sum()),"left":int(left.sum()),"right":int(right.sum()),
          "both":int(pair.sum()),"two_sided_knots":int(pair[::4,::4].sum())}
    mixed,info["mixed"]=add(original,smooth,(left,right))
    # All samples contributing to a single rise (through the outer contrast
    # checks) must have exactly the same neighboring rays at every depth.
    for cut,span in ((slice(0,16),left),(slice(49,65),right)):
        fixed=np.where(span[...,None],extended[:,:,cut],np.float32(np.nan))
        smooth[:,:,cut]=h.dense.lateral(fixed)
    far,info["far"]=add(original,smooth,(left,right))
    info["mixed_changed"]=int(np.any(~((far==mixed)|(np.isnan(far)&np.isnan(mixed))),axis=2).sum())
    middle,info["middle"]=add(original,smooth,(left,right),24.)
    both=np.where(pair[...,None],far,original)
    cut=np.where(pair[...,None],original,np.nan)
    full=np.where(pair[...,None],far,np.nan)
    return dict(regular=original,far=far,middle=middle,both=both,cut=cut,full=full,
                mixed=mixed),complete[::4,::4],info


def travel(roots,f):
    one=h.pick.one
    support=one.supported(f.old)
    pins=[one.pick(roots,support,4*f.mark+q) for q in one.OFFSETS]
    edges=one.c.connections(roots,.7)
    memo={}
    for pin in pins:
        if pin not in memo:
            memo[pin]=one.f.first(roots,edges,pin)[::4,::4].copy()
    lines=np.stack([memo[pin] for pin in pins])
    (choices,counts),moves=h.pick.reconstruct(lines,f.old)
    return h.Lines(pins,lines,np.clip(moves,-20.,20.),choices,counts)
