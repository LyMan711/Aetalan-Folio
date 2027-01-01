"""Sparse out-of-core trilinear XYZ profiles from individually verified ZYX tiles."""
from itertools import product
import numpy as np


def overlap(points,normals,lo,hi,step):
    """Per-ray list of candidate tile keys, no need to decode a full volume."""
    a,b=points+lo*normals,points+hi*normals
    low=np.floor(np.minimum(a,b)).astype(np.int64)//step
    high=(np.floor(np.maximum(a,b)).astype(np.int64)+1)//step
    # Group initial corners. A ray may visit up to 8 tiles in this use case.
    table={}
    if not len(points):
        return table
    unique,cat=np.unique(low,axis=0,return_inverse=True)
    cat=cat.reshape(-1)
    order=np.argsort(cat,kind="stable")
    grouped=np.split(order,np.cumsum(np.bincount(cat))[:-1])
    for base,ids in zip(unique,grouped):
        other=high[ids]
        ext=other.max(axis=0)-base
        for offset in product(*(range(int(k)+1) for k in ext)):
            box=base+offset
            key=tuple(map(int,box[::-1]))
            match=ids[np.all(other>=box,axis=1)]
            if match.size:
                table.setdefault(key,[]).append(match)
    return {pos:np.concatenate(parts) for pos,parts in table.items()}


def sample(points,normals,depths,keys,read,step,*,batch=2048):
    """Missing any corner yields NaN. Do not pad absent tiles by zero."""
    p,n,d=(np.asarray(v,dtype=float) for v in (points,normals,depths))
    if p.ndim!=2 or n.shape!=p.shape or p.shape[1]!=3 or d.ndim!=1 or not d.size:
        raise ValueError("ray shape")
    if not all(np.isfinite(v).all() for v in (p,n,d)) or step<1 or batch<1:
        raise ValueError("invalid ray")
    table=overlap(p,n,d.min(),d.max(),step)
    accum=np.zeros((len(p),len(d)),dtype=float)
    done=np.zeros(accum.shape,dtype=np.uint8)
    for key in sorted(set(keys)&set(table)):
        tile=read(key)
        if tile.shape!=(step,step,step) or tile.dtype!=np.uint8:
            raise ValueError("expected unsigned ZYX")
        base=np.array(key[::-1])*step
        rays=table[key]
        for first in range(0,len(rays),batch):
            ids=rays[first:first+batch]
            q=p[ids,None,:]+n[ids,None,:]*d[None,:,None]
            k=np.floor(q).astype(np.int64)
            f=q-k
            k-=base
            valid=np.all((k>=-1)&(k<step),axis=-1)
            i,j=np.nonzero(valid)
            pos=k[i,j]
            frac=f[i,j]
            count=np.zeros(len(i),dtype=np.uint8)
            result=np.zeros(len(i),dtype=float)
            inner=(pos.min(1)>=0)&(pos.max(1)<step-1)
            for corner in product((0,1),repeat=3):
                at=pos+corner
                fit=inner|(np.all((at>=0)&(at<step),axis=1))
                w=np.where(corner,frac,1-frac).prod(axis=1)
                result[fit]+=tile[tuple(at[fit,::-1].T)]*w[fit]
                count[fit]+=1
            accum[ids[i],j]+=result
            done[ids[i],j]+=count
    if np.any(done>8):
        raise ValueError("duplicate sample")
    accum[done!=8]=np.nan
    return accum.astype(np.float32)
