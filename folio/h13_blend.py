"""Form a single marked paper patch. Pure array operations, no I/O."""
import numpy as np
import h13_components as c

PITCH=.009362*4
FLOOR=int(np.ceil(.25/PITCH**2))


def components(mask):
    """Eight-connected labels, with -1 for the exterior."""
    h,w=mask.shape
    ids=np.arange(mask.size,dtype=np.int32).reshape(mask.shape)
    edges=[]
    for y,x in ((1,0),(0,1),(1,1),(1,-1)):
        a=ids[:h-y,max(-x,0):w-max(x,0)]
        b=ids[y:,max(x,0):w-max(-x,0)]
        near=mask.ravel()[a]&mask.ravel()[b]
        edges.append(np.stack([a[near],b[near]],axis=1))
    groups=c.label(mask.size,np.concatenate(edges)).reshape(mask.shape)
    groups[~mask]=-1
    return groups


def biggest(a,minimum=FLOOR):
    """One connected, sign-consistent region, with ties by first index."""
    if minimum<1 or a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError("invalid input")
    parts=np.where(a>=3,components(a>=3),components(a<=-3))
    ids,counts=np.unique(parts[parts>=0],return_counts=True)
    if not len(ids) or counts.max()<minimum:
        return np.zeros_like(a)
    return np.where(parts==ids[counts.argmax()],a,0.)


def expanded(piece,old,good):
    """Keep *only* base gaps that intersect the requested piece."""
    if (old&~good).any() or (piece[~good]!=0).any():
        raise ValueError("bad base")
    gap=good&~old
    labels=components(gap)
    touching=np.unique(labels[gap&(piece!=0)])
    return gap&np.isin(labels,touching)


def soft(piece,mask):
    """Normalized, separable 5x5 kernel. Missing chart coordinates don't act as zeros."""
    def blur(a):
        u=a.astype(float)
        for axis in (0,1):
            v=u.swapaxes(0,axis)
            t=v*6
            t[1:]+=v[:-1]*4
            t[:-1]+=v[1:]*4
            t[2:]+=v[:-2]
            t[:-2]+=v[2:]
            u=t.swapaxes(0,axis)
        return u
    mass=blur(mask)
    return np.divide(blur(piece*mask),mass,out=np.zeros_like(mass),where=mask)


def envelope(a,valid,slope):
    """Minimal slope-bounded majorant within the 4-connected component."""
    z=np.where(valid,a,-np.inf)
    n=1+int(np.ceil(np.max(abs(a))*2/slope))
    for _ in range(n):
        u=z.copy()
        u[:-1]=np.maximum(u[:-1],z[1:]-slope)
        u[1:]=np.maximum(u[1:],z[:-1]-slope)
        u[:,:-1]=np.maximum(u[:,:-1],z[:,1:]-slope)
        u[:,1:]=np.maximum(u[:,1:],z[:,:-1]-slope)
        u[~valid]=-np.inf
        if np.array_equal(u,z):
            return np.where(valid,u,0.)
        z=u
    raise ArithmeticError("envelope convergence")


def bounded(piece,valid,slope=2.):
    """Midpoint of slope-bounded envelopes, capped toward unchanged frame.

    Bounds the change in signed height, not the actual 3D length: validate
    full XYZ edge lengths and orientation separately before accepting a patch.
    """
    if not 0<slope<=4 or not np.isfinite(piece).all() or (abs(piece)>24).any():
        raise ValueError("depth range")
    h,w=valid.shape
    a=soft(piece,valid)
    lower=-envelope(-a,valid,slope)
    upper=envelope(a,valid,slope)
    y,x=np.indices(valid.shape)
    cap=slope*np.minimum(np.minimum(y,h-1-y),np.minimum(x,w-1-x))
    return np.clip(.5*(lower+upper),-cap,cap)


def versions(shift,old,good):
    piece=biggest(shift)
    extra=expanded(piece,old,good)
    valid=old|extra
    return {"hard":piece,"soft":soft(piece,valid),"ramp":bounded(piece,valid)},extra
