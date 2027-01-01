"""Diagnose connected corrections with a narrow bridge, retaining the old chart nearby."""
import numpy as np
import h13_selective as d

h=d.h
CONTROL=("original","soft4","deep4","local")
SHRINK=("trim","one","three","all","short","long","ordinary","remote","tall","inner","average")
SHAPE=("blur4","blur32","laplace")
METHODS=(*CONTROL,*SHRINK,*SHAPE)


def largest(bits):
    group=h.blend.components(bits)
    if not bits.any():
        return bits.copy()
    counts=np.bincount(group[bits])
    return group==counts.argmax()


def remove_rim(bits,layers):
    if bits.ndim!=2 or bits.dtype!=bool or layers<0:
        raise ValueError("core")
    for _ in range(layers):
        bits=bits&~h.fit.neighbors(~bits)
        bits[[0,-1]]=False
        bits[:,[0,-1]]=False
    return bits


def supports(piece,valid):
    if piece.shape!=valid.shape or valid.dtype!=bool or not np.isfinite(piece).all():
        raise ValueError("field")
    keep=(piece!=0)&valid
    wide=valid&(abs(piece)>=6)
    inner=[remove_rim(keep,k) for k in (1,2,3)]
    core=largest(inner[1])
    def soften(mask,steps=4):
        return h.blend.soft(d.grow(mask,valid,steps).astype(float),valid)
    def average(a):
        area=np.pad(a.astype(float),((5,4),(5,4))).cumsum(0).cumsum(1)
        return area[9:,9:]+area[:-9,:-9]-area[9:,:-9]-area[:-9,9:]
    density=np.divide(average(keep),average(valid),out=np.zeros_like(piece,float),where=valid)
    main=soften(core)
    fields=dict(trim=main,one=soften(largest(inner[0])),three=soften(largest(inner[2])),
           all=soften(inner[1]),short=soften(core,2),long=soften(core,6),ordinary=main,remote=main,
           tall=soften(largest(wide)),inner=soften(largest(inner[1]&wide)),average=density)
    return fields,dict(size=int(keep.sum()),core=int(core.sum()),retained=int((main>0).sum()),
                       totals=[int(z.sum()) for z in inner])


def harmonic(base,valid,active):
    """Discrete Laplace extension with free missing edges and pinned inactive points."""
    if (active&~valid).any() or not np.all(np.isfinite(base[valid])):
        raise ValueError("domain")
    out=base.astype(float)
    if not active.any():
        return out,0
    # Only keep solutions with a Dirichlet neighbor in each connected component.
    marked=valid&~active
    while True:
        nxt=marked|(active&h.fit.neighbors(marked))
        if np.array_equal(nxt,marked):
            break
        marked=nxt
    if (active&~marked).any():
        raise ValueError("free component")
    y,x=np.nonzero(active)
    masks=[]
    for parity in (0,1):
        use=(x+y)%2==parity
        i,j=y[use],x[use]
        if not len(i):
            continue
        iy=i[:,None]+np.array([-1,1,0,0])
        ix=j[:,None]+np.array([0,0,-1,1])
        ok=(iy>=0)&(iy<valid.shape[0])&(ix>=0)&(ix<valid.shape[1])
        iy=iy.clip(0,valid.shape[0]-1)
        ix=ix.clip(0,valid.shape[1]-1)
        ok&=valid[iy,ix]
        masks.append((i,j,iy,ix,ok,ok.sum(1)[:,None]))
    for it in range(2400):
        high=0.
        for i,j,iy,ix,ok,count in masks:
            avg=np.where(ok[...,None],out[iy,ix],0.).sum(1)/count
            residual=avg-out[i,j]
            high=max(high,float(abs(residual).max()))
            out[i,j]+=1.8*residual
        if high<1.e-8:
            return out,it+1
    raise ArithmeticError("not converged")


def shape(f,source):
    active=np.zeros_like(f.valid)
    active[f.inside]=f.old&(source!=f.original[f.inside]).any(2)
    prior=f.original
    out={}
    z=prior.copy()
    for n in range(8):
        block={i:t for i,t in d.c.r.smooth(z,prior,f.valid,active,False)}
        z=block[4]
        if n in (0,7):
            out["blur"+str(4*(n+1))]=d.c.r.protected(f,z,active,False)[0]
    surface,steps=harmonic(prior,f.valid,active)
    out["laplace"]=d.c.r.protected(f,surface,active,False)[0]
    return out,steps


def predict(f,piece,control):
    fields,record=supports(piece,f.old)
    out=dict(control)
    notes={}
    for name,w in fields.items():
        base=control[dict(ordinary="soft4",remote="deep4").get(name,"local")]
        active=np.zeros_like(f.valid)
        active[f.inside]=f.old&(base!=f.original[f.inside]).any(2)&(w>0)
        target=f.original.copy()
        target[f.inside]+=w[...,None]*(base-f.original[f.inside])
        out[name],notes[name]=d.c.r.protected(f,target,active,False)
    pure,count=shape(f,control["local"])
    out.update(pure)
    if set(out)!=set(METHODS):
        raise ValueError("arms")
    return out,dict(record,guard=notes,iterations=count)
