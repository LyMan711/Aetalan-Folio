"""Local image check at FINAL vertex positions. Not a test of sheet identity."""
import numpy as np
import h13_sample as sampler
import h13_refine as f


def crossing(signal):
    """Nearest rising T100 hit with contrast on both sides. Complete +/-4 required."""
    a=np.asarray(signal,dtype=float)
    if a.ndim!=2 or a.shape[1]!=9:
        raise ValueError("profile")
    out=np.full(len(a),np.inf)
    full=np.isfinite(a).all(1)
    for j in range(2,6):
        k=full&(a[:,j]<100)&(a[:,j+1]>=100)&(a[:,j-2:j+1].min(1)<=96)&(a[:,j+1:j+4].max(1)>=104)
        z=(j-4)+(100.-a[k,j])/(a[k,j+1]-a[k,j])
        out[k]=np.where(abs(z)<abs(out[k]),z,out[k])
    out[abs(out)>1.5]=np.nan
    return full,out


def check(points,directions,keys,reader,step=128):
    x,n=(np.asarray(v,dtype=float) for v in (points,directions))
    if x.ndim!=2 or x.shape!=n.shape or x.shape[1]!=3 or not np.isfinite(x+n).all():
        raise ValueError("rays")
    if not np.allclose(f.length(n),1.,atol=1.e-5):
        raise ValueError("directions")
    t=f.unit(np.cross(n,np.eye(3)[np.abs(n).argmin(1)]))
    b=np.cross(n,t)
    mean=np.zeros((len(x),9))
    for i in (-1,0,1):
        for j in (-1,0,1):
            rays=sampler.sample(x+i*t+j*b,n,np.arange(-4,5),keys,reader,step)
            mean+=rays*((2-abs(i))*(2-abs(j))/16.)
    return crossing(mean)


def contexts(base,edited,valid,normal,line,keys,reader,*,threshold=2.):
    """Return four Boolean masks. Skip unchanged or unmeasured points explicitly."""
    moved=valid&(f.length(edited-base)>threshold)
    ok=moved&np.isfinite(normal).all(-1)&(f.length(normal)>.9)
    target=base+f.vector(np.where(np.isfinite(line),line,0.),normal)
    near=ok&np.isfinite(line)&(f.length(edited-target)<=1.)
    full=np.zeros_like(valid)
    visible=np.zeros_like(valid)
    full[ok],depth=check(edited[ok],normal[ok],keys,reader)
    visible[ok]=np.isfinite(depth)
    return moved,near,full,visible
