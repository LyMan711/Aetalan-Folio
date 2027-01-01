"""Densify a regular surface chart without interpolating through missing coordinates."""
import numpy as np
from h13_sample import sample


def interpolate(points,valid,step):
    h,w=valid.shape
    if step<1 or not isinstance(step,int) or points.shape!=(h,w,3):
        raise ValueError("vector grid")
    out=np.full(((h-1)*step+1,(w-1)*step+1,3),np.nan,dtype=float)
    base=np.where(valid[...,None],points,np.nan).astype(float)
    # Preserve exact outer boundaries and partial edge lines.
    out[::step,::step]=base
    for i in range(1,step):
        left,right=(step-i)/step,i/step
        out[i::step,::step]=left*base[:-1]+right*base[1:]
    for j in range(1,step):
        left,right=(step-j)/step,j/step
        out[:,j::step]=left*out[:,:-1:step]+right*out[:,step::step]
    return out


def layers(xyz,normals,valid,keys,reader,*,step=4,radius=24,side=128):
    """Return signed depth in [-radius,+radius] along each unit chart normal."""
    p=interpolate(xyz,valid,step)
    unit=interpolate(normals,valid,step)
    length=np.linalg.norm(unit,axis=2)
    mask=(length>.2)&np.isfinite(p).all(2)
    n=unit[mask]/length[mask,None]
    view=np.full((*mask.shape,radius*2+1),np.nan,np.float32)
    view[mask]=sample(p[mask],n,np.arange(-radius,radius+1),keys,reader,side)
    return view


def lateral(data):
    """Smooth on the tangent lattice with mask-aware separable binomial weights."""
    a=np.asarray(data,dtype=np.float32)
    z=np.full_like(a,np.nan)
    for lo in range(0,len(a),96):
        hi=min(len(a),lo+96)
        i,j=max(0,lo-2),min(hi+2,len(a))
        raw=a[i:j]
        mask=np.isfinite(raw)
        def blur(v):
            for axis in (0,1):
                x=np.swapaxes(v,0,axis)
                u=x*6.
                u[1:]+=x[:-1]*4.
                u[:-1]+=x[1:]*4.
                u[2:]+=x[:-2]
                u[:-2]+=x[2:]
                v=np.swapaxes(u,0,axis)
            return v
        mass=blur(mask.astype(np.float32))
        val=blur(np.where(mask,raw,np.float32(0.)))
        use=mask&(mass>=128.)
        out=np.divide(val,mass,out=np.full_like(val,np.nan),where=use)
        z[lo:hi]=out[lo-i:hi-i]
    return z
