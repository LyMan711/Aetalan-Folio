"""Local one-mark surface proposals. NumPy only. No input files, labels or network."""
import numpy as np
import h13_dense as dense
import h13_components as c
import h13_forest as f
import h13_blend as blend

# q at the center first, then the eight neighboring marks in row-major order.
OFFSETS=((0,0),)+tuple((y,x) for y in (-96,0,96) for x in (-96,0,96) if y or x)


def roots(slab):
    fixed=slab.copy()
    fixed[~np.isfinite(fixed).all(2)]=np.nan
    return c.entries(dense.lateral(fixed),100)


def supported(mask):
    """Allow marks only on interpolated locations with old corner support."""
    # Interpolation explicitly preserves exact nodes and grid lines.
    a=np.ones((*mask.shape,3),np.float32)
    return np.isfinite(dense.interpolate(a,mask,4)[:,:,0])


def pick(z,near,mark):
    where=f.pin(np.where(near[:,:,None],z[:,:,:1],np.nan),mark)
    return where


def walk(z,edges,pin):
    # Keep both the measured raw trace and the first knot-level proposal.
    line=f.first(z,edges,pin)[::4,::4].copy()
    return line,c.coherent(line)


def nine(z,old,anchor):
    near=supported(old)
    edges,_=f.ordered(z,.7)
    coords=[]
    proposals=[]
    rays=[]
    for offset in OFFSETS:
        pin=pick(z,near,np.add(anchor,offset))
        path,update=walk(z,edges,pin)
        rays.append(path)
        proposals.append(update)
        coords.append(pin)
    # The median of nine edits includes all refusals at zero.
    a=np.stack(proposals)
    return coords,np.stack(rays),np.concatenate([a,np.median(a,axis=0,keepdims=True)])


def pieces(updates,old,valid):
    out={}
    for i,d in enumerate(updates):
        name="median" if i==9 else "p%d"%i
        versions,extra=blend.versions(d,old,valid)
        out[name+"_raw"]=d
        for mode,v in versions.items():
            out[name+"_"+mode]=v
    return out
