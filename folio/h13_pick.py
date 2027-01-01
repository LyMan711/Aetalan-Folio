"""Pick one of nine candidate traces by agreement on unsynthesized knots."""
import numpy as np
import h13_one as one
import h13_components as c

POLICIES=("center","reached","fraction","biggest","support","median")


def scores(lines,old,proposals):
    raw=np.asarray(lines)
    if raw.shape!=(9,*old.shape) or len(proposals)<9 or old.dtype!=bool:
        raise ValueError("nine traces aligned to a Boolean knot grid required")
    hit=np.isfinite(raw)&old
    size=hit.sum((1,2))
    votes=(hit&(abs(raw)<=1.5)).sum((1,2))
    area=np.array([np.count_nonzero(one.blend.biggest(x)) for x in proposals[:9]])
    take=dict(center=0,reached=int(size.argmax()),
              fraction=int((votes/np.maximum(size,1)).argmax()),
              biggest=int(area.argmax()),support=int(votes.argmax()),median=9)
    return take,dict(hits=size.tolist(),votes=votes.tolist(),area=area.tolist())


def reconstruct(lines,old):
    a=np.stack([c.coherent(x) for x in lines])
    proposals=np.concatenate((a,np.median(a,axis=0,keepdims=True)),axis=0)
    return scores(lines,old,proposals),proposals


def choices(slab,old,mark):
    """No direction, later grid or error mask is used to choose a path."""
    z=one.roots(slab)
    coords,lines,shifts=one.nine(z,old,mark)
    take,counts=scores(lines,old,shifts)
    return take,counts,coords,lines,shifts
