"""Patch guards for oriented XYZ meshes. Geometric safety is strictly local."""
import numpy as np
import h13_refine as f


def reached(hard,mark,radius=12.):
    y,x=np.nonzero(hard)
    return bool(len(y) and (((y-mark[0])**2+(x-mark[1])**2)<=radius**2).any())


def edges(p,old,valid):
    """Each individual defect has its own mask, including isolated strip edges."""
    v=valid
    cells=v[:-1,:-1]&v[:-1,1:]&v[1:,1:]&v[1:,:-1]
    row=f.length(np.diff(p,axis=0))
    col=f.length(np.diff(p,axis=1))
    both=v[1:]&v[:-1]
    next_column=v[:,1:]&v[:,:-1]
    a,b=f.shape(p)
    u,w=f.shape(old)
    return [both&(row<2),both&(row>6),next_column&(col<2),next_column&(col>6),
            cells&(f.dot(a,u)<=0),cells&(f.dot(b,w)<=0),cells&(f.dot(a,b)<=0),
            cells[1:]&cells[:-1]&(f.dot(a[1:],b[:-1])<=0),
            cells[:,1:]&cells[:,:-1]&(f.dot(a[:,:-1],b[:,1:])<=0)]


def unpack(q,shape):
    """Mark all endpoints implicated in at least one newly invalid primitive."""
    trouble=np.zeros(shape,bool)
    vertical=q[0]|q[1]
    horiz=q[2]|q[3]
    trouble[1:]|=vertical
    trouble[:-1]|=vertical
    trouble[:,1:]|=horiz
    trouble[:,:-1]|=horiz
    affected=q[4]|q[5]|q[6]
    affected[1:]|=q[7]
    affected[:-1]|=q[7]
    affected[:,1:]|=q[8]
    affected[:,:-1]|=q[8]
    trouble[:-1,:-1]|=affected
    trouble[1:,:-1]|=affected
    trouble[:-1,1:]|=affected
    trouble[1:,1:]|=affected
    return trouble


def new_defects(original,valid,z,before=None):
    if before is None:
        before=edges(original,original,valid)
    after=edges(z,original,valid)
    return [a&~b for a,b in zip(after,before,strict=True)]


def inspect(start,z,ok):
    return [int(fault.sum()) for fault in new_defects(start,ok,z)]


def backoff(start,proposal,valid,*,global_ratio=False,max_steps=64):
    """Monotone reduction of the proposed displacement near invalid cells.

    Constant grid and topology throughout. Compare the actual float32 export.
    Unresolved proposals eventually revert to the known input, never overwrite it.
    This is not a self-intersection, branch identity or image test.
    """
    if start.shape!=proposal.shape or start.shape!=(*valid.shape,3) or valid.dtype!=bool:
        raise ValueError("surface grid")
    if not (np.isfinite(start[valid]).all() and np.isfinite(proposal[valid]).all()):
        raise ValueError("nonfinite position")
    if not np.array_equal(start[valid],start[valid].astype("<f4")):
        raise ValueError("expected float32 starting positions")
    delta=proposal-start
    possible=valid&np.any(delta!=0,axis=2)
    h,w=valid.shape
    alpha=possible.astype(float)
    start=start.astype(float)
    before=edges(start,start,valid)
    initial=None
    turns=16 if global_ratio else max_steps
    for j in range(turns+1):
        z=start.copy()
        z[possible]=(start[possible]+alpha[possible,None]*delta[possible]).astype("<f4")
        failures=new_defects(start,valid,z,before)
        at=unpack(failures,(h,w))
        if initial is None:
            initial=int(at.sum())
        if not at.any():
            return z,dict(iterations=j,reverted=bool(j and not np.any(alpha)),
                          initial=initial,shrunk=int((possible&(alpha<1.)).sum()))
        if j==turns:
            raise ArithmeticError("input restoration failed")
        if global_ratio:
            alpha[possible]=1.-(j+1)/16.
        elif j+1==turns:
            alpha.fill(0.)
        else:
            # A four-step shoulder also avoids creating a hard seam at each iteration.
            influence=at.astype(float)
            for val in (.825,.55,.30,.12):
                at|=f.neighbors(at)
                influence=np.maximum(influence,val*at)
            alpha*=1.-.16*influence
            alpha[alpha<.008]=0.
    raise ArithmeticError("incomplete guard")
