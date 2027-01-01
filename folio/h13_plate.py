"""Local free-edge plate and length regularized continuation in an incomplete chart.

Coordinates are XYZ vectors. All three coordinates of known nodes are fixed.
No normal, assumption of a globally planar sheet, scan or text labels are used.
"""
import numpy as np

STENCILS=(
    (((0,-1),(0,0),(0,1)), (1,-2,1), 1.),
    (((-1,0),(0,0),(1,0)), (1,-2,1), 1.),
    (((0,0),(0,1),(1,0),(1,1)), (1,-1,-1,1), 2.),
)
EDGES=(((0,1),1.),((1,0),1.),((1,1),.5),((1,-1),.5))
LINKS=((0,1),(1,0),(0,2),(2,0),(1,1),(1,-1))


def groups(mask):
    """Components of possible couplings, including second differences across a pin."""
    todo=set(zip(*np.nonzero(mask)))
    links=LINKS+tuple((-dy,-dx) for dy,dx in LINKS)
    for source in sorted(todo):
        if source not in todo:
            continue
        todo.remove(source)
        active=[source]
        group=[]
        while active:
            i,j=active.pop()
            group.append((i,j))
            for di,dj in links:
                q=(i+di,j+dj)
                if q in todo:
                    active.append(q)
                    todo.remove(q)
        yield np.array(sorted(group),dtype=np.intp)


def system(pos,pins,unknown,terms):
    """Return normal equations, plus stencils needed for local projections."""
    count=int(unknown.sum())
    indices=np.full(unknown.shape,-1,dtype=np.intp)
    indices[unknown]=np.arange(count)
    domain=pins|unknown
    mat=np.zeros((count,count),float)
    rhs=np.zeros((count,3),float)
    rows=[]
    h,w=domain.shape
    for offsets,coefficients,weight in terms:
        yy,xx=zip(*offsets)
        y0,y1=-min(yy),h-max(yy)
        x0,x1=-min(xx),w-max(xx)
        if y1<=y0 or x1<=x0:
            continue
        cells=[np.s_[y0+i:y1+i,x0+j:x1+j] for i,j in offsets]
        select=(np.logical_and.reduce([domain[s] for s in cells])&
                np.logical_or.reduce([unknown[s] for s in cells]))
        if not select.any():
            continue
        ids=np.stack([indices[s][select] for s in cells],axis=1)
        known=np.zeros((len(ids),3),float)
        for k,c in enumerate(coefficients):
            bound=ids[:,k]<0
            known[bound]+=c*pos[cells[k]][select][bound]
        # Each specific offset has a one-to-one association to a grid row.
        for k,ck in enumerate(coefficients):
            i=ids[:,k]
            bound=i>=0
            rhs[i[bound]]-=weight*ck*known[bound]
            for j,cj in enumerate(coefficients):
                q=ids[:,j]
                keep=bound&(q>=0)
                mat[i[keep],q[keep]]+=weight*ck*cj
        rows.append((ids,known,weight))
    return mat,rhs,rows


def patch(p,pins,unknown,pitch):
    """Harmonic, unconstrained plate, projected plate. Absent anchors are not zeros."""
    if not pins.any():
        return [np.full((unknown.sum(),3),np.nan)]*3
    origin=p[pins].mean(axis=0)
    local=p-origin
    edges=[(((0,0),d),(-1,1),w) for d,w in EDGES]
    a,b,_=system(local,pins,unknown,edges[:2])
    ok=np.isfinite(a).all() and np.all(a.diagonal()>0)
    if not ok:
        return [np.full((unknown.sum(),3),np.nan)]*3
    try:
        harmonic=np.linalg.solve(a,b)
    except np.linalg.LinAlgError:
        return [np.full((unknown.sum(),3),np.nan)]*3
    del a,b
    bend,force,_=system(local,pins,unknown,STENCILS)
    # Anchor any affine null direction weakly to the harmonic solution.
    bend.flat[::len(bend)+1]+=1.e-9
    force+=harmonic*1.e-9
    free=np.linalg.solve(bend,force)
    length,fixed,terms=system(local,pins,unknown,edges)
    inverse=np.linalg.inv(bend+.4*length)
    constant=force+.4*fixed
    del bend,length
    z=free.copy()
    for _ in range(16):
        rhs=constant.copy()
        for ids,known,weight in terms:
            delta=known.copy()
            for i,sign in enumerate((-1,1)):
                active=ids[:,i]>=0
                delta[active]+=sign*z[ids[active,i]]
            unit=delta/np.maximum(1.e-10,np.linalg.norm(delta,axis=1)[:,None])
            target=unit*(pitch/np.sqrt(weight))
            for i,sign in enumerate((-1,1)):
                active=ids[:,i]>=0
                rhs[ids[active,i]]+=(.4*weight*sign)*target[active]
        z=inverse@rhs
    return harmonic+origin,free+origin,z+origin


def plate(xyz,valid,mask,pitch=4.):
    """Return proposed locations, one row per requested point in row-major order."""
    p=np.asarray(xyz,float)
    pins,missing=np.asarray(valid),np.asarray(mask)
    if (pins.ndim!=2 or pins.dtype!=bool or p.shape!=pins.shape+(3,)
            or missing.shape!=pins.shape or missing.dtype!=bool
            or np.any(missing&pins) or not np.isfinite(p[pins]).all()
            or not 0<pitch<1.e4):
        raise ValueError("incompatible grid, pitch or masks")
    h,w=pins.shape
    # Leave disconnected missing islands unanswered, even if a different
    # component has valid pins less than two grid steps away.
    linked=pins.copy()
    while True:
        reach=linked.copy()
        reach[1:]|=linked[:-1]
        reach[:-1]|=linked[1:]
        reach[:,1:]|=linked[:,:-1]
        reach[:,:-1]|=linked[:,1:]
        reach&=pins|missing
        if np.array_equal(reach,linked):
            break
        linked=reach
    order=np.full(pins.shape,-1,dtype=np.intp)
    order[missing]=np.arange(missing.sum())
    samples={k:np.full((missing.sum(),3),np.nan) for k in ("harmonic","plate","metric")}
    for g in groups(missing&linked):
        if len(g)>3200:
            raise ValueError("component too large for dense solve")
        y,x=g.T
        i,j=np.maximum(g.min(0)-2,0)
        f,c=np.minimum(g.max(0)+3,[h,w])
        box=np.s_[i:f,j:c]
        z=np.zeros((f-i,c-j),bool)
        z[y-i,x-j]=True
        for name,part in zip(samples,patch(p[box],pins[box],z,pitch)):
            samples[name][order[y,x]]=part
    return samples


def chord(p,valid,mask):
    """Shortest bracket along a row, column or diagonal. Open rays abstain."""
    h,w=valid.shape
    y,x=np.nonzero(mask)
    out=np.full((len(y),3),np.nan)
    best=np.full(len(y),np.inf)
    for (i,j),weight in EDGES:
        def reach(sign):
            steps=np.full(len(y),np.inf)
            todo=np.arange(len(y))
            for n in range(1,max(h,w)):
                r,c=y[todo]+sign*i*n,x[todo]+sign*j*n
                inside=(r>=0)&(c>=0)&(r<h)&(c<w)
                todo=todo[inside]
                if not len(todo):
                    break
                found=valid[r[inside],c[inside]]
                steps[todo[found]]=n
                todo=todo[~found]
            return steps
        u,v=reach(-1),reach(1)
        width=(u+v)/np.sqrt(weight)
        keep=width<best
        r,c=y[keep],x[keep]
        l,a=u[keep].astype(int),v[keep].astype(int)
        left=p[r-i*l,c-j*l]
        right=p[r+i*a,c+j*a]
        out[keep]=(left*a[:,None]+right*l[:,None])/(l+a)[:,None]
        best[keep]=width[keep]
    return out


def integral(mask,r):
    k=r*2+1
    a=np.pad(mask,((r+1,r),(r+1,r))).cumsum(0,dtype=float).cumsum(1)
    return (a[k:,k:]+a[:-k,:-k]-a[k:,:-k]-a[:-k,k:])/(k*k)


def targets(valid):
    return ~valid & ((integral(valid,32)+integral(valid,64))*.5>=.48)
