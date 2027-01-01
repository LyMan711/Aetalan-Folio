"""Connect measured depth transitions before choosing a proposal. No labels or text.

Arrays are in chart (row, col) order. Signed depths run from -24 to +24,
in native scan voxels. A missing candidate is represented by NaN.
"""
import numpy as np

WIDTH=6
LEVELS=(90,100,110)
ARMS=("keep","closest","seed","largest","bracket","coarse","stable","pair90","pair110")


def entries(slab,level):
    """Rising edge crossings. Reject unresolved shallow ripples and keep separate roots."""
    if slab.ndim!=3 or slab.shape[-1]!=49:
        raise ValueError("expected 49 depths")
    h,w=slab.shape[:2]
    data=slab.reshape((-1,49))
    d=np.full((len(data),WIDTH),np.nan,np.float32)
    for base in range(0,len(data),32768):
        v=data[base:base+32768]
        i,k=np.nonzero((v[:,:-1]<level)&(v[:,1:]>=level))
        low=np.minimum.reduce([v[i,np.maximum(k-j,0)] for j in (0,1,2)])
        high=np.maximum.reduce([v[i,np.minimum(k+j,48)] for j in (1,2,3)])
        z=k+(level-v[i,k])/(v[i,k+1]-v[i,k])-24.
        good=(abs(z)<=20)&(low<=level-4)&(high>=level+4)&np.isfinite(v).all(1)[i]
        row,a=i[good],z[good]
        order=np.lexsort((a,abs(a),row))
        row,a=row[order]+base,a[order]
        for j in range(WIDTH):
            if not len(row):
                break
            use=np.r_[True,row[1:]!=row[:-1]]
            d[row[use],j]=a[use]
            take=abs(d[row,j]-a)>=4.
            row,a=row[take],a[take]
    return d.reshape(h,w,WIDTH)


def connections(z,tol):
    """Mutually nearest heights only. Match to right and bottom, without index wrapping."""
    h,w,k=z.shape
    if k>16 or k<1 or not 0<tol<=3.5:
        raise ValueError("candidate count or tolerance")
    roots=z.reshape(-1,k)
    output=[]
    for step in (1,w):
        for a in range(0,h*w-step,16384):
            pos=np.arange(a,min(a+16384,h*w-step),dtype=np.int32)
            if step==1:
                pos=pos[pos%w<w-1]
            both=np.isfinite(roots[pos,0])&np.isfinite(roots[pos+step,0])
            pos=pos[both]
            if not len(pos):
                continue
            diff=np.abs(roots[pos,:,None]-roots[pos+step,None,:])
            diff[~np.isfinite(diff)]=100.
            other=diff.argmin(2)
            back=diff.argmin(1)
            i,r=np.nonzero(diff.min(2)<=tol)
            j=other[i,r]
            match=back[i,j]==r
            l=pos[i[match]]
            output.append(np.column_stack((l*k+r[match],(l+step)*k+j[match])).astype(np.int32))
    return np.concatenate(output) if output else np.empty((0,2),np.int32)


def label(size,edges):
    """Parallel minimum hooking and path compression. Smallest flat ID names the group."""
    parent=np.arange(size,dtype=np.int32)
    links=edges
    while len(links):
        u=parent[links[:,0]]
        v=parent[links[:,1]]
        valid=u!=v
        if not valid.any():
            break
        i,j=u[valid],v[valid]
        root=np.maximum(i,j)
        np.minimum.at(parent,root,np.minimum(i,j))
        while True:
            next_id=parent[parent]
            if np.array_equal(parent,next_id):
                break
            parent=next_id
        links=np.stack((i,j),axis=1)
    return parent


def groups(z,tol):
    if z.ndim!=3 or min(z.shape[:2])<2:
        raise ValueError("at least two rows and columns required")
    links=connections(z,tol)
    labels=label(z.size,links).reshape(z.shape)
    labels[~np.isfinite(z)]=-1
    return labels


def supports(index,a,b,root,limit=48):
    """Two pins in one graph component on opposite sides of the same row."""
    span=max(int(a.max()),int(b.max()))+1
    key=index.astype(np.int64)*span+a
    # Coordinate sorted within each (component ID, row).
    bases=key*(span+2)+b+1
    sorted_pins=np.sort(bases[root])
    if not len(sorted_pins):
        return np.zeros_like(root)
    i=np.searchsorted(sorted_pins,bases,side="left")
    j=np.searchsorted(sorted_pins,bases,side="right")
    left=sorted_pins[np.maximum(i-1,0)]
    right=sorted_pins[np.minimum(j,len(sorted_pins)-1)]
    return ((left//(span+2)==key)&(right//(span+2)==key)&(left<bases)&
            (bases<right)&(bases-left<=limit)&(right-bases<=limit))


def proposals(z,labels,old):
    h,w,k=z.shape
    if labels.shape!=z.shape or (h,w)!=old.shape or ((labels<0)!=~np.isfinite(z)).any():
        raise ValueError("graph domain")
    valid=np.isfinite(z)
    twice=np.zeros_like(valid)
    for j in range(k):
        same=labels==labels[:,:,j,None]
        twice[:,:,j]=(same.sum(2)>1)&valid[:,:,j]
    ids=np.flatnonzero(valid&~twice)
    use=ids//k
    y,x=use//w,use%w
    result={key:np.full((h,w),np.nan,np.float32)
            for key in ("closest","seed","largest","bracket")}
    result["closest"][:]=z[:,:,0]
    empty=dict(available=int(valid.any(2).sum()),repeated=int(twice.any(2).sum()),
               anchored=0,roots=0,has_pair=0)
    if not len(ids):
        return result,empty
    _,index=np.unique(labels.ravel()[ids],return_inverse=True)
    index=index.reshape(-1)
    core=old[y,x]&(abs(z.ravel()[ids])<=1.5)
    if not core.any():
        return result,empty
    supply=np.bincount(index[core],minlength=index.max()+1)
    # The single-start control uses only the geometrically central pin.
    where=np.where(core,((y-(h-1)/2)**2+(x-(w-1)/2)**2),np.inf).argmin()
    pinned=index==index[where]
    result["seed"].flat[use[pinned]]=z.ravel()[ids[pinned]]
    side=supports(index,y,x,core)|supports(index,x,y,core)
    weight=supply[index]
    # A component needs a twofold lead over every competing component,
    # even an unbracketed one. Counts concern grid pins, not independent sheets.
    scores=np.zeros((h*w,k),np.int32)
    scores.flat[ids]=weight
    order=np.sort(scores,axis=1)
    best=order[:,-1][use]
    second=order[:,-2][use] if k>1 else np.zeros_like(best)
    good=(weight==best)&(best>=8)&(best>=2*second)
    for key,accept in (("largest",good),("bracket",good&side)):
        result[key].flat[use[accept]]=z.ravel()[ids[accept]]
    info=dict(available=int(valid.any(2).sum()),repeated=int(twice.any(2).sum()),
              anchored=int(core.sum()),roots=int((supply>=8).sum()),
              has_pair=int(np.isfinite(result["bracket"]).sum()))
    return result,info


def graph(smooth,level,step,old):
    z=entries(smooth,level)
    labels=groups(z,.85 if step==4 else 2.8)
    return proposals(z[::step,::step],labels[::step,::step],old)


def coherent(z):
    """Median of consistent moves only. Other nodes remain at the original depth."""
    h,w=z.shape
    pad=np.pad(z,1,constant_values=np.nan)
    v=np.stack([pad[i:i+h,j:j+w] for i in range(3) for j in range(3)])
    agree=(abs(v-z)<=3)&(v*z>0)&(abs(v)>=3)
    keep=(abs(z)>=3)&(agree.sum(0)>=4)
    out=np.zeros_like(z)
    if keep.any():
        out[keep]=np.nanmedian(np.where(agree[:,keep],v[:,keep],np.nan),axis=0)
    return out


def solve(smooth,old):
    if tuple(smooth.shape[:2])!=tuple(4*d-3 for d in old.shape):
        raise ValueError("nonaligned lattice")
    info={}
    d={}
    for t in LEVELS:
        d[t],info[str(t)]=graph(smooth,t,4,old)
    coarse,info["coarse"]=graph(smooth[::4,::4],100,1,old)
    mid=d[100]["bracket"]
    repeat=(abs(d[90]["bracket"]-mid)<=2)&(abs(d[110]["bracket"]-mid)<=2)
    rules={**d[100],"pair90":d[90]["bracket"],"pair110":d[110]["bracket"],
           "coarse":coarse["bracket"],"stable":np.where(repeat,mid,np.nan)}
    edits={"keep":np.zeros(old.shape,np.float32)}
    edits.update({k:coherent(v) for k,v in rules.items()})
    if set(edits)!=set(ARMS):
        raise ValueError("missing rule")
    return edits,info,rules
