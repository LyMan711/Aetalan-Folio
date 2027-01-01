"""Mesh fairing for a fixed old-chart proposal. No scores or reference coordinates."""
import numpy as np
import h13_export as ex
import h13_repair as h

VARIANTS={"elastic":(.35,1.),"membrane":(0.,1.),"bend":(.35,0.),
          "weak":(.1,1.),"strong":(1.2,1.),"delivered":(.35,1.)}
SMOOTH=("soft1","soft4","final1","final4","shift1","shift4")
METHODS=("original",*SMOOTH,*VARIANTS)


def neighborhood(v,active):
    """Undirected springs and straight triples incident to an active knot."""
    pairs=[]
    triples=[]
    labels=np.arange(v.size).reshape(v.shape)
    for i,j in ((0,1),(1,0),(1,1),(1,-1)):
        w=v.shape[1]
        a=labels[:len(v)-i,max(-j,0):w-max(j,0)]
        b=labels[i:,max(j,0):w-max(-j,0)]
        ok=v.flat[a]&v.flat[b]&(active.flat[a]|active.flat[b])
        pairs.append((a[ok],b[ok],i*j!=0))
    for dim in (0,1):
        p=labels.swapaxes(0,dim)
        a,b,c=p[:-2],p[1:-1],p[2:]
        ok=v.flat[a]&v.flat[b]&v.flat[c]&(active.flat[a]|active.flat[b]|active.flat[c])
        triples.append((a[ok],b[ok],c[ok]))
    return pairs,triples


def springs(old,edges):
    return [(i,j,.25 if diag else 1.,
             np.clip(h.fit.length(old[i]-old[j]),*(np.array([3.5,4.5])*(np.sqrt(2) if diag else 1.))))
            for i,j,diag in edges]


def forces(z,edges,triples,bending,tension):
    acc=np.zeros_like(z)
    if tension:
        for i,j,w,length in edges:
            d=z[i]-z[j]
            n=h.fit.length(d)
            push=d*((tension*w)*(length/np.maximum(n,1.e-12)-1))[:,None]
            acc[i]+=push
            acc[j]-=push
    if bending:
        for i,j,k in triples:
            curve=bending*(z[i]+z[k]-2*z[j])
            acc[i]-=curve
            acc[k]-=curve
            acc[j]+=2*curve
    return acc


def elastic(old,target,normal,obs,measured,active,edges,triples,bending,tension):
    start=target.reshape(-1,3)
    base=old.reshape(-1,3)
    idx=np.flatnonzero(active)
    n=normal[active]
    # Signed normal constraint at a measured hit or, with less confidence,
    # the proposed plane. Keep a much weaker full-coordinate tether.
    goal=obs[active]
    weight=np.where(measured[active],1.,.18)
    step=.9/(1.08+32*bending+10*tension)
    x=start.copy()
    previous=x[idx].copy()
    for iteration in range(64):
        last=x[idx].copy()
        look=last+(iteration/(iteration+3.))*(last-previous)
        x[idx]=look
        force=forces(x,edges,triples,bending,tension)[idx]
        force+=.08*(start[idx]-look)
        force+=n*(weight*h.fit.dot(goal-look,n))[:,None]
        nxt=look+step*force
        nxt=start[idx]+h.fit.clip_vec(nxt-start[idx],6.)
        x[idx]=base[idx]+h.fit.clip_vec(nxt-base[idx],21.99)
        previous=last
    return x.reshape(old.shape)


def smooth(target,old,valid,active,shift):
    """Binomial mean, normalized at holes. Exterior held strictly fixed."""
    points=(target-old if shift else target).copy()
    def blur(z):
        for dim in (0,1):
            a=z.swapaxes(dim,0)
            b=a*2.
            b[1:]+=a[:-1]
            b[:-1]+=a[1:]
            z=b.swapaxes(dim,0)
        return z
    mass=blur(valid.astype(float))[active]
    for n in range(1,5):
        values=blur(np.where(valid[:,:,None],points,0.))[active]
        points[active]=values/mass[:,None]
        if n in (1,4):
            yield n,(points+old if shift else points.copy())


def protected(f,proposal,active,required):
    trial=f.original.copy()
    trial[active]+=h.fit.clip_vec(proposal[active]-trial[active],21.99)
    tmp,guard=h.guard.backoff(f.original,trial,f.valid)
    out,info=ex.protect(f,tmp[f.inside],require_mark=required)
    changed=f.old&(out!=f.original[f.inside]).any(2)
    if np.any(changed&~active[f.inside]) or (h.fit.length(out-f.original[f.inside])[changed]>22).any():
        raise ArithmeticError("edit outside proposal")
    return out,dict(guard=guard,export=info)


def alternatives(f,paths,idx,original,*,required=False,methods=METHODS):
    if not methods or not set(methods)<=set(METHODS):
        raise ValueError("variant")
    base=f.original
    active=np.zeros_like(f.valid)
    active[f.inside]=f.old&(original!=base[f.inside]).any(2)
    if not active.any():
        return {name:original.copy() for name in methods},{}
    if not np.isfinite(f.normal[active[f.inside]]).all():
        raise ValueError("missing normal")
    (coarse,soft,_),extra=h.strokes(f,paths,idx)
    xyz=base.copy()
    xyz[f.inside]=original
    target=base.copy()
    raw=base[f.inside]+h.fit.vector(soft,f.normal)
    target[active]=raw[active[f.inside]]
    results={}
    details={}
    def put(name,z):
        results[name],details[name]=protected(f,z,active,required)
    if "original" in methods:
        results["original"]=original.copy()
    for prefix,t in (("soft",target),("final",xyz),("shift",xyz)):
        if not any(name.startswith(prefix) for name in methods):
            continue
        for rounds,z in smooth(t,base,f.valid,active,prefix=="shift"):
            key=prefix+str(rounds)
            if key in methods:
                put(key,z)
    pairs,triples=neighborhood(f.valid,active)
    edges=springs(base.reshape(-1,3),pairs)
    for name,(bend,tension) in VARIANTS.items():
        if name not in methods:
            continue
        t=xyz if name=="delivered" else target
        n=h.normals(t,f.valid)
        bad=~np.isfinite(n).all(2)
        n[f.inside]=np.where(bad[f.inside][:,:,None],f.normal,n[f.inside])
        line=paths.lines[idx].astype(float)
        hits=base[f.inside]+h.fit.vector(line,f.normal)
        strong=np.zeros_like(f.valid)
        strong[f.inside]=(coarse!=0)&np.isfinite(line)&(h.fit.length(hits-t[f.inside])<=2.)
        q=t.copy()
        q[strong&active]=hits[(strong&active)[f.inside]]
        z=elastic(base,t,n,q,strong,active,edges,triples,bend,tension)
        put(name,z)
    return results,details
