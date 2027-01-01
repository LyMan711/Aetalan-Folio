"""Offline, no-mark PHerc0358 candidate repairs with a larger CT field.

A queue is not an accepted edit. Inspect the raw scan. Select specific item
numbers to make a separate derived chart. Keep the queue and original for undo.
"""
import argparse
import base64
from functools import lru_cache
from pathlib import Path
import numpy as np

import h13_scanwide as wide
import h13_quick as quick
import h13_branches as fork
import h13_selective as search
import h13_auto as auto
import h13_section as section
from h13_io import require

h=wide.h
ex=auto.ex
tool=auto.tool
desk=auto.desk
io=auto.io
EDITION="review-113/1"


def encode(p):
    require(p["schema"]==tool.SCHEMA and p["sweep"]["policy"]==EDITION,"different proposal")
    return tool.pack(dict(p,schema=EDITION))


def decode(raw):
    obj=io.parse(raw)
    require(obj["payload"]["schema"]==EDITION,"different proposal version")
    p=dict(obj["payload"],schema=tool.SCHEMA)
    require(encode(p)==raw,"different proposal contents")
    return p


def witnesses(groups):
    """At most one vote per origin and per distinct (window, coarse mark)."""
    def count(index,used):
        if index==len(groups):
            return 0
        skip=count(index+1,used)
        options=[1+count(index+1,used|{key}) for key in groups[index] if key not in used]
        return max([skip,*options])
    require(len(groups)==4 and len(groups[0])==1,"need the proposing group first")
    return 1+count(1,set(groups[0]))


def view_key(rec):
    return tuple(rec["roi"]+list(rec["mark"]))


def separate(x,picked,history,keys,read,seen):
    distinct=[]
    votes={}
    for p in picked:
        own=history["votes"][str(p.frame)]["group"]
        groups=[{view_key(history["rows"][p.frame]["expanded"]["record"])}]
        for i,group in enumerate(history["groups"]):
            if i==own:
                continue
            matches=set()
            for n in group["wide"]:
                row=history["rows"][n]["expanded"]["record"]
                if wide.a.distinct(row["roi"],p.box):
                    continue
                q,_=wide.infer(x,n,row,keys,read,seen)
                if q and len(wide.a.compatible(p,q))>=90:
                    matches.add(view_key(row))
            groups.append(matches)
        require(sum(bool(g) for g in groups)==p.votes,"whole-window vote changed")
        count=witnesses(groups)
        votes[str(p.frame)]=dict(distinct=count,matches=[sorted(g) for g in groups])
        if count>=wide.a.MIN_GROUPS:
            distinct.append(p)
    return distinct,votes


def adjust(x,v,live,history,keys,read,core):
    """Only originally retained crops can reach this stage."""
    chosen=[]
    notes={}
    for p in live:
        row=history["rows"][p.frame]
        rec=row["expanded"]["record"]
        require(p.box==rec["roi"],"invalid expanded crop")
        f=h.frame(x,p.box,rec["mark"])
        views,full,detail=search.d.profiles(f,keys,read)
        reg,line,piece,_=search.duo(f,views["regular"],full)
        far,trace,more,_=search.duo(f,views["far"],full)
        original=wide.delta(x,p.frame,rec,reg["original"])
        require(original is not None and np.array_equal(original.ids,p.ids)
                and np.array_equal(original.pos,p.pos),"proposal changed")
        seeds=search.gates(f.old,full,piece,line,more,trace)["local"]
        local,_=search.combine(f,reg["soft4"],far["soft4"],search.mixing(seeds,f.old))
        if core:
            fields,_=fork.n.supports(piece,f.old)
            w=fields["trim"]
            base=f.original[f.inside]
            active=np.zeros_like(f.valid)
            active[f.inside]=f.old&(local!=base).any(2)&(w>0)
            body=f.original.copy()
            body[f.inside]+=w[...,None]*(local-base)
            trial=search.c.r.protected(f,body,active,False)[0]
        else:
            w,_=fork.pruning(piece,f.old,minsize=9)
            trial=fork.save(f,local,w)[0]
        patch=wide.delta(x,p.frame,rec,trial)
        if patch:
            chosen.append(patch)
            n=int(seeds.sum())
            notes[p.frame]=dict(seeds=n,large_before=len(p.large),moves_before=len(p.ids))
    final,discard=wide.compose(x,v,chosen)
    require({p.frame for p in final}<={p.frame for p in live},"new position")
    return final,notes,discard


def details(raw,xyz,x,seen,volume,patch,source,log,info,keys,read,core):
    row=log["rows"][patch.frame]
    i,j,k,l=patch.box
    f=h.frame(x,patch.box,row["mark"])
    paths=h.traces(f,keys,read)
    idx=paths.choices["support"]
    require(idx==row["expanded"]["result"]["index"],"trace changed")
    base=f.original[f.inside]
    new=base.copy(order="C")
    yy,xx=np.unravel_index(patch.ids,seen.shape)
    new[yy-i,xx-k]=patch.pos
    flags=ex.evidence(f,base,new,paths.lines[idx],keys,read)
    take=flags!=0
    shifted=(flags&2)!=0
    focus=desk.landmark(shifted)
    require(focus is not None,"no large move")
    mark=[focus[0]+i,focus[1]+k]
    out=xyz.copy()
    out[i:j,k:l][take]=new[take]
    tool.inspect(xyz,out,patch.box,mark,flags)
    miss=take&~seen[i:j,k:l]
    require(flags[take].shape==(len(patch.pos),)
            and np.array_equal(out[yy,xx],patch.pos),"edit order")
    report=dict(**ex.explain(flags),old=int(f.old.sum()),index=int(idx),starts=paths.pins,
                missing_original_profile=int(miss.sum()),missing_large=int((miss&shifted).sum()),
                small_not_rechecked=int((flags==1).sum()),votes=paths.counts["votes"])
    voters=log["votes"][str(patch.frame)]
    criteria=dict(policy=EDITION,mode="core" if core else "small",center=row["mark"],focus="automatic",
                  group_votes=voters["votes"],origin=voters["group"],phase=patch.phase,frame=patch.frame,
                  repeated=row["repeat"],**info)
    p=dict(schema=tool.SCHEMA,source=source,source_meta=base64.b64encode(raw).decode("ascii"),
           box=patch.box,mark=mark,bridge=False,scan=dict(level=volume.sha,chunks=dict(volume.digests),
           roster=io.sha(io.ascii_json(sorted(volume.entries)))),sweep=criteria,report=report,
           ids=np.flatnonzero(take).tolist(),flags=flags[take].tolist(),incomplete_input=np.flatnonzero(miss).tolist(),
           old=xyz[i:j,k:l][take].tolist(),new=patch.pos.tolist())
    p["target"]=io.identity(tool.target_meta(out,raw,p),out)
    return p,paths


def planes_page(source,volume,p,paths,read):
    raw,xyz=io.planes(source)
    require(p["source"]==io.identity(raw,xyz),"changed chart")
    x,v=ex.grid(xyz)
    _,dst=tool.verify(source,p)
    i,j,k,l=p["box"]
    old=x[i:j,k:l]
    new=ex.grid(dst)[0][i:j,k:l]
    keys=tuple(sorted(volume.entries))
    f=h.frame(x,p["box"],p["sweep"]["center"])
    flags=np.zeros_like(f.old,"u1")
    flags.flat[p["ids"]]=p["flags"]
    active=(flags&2)!=0
    focus=[p["mark"][0]-i,p["mark"][1]-k]
    low,size=section.extent(old,new,active,focus)
    cube=section.crop(low,size,keys,read)
    included=np.ones_like(active)
    for surface in old,new:
        included&=((surface>=low)&(surface<low+size)).all(2)
    spots=dict(focus=focus)
    for label,bits in desk.severity(flags).items():
        mark=desk.landmark(bits&included)
        if mark is not None and mark not in spots.values():
            spots[label]=mark
    data=dict(cube=cube,shape=list(active.shape),box=p["box"],focus=focus,spots=spots,
              count=int(active.sum()),inside=int((active&included).sum()),pitch=io.ALLOWED["voxelsize"],
              automatic=True,flags=section.encode(flags),id=io.sha(encode(p))[:16],
              crop=io.sha(io.ascii_json(cube))[:12],geometry={},refs={})
    for label,coords in (("old",old),("proposed",new)):
        section.add(data,label,coords,keys,read)
    for tag in ("center","reached","fraction","median"):
        z,_=ex.candidate(f,paths,paths.choices[tag],require_mark=False)
        section.add(data,tag,z.astype("<f4"),keys,read)
    html=section.page(data)
    for oldtext,newtext in (
       ("对照在相同框内重新选路线，没有重新选框。","四条对照只在同一框里重选普通路线，未参加整图筛选、局部扩深或窄口收边。"),
       ("Controls reroute inside this window without repeating the whole-window selection.",
        "The four controls reroute in this crop. They skip whole-chart selection, deeper tracing and retraction.")):
        require(html.count(oldtext.encode())==1,"missing method note")
        html=html.replace(oldtext.encode(),newtext.encode())
    return html


def page(info,items,x,v,seen,manual=None):
    shape=np.where(v,106.+69.*np.nan_to_num(h.normals(x,v)[:,:,2]),np.nan)
    data=io.ascii_json(dict(info=info,items=items,shape=desk.panel(shape),
                        profiles=desk.panel(np.where(seen,220,np.nan)),manual=manual))
    html=io.read(desk.CODE/"h13_auto.html",90_000).decode("utf8")
    replacements={
      'say("method",':'''  say("method",tr("先在小框换起点追线，再扩大到最多 113 × 113 格，边界处会裁短。至少三组有不同的框或起点，在局部同意，才向深处复查追线中断的位置。"+(info.mode==="core"?"只保留最大内核周边。":"撤回窄口后部分小支上的改动。")+"不填原稿空洞。票数只描述收边前的整框。","Expand a nominated crop to at most 113 × 113, clipped at chart edges. Three groups with distinct crops or starts must agree locally before deeper tracing. "+(info.mode==="core"?"Keep only the largest core and its surroundings. ":"Retract parts of smaller branches. ")+"Chart holes remain untouched. Votes do not certify final points."));''',
      'element("p","",box,tr(num(a.large)':'''   element("p","",box,tr(num(a.large)+" 点移动超过 2 格。较大框入选时有 "+num(a.method.origin_votes)+" 组局部吻合。",num(a.large)+" move over 2 voxels. "+num(a.method.origin_votes)+" groups agreed locally before final adjustments."));''',
    }
    for key,z in replacements.items():
        lines=[line for line in html.splitlines() if line.strip().startswith(key)]
        require(len(lines)==1,"template mismatch")
        html=html.replace(lines[0],z)
    title="Core" if info["mode"]=="core" else "Fork"
    html=html.replace("PHerc. 0358 &nbsp;/",title+" 113 &nbsp;·&nbsp; PHerc. 0358 &nbsp;/")
    require(html.count("@@DATA@@")==1 and b"<" not in data,"index")
    return html.encode("utf8").replace(b"@@DATA@@",data)



def fixture_page(source_digest, volume, page_bytes):
    """Only the original smoke-test chart AND its exact four simulated blocks qualify."""
    if source_digest!="575e5e8b754ca087fd7adc592945f81a08429b889c4a7aaef360bd56364d8d99":
        return page_bytes
    if len(volume.entries)!=4 or volume.digests!={
            "0/0/0":"5f2ed178e5b22337321f4900eeec32d91337db6d573c678d4a16944aa53e4e8b",
            "0/0/1":"81a8581ab3be9f2a0312929f694150d640cdbcacfcd1d29336e8c8f0eb0faa8a",
            "0/1/0":"1e8bbf9b5cbcb3dfc26a399ba958c259cca6885c7120391db86682ae70719320",
            "0/1/1":"dd0dccc22bdba789e8c07e4f1089a6193a484872f15823ea030a9341b1f11b86"}:
        return page_bytes
    text=page_bytes.decode("utf-8")
    require(text.count("<header>")==1,"unexpected HTML template")
    text=text.replace("PHerc. 0358", "Synthetic dome").replace("PHerc0358", "Synthetic dome")
    text=text.replace("The Greek Library Team · Synthetic dome", "Folio · Synthetic dome")
    text=text.replace("Private research copy · Contains CT data","Synthetic data only")
    text=text.replace("本机研究 · 含原始扫描 · 请勿外传","仅合成数据")
    text=text.replace("Private research copy","Synthetic data only")
    text=text.replace("本机研究 · 请勿外传","仅合成数据")
    ribbon='<div style="background:#fae7ad;color:#422a09;font:600 13px/1.5 system-ui;text-align:center;padding:7px">SYNTHETIC DEMO &nbsp; / &nbsp; 合成演示 · No scroll data</div>'
    return text.replace("<header>",ribbon+"<header>").encode("utf-8")

def scan(source,level,destination,selection=None,core=False,sections=False,progress=None,rapid=False):
    root=io.new(destination,[source,level])
    raw,xyz=io.planes(source)
    identity=io.identity(raw,xyz)
    x,v=ex.grid(xyz)
    volume=io.Level(level,selection)
    keys=tuple(sorted(volume.entries))
    read=lru_cache(maxsize=56)(volume)
    profiles=wide.a.profile_buffer(v.shape,sections)
    seen=wide.a.visible(x,v,keys,read,profiles=profiles)
    require(volume.digests,"no CT sampled; check chart neighbors and CT overlap before review")
    searcher=quick.sweep if rapid else wide.sweep
    picked,log=searcher(x,v,seen,keys,read,0,progress)
    nonrepeat,counts=separate(x,picked,log,keys,read,seen)
    final,notes,dropped=adjust(x,v,nonrepeat,log,keys,read,core)
    for n,details0 in notes.items():
        details0["origin_votes"]=counts[str(n)]["distinct"]
    require(len(final)<=auto.LIMIT,"too many suggestions")
    info=dict(schema=EDITION,mode="core" if core else "small",
              source=identity,groups=log["groups"],consensus=True,rows=len(v),cols=v.shape[1],
              old=int(v.sum()),seen=int(seen.sum()),count=len(final),
              checks=dict(proposed=[p.frame for p in picked],removed=log["removed"],final=dropped,
                          votes=counts,abstain=[p.frame for p in picked if p.frame not in notes]))
    info["screening"]=wide.a.screening(log["rows"],log["groups"],v,seen,len(final),
                                       view_key=lambda r:view_key(wide.broaden(x,r)))
    manual=auto.manual_preview(info,profiles)
    root.mkdir()
    items=[]
    for n,patch in enumerate(final,1):
        p,paths=details(raw,xyz,x,seen,volume,patch,identity,log,notes[patch.frame],keys,read,core)
        folder=root/("%02d"%n)
        folder.mkdir()
        packed=encode(p)
        require(len(packed)<16_000_000,"oversize")
        report=desk.checkpoint(source,volume,decode(packed))
        report["fingerprint"]=io.sha(packed)[:16]
        files={"proposal.json":auto.save(folder/"proposal.json",packed),
               "review.html":auto.save(folder/"review.html",fixture_page(identity,volume,auto.review_html(report)))}
        if sections:
            blob=planes_page(source,volume,p,paths,read)
            files["slice.html"]=auto.save(folder/"slice.html",fixture_page(identity,volume,blob))
        items.append(dict(number=n,files=files,box=p["box"],focus=p["mark"],method=p["sweep"],
                     edited=len(p["ids"]),large=p["report"]["large"],missing=report["missing"],
                     missing_large=p["report"]["missing_large"],groups=report["groups"]))
    read.cache_clear()
    state=auto.validate_level(volume,selection)
    require(io.identity(*io.planes(source))==identity,"changed source")
    index=auto.save(root/auto.PAGE,fixture_page(identity,volume,page(info,items,x,v,seen,manual)))
    manifest=io.ascii_json(dict(info=info,items=items,scan=state,index=index))
    require(len(manifest)<=16_000_000,"manifest")
    auto.save(root/auto.MANIFEST,manifest)
    return info


def validate_selection(info,items):
    flags=info["checks"]
    initial=set(flags["proposed"])
    blocked=lambda mark:set(mark["clash"]+mark["defect"])
    require(not (initial&blocked(flags["removed"])),"picked a withdrawn frame")
    refused=blocked(flags["final"])|set(flags["abstain"])
    frames={item["method"]["frame"] for item in items}
    require(refused<=initial and initial-refused==frames and len(frames)==len(items),"inconsistent withdrawals")
    for entry in items:
        sw=entry["method"]
        v=flags["votes"][str(sw["frame"])]
        groups=[{tuple(a) for a in g} for g in v["matches"]]
        require(sw["origin_votes"]==v["distinct"]==witnesses(groups) and v["distinct"]>=3
                and sw["group_votes"]==sum(bool(g) for g in groups)
                and tuple(entry["box"]+list(sw["center"])) in groups[0],"invalid repeated vote")


def validate(root,requested):
    root=io.check_dir(root)
    meta=io.read(root/auto.MANIFEST,16_000_000)
    record=io.parse(meta)
    info,items,scan=record["info"],record["items"],record["scan"]
    require(info["schema"]==EDITION and info.get("mode") in ("small","core"),"different queue type")
    require(type(items) is list and 0<len(items)==info["count"]<=auto.LIMIT,"invalid or empty queue")
    require(requested and all(type(t) is int and 1<=t<=len(items) for t in requested)
            and len(set(requested))==len(requested),"distinct reviewed numbers required")
    require(io.sha(io.read(root/auto.PAGE,32_000_000))==record["index"],"index changed")
    validate_selection(info,items)
    proposals=[]
    receipt=dict(schema=EDITION,source=info["source"],selection=sorted(requested),
                 manifest=io.sha(meta),mode=info["mode"])
    for n in sorted(requested):
        item=items[n-1]
        folder=io.check_dir(root/("%02d"%n))
        files=item["files"]
        require(item["number"]==n and {"proposal.json","review.html"}<=set(files)
                <={"proposal.json","review.html","slice.html"},"review files changed")
        data=io.read(folder/"proposal.json",16_000_000)
        require(io.sha(data)==files["proposal.json"],"patch changed")
        p=decode(data)
        for page in ("review.html","slice.html"):
            if page in files:
                require(files[page]==io.sha(io.read(folder/page,72_000_000)),"review changed")
        require(p["source"]==receipt["source"] and p["box"]==item["box"] and
                p["mark"]==item["focus"] and p["sweep"]==item["method"] and
                p["scan"]["level"]==scan["level"] and p["scan"]["roster"]==scan["roster"]
                and all(scan["chunks"].get(k)==v for k,v in p["scan"]["chunks"].items()),"different input")
        require(all(wide.a.distinct(p["box"],q["box"]) for q in proposals),"overlapping windows")
        sweep=p["sweep"]
        require(sweep.get("policy")==EDITION and sweep.get("mode")==info["mode"]
                and p["bridge"] is False and 3<=sweep["origin_votes"]<=4,"different policy")
        require(sweep["frame"] in info["checks"]["proposed"] and item["edited"]==len(p["ids"])
                and item["large"]==p["report"]["large"],"different selection")
        proposals.append(p)
    return proposals,receipt


def merge(surface,root,destination,requested,undo=False):
    io.new(destination,[surface,root])
    patches,receipt=validate(root,requested)
    raw,xyz=io.planes(surface)
    parent=base64.b64decode(patches[0]["source_meta"],validate=True)
    require(len(parent)<=256_000,"metadata size")
    io.metadata(parent)
    out=xyz.copy()
    for p in patches:
        i,j,k,l=p["box"]
        require(all(type(t) is int for t in p["box"]) and 0<=i<j<=len(xyz) and 0<=k<l<=xyz.shape[1]
                and max(j-i,l-k)<=113 and p["source_meta"]==patches[0]["source_meta"],"window")
        if undo:
            ids=p["ids"]
            require(0<len(ids)<=(j-i)*(l-k) and all(type(t) is int and 0<=t<(j-i)*(l-k) for t in ids)
                    and sorted(set(ids))==ids,"edit addresses")
            y,x=np.unravel_index(ids,(j-i,l-k))
            require(np.array_equal(xyz[y+i,x+k],np.asarray(p["new"],"<f4")),"edited surface changed")
            back=np.asarray(p["old"],"<f4")
            require(back.shape==(len(ids),3) and np.isfinite(back).all(),"invalid original")
            out[y+i,x+k]=back
        else:
            _,arr=tool.verify(surface,p)
            out[i:j,k:l]=arr[i:j,k:l]
    before,after=(out,xyz) if undo else (xyz,out)
    require(io.identity(parent,before)==receipt["source"] and (undo or raw==parent),"wrong parent")
    meta=io.parse(tool.target_meta(after,parent,receipt))
    target=io.ascii_json(dict(meta,review_receipt=receipt))
    require(not undo or raw==target,"wrong undo selection or receipt")
    a,v=ex.grid(before)
    b,w=ex.grid(after)
    require(np.array_equal(v,w),"missing point changed")
    for p in patches:
        i,j,k,l=p["box"]
        area=np.s_[max(i-4,0):j+4,max(k-4,0):l+4]
        require(not ex.checks(a[area],v[area])(b[area]).any(),"bad combined geometry")
    require(io.identity(*io.planes(surface))==io.identity(raw,xyz)
            and validate(root,requested)[1]==receipt,"input changed")
    return io.publish_local(destination,parent if undo else target,out,[surface,root])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    scanner=actions.add_parser("scan",help="make a private local review queue")
    scanner.add_argument("surface",type=Path)
    scanner.add_argument("level",type=Path)
    scanner.add_argument("queue",type=Path)
    scanner.add_argument("--selection",type=Path,help="optional map of z/y/x keys to SHA-256")
    scanner.add_argument("--core",action="store_true",help="only use the largest surviving core")
    scanner.add_argument("--sections",action="store_true",help="embed CT locally, including read-only profiles for small empty queues")
    scanner.add_argument("--rapid",action="store_true",help="cache ordinary CT profiles in memory")
    for name in ("apply","undo"):
        cli=actions.add_parser(name,help="save into a new directory")
        cli.add_argument("surface",type=Path)
        cli.add_argument("queue",type=Path)
        cli.add_argument("destination",type=Path)
        cli.add_argument("--only",type=int,nargs="+",required=True)
    args=parser.parse_args(argv)
    if args.action=="scan":
        row=scan(args.surface,args.level,args.queue,desk.read_subset(args.selection),args.core,args.sections,rapid=args.rapid)
    else:
        row=dict(surface_sha256=merge(args.surface,args.queue,args.destination,args.only,args.action=="undo"),
                 reviewed=sorted(args.only),action=args.action)
    print(io.ascii_json(row).decode("ascii"))


if __name__=="__main__":
    try:
        main()
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,OSError) as err:
        raise SystemExit("Stopped. "+str(err)) from err
