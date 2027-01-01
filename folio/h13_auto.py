"""Offline PHerc0358 review queue. No marks, later chart or network needed.

scan produces a private review directory only. Use apply and a list of reviewed
proposal numbers to generate a separate chart. Keep everything needed for undo.
"""
import argparse
import base64
from functools import lru_cache
from pathlib import Path

import numpy as np
import h13_desk as desk
import h13_sweep as sweep
import h13_export as ex
import h13_tool as tool
import h13_io as io
from h13_io import require

VERSION="surface-review-queue/1"
PAGE="index.html"
MANIFEST="manifest.json"
LIMIT=128


def validate_level(volume,selected):
    """Check for stale CT, including newly appeared keys when no subset was specified."""
    clone=io.Level(volume.root,selected)
    require(volume.sha==clone.sha and volume.entries==clone.entries,"changed CT input set")
    for key in sorted(volume.digests):
        clone(tuple(map(int,key.split("/"))))
    require(clone.digests==volume.digests,"changed CT intensity")
    return dict(level=volume.sha,chunks=dict(sorted(volume.digests.items())),
                roster=io.sha(io.ascii_json(sorted(volume.entries))))


def find(xyz,volume,consensus=False,progress=None,*,profiles=None,screening=None):
    x,valid=ex.grid(xyz)
    reader=lru_cache(maxsize=56)(volume)
    keys=volume.entries
    seen=sweep.visible(x,valid,keys,reader,profiles=profiles)
    require(volume.digests,"no CT sampled; check chart neighbors and CT overlap before review")
    entries=[]
    log=[]
    groups=[]
    for b,base in enumerate(sweep.BASES if consensus else sweep.BASES[:1]):
        def tick(i,n):
            if progress:
                progress(b,i,n)
        rows,book=sweep.one_pass(x,valid,seen,keys,reader,base,progress=tick)
        windows=book["support"]
        keep=sweep.select(windows,valid.shape)
        entries.append(rows)
        groups.append(keep)
        log.append(dict(base=list(base),windows=len(rows),examined=sum(int(r["eligible"]) for r in rows),
                        proposed=len(windows),kept=len(keep)))
    selected=sweep.combine(groups) if consensus else [(0,t) for t in groups[0]]
    require(len(selected)<=LIMIT,"too many reviews for a single run")
    # The automatic cropped-window marker is independent of the review focus.
    targets=[(b,t,entries[b][t.frame]) for b,t in selected]
    if screening is not None:
        rows=[r for group in entries for r in group]
        screening.update(sweep.screening(rows,log,valid,seen,len(targets)))
    reader.cache_clear()
    return x,valid,seen,log,targets


def proposal(raw,xyz,x,seen,volume,b,t,row):
    """Independently reconstruct the chosen surface and match the quick pass exactly."""
    reader=lru_cache(maxsize=40)(volume)
    i,j,k,l=t.box
    keys=tuple(sorted(volume.entries))
    f=sweep.h.frame(x,t.box,row["mark"])
    paths=sweep.h.traces(f,keys,reader)
    idx=paths.choices["support"]
    trial,log=ex.candidate(f,paths,idx,require_mark=False)
    flags=ex.evidence(f,f.original[f.inside],trial,paths.lines[idx],keys,reader)
    take=flags!=0
    y,z=np.nonzero(take)
    require(np.array_equal(t.ids,(y+i)*x.shape[1]+z+k) and
            t.pos.tobytes()==trial[take].astype("<f4").tobytes() and
            paths.counts["votes"]==row["votes"],"scan and review disagree")
    shifted=(flags&2)!=0
    focus=desk.landmark(shifted)
    require(focus is not None,"empty proposal")
    mark=[focus[0]+i,focus[1]+k]
    out=xyz.copy()
    out[i:j,k:l][take]=trial[take]
    tool.inspect(xyz,out,t.box,mark,flags)
    miss=take&~seen[i:j,k:l]
    report=dict(**log,**ex.explain(flags),index=int(idx),starts=paths.pins,
                votes=paths.counts["votes"],old=int(f.old.sum()),provisional=0,
                missing_original_profile=int(miss.sum()),missing_large=int((miss&shifted).sum()),
                small_not_rechecked=int((flags==1).sum()))
    # The mark is a focus picked AFTER inference. Never treat it as a human label.
    method=dict(base=list(sweep.BASES[b]),phase=t.phase,frame=t.frame,center=row["mark"],
                repeated=t.repeated,origin_votes=t.votes,focus="automatic",policy="support-span")
    p=dict(schema=tool.SCHEMA,source=io.identity(raw,xyz),source_meta=base64.b64encode(raw).decode("ascii"),
           box=t.box,mark=mark,bridge=False,scan=dict(level=volume.sha,chunks=dict(volume.digests),
           roster=io.sha(io.ascii_json(sorted(volume.entries)))),
           sweep=method,report=report,ids=np.flatnonzero(take).tolist(),flags=flags[take].tolist(),
           incomplete_input=np.flatnonzero(miss).tolist(),
           old=xyz[i:j,k:l][take].tolist(),new=t.pos.tolist())
    p["target"]=io.identity(tool.target_meta(out,raw,p),out)
    return p


def save(path,data):
    io.write(path,data)
    require(io.read(path,len(data))==data,"output readback")
    return io.sha(data)


def review_html(report):
    # Preserve the original marked desk. Distinguish automatic locations in this variant.
    text=desk.html(report).decode("utf8")
    for key,word in (("Near mark","Auto focus"),("落点附近","自动落点"),
                     ("Chart window and mark","Window and automatic focus"),("取样范围与落点","取样范围与自动落点"),
                     ("Repropose with --focus ROW COLUMN to inspect another valid knot.",
                      "The focus is assigned after the automatic search."),
                     ("可加 --focus 行 列 重新提议，检查框内其它有效结点。","自动落点在找线完成后生成。")):
        require(key in text,"desk template changed")
        text=text.replace(key,word)
    return text.encode("utf8")


def manual_preview(info,profiles):
    """Stack read-only row profiles in a private PNG. Never add a queue item."""
    stats=info["screening"]
    stats["preview_limit"]=sweep.PREVIEW_SIDE
    if info["count"]:
        reason="has_proposals"
    elif max(info["rows"],info["cols"])>sweep.PREVIEW_SIDE:
        reason="large_chart"
    elif profiles is None:
        reason="not_requested"
    elif not np.isfinite(profiles).any():
        reason="no_samples"
    else:
        reason=None
    stats.update(manual_profiles=reason is None,preview_unavailable=reason)
    if reason is None:
        return desk.panel(profiles.transpose(0,2,1).reshape(-1,info["cols"]))
    return None


def scan(source,level,dest,selection=None,consensus=False,sections=False,progress=None):
    target=io.new(dest,[source,level])
    raw,xyz=io.planes(source)
    identity=io.identity(raw,xyz)
    volume=io.Level(level,selection)
    profiles=sweep.profile_buffer(xyz.shape[:2],sections)
    screening={}
    x,v,seen,log,targets=find(xyz,volume,consensus,progress,profiles=profiles,screening=screening)
    # Map shows shape shading plus exact 49-point original profile availability.
    normal=sweep.h.normals(x,v)
    shape=np.where(v,106.+69.*np.nan_to_num(normal[:,:,2]),np.nan)
    info=dict(schema=VERSION,source=identity,consensus=consensus,groups=log,rows=len(v),cols=v.shape[1],
              old=int(v.sum()),seen=int(seen.sum()),count=len(targets),screening=screening)
    manual=manual_preview(info,profiles)
    p_all=[proposal(raw,xyz,x,seen,volume,b,t,row) for b,t,row in targets]
    queue=[]
    target.mkdir()
    for number,p in enumerate(p_all,1):
        folder=target/("%02d"%number)
        folder.mkdir()
        packet=tool.pack(p)
        require(len(packet)<=16_000_000,"oversize proposal")
        report=desk.checkpoint(source,volume,tool.unpack(packet))
        files={"proposal.json":save(folder/"proposal.json",packet),
               "review.html":save(folder/"review.html",review_html(report))}
        if sections:
            import h13_section as section
            data=section.page(section.data(source,volume,p))
            files["slice.html"]=save(folder/"slice.html",data)
        queue.append(dict(number=number,files=files,box=p["box"],focus=p["mark"],method=p["sweep"],
                          edited=len(p["ids"]),large=p["report"]["large"],missing=report["missing"],
                          missing_large=p["report"]["missing_large"],groups=report["groups"]))
    state=validate_level(volume,selection)
    require(io.identity(*io.planes(source))==identity,"changed source chart")
    template=io.read(desk.CODE/"h13_auto.html",90_000)
    payload=io.ascii_json(dict(info=info,items=queue,shape=desk.panel(shape),
                               profiles=desk.panel(np.where(seen,220,np.nan)),manual=manual))
    require(b"<" not in payload and template.count(b"@@DATA@@")==1,"index payload")
    index=save(target/PAGE,template.replace(b"@@DATA@@",payload))
    manifest=io.ascii_json(dict(info=info,items=queue,scan=state,index=index))
    require(len(manifest)<=16_000_000,"oversize manifest")
    save(target/MANIFEST,manifest)
    return info


def checked(root,requested):
    """Verify the exact reviewed batch and files. Only use literal, local filenames."""
    root=io.check_dir(root)
    raw=io.read(root/MANIFEST,16_000_000)
    record=io.parse(raw)
    items=record["items"]
    info=record["info"]
    require(info["schema"]==VERSION and type(items) is list and
            0<len(items)==info["count"]<=LIMIT,"invalid or empty queue")
    require(requested and all(type(n) is int and 1<=n<=len(items) for n in requested) and
            len(set(requested))==len(requested),"list distinct reviewed numbers")
    require(record["index"]==io.sha(io.read(root/PAGE,32_000_000)),"review index changed")
    boxes=[]
    patches=[]
    for n in sorted(requested):
        entry=items[n-1]
        folder=io.check_dir(root/("%02d"%n))
        files=entry["files"]
        require(entry["number"]==n and {"proposal.json","review.html"}<=set(files)
                <={"proposal.json","review.html","slice.html"},"unexpected item")
        packet=io.read(folder/"proposal.json",16_000_000)
        require(files["proposal.json"]==io.sha(packet),"patch changed")
        for name in ("review.html","slice.html"):
            if name in files:
                require(files[name]==io.sha(io.read(folder/name,72_000_000)),"review changed")
        p=tool.unpack(packet)
        require(p["source"]==info["source"] and p["box"]==entry["box"] and
                p["sweep"]==entry["method"] and p["mark"]==entry["focus"] and
                p["scan"]["roster"]==record["scan"]["roster"] and
                p["scan"]["level"]==record["scan"]["level"] and all(
                record["scan"]["chunks"][k]==v for k,v in p["scan"]["chunks"].items()),"review mismatch")
        require(all(sweep.distinct(p["box"],r) for r in boxes),"overlapping proposals")
        boxes.append(p["box"])
        patches.append(p)
    return patches,dict(schema=VERSION,source=info["source"],selection=sorted(requested),manifest=io.sha(raw))


def merge(surface,root,dest,numbers,undo=False):
    """Undo needs the exact reviewed queue and numbers. Never mutate the source."""
    io.new(dest,[surface,root])
    patches,ref=checked(root,numbers)
    raw,xyz=io.planes(surface)
    original=base64.b64decode(patches[0]["source_meta"],validate=True)
    require(len(original)<=256_000,"metadata size")
    io.metadata(original)
    out=xyz.copy()
    for p in patches:
        require(p["source_meta"]==patches[0]["source_meta"],"different parents")
        i,j,k,l=p["box"]
        require(all(type(t) is int for t in p["box"]) and 0<=i<j<=len(xyz)
                and 0<=k<l<=xyz.shape[1] and max(j-i,l-k)<=81,"bounds")
        if undo:
            ids=p["ids"]
            require(0<len(ids)<=(j-i)*(l-k) and all(type(t) is int and 0<=t<(j-i)*(l-k) for t in ids)
                    and ids==sorted(set(ids)),"bad indices")
            idx=np.unravel_index(ids,(j-i,l-k))
            require(np.array_equal(xyz[i:j,k:l][idx],np.asarray(p["new"],"<f4")),"changed proposal")
            out[i:j,k:l][idx]=p["old"]
        else:
            _,arr=tool.verify(surface,p)
            out[i:j,k:l]=arr[i:j,k:l]
    a,b=(out,xyz) if undo else (xyz,out)
    require(io.identity(original,a)==ref["source"] and (undo or raw==original),"wrong parent")
    metadata=io.parse(tool.target_meta(b,original,ref))
    target=io.ascii_json(dict(metadata,review_receipt=ref))
    require(not undo or raw==target,"wrong derived identity or selection")
    # Unchanged triangles may enter the one-knot halo, so validate all seams together.
    x,v=ex.grid(a)
    y,ok=ex.grid(b)
    require(np.array_equal(v,ok),"domain changed")
    for p in patches:
        f=sweep.h.frame(x,p["box"],p["mark"])
        i,j,k,l=p["box"]
        r,c=i-f.inside[0].start,k-f.inside[1].start
        extent=y[r:r+len(f.valid),c:c+f.valid.shape[1]]
        require(not ex.checks(f.original,f.valid)(extent).any(),"bad combined geometry")
    require(io.identity(*io.planes(surface))==io.identity(raw,xyz),"source changed")
    return io.publish_local(dest,original if undo else target,out,[surface,root])


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    p=sub.add_parser("scan",help="generate local review proposals only")
    p.add_argument("surface",type=Path)
    p.add_argument("level",type=Path)
    p.add_argument("queue",type=Path,help="new directory, open index.html when the command succeeds")
    p.add_argument("--selection",type=Path,help="optional JSON map of z/y/x chunk keys to SHA-256")
    p.add_argument("--consensus",action="store_true",help="experimental three-of-four origin agreement")
    p.add_argument("--sections",action="store_true",help="embed CT locally, including read-only profiles for small empty queues")
    for action in ("apply","undo"):
        p=sub.add_parser(action,help="write a new surface after verification")
        p.add_argument("surface",type=Path)
        p.add_argument("queue",type=Path)
        p.add_argument("destination",type=Path)
        p.add_argument("--only",nargs="+",type=int,required=True,metavar="NUMBER")
    a=cli.parse_args(argv)
    if a.action=="scan":
        result=scan(a.surface,a.level,a.queue,desk.read_subset(a.selection),a.consensus,a.sections)
    else:
        result=dict(surface_sha256=merge(a.surface,a.queue,a.destination,a.only,undo=a.action=="undo"),
                    reviewed=sorted(a.only),action=a.action)
    print(io.ascii_json(result).decode("ascii"))


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,TypeError,IndexError,OSError,ArithmeticError) as exc:
        raise SystemExit("Stopped: "+str(exc)) from exc
