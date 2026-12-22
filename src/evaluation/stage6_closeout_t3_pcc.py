"""Route archived T3 renders into PCC within the closeout workers."""
from contextlib import contextmanager

import numpy as np

import stage6_v3_pcc_e7 as pcc
from stage6_closeout_execution import ROOT, out, read, sha

ARCHIVE=ROOT/"results/26/20261206_stage4_tjr_bfs_v2_6_g4c_fix"
T3=ARCHIVE/"prediction/T3/792"
CANDIDATES=ARCHIVE/"associations/admitted/T3/792/candidates_frozen.json"


def archived_renders(graph,cache):
    intake=read(out(36)/"BFS_archive_intake.json")
    plan=ARCHIVE/"run_plan.json"
    if sha(plan)!=intake["run_plan_sha256"]:
        raise ValueError("The archived T3 run plan changed")
    frozen=intake["archived_prediction_files"]
    if sha(CANDIDATES)!=frozen[str(CANDIDATES.relative_to(ROOT))] or graph!=read(CANDIDATES):
        raise ValueError("The BFS T3 candidate graph differs from the frozen intake")
    plans={"2025-"+r["date"]:r for r in read(plan)["entries"] if r["group"]=="T3" and r["seed"]==792}
    renders={}
    for day,scan in graph["scans"].items():
        item=plans[day]
        if item.get("frozen"):
            continue
        path=(ROOT/item["path"]/"modeling_renders").resolve(strict=True)
        if path!=T3/f"BFS_{day}"/"modeling_renders":
            raise ValueError(f"Unexpected T3 render directory for {day}: {path}")
        expected={r["image"]+".npz" for r in read(scan["poses"])["images"] if r["split"]=="modeling"}
        files=tuple(sorted(path.glob("*.npz")))
        metric=ROOT/cache[f"BFS_{day}"]["metric"]
        training={f.name for f in (metric/"training_views").glob("*.npz")}
        if not files or {f.name for f in files}!=expected or not expected<=training:
            raise ValueError(f"T3 render, training and modeling views disagree for {day}")
        for file in files:
            key=str(file.relative_to(ROOT))
            if file.resolve()!=file or frozen.get(key)!=sha(file):
                raise ValueError(f"T3 render differs from frozen intake: {key}")
        renders[day]=path,files
    return renders


def t3_support(cloud,day,crops,hashes,files):
    """Replay the frozen v3 B2 support calculation on signed T3 renders."""
    summary=(ROOT/cloud["surface"]).with_name("surface_summary.json")
    metric=ROOT/cloud["metric"]
    initial=metric/"initialization.npz"
    alpha=read(summary)["min_alpha"]
    for source in (summary,initial):
        hashes[str(source.relative_to(ROOT))]=sha(source)
    with np.load(initial) as data:
        origin=data["center_mm"]
    points=np.concatenate([values[1] for values in crops.values()])-origin
    support=np.zeros((len(files),len(points)),dtype=bool)
    camera=np.empty((len(files),3))
    for i,render in enumerate(files):
        training=metric/"training_views"/render.name
        for source in (training,render):
            hashes[str(source.relative_to(ROOT))]=sha(source)
        with np.load(training) as data:
            view=data["view"]
        camera[i]=-view[:3,:3].T@view[:3,3]+origin
        support[i]=pcc.project(points,np.zeros(3),training,render,alpha)[0]
    start=0
    for sample,(axis,roi,_,_) in crops.items():
        size=len(roi)
        bits=np.zeros(size,dtype=np.uint16)
        for i,position in enumerate(camera):
            bits[support[i,start:start+size]] |= pcc.azimuth_bit(position-axis.points.mean(axis=0))
        start+=size
        yield sample,bits,dict(sample=sample,date=day,provenance="frozen_B2_alpha_mask_depth_replay",
                              mapped_modeling_views=len(files),unmapped_crop_view_ids=[])


@contextmanager
def use_t3_renders(renders):
    original=pcc.b2_support

    def scoped(daily,day,crops,hashes):
        if day not in renders:
            return original(daily,day,crops,hashes)
        path,files=renders[day]
        cloud=daily["B2",day]
        if (ROOT/cloud["renders"]).resolve(strict=True)!=path:
            raise ValueError(f"PCC received the wrong T3 render directory for {day}")
        return t3_support(cloud,day,crops,hashes,files)

    pcc.b2_support=scoped
    try:
        yield
    finally:
        pcc.b2_support=original
