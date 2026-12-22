"""Build natural-support, occlusion and true-calendar-gap E4 predictions."""
from collections import defaultdict
from copy import deepcopy
from datetime import date
from hashlib import sha256
from importlib import import_module, reload
from pathlib import Path
import sys

import numpy as np

from stage6_closeout_execution import CACHE, CORE, FOLDS, ROOT, SAM, V3, out, read, rows, run, save, sha, table
from stage6_v2_ita_prediction import bind

ALIGN=import_module("16_ita_alignment_and_candidates_v7_3")
RULE=import_module("17_ita_baselines")
JOINT=import_module("18_ita_joint_milp_v7_3")
SEQUENCE=import_module("19_ita_multiday_recovery_v7_3")
COMMON=import_module("ita_common")
BASE="R1"


def seed_for(*parts):
    return int.from_bytes(sha256("|".join(map(str,parts)).encode()).digest()[:8],"big")


def calendar(first,last):
    return (date.fromisoformat(last)-date.fromisoformat(first)).days


def stratum(r):
    numerator,denominator=[r.get(key) for key in ("modeling_mask_hits","modeling_views")]
    if numerator in ("",None):
        numerator=r.get("effective_modeling_views")
    if numerator in ("",None) or not denominator or float(denominator)<=0:
        return None,"unavailable"
    score=max(0.,min(1.,float(numerator)/float(denominator)))
    return score,("low" if score<1/3 else "mid" if score<2/3 else "high")


def natural(plant,arm,graph,cache):
    selections=[]
    for day,actual in graph["scans"].items():
        path=ROOT/cache[f"{plant}_{day}"][arm+"_candidates"]/"nodes.csv"
        observed={r["node"]:r for r in rows(path)}
        for node in actual["nodes"]:
            score,label=stratum(observed[node["id"]])
            selections.append(dict(plant=plant,backend=arm,date=day,node=node["id"],support=score,stratum=label))
    return selections


def select_hide(plant,arm,scan,day,kind,rate,seed):
    nodes=scan["nodes"]
    count=min(len(nodes),int(np.floor(len(nodes)*rate+.5)))
    if not count:
        return set()
    rng=np.random.default_rng(seed_for(plant,arm,day,kind,seed))
    if kind=="random":
        return {nodes[i]["id"] for i in rng.permutation(len(nodes))[:count]}
    center=rng.uniform(0.,360.)
    cloud=np.asarray([n["xyz"][:2] for n in nodes])
    xy=cloud-np.median(cloud,axis=0)
    tips=np.degrees(np.arctan2(xy[:,1],xy[:,0]))
    azimuth=np.asarray([n["azimuth"] if n["azimuth"] is not None else tips[i] for i,n in enumerate(nodes)])
    distance=np.abs((azimuth-center+180.)%360.-180.)
    return {nodes[i]["id"] for i in np.argsort(distance,kind="stable")[:count]}


def remove_nodes(scan,hidden):
    x=deepcopy(scan)
    if not hidden:
        return x
    old={node["id"]:node["parent_node"] for node in x["nodes"]}
    x["nodes"]=[node for node in x["nodes"] if node["id"] not in hidden]
    for node in x["nodes"]:
        parent=node["parent_node"]
        while parent in hidden:
            parent=old[parent]
        node["parent_node"]=parent
    visible={n["id"] for n in x["nodes"]}
    x["edges"]=[edge for edge in x["edges"] if edge["type"]=="adjacent" and {edge["lower"],edge["upper"]}<=visible]
    return ALIGN.with_bypass_candidates(x)


def run_links(graph,profile,folder,gap=None):
    folder.mkdir(parents=True)
    save(folder/"candidates_frozen.json",graph)
    reload(JOINT)
    bind(JOINT,profile)
    output={BASE:dict(nodes=[],edges=[])}
    pair={"nodes":[],"edges":[]}
    for f in graph["alignments"]:
        a,b=(graph["scans"][f[key]] for key in ("date_from","date_to"))
        n,e,_=RULE.baseline_pair(a,b,f,BASE,(),{})
        output[BASE]["nodes"].extend(n)
        output[BASE]["edges"].extend(e)
        n,e,_=JOINT.joint(a,b,f)
        pair["nodes"].extend(n)
        pair["edges"].extend(e)
    full=SEQUENCE.sequence(graph,"ITA-Full",tuple(SEQUENCE.by_window(pair[k]) for k in ("nodes","edges")),
                          whole_scan_gap=gap is not None)
    output["ITA-Full"]=full
    for name,values in output.items():
        for kind,field in (("nodes",COMMON.NODE_FIELDS),("edges",COMMON.EDGE_FIELDS)):
            table(folder/f"{name}_{kind}.csv",values[kind],field)
    if full.get("node_tracks"):
        table(folder/"ITA-Full_node_tracks.csv",full["node_tracks"])
    if full.get("edge_tracks"):
        table(folder/"ITA-Full_edge_tracks.csv",full["edge_tracks"])
    save(folder/"association_receipt.json",dict(profile=profile,baseline=BASE,whole_scan_skip=gap,
         matched_counts={name:{k:sum(r["status"]=="matched" for r in values[k]) for k in ("nodes","edges")}
                         for name,values in output.items()}))


def worker():
    spec=read(CORE)["E4_occlusion"]
    cache=read(CACHE)["scans"]
    dest=out(39)
    obs,natural_dates,occlusion,skips=[],[],[],[]
    for plant,fold in FOLDS.items():
        source=read(ROOT/"results/35"/V3/fold/"associations.json")
        planned_dates=sorted(k.split("_",1)[1] for k,r in cache.items()
                             if k.startswith(plant+"_") and r["status"]!="rgb_missing")
        for arm,incoming in source.items():
            graph=read(incoming["candidates"])
            obs.extend(natural(plant,arm,graph,cache))
            natural_dates.extend(dict(plant=plant,backend=arm,date_from=f["date_from"],date_to=f["date_to"],
                delta_t_days=calendar(f["date_from"],f["date_to"]),source_manifest=str(
                (ROOT/"results/35"/V3/fold/"associations.json").relative_to(ROOT))) for f in graph["alignments"])
            for rate in spec["levels"]:
                for kind in spec["disturbance"]:
                    for seed in spec["seeds"]:
                        label=f"{plant}_{arm}_{kind}_{int(100*rate):02}_{seed}"
                        target=dest/"occlusion"/label
                        altered=deepcopy(graph)
                        removed={}
                        for day,scan in graph["scans"].items():
                            mask=select_hide(plant,arm,scan,day,kind,rate,seed)
                            altered["scans"][day]=remove_nodes(scan,mask)
                            removed[day]=sorted(mask)
                        if rate:
                            altered["alignments"]=[ALIGN.alignment(altered["scans"][a],altered["scans"][b],a,b)
                                                   for a,b in zip(graph["dates"],graph["dates"][1:])]
                        run_links(altered,incoming["profile"],target)
                        save(target/"occlusion_mask.json",dict(seed=seed,policy=kind,requested_rate=rate,hidden=removed))
                        occlusion.append(dict(plant=plant,backend=arm,seed=seed,rate=rate,disturbance=kind,
                             prediction_dir=str(target),removed=sum(len(v) for v in removed.values()),
                             total_nodes=sum(len(v["nodes"]) for v in graph["scans"].values())))
                        print("occlusion",label,flush=True)
            for a,middle,b in zip(planned_dates,planned_dates[1:],planned_dates[2:]):
                if not {a,middle,b}<=set(graph["dates"]):
                    continue
                target=dest/"gap"/f"{plant}_{arm}_{a}_{b}"
                scans={d:graph["scans"][d] for d in (a,b)}
                gap=dict(plant=plant,backend=arm,date_from=a,middle=middle,date_to=b,
                         delta_t_days=calendar(a,b),prediction_dir=str(target))
                restricted=dict(plant=plant,backend=arm,dates=[a,b],scans=scans,alignments=[
                    ALIGN.alignment(scans[a],scans[b],a,b,gap_relocation=True)])
                run_links(restricted,incoming["profile"],target,gap)
                skips.append(gap)
                print("gap",plant,arm,a,middle,b,gap["delta_t_days"],flush=True)
    table(dest/"natural_visibility_prediction_strata.csv",obs)
    table(dest/"adjacent_prediction_windows.csv",natural_dates)
    table(dest/"occlusion_prediction_index.csv",occlusion)
    table(dest/"skip_prediction_index.csv",skips)
    save(dest/"prediction_complete.json",dict(status="complete",visibility_rows=len(obs),occlusion_runs=len(occlusion),skip_windows=len(skips)))


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:
        worker()
    else:
        out(39).mkdir(parents=True)
        run("E4_occlusion_and_gap",SAM,Path(__file__).name,"worker",write=(out(39),))
