"""Run the selected ITA profile and the explicitly requested baseline roster."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from stage6_v2_ita_prediction import MODULES, bind
from stage6_v3_execution import LOG,ROOT,digest,job,read,save
from stage6_v3_junction_candidates import PROFILES


BASELINES=("R0","R1","R2","R3","R4","GrowSplat-Reg","TrackPlant3D-Adapt")
METHODS=(*BASELINES,"ITA-Node","ITA-Joint","ITA-Temporal","ITA-Full")


def node_only(common, solver, baselines, a, b, frame):
    first,last=frame["date_from"],frame["date_to"]
    left,right=([n["id"] for n in scan["nodes"]] for scan in (a,b))
    fa,fb=(solver.attachment_features(scan)[0] for scan in (a,b))
    cost,reject,_,_=solver.attachment_cost(a,b,frame,fa,fb)
    valid=frame["ita_mode"]!="uncertain_fallback" and frame["ita_alignment"]["converged"]
    raw=common.assignment(cost-reject,0.) if valid else []
    selected,reasons=baselines.reject_crossings(raw,left,right,cost-reject,common.ancestors(a),common.ancestors(b))
    if not valid:
        cost=np.full_like(cost,np.inf)
        reasons={i:"abstain_unconverged" for i in range(len(left))}
    nodes=common.pair_rows(first,last,left,right,cost,selected,"node",reject,reasons)
    edges=baselines.derived_edges(a,b,first,last,nodes)
    common.validate_pairs(a,b,nodes,edges)
    return nodes,edges


def worker(manifest, work, backend, profile, tuning):
    spec=read(manifest)
    common=import_module("ita_common")
    common.RESULTS=work
    stage16,baselines,solver,sequence=(import_module(name) for name in MODULES)
    bind(solver,profile)
    argv=[__file__,"--batch","prediction","--backend",backend,"--plant",spec["plant"],
          "--year",str(spec["year"]),"--dates",*sorted(spec["scan_inputs"]),"--scan-manifest",str(manifest)]
    for stage in (stage16,solver,sequence) if tuning else (stage16,baselines,solver,sequence):
        sys.argv=argv
        stage.main()
    if tuning:
        return
    base=lambda stage:work/str(stage)/"prediction"/backend
    frozen=common.load(base(16)/"candidates_frozen.json")
    node_rows,edge_rows=[],[]
    for frame in frozen["alignments"]:
        a,b=(frozen["scans"][frame[k]] for k in ("date_from","date_to"))
        n,e=node_only(common,solver,baselines,a,b,frame)
        node_rows.extend(n)
        edge_rows.extend(e)
    common.csv_write(base(17)/"ITA-Node_node_matches.csv",node_rows,common.NODE_FIELDS)
    common.csv_write(base(17)/"ITA-Node_edge_matches.csv",edge_rows,common.EDGE_FIELDS)
    # Put all association arms, including the three versioned ITA outputs, under
    # one test manifest and write the measurement on the predictions only.
    methods={}
    for method in METHODS:
        suffix="ITA-Pairwise" if method=="ITA-Joint" else method
        folder=base(19 if method in ("ITA-Joint","ITA-Temporal","ITA-Full") else 17)
        paths={k:str(folder/f"{suffix}_{stem}_matches.csv") for k,stem in (("nodes","node"),("edges","edge"))}
        if folder==base(19):
            paths["tracks"]=str(folder/("tracks_nodes.csv" if method=="ITA-Full" else f"{suffix}_tracks_nodes.csv"))
        methods[method]=paths
    values=[]
    for method,paths in methods.items():
        for row in common.csv_read(paths["edges"]):
            source,target=[{e["id"]:e for e in frozen["scans"][row[k]]["edges"]} for k in ("date_from","date_to")]
            before=source[row["source_edge"]]["chord_mm"]
            upper=target.get(row["target_edge"],{})
            after=upper.get("chord_mm")
            values.append(dict(method=method,date_from=row["date_from"],date_to=row["date_to"],
                               source_edge=row["source_edge"],target_edge=row["target_edge"],status=row["status"],
                               chord_from_mm=before,chord_to_mm=after,delta_L_mm=after-before if after is not None else None))
    common.csv_write(work/"predicted_delta_L.csv",values,
                     ["method","date_from","date_to","source_edge","target_edge","status","chord_from_mm","chord_to_mm","delta_L_mm"])
    save(work/"methods.json",dict(plant=spec["plant"],backend=backend,profile=profile,
        candidates=str(base(16)/"candidates_frozen.json"),methods=methods,
        ITA_Full_internodes=str(base(19)/"tracks_internodes.csv")),seal=True)


def predict(plant, scans, folder, backend, profile, name, runtime, *, tuning=False, allowed_policy=None):
    from stage6_v3_execution import SAM,timed
    folder.mkdir(parents=True)
    scope={}
    for date,row in sorted(scans.items()):
        if not row.get("B2_qualified") or not row.get(backend+"_candidates"):
            continue
        src=dict(row,mask_images=str(ROOT/row["masks"]/"plant_masks"))
        if profile in ("conservative","recall"):
            target=folder/"candidates"/date
            target.parent.mkdir(exist_ok=True)
            args=[ROOT/row[k] for k in (backend,"poses","calibration","masks","ridge_cache",backend+"_v76")]
            if allowed_policy is None:
                job(f"{name}_{date}_14",SAM,"stage6_v3_junction_candidates.py",(*args,target,"--profile",profile),writes=[folder])
            else:
                command=[SAM,"-B",ROOT/"scripts/stage6_v3_junction_candidates.py",*args,target,"--profile",profile]
                if timed(f"{name}_{date}_14",command,sandbox=allowed_policy):
                    raise RuntimeError(f"{name}/{date} profile candidates failed")
            src[backend+"_candidates"]=str(target)
        scope[date.removeprefix("2025-")]=src
    if not scope:
        raise RuntimeError(f"Empty prediction scope: {plant}/{backend}")
    manifest=folder/"inputs.json"
    save(manifest,dict(plant=plant,year=2025,scan_inputs=scope),seal=True)
    work=folder/"tree"
    args=[manifest,work,backend,profile,*(["--tuning"] if tuning else [])]
    if allowed_policy is None:
        job(name,runtime,Path(__file__).name,args,writes=[folder])
    elif timed(name,[runtime,"-B",__file__,*args],sandbox=allowed_policy,input_scope=f"{len(scope)} {backend} dates"):
        raise RuntimeError(f"{name} association failed")
    if not tuning:
        return read(work/"methods.json")
    base=work/"19/prediction"/backend
    paths=dict(candidates=str(work/"16/prediction"/backend/"candidates_frozen.json"),
               node=str(base/"ITA-Full_node_matches.csv"),edge=str(base/"ITA-Full_edge_matches.csv"),
               tracks=str(base/"tracks_nodes.csv"))
    return dict(paths,sha256={p:digest(p) for p in paths.values()})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("work",type=Path)
    cli.add_argument("backend",choices=("B1","B2"))
    cli.add_argument("profile",choices=PROFILES)
    cli.add_argument("--tuning",action="store_true")
    args=cli.parse_args()
    worker(args.manifest,args.work,args.backend,args.profile,args.tuning)
