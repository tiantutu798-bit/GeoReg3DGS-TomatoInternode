"""建立 BFS 全期训练白名单、同日交汇与同窗负控。"""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from stage4_tjr_preflight import ROOT,project_path,digest
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_protocol import V1_INPUTS,V1_OBSERVATIONS,V1_ROI,V1_FREEZE
from stage4_tjr_v1_2a_protocol import LOG,SPEC,SIGNATURE,acceptance,load,stage

MANIFEST=LOG/"prediction"/"training_inputs.json"


def allowed(row):
    return not (set(row["blocked"])-{"ITA_LINK_MISSING_OR_LOW_MARGIN","LOW_ID_CONFIDENCE"}) and len(row["competition"])>=2


def entry(row,margin,route,window,quality=None,visible_count=None):
    return dict(node=row["node"],margin=margin,route=route,window=window,
                quality=row["candidate_quality"] if quality is None else quality,
                visible_count=row["visible_views"] if visible_count is None else visible_count)


def strata(rows):
    ranks={r["node"]:i for i,r in enumerate(sorted(rows,key=lambda r:(r["candidate_quality"],r["node"])))}
    result={}
    for r in rows:
        n,d,v=len(r["competition"]),r["nearest_mm"],r["visible_views"]
        result[r["node"]]=(0 if n==2 else 1 if n<=4 else 2,0 if d<3 else 1 if d<6 else 2,
                           int(v>5),min(2,3*ranks[r["node"]]//len(rows)))
    return result


def control(originals,pool,key,day,scores):
    bins=strata(pool)
    compounds=defaultdict(list)
    for row,margin in originals:
        compounds[bins[row["node"]]].append((row,margin))
    result=[]
    for label, items in sorted(compounds.items()):
        rng=np.random.default_rng([scores,key,2025,int(day.replace("-","")),*label])
        candidates=[r for r in pool if bins[r["node"]]==label]
        order=rng.permutation(len(candidates))
        ordered=[candidates[i] for i in order]
        matched={}
        def augment(i,seen):
            for r in ordered:
                node=r["node"]
                if node==items[i][0]["node"] or node in seen:
                    continue
                seen.add(node)
                if node not in matched or augment(matched[node],seen):
                    matched[node]=i
                    return True
            return False
        if all(augment(i,set()) for i in range(len(items))):
            by_index={i:node for node,i in matched.items()}
            substitute={r["node"]:r for r in ordered}
            result.extend(entry(substitute[by_index[i]],m,"permuted",key,r["candidate_quality"],r["visible_views"])
                          for i,(r,m) in enumerate(items))
        else:
            # 无可行置换时以固定当日排序匹配同一难度层，保留权重及监督条数。
            fallback=sorted(candidates,key=lambda r:(-r["candidate_quality"],r["node"]))
            result.extend(entry(candidate,m,"screened_identity_same_day",key,source["candidate_quality"],source["visible_views"])
                          for candidate,(source,m) in zip(fallback,items))
    return result


def make_plans(by_day,spec,edges):
    qualifying={}
    for idx,(first,last) in enumerate(zip(spec["dates"],spec["dates"][1:])):
        pairs=[]
        for e in edges:
            if (e["date_from"],e["date_to"],e["status"])!=(f"2025-{first}",f"2025-{last}","matched"):
                continue
            margin=float(e["margin"])
            a,b=by_day[first][e["source_node"]],by_day[last][e["target_node"]]
            if margin>=spec["identity"]["confidence_min"] and a["persistent_id"]==b["persistent_id"] and allowed(a) and allowed(b):
                pairs.append((a,b,margin))
        qualifying[idx]=(first,last,pairs)
    all_plans={}
    by_seed_windows={}
    for seed in spec["seeds"]:
        plan={d:dict(T2=[entry(r,1.,"single_day",None) for r in by_day[d].values() if allowed(r)],T3=[],T4=[]) for d in by_day}
        per_window=[]
        for idx,(first,last,pairs) in qualifying.items():
            for side,day in enumerate((first,last)):
                existing=[(p[side],p[-1]) for p in pairs]
                chosen=[entry(r,m,"ita_margin",idx) for r,m in existing]
                shuffled=control(existing,[r for r in by_day[day].values() if allowed(r)],idx,day,seed)
                plan[day]["T3"].extend(chosen)
                plan[day]["T4"].extend(shuffled)
                per_window.extend(dict(seed=seed,first=first,last=last,date=day,group=group,**item)
                                  for group,entries in (("T3",chosen),("T4",shuffled)) for item in entries)
        all_plans[str(seed)]=plan
        by_seed_windows[str(seed)]=per_window
    return all_plans,by_seed_windows


def prepare():
    cfg=acceptance()
    if not load(stage(25)/"gradient_evidence.json")["test_passed"]:
        raise ValueError("硬门禁未通过，禁止启动第26项")
    spec=load(V1_INPUTS)
    scans=spec["scans"]
    days=cfg["dates"]
    obs=load(V1_OBSERVATIONS)["dates"]
    roi={r["date"]:r for r in load(V1_ROI)}
    contracts={r["date"]:r for r in load(V1_FREEZE)["checkpoints"]}
    with Path(spec["identity"]["matches"]).open(encoding="utf-8-sig",newline="") as f:
        edges=list(csv.DictReader(f))
    by_day={d:{r["node"]:r for r in obs[d]} for d in days}
    plans,windows=make_plans(by_day,cfg,edges)
    allowed_files=[str(SPEC),str(SIGNATURE)]
    manifest_scans={}
    for d in days:
        data=scans[d]
        cp=project_path(data["checkpoint"]).resolve()
        assert digest(cp)==contracts[d]["sha256"]
        views=[str(project_path(p).resolve()) for p in data["views"]]
        hold=project_path(ROOT/"results/13/20261203_bfs_phase2_full11_v7"/f"BFS_2025-{d}"/"holdout_inputs")
        hold_files=[str(project_path(p).resolve()) for p in sorted(hold.glob("*.npz"))]
        assert len(hold_files)==8
        out=dict(checkpoint=str(cp),checkpoint_sha256=contracts[d]["sha256"],views=views,holdout=hold_files,
                 roi_indices=roi[d]["roi_indices"],rows=by_day[d],
                 roi_centers=[by_day[d][n]["xyz_mm"] for n in roi[d]["roi_prediction_nodes"]])
        manifest_scans[d]=out
        allowed_files.extend([str(cp),*views,*hold_files])
    write_json(MANIFEST,dict(scans=manifest_scans,plans=plans,files=sorted(set(allowed_files))))
    write_json(stage(26)/"window_supervision.json",windows)
    print({d:{k:len(v) for k,v in plans["792"][d].items()} for d in days},flush=True)


if __name__=="__main__":
    prepare()
