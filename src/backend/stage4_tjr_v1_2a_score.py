"""仅评分侧读取 BFS 参考，使用共同冻结坐标与两种下游。"""

import argparse
from collections import defaultdict
from importlib import import_module
from pathlib import Path
import csv
import json

import cv2
import numpy as np

import stage4_tjr_isolation as isolation
from ita_common import csv_read,csv_write,windows
from stage4_tjr_preflight import ROOT,digest
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_2a_associate import association_paths,lookup
from stage4_tjr_v1_2a_inputs import MANIFEST,allowed,entry
from stage4_tjr_v1_2a_protocol import LOG,SPEC,SIGNATURE,acceptance,load,stage

V2=import_module("20_ita_scoring")
SOLVER=import_module("18_ita_joint_milp_v7_3")
SEQ=import_module("19_ita_multiday_recovery_v7_3")
REFS=import_module("06_07_build_v3_4_final_ledgers")
REF_LEDGER=REFS.REF/"78条身份裁决与公制资格_v3_4.csv"
ROOTED=REFS.led.ROOTED/"BFS"
REVIEWS=REFS.led.V2CONF/"155条节点人工确认.csv"
NEGATIVE_ROWS=REFS.LEDGER/"all_temporal_edge_candidates_v3_4.csv"
BASE=ROOT/"results/20/20261204_ita_bfs_full11_v7_3/B2"
STAGE3_POLICY=ROOT/"configs/stage3_v7_3_acceptance.json"
DIAGNOSTIC_DIR=stage(27)/"DEV_ORACLE_DIAGNOSTIC_ONLY"
ORACLE_INPUT=DIAGNOSTIC_DIR/"DEV_ORACLE_DIAGNOSTIC_ONLY_supervision.json"
BASE_GRAPH=ROOT/"results/16/20261204_ita_bfs_full11_v7_3/B2/candidates_frozen.json"
DENSE={("2025-07-21","10"),("2025-07-21","11")}
DROP=("2025-06-17","2025-06-20")
TAUS=(2.5,3.5)


def only_bfs_table(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as handle:
        reader=csv.reader(handle)
        header=next(reader)
        column=header.index("plant")
        return [dict(zip(header,r)) for r in reader if r[column]=="BFS"]


def reference():
    registered=load(BASE/"registration.json")
    truth=[r for r in only_bfs_table(REF_LEDGER) if r["identity_eval_eligible"]=="1"]
    assert len(truth)==31
    raw=defaultdict(dict)
    stems=defaultdict(set)
    rank={}
    for row in csv_read(ROOTED/"nodes.csv"):
        d,n=row["date"],row["node_id"]
        raw[d][n]=[float(row[k+"_mm"]) for k in "xyz"]
        rank[d,row["rank"]]=n
    for row in csv_read(ROOTED/"day_edges.csv"):
        if row["contains_root"]=="0":
            stems[row["date"]].add((row["a"],row["b"]))
    nodes=defaultdict(dict)
    for row in only_bfs_table(REVIEWS):
        if row["decision"] in ("same","unmatched"):
            a,b=row["date_from"],row["date_to"]
            nodes[a,b][row["source_node_id"]]=rank[b,row["target_node"][1:]] if row["decision"]=="same" else None
    edges=defaultdict(dict)
    for row in truth:
        edges[row["date_from"],row["date_to"]][row["local_a_from"],row["local_b_from"]]=(row["local_a_to"],row["local_b_to"])
    for row in only_bfs_table(NEGATIVE_ROWS):
        if row["reason"]=="excluded_organ_shed_or_buried":
            edges[row["date_from"],row["date_to"]].setdefault((row["a_from"],row["b_from"]),None)
    fixed={}
    for d,info in registered.items():
        chosen=info.get("attribution_2_5_mm",{}).get("selected")
        if chosen:
            xyz={n:row["reference_board_xyz_mm"] for n,row in chosen.items()}
        else:
            r,t=np.asarray(info["rotation"]),np.asarray(info["translation_mm"])
            xyz={n:(r @ np.asarray(x)+t).tolist() for n,x in raw[d].items()}
        fixed[d]=dict(info=info,stem_edges=stems[d],reference_nodes=xyz)
    return fixed,truth,nodes,edges


def map_candidates(fixed,graph,penalty):
    ref={}
    loc=[]
    for day,f in fixed.items():
        scan=graph["scans"][day]
        xyz=f["reference_nodes"]
        support=V2.multiview_pair_support(xyz,scan["nodes"],scan) if f["info"]["status"] in (
            "multiview_fallback_pass","txt_multiview_fallback_pass") else None
        qualified=f["info"]["usable"]
        maps={t:V2.daily_assignment(xyz,scan["nodes"],t,support) if qualified else {} for t in V2.TAUS}
        assignment=V2.daily_assignment(xyz,scan["nodes"],penalty,support) if qualified else {}
        for n in xyz:
            candidate,distance=assignment.get(n,("",None))
            loc.append(dict(date=day,reference_node=n,predicted_candidate=candidate,raw_error_mm=distance,
                            error_mm=penalty if distance is None else distance,
                            matched=distance is not None,registration_usable=qualified,dense=(day,n) in DENSE))
        ref[day]=dict(f,maps=maps)
    return ref,loc


def oracle_reach(graph,truth,refs):
    output=[]
    for t in TAUS:
        for row in truth:
            a,b=row["date_from"],row["date_to"]
            present=[]
            for day,side in ((a,"from"),(b,"to")):
                lo,hi=[row[f"local_{x}_{side}"] for x in ("a","b")]
                present.append(bool((lo,hi) in refs[day]["stem_edges"] and refs[day]["info"]["usable"]
                                    and V2.lookup(graph["scans"][day],refs[day]["maps"][t],lo,hi)))
            output.append(dict(date_from=a,date_to=b,case_id=row["case_id"],reference_id=row["persistent_internode_id"],
                               tau_mm=t,reachable_from=present[0],reachable_to=present[1],reachable=all(present),july=b[5:7]=="07"))
    assert sum(r["july"] for r in output if r["tau_mm"]==2.5)==17
    return output


def metrics(graph,official,bundled,truth,node_reviews,edge_reviews):
    results=[]
    all_windows=windows(graph)
    for method,(nodes,edges,tracks) in bundled.items():
        for tau in TAUS:
            reference_at_tau={d:dict(r,maps={2.5:r["maps"][tau]}) for d,r in official.items()}
            with SOLVER.v7_packing():
                merges=list(V2.merge_audit(graph,reference_at_tau,edges,2.5))
            # 各日期窗单独汇总，敏感性分析保持原匹配和持久身份，只从计分中移除指定窗。
            for label,scope in [("全部",all_windows),("不含06-17→06-20",[w for w in all_windows if w!=DROP]),
                                *[(f"{a[5:]}→{b[5:]}",[(a,b)]) for a,b in all_windows]]:
                sums=defaultdict(int)
                for a,b in scope:
                    pair_graph=dict(graph,dates=[a,b])
                    use=[r for r in merges if (r["date_from"],r["date_to"])==(a,b)]
                    data=V2.reviewed_metrics(pair_graph,reference_at_tau,nodes,edges,node_reviews,edge_reviews,tracks,merges=use)
                    for k,v in data.items():
                        sums[k]+=v
                out=dict(method=method,tau_mm=tau,scope=label,windows=len(scope),
                         id_switches=sums["identity_switches"],id_evaluable=sums["identity_switch_opportunities"],
                         false_merges=sums["false_merges"],merge_evaluable=sums["merge_evaluable"])
                for k in ("node","edge"):
                    tp,pp,np_=(sums[f"{k}_{m}"] for m in ("tp","scorable_predictions","positive"))
                    # 节间分母来自固定参考记录，而不是唯一端点键可能去重后的数。
                    if k=="edge":
                        np_=sum((r["date_from"],r["date_to"]) in scope for r in truth)
                    out.update({f"{k}_tp":tp,f"{k}_precision_n":pp,f"{k}_recall_n":np_,
                                f"{k}_f1":2*tp/(pp+np_) if pp+np_ else None})
                results.append(out)
    return results


def read_predicted(folder,frozen):
    methods=(frozen["baseline"],"ITA-Full")
    contents={}
    for method in methods:
        nodes,edges=[SEQ.by_window(csv_read(folder/f"{method}_{k}_matches.csv")) for k in ("node","edge")]
        tracked=csv_read(folder/f"{method}_tracks_nodes.csv")
        tracks={(x["date"],x["node"]):x["persistent_node_id"] for x in tracked}
        contents[method]=(defaultdict(dict,{k:SEQ.ids(v,"node") for k,v in nodes.items()}),
                          defaultdict(dict,{k:SEQ.ids(v,"edge") for k,v in edges.items()}),tracks)
    return contents


def csv_summary(path,rows):
    csv_write(path,rows)


def appearance(group,seed,oracle):
    outputs=[]
    old=ROOT/"results/13/20261203_bfs_phase2_full11_v7"
    for r in lookup(group,seed,oracle):
        d=r["date"]
        new=csv_read(Path(r["path"])/"holdout_metrics.csv")
        frozen=csv_read(old/f"BFS_2025-{d}"/"fit2600/holdout_metrics.csv")
        by_image={x["image"]:x for x in frozen}
        for row in new:
            base=by_image[row["image"]]
            outputs.append(dict(date=d,image=row["image"],psnr_db=float(row["foreground_psnr_db"]),
                                input_psnr_db=float(base["foreground_psnr_db"]),ssim=float(row["foreground_ssim"]),
                                input_ssim=float(base["foreground_ssim"])))
    return outputs


def score(group,seed,oracle,out):
    folder=association_paths(group,seed,oracle)
    frozen=load(folder/"prediction_freeze.json")
    for file,sha in frozen["files"].items():
        assert digest(folder/file)==sha
    for file,sha in frozen["extraction_files"].items():
        assert digest(ROOT/file)==sha
    fixed,truth,node_reviews,edge_reviews=reference()
    graph=load(folder/"candidates_frozen.json")
    official,loc=map_candidates(fixed,graph,acceptance()["scoring"]["missing_distance_penalty_mm"])
    reach=oracle_reach(graph,truth,official)
    values=read_predicted(folder,frozen)
    growth,negative=[],[]
    for method,(_,edges,_) in values.items():
        growth.extend(dict(method=method,**r) for r in V2.main_rows(graph["scans"],official,truth,edges,method=="ITA-Full")
                      if r["tau_node_mm"] in TAUS)
    for method,(nodes,edges,_) in values.items():
        for a,b in load(STAGE3_POLICY)["negative_controls"]:
            first,last=f"2025-{a}",f"2025-{b}"
            negative.append(dict(method=method,date_from=first,date_to=last,node_links=len(nodes[first,last]),
                                 edge_links=len(edges[first,last]),reference_n=0))
    data={"junction_localization":loc,"oracle_reachability":reach,"score_metrics":metrics(graph,official,values,truth,node_reviews,edge_reviews),
          "growth_rows":growth,"negative_controls":negative,"holdout":appearance(group,seed,oracle)}
    for k,rows in data.items():
        if oracle:
            rows=[dict(DEV_ORACLE_DIAGNOSTIC_ONLY=True,**r) for r in rows]
        csv_summary(out/f'{"DEV_ORACLE_DIAGNOSTIC_ONLY_" if oracle else ""}{k}.csv',rows)
    print(group,seed, "独立评分完成",flush=True)


def oracle_supervision():
    _,_,reviews,_=reference()
    attribution=load(BASE/"registration_attribution.json")
    observations=load(MANIFEST)["scans"]
    output={d:[] for d in observations}
    for i,((a,b),pairs) in enumerate(sorted(reviews.items())):
        if a[5:] not in observations or b[5:] not in observations:
            continue
        if [a[5:],b[5:]] not in [list(w) for w in zip(observations,list(observations)[1:])]:
            continue
        by_day=[attribution[d]["2.5"] for d in (a,b)]
        for first,last in pairs.items():
            if last is None or first not in by_day[0] or last not in by_day[1]:
                continue
            rows=[observations[d[5:]]["rows"].get(m[k][0]) for d,m,k in zip((a,b),by_day,(first,last))]
            if all(row is not None and allowed(row) for row in rows):
                for d,row in zip((a,b),rows):
                    output[d[5:]].append(entry(row,1.,"DEV_ORACLE_DIAGNOSTIC_ONLY",i))
    write_json(ORACLE_INPUT,output)



def baseline_methods(graph):
    target=BASE_GRAPH.parent.name
    prior="20261204_ita_bfs_full11_v7_3"
    files=[]
    for method,part in (("R4","17"),("ITA-Full","19")):
        paths=[ROOT/"results"/part/prior/target/f"{method}_{k}_matches.csv" for k in ("node","edge")]
        if method=="ITA-Full":
            paths.append(ROOT/"results"/part/prior/target/"tracks_nodes.csv")
        files.extend(paths)
    return files


def compare_known_metrics(graph,refs,truth,node_reviews,edge_reviews):
    r4_nodes,r4_edges,ita_nodes,ita_edges,ita_tracks=baseline_methods(graph)
    seq_pairs=[SEQ.by_window(csv_read(p)) for p in (r4_nodes,r4_edges)]
    baseline=SEQ.sequence(graph,"ITA-Pairwise",tuple(seq_pairs))
    packed={}
    for method,pairs,tracks in (("R4",seq_pairs,baseline["node_tracks"]),
                                ("ITA-Full",[SEQ.by_window(csv_read(p)) for p in (ita_nodes,ita_edges)],csv_read(ita_tracks))):
        nodes,edges=[defaultdict(dict,{w:SEQ.ids(rs,k) for w,rs in data.items()})
                     for data,k in zip(pairs,("node","edge"))]
        packed[method]=(nodes,edges,{(r["date"],r["node"]):r["persistent_node_id"] for r in tracks})
    return metrics(graph,refs,packed,truth,node_reviews,edge_reviews)


def allow_reference():
    return [REF_LEDGER,REVIEWS,ROOTED/"nodes.csv",ROOTED/"day_edges.csv",NEGATIVE_ROWS,
            BASE/"registration.json",BASE/"registration_attribution.json"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("seed",type=int)
    p.add_argument("out",type=Path)
    p.add_argument("--oracle",action="store_true")
    p.add_argument("--make-oracle-plan",action="store_true")
    p.add_argument("--baseline-check",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    # 进程沙盒已限制可读原始参考至 allow_reference() 列表。
    isolation.FORBIDDEN=[x for x in isolation.FORBIDDEN if x not in (ROOT/"reference",ROOT/"results/20")]
    isolation.RUN_DIRS=[a.out, DIAGNOSTIC_DIR] if a.make_oracle_plan else [a.out]
    allowed_files=[*map(str,allow_reference()),str(STAGE3_POLICY),str(SPEC),str(SIGNATURE)]
    if a.make_oracle_plan:
        allowed_files.append(str(MANIFEST))
    elif a.baseline_check:
        allowed_files.append(str(BASE_GRAPH))
        graph=load(BASE_GRAPH)
        allowed_files.extend(str(p) for p in baseline_methods(graph))
        for scan in graph["scans"].values():
            allowed_files.extend(str(ROOT/scan[k]) for k in ("poses","calibration"))
    else:
        folder=association_paths(a.group,a.seed,a.oracle)
        pred=load(folder/"prediction_freeze.json")
        allowed_files.extend([*[str(folder/x) for x in ["prediction_freeze.json",*pred["files"]]],
                              *[str(ROOT/k) for k in pred["extraction_files"]],
                              str(stage(26)/"run_plan.json"),str(DIAGNOSTIC_DIR/"run_plan.json")])
        for r in lookup(a.group,a.seed,a.oracle):
            allowed_files.extend([str(Path(r["path"])/"holdout_metrics.csv"),
                                  str(ROOT/"results/13/20261203_bfs_phase2_full11_v7"/f'BFS_2025-{r["date"]}'/"fit2600/holdout_metrics.csv")])
        graph=load(folder/"candidates_frozen.json")
        for s in graph["scans"].values():
            allowed_files.extend(str(ROOT/s[k]) for k in ("poses","calibration"))
    audit_file=a.out/("opened_oracle_plan.json" if a.make_oracle_plan else "opened_scoring.json")
    audit_end=isolation.audit(allowed_files,audit_file)
    try:
        if a.make_oracle_plan:
            oracle_supervision()
        elif a.baseline_check:
            fixed,truth,node_reviews,edge_reviews=reference()
            graph=load(BASE_GRAPH)
            ref,loc=map_candidates(fixed,graph,acceptance()["scoring"]["missing_distance_penalty_mm"])
            reach=oracle_reach(graph,truth,ref)
            observed=load(BASE/"registration_attribution.json")
            recorded={d:{float(t):m for t,m in maps.items()} for d,maps in observed.items()}
            comparison={d:{str(t):sorted(n for n in ref[d]["maps"][t].keys() ^ recorded[d][t].keys()) for t in TAUS} for d in ref}
            result=dict(reachable={str(t):sum(x["reachable"] for x in reach if x["tau_mm"]==t) for t in TAUS},
                        july={str(t):sum(x["reachable"] and x["july"] for x in reach if x["tau_mm"]==t) for t in TAUS},
                        unmatched_key_differences=comparison,localization_n=len(loc))
            write_json(a.out/"baseline_validation.json",result)
            csv_write(a.out/"baseline_scores.csv",compare_known_metrics(graph,ref,truth,node_reviews,edge_reviews))
            assert result["reachable"]["2.5"]==1 and all(j==0 for j in result["july"].values())
        else:
            score(a.group,a.seed,a.oracle,a.out)
    finally:
        audit_end()
        evidence=load(audit_file)
        opened=evidence["opened"]
        known={"read "+str(path.relative_to(ROOT.parent)) for path in allow_reference()}
        reference_opens={p:opened[p] for p in sorted(known & opened.keys())}
        scope_name="scoring_oracle_plan_scope.json" if a.make_oracle_plan else "scoring_reference_scope.json"
        write_json(a.out/scope_name,dict(scope="隔离诊断" if a.oracle else "独立评分",
                   explicit_reference_input_opens=reference_opens,trace_file=audit_file.name,
                   note="通用文件打开表同时记录原路径；此表报告评分侧有权限的参考输入。"))
