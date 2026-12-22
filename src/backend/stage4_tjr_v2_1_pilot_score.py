"""Re-extract, associate and independently score the declared v2.1 pilot."""
import sys

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from importlib import import_module
import os
from pathlib import Path
from statistics import mean
import subprocess
import time

from stage4_tjr_isolation import audit
from stage4_tjr_preflight import B2_RUN, digest, project_path
from stage4_tjr_protocol import write_json
from stage4_tjr_v2_1_inputs import MANIFEST
from stage4_tjr_v2_1_pilot import PLAN
from stage4_tjr_v2_1_protocol import LOG, ROOT, SIGNATURE, SPEC, acceptance, configure_isolation, invoke, load, stage

SAM = Path(os.environ.get("SAM2_PYTHON", sys.executable))
PILOT = stage(26)/"pilot"
PRED = PILOT/"associations"
SCORED = stage(27)/"pilot_scoring"
PREV_CONFIG = ROOT/"logs/20261204_stage4_tjr_bfs_v1_2a/prediction/extraction_inputs.json"


def render_models(day, out):
    import torch
    import numpy as np
    from stage4_tjr_backend import to_mps
    from stage4_tjr_losses import render

    configure_isolation()
    data = load(MANIFEST)
    scan = data["scans"][day]
    holdout = project_path(B2_RUN/f"BFS_2025-{day}"/"holdout_inputs")
    held_out = sorted(holdout.glob("*.npz"))
    if len(held_out)!=8:
        raise ValueError(f"留出输入不全：{day}")
    finish = audit([MANIFEST,*scan["views"],*held_out],out/"opened_render.json")
    try:
        checkpoint = torch.load(out/"checkpoint.pt",map_location="cpu",weights_only=True)
        params = {key:value.to("mps") for key,value in checkpoint["params"].items()}
        dest = out/"modeling_renders"
        dest.mkdir(exist_ok=False)
        with torch.no_grad():
            for name in scan["views"]:
                with np.load(name) as view:
                    h,w = view["mask"].shape
                    rgb,alpha,_ = render(params,to_mps(view["view"]),to_mps(view["intrinsics"]),w,h,"b2")
                    np.savez_compressed(dest/Path(name).name,alpha=alpha.cpu().numpy(),z_mm=rgb[...,3].cpu().numpy(),
                                        rgb=rgb[...,:3].cpu().numpy().astype(np.float16))
        monitor = load(out/"summary.json")["trace"]
        with (out/"modeling_monitor.csv").open("x",encoding="utf-8-sig",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(monitor[0]))
            writer.writeheader()
            writer.writerows(monitor)
        import_module("13_bfs_holdout").evaluate(out/"checkpoint.pt",holdout,out/"holdout_metrics.csv")
        write_json(out/"rendered.json",dict(modeling_views=len(scan["views"]),holdout_views=len(held_out)))
    finally:
        finish()


def extract(day,out):
    import cv2
    import stage4_tjr_v1_2a_extract as legacy

    cv2.setNumThreads(2)
    legacy.configure_isolation = lambda oracle: configure_isolation()
    legacy.CONFIG = PREV_CONFIG
    legacy.extract(day,out,False)


def associate(group):
    from ita_common import csv_write, NODE_FIELDS, EDGE_FIELDS, windows
    import stage4_tjr_v1_2a_associate as legacy

    configure_isolation()
    plan = load(PLAN)
    prepare = load(PREV_CONFIG)
    target = "T0" if group=="T1" else group
    records = sorted((r for r in plan["entries"] if r["group"]==target),key=lambda r:r["date"])
    if [r["date"] for r in records]!=plan["dates"]:
        raise ValueError("预测日期与小窗计划不一致")
    out = PRED/group
    out.mkdir(parents=True,exist_ok=False)
    files, extracted_hashes = [PLAN,PREV_CONFIG], {}
    for r in records:
        scan = prepare[r["date"]]
        extracted_path = Path(r["path"])/"extracted.json"
        extracted = load(extracted_path)
        paths = [extracted_path,ROOT/extracted["surface"],*[ROOT/extracted["candidate_dir"]/f"{k}.csv"
                                                          for k in ("nodes","edges","sections")]]
        files.extend([*scan["files"],*paths])
        for path in paths:
            extracted_hashes[str(path.relative_to(ROOT))] = digest(path)
    finish = audit(files,out/"opened_association.json")
    try:
        graph = dict(plant="BFS",backend="B2",scans={},dates=[])
        for row in records:
            day = row["date"]
            frozen = prepare[day]
            result = load(Path(row["path"])/"extracted.json")
            info = dict(B2=result["surface"],B2_candidates=result["candidate_dir"],
                        poses=frozen["poses"],calibration=frozen["calibration"],
                        mask_images=str(Path(frozen["masks"])/"plant_masks"),masks=frozen["masks"])
            date = f"2025-{day}"
            graph["dates"].append(date)
            graph["scans"][date] = legacy.FRAMES.scan_data(info,"B2")
        graph["alignments"] = [legacy.FRAMES.alignment(graph["scans"][a],graph["scans"][b],a,b) for a,b in windows(graph)]
        if [[a[5:],b[5:]] for a,b in windows(graph)] != plan["predeclared_windows"]:
            raise ValueError("小窗 R1/R4 日期顺序超出预注册")
        name = "R1" if group=="T0" else "R4"
        nodes, edges, history = [], [], {}
        for frame in graph["alignments"]:
            a,b = [graph["scans"][frame[k]] for k in ("date_from","date_to")]
            nr,er,_ = legacy.BAS.baseline_pair(a,b,frame,name,(None,None),history)
            nodes.extend(nr)
            edges.extend(er)
            if name=="R4":
                history = legacy.BAS.unresolved_history(a,nr)
        csv_write(out/"nodes.csv",nodes,NODE_FIELDS)
        csv_write(out/"edges.csv",edges,EDGE_FIELDS)
        write_json(out/"candidates_frozen.json",graph)
        write_json(out/"prediction_freeze.json",dict(group=group,method=name,
                   files={k:digest(out/k) for k in ("nodes.csv","edges.csv","candidates_frozen.json")},
                   extraction_files=dict(sorted(extracted_hashes.items()))))
    finally:
        finish()


def reference_paths():
    import stage4_tjr_v1_2a_score as scorer

    return [scorer.ROOTED/"nodes.csv",scorer.ROOTED/"day_edges.csv",scorer.BASE/"registration.json",
            scorer.BASE/"growth_rows.csv"]


def pilot_reference(dates):
    from ita_common import csv_read
    import numpy as np

    nodes_path,edges_path,registration,scored = reference_paths()
    coordinates = defaultdict(dict)
    stems = defaultdict(set)
    for row in csv_read(nodes_path):
        day,node = row["date"],row["node_id"]
        coordinates[day][node] = [float(row[f"{axis}_mm"]) for axis in "xyz"]
    for row in csv_read(edges_path):
        if row["contains_root"]=="0":
            stems[row["date"]].add((row["a"],row["b"]))
    truth = []
    for row in csv_read(scored):
        if row["method"]!="R0" or float(row["tau_node_mm"])!=2.5 or row["identity_eval_eligible"]!="1":
            continue
        rs, rt = [row[k].split("-") for k in ("reference_source_nodes","reference_target_nodes")]
        truth.append(dict(date_from=row["date_from"],date_to=row["date_to"],case_id=row["case_id"],
                          local_a_from=rs[0],local_b_from=rs[1],local_a_to=rt[0],local_b_to=rt[1],
                          persistent_internode_id=row["persistent_internode_id"]))
    if len(truth)!=31 or sum(row["date_to"][5:7]=="07" for row in truth)!=17:
        raise ValueError("冻结 BFS 分母无法对账")
    for r in truth:
        for suffix in ("from","to"):
            assert all(r[f"local_{k}_{suffix}"] in coordinates[r[f"date_{suffix}"]] for k in ("a","b"))
    reg = load(registration)
    fixed = {}
    for day in dates:
        info = reg[day]
        chosen = info.get("attribution_2_5_mm",{}).get("selected")
        if chosen:
            xyz = {n:row["reference_board_xyz_mm"] for n,row in sorted(chosen.items())}
        else:
            r,t = np.asarray(info["rotation"]),np.asarray(info["translation_mm"])
            xyz = {n:(r@np.asarray(x)+t).tolist() for n,x in sorted(coordinates[day].items())}
        fixed[day] = dict(info=info,stem_edges=stems[day],reference_nodes=xyz)
    return fixed,[row for row in truth if row["date_from"] in dates and row["date_to"] in dates]


def load_arm(group, declared, cfg):
    from ita_common import csv_read
    import stage4_tjr_v1_2a_score as scorer

    base = PRED/group
    manifest = load(base/"prediction_freeze.json")
    for name,sha in sorted(manifest["files"].items()):
        if digest(base/name)!=sha:
            raise ValueError(f"小窗预测 SHA-256 变化 {group} {name}")
    for name,sha in sorted(manifest["extraction_files"].items()):
        if digest(ROOT/name)!=sha:
            raise ValueError(f"小窗提取 SHA-256 变化 {group} {name}")
    graph = load(base/"candidates_frozen.json")
    fixed,truth = pilot_reference(graph["dates"])
    official,loc = scorer.map_candidates(fixed,graph,cfg["scoring"]["missing_distance_penalty_mm"])
    positive = tuple(f"2025-{d}" for d in declared["positive_window"])
    genuine = [r for r in truth if (r["date_from"],r["date_to"])==positive]
    reach = {}
    for tau in (2.5,3.5):
        reachable = []
        for row in genuine:
            visible = []
            for day,side in zip(positive,("from","to")):
                a,b = [row[f"local_{k}_{side}"] for k in ("a","b")]
                ref = official[day]
                visible.append(bool((a,b) in ref["stem_edges"] and ref["info"]["usable"] and
                                    scorer.V2.lookup(graph["scans"][day],ref["maps"][tau],a,b)))
            if all(visible):
                reachable.append(dict(case_id=row["case_id"],reference_id=row["persistent_internode_id"]))
        reach[str(tau)] = reachable
    negatives = {}
    for a,b in declared["negative_windows"]:
        pair = (f"2025-{a}",f"2025-{b}")
        negatives[f"{a}→{b}"] = {
            name:sum((r["date_from"],r["date_to"])==pair and r["status"]=="matched" for r in csv_read(base/f"{name}.csv"))
            for name in ("nodes","edges")}
    active = [r for r in loc if r["date"] in positive]
    return dict(group=group,method=manifest["method"],positive_localization_n=len(active),
                positive_localization_mm=mean(r["error_mm"] for r in active),
                pilot_localization_n=len(loc),pilot_localization_mm=mean(r["error_mm"] for r in loc),
                reference_positive_internodes=len(genuine),reachable=reach,negative_controls=negatives)


def score():
    import stage4_tjr_isolation as isolation

    allowed = reference_paths()
    isolation.FORBIDDEN = [p for p in isolation.FORBIDDEN if p not in (ROOT/"reference",ROOT/"results/20")]
    isolation.RUN_DIRS = [SCORED]
    covers = load(PLAN)
    frozen_inputs = load(PREV_CONFIG)
    files = [*allowed,PLAN,SPEC,SIGNATURE,*[p for day in covers["dates"] for p in frozen_inputs[day]["files"]]]
    for group in ("T0","T1","T2","T3","T4"):
        base = PRED/group
        manifest = load(base/"prediction_freeze.json")
        files.extend([base/"prediction_freeze.json",*[base/name for name in manifest["files"]],
                      *[ROOT/name for name in manifest["extraction_files"]]])
    finish = audit(files,SCORED/"opened_scoring.json")
    try:
        cfg = acceptance()
        arms = {g:load_arm(g,covers,cfg) for g in ("T0","T1","T2","T3","T4")}
        true,sham = arms["T3"],arms["T4"]
        ae,be = true["positive_localization_mm"],sham["positive_localization_mm"]
        r = {t:len(x) for t,x in true["reachable"].items()}
        s = {t:len(x) for t,x in sham["reachable"].items()}
        reach_non_decrease = all(r[t]>=s[t] for t in sorted(r))
        geometry = ae<=be and reach_non_decrease and (ae<be or any(r[t]>s[t] for t in sorted(r)))
        neg = {win:{k:v<=arms["T1"]["negative_controls"][win][k] for k,v in sorted(values.items())}
               for win,values in sorted(true["negative_controls"].items())}
        neg_pass = all(all(row.values()) for row in neg.values())
        passed = bool(geometry and neg_pass)
        write_json(SCORED/"pilot_acceptance.json",dict(passed=passed,geometry_pass=geometry,
                   negative_pass=neg_pass,negative_checks=neg,arms=arms,positive_window=covers["positive_window"]))
        print("小窗机制",geometry,"负控",neg_pass,"放行",passed,flush=True)
        return 0 if passed else 2
    finally:
        finish()


def post_one(row):
    out = Path(row["path"])
    for action, python, marker in (("render",None,"rendered.json"),("extract",SAM,"extracted.json")):
        if (out/marker).exists():
            continue
        result = invoke(__file__,action,row["date"],out,python=python,capture_output=True)
        path = LOG/"prediction"/f"pilot_{action}_{row['group']}_{row['date']}.log"
        path.write_text(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(f"小窗 {action} 退出 {result.returncode}：{path}")
        print(action,row["group"],row["date"],flush=True)


def watch_train(producer):
    pending = load(PLAN)["entries"]
    while pending:
        ready = [r for r in pending if (Path(r["path"])/"opened.json").is_file()
                 and (Path(r["path"])/"summary.json").is_file()]
        for row in ready:
            post_one(row)
            pending.remove(row)
        if pending:
            try:
                os.kill(producer,0)
            except ProcessLookupError as error:
                raise RuntimeError(f"小窗训练协调器结束且尚有 {len(pending)} 项未完成") from error
            time.sleep(12)


def predict_and_score(producer=None):
    if producer is not None:
        watch_train(producer)
    args = load(PLAN)
    true = {r["date"]:load(Path(r["path"])/"summary.json") for r in args["entries"] if r["group"]=="T3"}
    wrong = {r["date"]:load(Path(r["path"])/"summary.json") for r in args["entries"] if r["group"]=="T4"}
    matched = {d:all(true[d][k]==wrong[d][k] for k in ("schedule_sha256","steps","roi_gaussians","active_xday_steps"))
               for d in args["dates"]}
    if not all(matched.values()):
        raise ValueError(f"T3/T4 的样本序列或共同结构项不一致：{matched}")
    if not (PILOT/"control_schedule_audit.json").exists():
        write_json(PILOT/"control_schedule_audit.json",dict(passed=True,matched=matched))
    log = LOG/"prediction"
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(post_one,args["entries"]))
    for group in ("T0","T1","T2","T3","T4"):
        if not (PRED/group/"prediction_freeze.json").exists():
            result = invoke(__file__,"associate",group,python=SAM,capture_output=True)
            path = log/f"pilot_associate_{group}.log"
            path.write_text(result.stdout+result.stderr)
            if result.returncode:
                raise RuntimeError(f"冻结关联失败：{path}")
    SCORED.mkdir(parents=True,exist_ok=True)
    code = ("from stage4_tjr_v2_1_pilot_score import reference_paths; "
            "print(*map(str,reference_paths()),sep=chr(10))")
    env = dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH=str(ROOT/"scripts"),
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    allowed = [Path(s) for s in subprocess.check_output([str(SAM),"-B","-c",code],env=env,cwd=ROOT,text=True).splitlines()]
    from stage4_tjr_v1_2a_finish import score_profile
    result = subprocess.run(["/usr/bin/sandbox-exec","-p",score_profile(allowed,[SCORED]),str(SAM),"-B",
                             __file__,"score"],env=env,cwd=ROOT,text=True,capture_output=True)
    dest = LOG/"pilot_scoring.log"
    dest.write_text(result.stdout+result.stderr)
    print(result.stdout,flush=True)
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    for name in ("render","extract"):
        task = sub.add_parser(name)
        task.add_argument("day")
        task.add_argument("out",type=Path)
    assoc = sub.add_parser("associate")
    assoc.add_argument("group")
    sub.add_parser("score")
    run = sub.add_parser("run")
    run.add_argument("--producer",type=int)
    args = parser.parse_args()
    if args.action=="render":
        render_models(args.day,args.out)
    elif args.action=="extract":
        extract(args.day,args.out)
    elif args.action=="associate":
        associate(args.group)
    elif args.action=="score":
        raise SystemExit(score())
    else:
        raise SystemExit(predict_and_score(args.producer))
