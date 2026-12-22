"""Assemble the presigned E8 factorial arms and run prediction-side PCC."""
import argparse
from datetime import date
from itertools import count
import json
from pathlib import Path

import stage6_v3_pcc_e7 as pcc
from stage6_closeout_execution import CACHE, CORE, FOLDS, LOG, ROOT, SAM, V3, out, read, rows, run, save, sha, table
from stage6_closeout_robustness import BASE, run_links
from stage6_closeout_t3_pcc import CANDIDATES, archived_renders, use_t3_renders


def pair_measurement(plant,method,backend,graph,links):
    predictions=[]
    for row in links:
        source,target=row["source_edge"],row["target_edge"]
        if not target:
            continue
        first,last=row["date_from"],row["date_to"]
        sides=(graph["scans"][first],graph["scans"][last])
        endpoints=[next(e for e in s["edges"] if e["id"]==edge) for s,edge in zip(sides,(source,target))]
        if any(e["type"]!="adjacent" for e in endpoints):
            continue
        days=(date.fromisoformat(last)-date.fromisoformat(first)).days
        delta=endpoints[1]["chord_mm"]-endpoints[0]["chord_mm"]
        token=f"{plant}-{backend}-{method}-{first}-{last}-{source}-{target}"
        sample=dict(sample=token,plant=plant,branch=backend,date_from=first,date_to=last,persistent_internode_id=token,
                    source_edge=source,target_edge=target,dt_days=days,delta_D_mm=delta,delta_D_mm_per_day=delta/days)
        for i,(scan,edge) in enumerate(zip(sides,endpoints),1):
            nodes={n["id"]:n for n in scan["nodes"]}
            sample[f"axis_order_{'from' if i==1 else 'to'}"]=nodes[edge["upper"]]["axis_order"]
            for role,key in (("lower","lower"),("upper","upper")):
                sample[f"{role}_t{i}_xyz_mm"]=json.dumps(nodes[edge[key]]["xyz"])
        predictions.append(sample)
    return predictions


def t3_source(plant,origin,root):
    if plant!="BFS":
        raise RuntimeError("Only BFS T3 reuse has a passed upstream gate")
    graph=read(CANDIDATES)
    receipt=root/"T3_association"
    # R1 is kept fixed across all no-ITA combinations, even on the
    # archived T3 geometry. ITA-Full is run with the v3 frozen profile.
    if receipt.exists():
        if not prediction_event("BFS", allow_failed=True) or read(receipt/"candidates_frozen.json")!=graph:
            raise ValueError("The existing BFS T3 association lacks verified provenance")
        proof=read(receipt/"association_receipt.json")
        for method in (BASE,"ITA-Full"):
            for kind in ("nodes","edges"):
                matches=rows(receipt/f"{method}_{kind}.csv")
                if sum(r["status"]=="matched" for r in matches)!=proof["matched_counts"][method][kind]:
                    raise ValueError(f"Incomplete T3 association {method} {kind}")
    else:
        run_links(graph,origin["profile"],receipt)
    return graph,{method:{key:str(receipt/f"{method}_{key}.csv") for key in ("nodes","edges")}
                  for method in (BASE,"ITA-Full")}


def daily_data(plant,graph,renders,cache):
    data={}
    for day,info in graph["scans"].items():
        sample=cache[f"{plant}_{day}"]
        home=ROOT/info["input_directory"]
        secondary=home/"secondary_axis.csv"
        render=sample["gaussian_renders"]
        if day in renders:
            render=str(renders[day][0])
        data["B2",day]=dict(surface=info["surface"],poses=info["poses"],calibration=info["calibration"],
             sections=str(home/"sections.csv"),secondary=str(secondary) if secondary.is_file() else None,
             mvs=sample["mvs"],metric=sample["metric"],renders=render)
    return data


def prediction_event(plant,*,allow_failed=False):
    prefix="E8_predict_"+plant
    for line in (LOG/"e9_events_closeout.jsonl").read_text().splitlines():
        event=json.loads(line)
        tag=event["task"]
        if tag==prefix or tag.startswith(prefix+"_retry_"):
            if (allow_failed or event["exit_code"]==0) and read(LOG/f"{tag}_isolation.json")["passed"]:
                return True
    return False


def pcc_results(folder,selected):
    output=folder/"PCC"
    audit=read(output/"pilot_input_audit.json")
    if audit["selected"]!=selected or audit["preregistration_sha256"]!=sha(pcc.CONFIG):
        raise ValueError(f"PCC endpoints or contract differ at {folder}")
    if any(sha(path)!=digest for path,digest in audit["input_sha256"].items()):
        raise ValueError(f"PCC input changed at {folder}")
    results=rows(output/"growth_differences.csv")
    expected={"endpoints_chord","independent_spline","azimuth_balanced_only","MST_sections","PCC",pcc.METHOD}
    pairs={(r["sample"],r["method"]) for r in results}
    if len(results)!=len(pairs) or pairs!={(row["sample"],method) for row in selected for method in expected}:
        raise ValueError(f"Incomplete PCC method grid at {folder}")
    return results


def predictions(plant):
    protocol=read(CORE)["E8"]
    cache=read(CACHE)["scans"]
    states={r["plant"]:r["status"] for r in rows(out(36)/"E3_prediction_status.csv")}
    source=read(ROOT/"results/35"/V3/FOLDS[plant]/"associations.json")["B2"]
    root=out(40)/plant
    root.mkdir(exist_ok=True)
    graph0=read(source["candidates"])
    avail={False:(graph0,source["methods"],{})}
    ready=states[plant]=="reused_sealed_stage4"
    if ready:
        graph,methods=t3_source(plant,source,root)
        avail[True]=(graph,methods,archived_renders(graph,cache))
    elif states[plant] not in ("blocked_g4b","blocked_no_active_high_support_window"):
        raise RuntimeError(f"Unexpected E3 status for {plant}: {states[plant]}")
    arms=[]
    for combo in protocol["combinations"]:
        method="ITA-Full" if combo["ITA"] else protocol["base_method_without_ITA"]
        variant=dict(combo,plant=plant,method=method,geometry="T3" if combo["TJR"] else "T0",
                     measurement="PCC_delta_S" if combo["PCC"] else "chord_delta_D")
        if combo["TJR"] and not ready:
            arms.append(dict(variant,actual_executed=False,blocking_reason=states[plant]))
            continue
        graph,methods,renders=avail[combo["TJR"]]
        data=daily_data(plant,graph,renders,cache)
        scope=methods[method]
        selected=pair_measurement(plant,method,"B2",graph,rows(Path(scope["edges"])))
        folder=root/combo["id"]
        folder.mkdir(exist_ok=True)
        endpoints=folder/"selected_endpoints.csv"
        if endpoints.exists():
            if not prediction_event(plant,allow_failed=True) or rows(endpoints)!=[
                {key:str(value) for key,value in row.items()} for row in selected
            ]:
                raise ValueError(f"Existing E8 endpoints differ at {folder}")
        else:
            table(endpoints,selected,fields=("sample","date_from","date_to","source_edge","target_edge"))
        pcc_count=0
        if combo["PCC"]:
            output=folder/"PCC"
            if (output/"growth_differences.csv").is_file() and (output/"pilot_input_audit.json").is_file():
                pcc_result=pcc_results(folder,selected)
            else:
                if output.exists():
                    archive=next(folder/f"PCC_interrupted_{i:02d}" for i in count(1)
                                 if not (folder/f"PCC_interrupted_{i:02d}").exists())
                    output.rename(archive)
                with use_t3_renders(renders):
                    pcc.measure(selected,data,{"B2":graph},{},output,"closeout E8 prediction endpoints only")
                pcc_result=pcc_results(folder,selected)
            pcc_count=sum(r["method"]=="PCC" and r["status"]=="full" for r in pcc_result)
        arms.append(dict(variant,actual_executed=True,blocking_reason="",endpoint_pairs=len(selected),
                         pcc_predictable=pcc_count,prediction_dir=str(folder),node_matches=scope["nodes"],
                         edge_matches=scope["edges"]))
        print(plant,combo["id"],method,"endpoint pairs",len(selected),"PCC full",pcc_count,flush=True)
    save(root/"prediction_grid.json",dict(plant=plant,status="complete",arms=arms))


def main():
    out(40).mkdir(parents=True,exist_ok=True)
    for plant in FOLDS:
        prefix="E8_predict_"+plant
        grid_path=out(40)/plant/"prediction_grid.json"
        if grid_path.is_file() and prediction_event(plant):
            arms=read(grid_path)["arms"]
            if len(arms)!=8 or {r["id"] for r in arms}!={f"M{i}" for i in range(8)}:
                raise ValueError(f"Incomplete prior E8 grid for {plant}")
            for arm in arms:
                if arm["actual_executed"]:
                    folder=Path(arm["prediction_dir"])
                    for file in (folder/"selected_endpoints.csv",Path(arm["node_matches"]),Path(arm["edge_matches"])):
                        if not file.is_file() or not file.stat().st_size:
                            raise ValueError(f"Missing E8 evidence: {file}")
                    if arm["PCC"]:
                        selected=read(folder/"PCC/pilot_input_audit.json")["selected"]
                        if rows(folder/"selected_endpoints.csv")!=[
                            {key:str(value) for key,value in row.items()} for row in selected
                        ]:
                            raise ValueError(f"Existing E8 endpoints differ at {folder}")
                        pcc_results(folder,selected)
            print("Reused verified E8 grid",plant,flush=True)
            continue
        tag=prefix
        for retry in count(1):
            if not (LOG/f"{tag}.log").exists():
                break
            tag=f"{prefix}_retry_{retry:02d}"
        run(tag,SAM,Path(__file__).name,"worker",plant,write=(out(40)/plant,))
    grid=[arm for plant in FOLDS for arm in read(out(40)/plant/"prediction_grid.json")["arms"]]
    if len(grid)!=24:
        raise RuntimeError("E8 factorial grid is incomplete")
    table(out(40)/"module_combinations_prediction_index.csv",grid)
    save(out(40)/"prediction_complete.json",dict(status="complete",arms=24,active=sum(r["actual_executed"] for r in grid)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","worker"))
    p.add_argument("plant",nargs="?",choices=FOLDS)
    args=p.parse_args()
    main() if args.action=="run" else predictions(args.plant)
