"""Recompute the seven locked traces and four independent stage-seven v2 traces."""
from pathlib import Path
from zipfile import ZipFile
import math

import numpy as np

from stage5_pcc_v4_centerline import endpoint_band, native_spacing, section_profile, spans, station_grid
from stage5_pcc_v4_treeqsm_adapter import read_chain
from stage7_e5a_wur import segment_path, skeleton
from stage7_traceability import are_same, entry, find, pgt_case, pheno_cases, wur_case
from stage7_execution import PHENO_RUN
from stage7_v2_execution import FROZEN, PHENO, PROTOCOL, ROOT, V1, WUR, now, out, put, read, ref, rows, sha, verify_seal
from stage7_v2_geometry import laser_input, scaled
from stage7_v2_statistics import A, B, S, column_table, write_md


def by_keys(r, keys):
    return tuple(r[k] for k in keys)


def prior_cases():
    cases=[]
    pgt_case("BFS_success","fold_3","ITA-Full","B1",lambda r:
        r["tier"]=="metric_chord" and r["case_id"]=="CASE-01" and r["correct_measurable"]=="True",cases)
    pgt_case("BFS_cross_date_identity_error","fold_3","R0","B1",lambda r:
        r["tier"]=="identity" and r["case_id"]=="CASE-01" and r["failure_code"]=="identity_mismatch_or_bridging",cases)
    pgt_case("CH_candidate_background","fold_1","ITA-Full","B2",lambda r:
        r["tier"]=="identity" and r["case_id"]=="CASE-27" and r["failure_code"]=="endpoint_unattributed",cases)
    pgt_case("BBH_laser_extent","fold_2","ITA-Full","B2",lambda r:
        r["tier"]=="identity" and r["case_id"]=="CASE-21" and r["failure_code"]=="pose_fail",cases)
    wur_case(cases)
    pheno_cases(cases)
    old = read(out(46, V1) / "end_to_end_traceability_audit.json")
    if not old["passed"] or old["cases"] != cases:
        raise RuntimeError("Seven v1 archived audit cases differ from recomputation")
    return cases


def wur_cases(cases):
    home = out(41) / "predictions"
    pred = home / "e5a_predictions.csv"
    clean = out(41,V1) / "geometry_input"
    sealed_path, seal = verify_seal("e5a")
    spec = read(PROTOCOL)["E5a"]
    base = read(FROZEN)
    for target, core, evaluated in (("PC_PCC_SingleDate","PCC","rejected"),
                                    ("PC_TreeQSM_Stem","TreeQSM","full")):
        pr, pr_line = find(pred,lambda r:r["method"]==target and r["status"]==evaluated)
        keys = ("plant_id","node_id","lower_node_id")
        plant,node,lower = by_keys(pr,keys)
        match = lambda r:by_keys(r,keys)==(plant,node,lower) and r["method"]==target
        detail, detail_line = find(A/"e5a_wur_per_method_long.csv", match)
        source, source_line = find(ref(41)/"wur_eligibility_and_manual_lengths.csv",
                                   lambda r:r["plant_id"]==plant and r["node_id"]==node)
        bed = clean / f"{plant}.json"
        surf = clean / f"{plant}.npy"
        data = read(bed)
        case_id = "_".join((plant,lower,node))
        fit = home/"fit_receipts"/f"{case_id}.json"
        recorded = read(fit)["fits"][core]
        path = segment_path(data["nodes"], lower, node)
        with ZipFile(WUR) as archive:
            nodes, distances = skeleton(archive,source["skeleton_member"])
            manual,line = distances[int(node)]
            raw_path = segment_path({str(k):v for k,v in nodes.items()},lower,node)
            members = [dict(member=source[k+"_member"], crc32=f"{archive.getinfo(source[k+'_member']).CRC:08x}")
                       for k in ("skeleton","cloud")]
        inputs,r0 = laser_input(path,np.load(surf,mmap_mode="r",allow_pickle=False),base,spec["r0_quantile"])
        axis, points, u, bits = inputs
        config,kappa = scaled(base,spec,r0,axis.length,preserve_seedlings=True)
        tips = axis.points[[0,-1]]
        tests = {
            "raw_skeleton_coordinates":are_same(raw_path.tolist(),path.tolist(),target),
            "skeleton_crc32":are_same(members[0]["crc32"],source["skeleton_crc32"],target),
            "cloud_crc32":are_same(members[1]["crc32"],source["cloud_crc32"],target),
            "manual_length_mm":are_same(manual,float(source["manual_length_mm"]),target),
            "manual_source_line":are_same(line,int(source["skeleton_csv_line"]),target),
            "r0_mm":are_same(r0,float(pr["r0_mm"]),target),
            "kappa":are_same(kappa,float(pr["kappa"]),target),
            "fit_status":are_same(recorded["status"],pr["status"],target),
        }
        links=[entry(sealed_path),entry(pred,seal["files"][pred.relative_to(ROOT).as_posix()]),pr_line,
               entry(fit,seal["files"][fit.relative_to(ROOT).as_posix()]),entry(bed),entry(surf),detail_line,source_line,
               dict(zip_path=str(WUR),members=members,manual_row=line)]
        if core=="PCC":
            band = endpoint_band(axis, points, bits, config["support"])
            grid = station_grid(native_spacing(axis,points,u,bits,config)/axis.length)
            stations = section_profile(axis,points,u,bits,grid,config,True,band)
            supported = np.array([r["status"]=="supported" for r in stations], dtype=bool)
            status = spans(grid,supported,[axis.length],config,band)
            tests["refit_support_fraction"] = are_same(status["support_fraction"],recorded["support_fraction"],target)
            tests["refit_max_gap_mm"] = are_same(status["max_gap_mm"],recorded["max_gap_mm"],target)
            tests["full_gate_disposition"] = are_same(status["full"],False,target)
        else:
            tree = home/"treeqsm_fits"/case_id
            m = recorded["selected_model"]
            model = tree/f"model_{m}_cylinders_m.csv"
            d = tips[1]-tips[0]
            chord = float(np.linalg.norm(d))
            z = d/chord
            x = np.cross(z,np.eye(3)[np.argmin(np.abs(z))])
            x /= np.linalg.norm(x)
            rotation = np.stack((x,np.cross(z,x),z),axis=1)
            replay = read_chain(np.atleast_2d(np.loadtxt(model,delimiter=",")),chord,
                                config["treeqsm"]["max_axial_gap_mm"],rotation,tips)
            for metric,col in (("S_mm","length_mm"),("Q_mm","Q_mm")):
                tests[f"cylinders_to_{metric}"] = are_same(replay[metric],float(pr[col]),target)
            tests["absolute_reference_error"] = are_same(replay["S_mm"]-manual,float(detail["signed_error_mm"]),target)
            links.append(entry(model,seal["files"][model.relative_to(ROOT).as_posix()]))
        cases.append(dict(case=f"WUR_v2_{core}_{evaluated}",plant=plant,node=node,verified_cells=tests,trace=links))


def leaf_cases(cases):
    data = B/"e5b_v2_per_pair_rows.csv"
    score = B/"e5b_v2_pheno4d_leaf_main_summary.csv"
    pred = out(42)/"predictions/natural/natural_predictions.csv"
    clean = out(42,V1)/"permuted_features"
    index = ref(42)/"perm_to_published_leaf_ids.csv"
    source = PHENO_RUN/"pheno4d_tomato_scans.csv"
    inverse = {by_keys(r,("plant_id","date","perm_leaf_id")):r for r in rows(index)}
    inventory = {by_keys(r,("plant_id","month_day")):r for r in rows(source)}
    seal_path,seal = verify_seal("e5b")
    detail = rows(data)
    for outcome in (1,0):
        r, source_line = find(data,lambda t:t["method"]=="ITA-Leaf" and t["target_perm_id"] and int(t["correct"])==outcome)
        plant,a,b = by_keys(r,("plant_id","date_from","date_to"))
        fields = ("plant_id","date_from","date_to","method","source_perm_id","target_perm_id")
        prediction, line = find(pred,lambda t:by_keys(t,fields)==by_keys(r,fields))
        mapping = [inverse[plant,day,prediction[f"{key}_perm_id"]] for day,key in ((a,"source"),(b,"target"))]
        tests = {"identity_match":are_same(int(mapping[0]["published_leaf_id"]==mapping[1]["published_leaf_id"]),outcome,"ITA-Leaf")}
        tests["sealed_normalized_cost"] = are_same(float(r["cost"]),float(prediction["cost"]),"ITA-Leaf")
        tests["confidence"] = are_same(1.-float(prediction["cost"]),float(r["confidence"]),"ITA-Leaf")
        metrics,line_summary = find(score,lambda x:x["plant_id"]==plant and x["method"]=="ITA-Leaf")
        chosen = [x for x in detail if x["plant_id"]==plant and x["method"]=="ITA-Leaf"]
        tp,npred,n = sum(int(x["correct"]) for x in chosen),sum(bool(x["target_perm_id"]) for x in chosen),sum(
            int(x["fixed_common"]) for x in chosen)
        tests["plant_F1"] = are_same(2*tp/(n+npred),float(metrics["F1"]),"ITA-Leaf")
        links = [entry(seal_path),entry(pred,seal["files"][pred.relative_to(ROOT).as_posix()]),line,
                 source_line,line_summary,entry(index),entry(source)]
        members = []
        with ZipFile(PHENO) as archive:
            for day,m in zip((a,b),mapping):
                record = inventory[plant,day]
                crc = f"{archive.getinfo(record['member']).CRC:08x}"
                tests[f"original_{day}_CRC32"] = are_same(crc,m["zip_crc32"],"ITA-Leaf")
                members.append(dict(member=record["member"],crc32=crc))
                feature = clean/f"{plant}_{day}.json"
                sample = read(feature)
                tests[f"reencoded_{day}_CRC32"] = are_same(sample["crc32"],crc,"ITA-Leaf")
                tests[f"feature_leaf_present_{day}"] = are_same(
                    any(str(leaf["id"])==m["perm_leaf_id"] for leaf in sample["leaves"]),True,"ITA-Leaf")
                links.append(entry(feature))
        links.append(dict(zip_path=str(PHENO),members=members))
        cases.append(dict(case=f"Pheno_v2_ITA_Leaf_{'correct' if outcome else 'wrong'}",
                          plant=plant, dates=[a,b], method="ITA-Leaf", verified_cells=tests, trace=links))


def main():
    cases = prior_cases()
    wur_cases(cases)
    leaf_cases(cases)
    if len(cases)!=11 or any(check["absolute_delta"]!=0 for c in cases for check in c["verified_cells"].values()):
        raise RuntimeError("Appendix A audit is incomplete")
    put(S/"end_to_end_traceability_audit_v2.json", dict(at=now(),passed=True,complete_n=len(cases),
        inherited_recomputed=7,new_cases=4,numeric_difference=0,cases=cases))
    display = [dict(case=c["case"],plant=c["plant"], checks=", ".join(c["verified_cells"]),hops=len(c["trace"]))
               for c in cases]
    write_md(S/"end_to_end_traceability_audit_v2.md","\n\n".join([
        "# 附录 A 第七阶段 v2 溯源审计",
        "7 条 v1 案例重新验算。新增 WUR PCC 拒测、WUR TreeQSM 成功以及 Pheno4D ITA-Leaf 成功和误配各一条。11 条已列检查的偏差均为零。",
        column_table([("case","案例"),("plant","植株"),("checks","检核项"),("hops","溯源跳数")],display),
    ]))


if __name__=="__main__":
    main()
