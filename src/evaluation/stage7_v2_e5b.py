"""Pheno4D v2 normalized, tolerance-ordered association and sealed-reference scoring."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist

from stage7_leaf_association import angles, basal, days, fit_registration, geom, hungarian, key, make_cloud_cache, rates, scene
from stage7_v2_execution import PROTOCOL, V1, now, out, put, read, ref, rows, sha, table, verify_seal

HOME = out(42)
FEATURES = out(42, V1) / "permuted_features"


def vector(leaves, key):
    return np.asarray([row[key] for row in leaves], dtype=float)


def pair_features(a, b, left, right, p, q, spec):
    p0, q0 = p - basal(a), q - basal(b)
    dz = q0[None, :, 2] - p0[:, None, 2]
    z1 = vector(left, "axis_point_mm")[:, 2] - basal(a)[2]
    z2 = vector(right, "axis_point_mm")[:, 2] - basal(b)[2]
    h1, h2 = (vector(leaf, "attach_height") for leaf in (left, right))
    az1, az2 = (vector(leaf, "azimuth_rad") for leaf in (left, right))
    u, v = (vector(leaf, "direction") for leaf in (left, right))
    sz1, sz2 = (np.linalg.norm(np.diff(vector(leaf, "bbox_mm"), axis=1)[:, 0, :], axis=1)
                for leaf in (left, right))
    c1 = np.asarray([r.get("centroid_mm", r["attachment_mm"]) for r in left]) - basal(a)
    c2 = np.asarray([r.get("centroid_mm", r["attachment_mm"]) for r in right]) - basal(b)
    expected = h1**2 * min(4., .5 * days(a["date"], b["date"]))
    growth = 1.5 * np.maximum(0., -dz) + np.maximum(0., dz - expected[:, None])
    return dict(d3d=cdist(p0, q0), dz=np.abs(dz), growth=growth, dh=np.abs(h1[:, None]-h2[None, :]),
        daz=angles(az1[:, None]-az2[None, :])/np.pi, ddir=(1-np.clip(u @ v.T, -1., 1.))/2,
        dsz=np.minimum(1., np.abs(np.log((sz2[None, :]+5.)/(sz1[:, None]+5.)))),
        dcent=cdist(c1, c2), z1=z1, z2=z2, h1=h1, h2=h2, az1=az1, az2=az2)


def ordered_integer(cost, features, left, right, spec, history, joint):
    """Binary node assignment with strict inversion exclusions and optional binary edges."""
    positions = [tuple(map(int, row)) for row in np.argwhere(cost < 1.)]
    if not positions:
        return {}
    z1, z2 = features["z1"], features["z2"]
    az1, az2 = features["az1"], features["az2"]
    h1, h2 = features["h1"], features["h2"]
    tie = spec["tie_mm"]
    ids = {pair: n for n, pair in enumerate(positions)}
    objective = []
    for i, j in positions:
        reward = 0.
        prev = history.get(left[i]["id"]) if joint else None
        if prev is not None:
            azimuth = 1. - float(angles(az2[j] - prev[0])) / np.pi
            height = max(0., 1. - abs(h2[j] - h1[i] - prev[1]) / spec["history_height_scale"])
            reward = spec["history_bonus_max"] * (azimuth + height) / 2.
        objective.append(cost[i, j] - 1. - reward)

    rr, cc, vv, upper = [], [], [], []
    def add(indices, values, limit):
        rr.extend([len(upper)] * len(indices))
        cc.extend(indices)
        vv.extend(values)
        upper.append(limit)

    for axis, leaves in enumerate((left, right)):
        for i in range(len(leaves)):
            keys = [k for k, pair in enumerate(positions) if pair[axis] == i]
            if keys:
                add(keys, [1.] * len(keys), 1.)
    # Sort order follows rooted-axis elevation. Near-equal leaf strata may swap.
    for k, (a, c) in enumerate(positions):
        for n in range(k + 1, len(positions)):
            b, d = positions[n]
            if z1[b] - z1[a] > tie and z2[d] - z2[c] < -tie:
                add([k, n], [1., 1.], 1.)

    if joint:
        smoothing = spec["edge_spacing_regularization_mm"]
        for i in range(len(left) - 1):
            for j in range(len(right) - 1):
                for c, d in ((j, j+1), (j+1, j)):
                    first, second = ids.get((i, c)), ids.get((i+1, d))
                    if first is None or second is None:
                        continue
                    if z1[i+1]-z1[i] > tie and z2[d]-z2[c] < -tie:
                        continue
                    spacing = abs(np.log((abs(z2[d]-z2[c])+smoothing)/(abs(z1[i+1]-z1[i])+smoothing)))
                    phase = float(angles((az1[i+1]-az1[i])-(az2[d]-az2[c]))) / np.pi
                    reward = spec["edge_reward_max"] * (.5*np.exp(-spacing) + .5*(1.-phase))
                    y = len(objective)
                    objective.append(-float(reward))
                    add([y, first], [1., -1.], 0.)
                    add([y, second], [1., -1.], 0.)
    n = len(objective)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(upper), n)).tocsc()
    solved = milp(np.array(objective), integrality=np.ones(n), bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix, -np.inf, upper), options={"mip_rel_gap": 0.})
    if not solved.success:
        raise RuntimeError(f"Association ILP failed ({solved.status}): {solved.message}")
    return {i:j for k, (i,j) in enumerate(positions) if solved.x[k] > .5}


def record_pair(a, b, spec, reg, method, variant, history=None, multiplier=1.):
    left, p = geom(a)
    right, q = geom(b)
    shared_gate = spec["gate_mm"] * multiplier
    features = pair_features(a, b, left, right, p, q, spec) if len(left) and len(right) else {}
    links, new_history = {}, {}
    history = history or {}
    if features:
        distance = features["d3d"]
        if method in ("GrowSplat-Reg", "TrackPlant3D-Adapt"):
            if method == "GrowSplat-Reg":
                cost = cdist(p @ reg["rotation"].T + reg["translation"], q) / shared_gate
            else:
                warped = np.asarray([reg["cpd"][leaf["id"]] for leaf in left])
                mm, az, direction = spec["track_weights"]
                cost = mm * cdist(warped,q) / shared_gate + az * features["daz"] + direction * features["ddir"]
        elif method in ("R0", "R1"):
            cost = distance / shared_gate
        else:
            wd, wg, wz = spec["position_weights"]
            cost = (wd * distance + wg * features["growth"] + wz * features["dz"]) / shared_gate
            if method != "R2":
                wp, wa, wv = spec["orientation_weights"]
                cost = wp * cost + wa * features["daz"] + wv * features["ddir"]
                if method != "R3":
                    size = spec["size_weight"]
                    base, scale = spec["confidence_adjustment"]
                    support = np.minimum(vector(left, "confidence")[:, None], vector(right, "confidence")[None, :])
                    cost = (1. - size) * cost * (base - scale * support) + size * features["dsz"]
        cost = np.where(distance < shared_gate, cost, np.inf)
        if method == "R0":
            links = {i: int(j) for i, j in enumerate(cost.argmin(axis=1)) if cost[i,j] < 1.}
        elif method in ("R1", "GrowSplat-Reg", "TrackPlant3D-Adapt"):
            links = dict(hungarian(cost, 1.))
        else:
            links = ordered_integer(cost, features, left, right, spec, history, method.startswith("ITA-"))
    output = []
    for i, leaf in enumerate(left):
        j = links.get(i)
        target = right[j] if j is not None else None
        value = float(cost[i,j]) if target is not None else None
        scales = ("d3d", "dz", "dh", "daz", "ddir", "dsz", "dcent")
        used = {name: float(features[name][i,j]) if target is not None else None for name in scales}
        if target is not None:
            az, height = float(target["azimuth_rad"]), float(target["attach_height"] - leaf["attach_height"])
            earlier = history.get(leaf["id"])
            if earlier is not None:
                alpha = spec["history_ema_new"]
                az = float(np.angle((1.-alpha)*np.exp(1j*earlier[0]) + alpha*np.exp(1j*az)))
                height = (1.-alpha)*earlier[1] + alpha*height
            new_history[target["id"]] = (az, height)
        output.append(dict(plant_id=a["plant"], date_from=a["date"], date_to=b["date"],
                    delta_t_days=days(a["date"], b["date"]), method=method, variant=variant, gate_mm=shared_gate,
                    source_perm_id=leaf["id"], target_perm_id=target["id"] if target else None,
                    cost=value, confidence=1.-value if value is not None else None, **used))
    return output, new_history


def prediction():
    spec = read(PROTOCOL)["E5b"]
    scopes = defaultdict(list)
    for p in sorted(FEATURES.glob("*.json")):
        scopes[p.stem.split("_", 1)[0]].append(p)
    if sum(map(len,scopes.values()))!=spec["annotated_scans"]:
        raise RuntimeError("Missing prepared scans")
    dest = HOME/"predictions"
    main,sensitivity,skip,stress,masks = [],[],[],[],[]
    for plant, files in sorted(scopes.items()):
        scans = [scene(p) for p in files]
        make_cloud_cache(scans,spec)
        pairs = {(a["date"], b["date"]): fit_registration(a,b,spec) for i,a in enumerate(scans)
                 for b in scans[i+1:i+3]}
        for method in spec["methods"]:
            for multiplier in spec["gate_multipliers"]:
                history = {}
                for a,b in zip(scans,scans[1:]):
                    output,history = record_pair(a,b,spec,pairs[a["date"],b["date"]],method,
                        "natural" if multiplier==1. else f"gate_{multiplier:.2f}x",history,multiplier)
                    (main if multiplier==1. else sensitivity).extend(output)
            for a,b in zip(scans,scans[2:]):
                vals,_ = record_pair(a,b,spec,pairs[a["date"],b["date"]],method,"skip_one_annotated_scan")
                skip.extend(vals)
        for seed in spec["stress_seeds"]:
            for level in spec["mask_levels"]:
                kept = []
                for k,s in enumerate(scans):
                    mask = []
                    if 0<k<len(scans)-1 and level:
                        key = f"{seed}|{level}|{plant}|{s['date']}".encode()
                        rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8],"little"))
                        ids = [leaf["id"] for leaf in s["leaves"]]
                        mask = sorted(map(int,rng.choice(ids,int(np.floor(len(ids)*level+.5)),replace=False)))
                    kept.append({**s,"leaves":[leaf for leaf in s["leaves"] if leaf["id"] not in mask]})
                    masks.extend(dict(plant_id=plant,date=s["date"],seed=seed,level=level,masked_perm_id=i) for i in mask)
                for method in spec["methods"]:
                    history = {}
                    for k,(a,b) in enumerate(zip(kept,kept[1:])):
                        direct,history = record_pair(a,b,spec,pairs[a["date"],b["date"]],method,
                                                    f"mask_{seed}_{level:.2f}",history)
                        stress.extend(direct)
                        if k:
                            origin = kept[k-1]
                            older,_ = record_pair(origin,b,spec,pairs[origin["date"],b["date"]],method,
                                                  f"recover_{seed}_{level:.2f}")
                            covered = {r["target_perm_id"] for r in direct if r["target_perm_id"] is not None}
                            for r in sorted(older,key=lambda row: -(row["confidence"] or -1.)):
                                recovered = r["target_perm_id"]
                                if recovered is not None and recovered in covered:
                                    r.update(target_perm_id=None, confidence=None, cost=None,
                                             **{f: None for f in spec["features"]})
                                elif recovered is not None:
                                    covered.add(recovered)
                            stress.extend(older)
        print(plant,"10 natural and 9 skipped calendar windows, 8 methods",flush=True)
    table(dest/"natural"/"natural_predictions.csv",main,sealed=True)
    table(dest/"threshold_sensitivity"/"threshold_predictions.csv",sensitivity,sealed=True)
    table(dest/"controlled_stress"/"masked_and_recovery_predictions.csv",stress,sealed=True)
    table(dest/"controlled_stress"/"masked_leaf_roster.csv",masks,sealed=True)
    table(dest/"controlled_stress"/"skip_predictions.csv",skip,sealed=True)


def score_leaf():
    path,manifest=verify_seal("e5b")
    scoring=HOME/"unblinded"
    prediction_root = HOME / "predictions"
    mask = prediction_root / "controlled_stress/masked_leaf_roster.csv"
    old_mask = out(42, V1) / "predictions/controlled_stress/masked_leaf_roster.csv"
    if sha(mask) != sha(old_mask):
        raise RuntimeError("Controlled stress mask differs from v1")
    put(scoring/"unblind_started.json",dict(at=now(),seal_sha256=sha(path), masks_match_v1=True))
    reference=ref(42)
    spec=read(PROTOCOL)["E5b"]
    inverse={(r["plant_id"],r["date"],int(r["perm_leaf_id"])):int(r["published_leaf_id"])
             for r in rows(reference/"perm_to_published_leaf_ids.csv")}
    by_date=defaultdict(dict)
    for (plant,day,ephemeral),published in inverse.items():
        by_date[plant,day][published]=ephemeral
    fixed=defaultdict(dict)
    for r in rows(reference/"common_visible_leaf_pairs.csv"):
        fixed[key(r)][int(r["source_perm_id"])]=(int(r["target_perm_id"]),int(r["unresolved_geometry"]))
    first=defaultdict(set)
    for r in rows(reference/"first_seen_leaves.csv"):
        first[key(r)].add(int(r["target_perm_id"]))
    def score_row(r):
        plant,a,b=key(r)
        source=int(r["source_perm_id"])
        target=int(r["target_perm_id"]) if r["target_perm_id"] else None
        x=inverse[plant,a,source]
        y=inverse[plant,b,target] if target is not None else None
        return dict(r,source_published_leaf_id=x,target_published_leaf_id=y,correct=int(x==y),
                    expected_target_perm_id=by_date[plant,b].get(x))
    d=HOME/"predictions"
    if sum(map(len, fixed.values())) != spec["visible_common"] or sum(
            not flag for value in fixed.values() for _, flag in value.values()) != spec["clean_visible_common"]:
        raise RuntimeError("Frozen external reference denominators do not reproduce")
    main=[score_row(r) for r in rows(d/"natural/natural_predictions.csv")]
    for r in main:
        info=fixed[key(r)].get(int(r["source_perm_id"]))
        r["fixed_common"]=int(info is not None)
        r["unresolved_geometry"]=info[1] if info else 0
        r["first_seen_merge"]=int(bool(r["target_perm_id"]) and int(r["target_perm_id"]) in first[key(r)])
    plants=sorted({x[0] for x in fixed})
    summary=[]
    for m in spec["methods"]:
        per=[]
        for p in plants:
            subset=[r for r in main if r["method"]==m and r["plant_id"]==p]
            n=sum(len(v) for k,v in fixed.items() if k[0]==p)
            nnew=sum(len(v) for k,v in first.items() if k[0]==p)
            full=rates(sum(r["correct"] for r in subset),sum(bool(r["target_perm_id"]) for r in subset),n)
            trimmed=[r for r in subset if not r["unresolved_geometry"]]
            clean=rates(sum(r["correct"] for r in trimmed),sum(bool(r["target_perm_id"]) for r in trimmed),
                        sum(r["fixed_common"] for r in trimmed))
            wrong=full["predicted"]-full["tp"]
            new_hits={(r["date_to"],r["target_perm_id"]) for r in subset if r["first_seen_merge"]}
            value=dict(method=m,plant_id=p,**full,correct_tracking_rate=full["recall"],
                       id_switches=wrong,wrong_match_rate=wrong/full["predicted"] if full["predicted"] else None,
                       first_seen_N=nnew,first_seen_false_merge_count=len(new_hits),
                       first_seen_false_merge_rate=len(new_hits)/nnew if nnew else None,
                       reappear_N=0,recovery_rate="N/A",**{f"clean_{k}":v for k,v in clean.items()})
            summary.append(value); per.append(value)
        summed = {"N","predicted","tp","id_switches","first_seen_N","first_seen_false_merge_count","reappear_N",
                  "clean_N","clean_tp","clean_predicted"}
        values={}
        for k in per[0].keys()-{"method","plant_id"}:
            data=[r[k] for r in per if isinstance(r[k],(float,int))]
            values[k]=sum(data) if k in summed else (sum(data)/len(data) if data else "N/A")
        summary.append(dict(method=m,plant_id="seven_plant_equal_weight",**values))
    pair_summary=[]
    for p in plants:
        l={r["method"]:r for r in summary if r["plant_id"]==p}
        for baseline in ("R1","R4","GrowSplat-Reg","TrackPlant3D-Adapt"):
            for metric in ("precision","recall","F1","first_seen_false_merge_rate"):
                a,b=l["ITA-Leaf"][metric],l[baseline][metric]
                pair_summary.append(dict(plant_id=p,method="ITA-Leaf",comparator=baseline,metric=metric,
                                         paired_delta=a-b if a is not None and b is not None else None,
                                         interpretation="descriptive_only"))
    mask=defaultdict(set)
    for r in rows(d/"controlled_stress/masked_leaf_roster.csv"):
        plant,day=r["plant_id"],r["date"]
        original=inverse[plant,day,int(r["masked_perm_id"])]
        mask[plant,day,int(r["seed"]),float(r["level"])].add(original)
    previous={(p,b):a for p,a,b in fixed}
    stress_groups=defaultdict(list)
    for name in ("masked_and_recovery_predictions.csv","skip_predictions.csv"):
        for r in rows(d/"controlled_stress"/name):
            scored=score_row(r)
            p,a,b=key(r)
            v=r["variant"]
            target=r["target_perm_id"]
            visible=by_date[p,b]
            x=scored["source_published_leaf_id"]
            denominator=x in visible
            if v.startswith(("recover_","mask_")):
                kind,seed,level=v.split("_")
                seed,level=int(seed),float(level)
                if kind=="recover":
                    mid=previous[p,b]
                    denominator &= x in mask[p,mid,seed,level] and x not in mask[p,b,seed,level]
                    if not denominator:
                        continue
                else:
                    denominator &= x not in mask[p,b,seed,level]
            stress_groups[p,r["method"],v,r["delta_t_days"]].append((scored["correct"],bool(target),denominator))
    stress_summary=[]
    for (p,m,v,delta),items in sorted(stress_groups.items()):
        stress_summary.append(dict(plant_id=p,method=m,variant=v,delta_t_days=int(delta),
                                   table_scope="CONTROLLED_STRESS_SUBTABLE",**rates(*map(sum,zip(*items)))))
    sens=defaultdict(list)
    for r in rows(d/"threshold_sensitivity/threshold_predictions.csv"):
        sens[r["plant_id"],r["method"],r["variant"]].append(score_row(r))
    for r in main:
        sens[r["plant_id"],r["method"],"gate_1.00x"].append(r)
    sensitivity=[]
    for (p,m,v),tests in sorted(sens.items()):
        sensitivity.append(dict(plant_id=p,method=m,gate_variant=v,
            **rates(sum(x["correct"] for x in tests),sum(bool(x["target_perm_id"]) for x in tests),
                    sum(len(v) for k,v in fixed.items() if k[0]==p))))
    table(scoring/"e5b_v2_pheno4d_leaf_main_summary.csv",summary)
    table(scoring/"e5b_v2_paired_comparisons.csv",pair_summary)
    table(scoring/"e5b_v2_occlusion_and_skip_recovery.csv",stress_summary)
    table(scoring/"e5b_v2_per_pair_rows.csv",main)
    table(scoring/"e5b_v2_gate_sensitivity.csv",sensitivity)
    previous = {(r["method"], r["plant_id"]): r for r in rows(
        out(42, V1) / "unblinded/e5b_pheno4d_leaf_main_summary.csv")}
    compared = ("N", "tp", "predicted", "F1", "precision", "recall", "clean_N", "clean_tp",
                "clean_predicted", "clean_F1", "clean_precision", "clean_recall", "id_switches",
                "first_seen_false_merge_rate")
    dual = [dict(method=r["method"], plant_id=r["plant_id"],
                 **{f"v1_{k}": previous[r["method"], r["plant_id"]][k] for k in compared},
                 **{f"v2_{k}": r[k] for k in compared}) for r in summary]
    table(scoring / "e5b_v1_vs_v2_dual_column.csv", dual)
    put(scoring/"unblind_completed.json",dict(at=now(),seal_sha256=sha(path),
        reference_sha256=sha(reference/"perm_to_published_leaf_ids.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    if parser.parse_args().action == "predict":
        prediction()
    else:
        score_leaf()
