"""Geometry-only association over independently reindexed Pheno4D leaf instances."""
import argparse
from collections import defaultdict
from datetime import date
from hashlib import sha256
from itertools import combinations
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ita_registration import coherent_drift, rigid_fit
from stage7_execution import PROTOCOL, ROOT, now, out, read, ref, rows, put, sha, table, verify_seal

HOME = out(42)
FEATURES = HOME / "permuted_features"


def days(a, b):
    return (date.fromisoformat("2000-"+b) - date.fromisoformat("2000-"+a)).days


def scene(path):
    result = read(path)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        result["cloud"] = np.concatenate([data[key] for key in data.files])
    return result


def geom(s):
    leaves = sorted(s["leaves"], key=lambda leaf: (leaf["axis_point_mm"][2], leaf["id"]))
    return leaves, np.asarray([l["attachment_mm"] for l in leaves], dtype=float).reshape(-1, 3)


def angles(radians):
    return np.abs(np.arctan2(np.sin(radians), np.cos(radians)))


def sampled(x, voxel=5., cap=800):
    _, ids = np.unique(np.floor(x/voxel).astype(np.int32), axis=0, return_index=True)
    return x[ids[np.linspace(0, len(ids)-1, min(len(ids), cap)).astype(int)]]


def fpfh(points, normal_radius, feature_radius):
    """Three eleven-bin angular histograms and distance-weighted neighbour aggregation."""
    tree = cKDTree(points)
    d, j = tree.query(points, k=min(24, len(points)))
    known = (d <= normal_radius) & (d > 0)
    offset = points[j]-points[:, None, :]
    covariance = np.einsum("nki,nkj,nk->nij", offset, offset, known)
    _, basis = np.linalg.eigh(covariance)
    normals = basis[:, :, 0]
    guide = points - np.median(points, axis=0)
    normals[np.einsum("ij,ij->i", normals, guide) < 0] *= -1
    score = np.zeros((len(points), 33))
    neighbours = tree.query_ball_point(points, feature_radius)
    for i, ix in enumerate(neighbours):
        ids = np.asarray([j for j in ix if j != i], dtype=int)
        if not len(ids):
            continue
        v = points[ids] - points[i]
        v /= np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)
        normal_src = np.broadcast_to(normals[i], v.shape).copy()
        normal_dst = normals[ids].copy()
        swap = np.abs(v @ normals[i]) < np.abs(np.einsum("ij,ij->i", v, normal_dst))
        normal_src[swap], normal_dst[swap] = normal_dst[swap].copy(), normal_src[swap].copy()
        v[swap] *= -1
        cross = np.cross(v, normal_src)
        cross /= np.linalg.norm(cross, axis=1, keepdims=True).clip(1e-12)
        w = np.cross(normal_src, cross)
        alpha = np.einsum("ij,ij->i", cross, normal_dst)
        phi = np.einsum("ij,ij->i", normal_src, v)
        theta = np.arctan2(np.einsum("ij,ij->i", w, normal_dst),
                           np.einsum("ij,ij->i", normal_src, normal_dst))
        score[i] = np.concatenate([np.histogram(a, bins=11, range=b)[0]/len(ids)
                                   for a,b in ((alpha, (-1, 1)), (phi, (-1, 1)), (theta, (-np.pi, np.pi)))])
    result = score.copy()
    for i, ix in enumerate(neighbours):
        ids = np.asarray([j for j in ix if j != i], dtype=int)
        if len(ids):
            weight = 1./np.linalg.norm(points[ids]-points[i], axis=1).clip(1e-9)
            result[i] += np.average(score[ids], weights=weight, axis=0)
    return result


def basal(s):
    return np.median(np.asarray(s["stem_axis_mm"])[:3], axis=0)


def fit_registration(a, b, spec):
    p, q = a["registration_points"], b["registration_points"]
    d1, d2 = a["fpfh"], b["fpfh"]
    match = cKDTree(d2).query(d1)[1]
    reverse = cKDTree(d1).query(d2)[1]
    mutual = np.flatnonzero(reverse[match] == np.arange(len(p)))
    target = cKDTree(q)
    init = np.eye(3), basal(b)-basal(a)
    key = f"{a['plant']}|{a['date']}|{b['date']}".encode()
    rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "little"))
    hypotheses = [init]
    for _ in range(120 if len(mutual) >= 3 else 0):
        idx = rng.choice(mutual, 3, replace=False)
        if np.linalg.matrix_rank(p[idx][1:]-p[idx][0]) < 2:
            continue
        r, t = rigid_fit(p[idx], q[match[idx]])
        # Disallow gross changes of scanner vertical and enforce rigid, unit-scale registration.
        if r[2,2] > .6 and np.linalg.norm(basal(a) @ r.T+t-basal(b)) < 25.:
            hypotheses.append((r, t))
    def cost(pair):
        r,t = pair
        change = target.query(p @ r.T+t)[0]
        return float(np.median(change)) + .15*np.linalg.norm(basal(a) @ r.T+t-basal(b))
    r,t = min(hypotheses, key=cost)
    for _ in range(12):
        positions = p @ r.T + t
        dist, j = target.query(positions)
        idx = np.flatnonzero(dist <= min(20., np.quantile(dist, .75)))
        if len(idx) < 3:
            break
        nr, nt = rigid_fit(p[idx], q[j[idx]])
        if nr[2,2] < .6:
            break
        r,t = nr,nt
    earlier, pp = geom(a)
    later, qq = geom(b)
    align = basal(b)-basal(a)
    local_a = cKDTree(p).query(pp, k=min(len(p), 12))[1].ravel()
    local_b = cKDTree(q).query(qq, k=min(len(q), 12))[1].ravel()
    local_a, local_b = np.unique(local_a)[:220],np.unique(local_b)[:220]
    warped = pp+align
    if len(local_a) >= 4 and len(local_b) >= 4:
        warped, _ = coherent_drift(p[local_a]+align, q[local_b], pp+align)
    return dict(rotation=r, translation=t, cpd={leaf["id"]: point for leaf,point in zip(earlier, warped)},
                registration_cost=cost((r,t)))


def hungarian(cost, gate):
    n,m = cost.shape
    if not n or not m:
        return []
    block = np.full((n+m,n+m), gate*10000.)
    block[:n,:m] = np.where(cost < gate, cost, gate*10000.)
    block[:n,m:] = np.eye(n)*gate/2 + (1.-np.eye(n))*gate*10000.
    block[n:,:m] = np.eye(m)*gate/2 + (1.-np.eye(m))*gate*10000.
    block[n:,m:] = 0.
    return [(int(i),int(j)) for i,j in zip(*linear_sum_assignment(block)) if i<n and j<m and cost[i,j]<gate]


def ordered(cost, gate):
    n,m = cost.shape
    dp = np.add.outer(np.arange(n+1), np.arange(m+1)).astype(float)*gate/2
    record = np.zeros((n+1,m+1),dtype=np.int8)
    record[0,1:] = 1
    for i in range(1,n+1):
        for j in range(1,m+1):
            match = cost[i-1,j-1] if cost[i-1,j-1]<gate else np.inf
            vals = (dp[i-1,j]+gate/2,dp[i,j-1]+gate/2,dp[i-1,j-1]+match)
            record[i,j] = np.argmin(vals)
            dp[i,j] = vals[record[i,j]]
    matches = []
    while n or m:
        step = record[n,m]
        if step == 2:
            matches.append((n-1,m-1))
        n -= step != 1
        m -= step != 0
    return matches


def rooted_joint(cost, gate, left, right, history):
    """Root-ordered pair/edge objective solved exactly by a longest path in its DAG."""
    positions = np.argwhere(cost < gate)
    if not len(positions):
        return []
    z1, z2 = (np.array([x["axis_point_mm"][2] for x in s]) for s in (left,right))
    a1, a2 = (np.array([x["azimuth_rad"] for x in s]) for s in (left,right))
    i,j = positions.T
    gains = gate-cost[i,j]
    for n, (s,t) in enumerate(positions):
        h = history.get(left[s]["id"])
        if h is not None:
            gains[n] -= 1.2*float(angles(right[t]["azimuth_rad"]-h))/np.pi
    paths = np.full(len(gains), -1, dtype=int)
    best = gains.copy()
    for n,(s,t) in enumerate(positions):
        prev = np.flatnonzero((i[:n]<s) & (j[:n]<t))
        if not len(prev):
            continue
        one = z1[s]-z1[i[prev]]
        two = z2[t]-z2[j[prev]]
        spacing = np.minimum(2.5, np.abs(np.log((two+2.)/(one+2.)))*1.4)
        phase = angles((a1[s]-a1[i[prev]])-(a2[t]-a2[j[prev]]))*.55
        objective = best[prev]+gains[n]-spacing-phase
        k = int(np.argmax(objective))
        if objective[k]>best[n]:
            paths[n],best[n] = prev[k],objective[k]
    n = int(np.argmax(best))
    selected = []
    while n != -1 and best[n]>0:
        selected.append(tuple(positions[n]))
        n = paths[n]
    return selected


def pair(a, b, spec, reg, method, multiplier=1., history=None):
    left, p = geom(a)
    right, q = geom(b)
    gate = spec["gate_mm"]*multiplier
    if not len(p) or not len(q):
        return left, right, {}, np.empty((len(p),len(q)))
    if method in ("GrowSplat-Reg","TrackPlant3D-Adapt"):
        if method == "GrowSplat-Reg":
            estimate = p @ reg["rotation"].T + reg["translation"]
        else:
            estimate = np.array([reg["cpd"][l["id"]] for l in left])
        cost = cdist(estimate,q)
        if method == "TrackPlant3D-Adapt":
            az0,az1 = (np.array([x["azimuth_rad"] for x in s]) for s in (left,right))
            cost = .86*cost+1.1*angles(az0[:,None]-az1[None,:])
        links = hungarian(cost,gate)
    else:
        p = p-basal(a)
        q = q-basal(b)
        spatial = cdist(p,q)
        heights = np.abs(p[:,2,None]-q[None,:,2])
        cost = spatial.copy()
        if method == "R0":
            links = [(n,int(j)) for n,j in enumerate(cost.argmin(axis=1)) if cost[n,j]<gate]
        elif method == "R1":
            links = hungarian(cost,gate)
        else:
            elapsed = days(a["date"],b["date"])
            future = np.array([x["attach_height"] for x in left])**2 * min(4., .5*elapsed)
            adjusted = np.abs(q[:,2][None,:]-p[:,2,None]-future[:,None])
            cost = .68*adjusted+.22*spatial+.10*heights
            if method in ("R3","R4","ITA-Leaf","ITA-Full"):
                az0,az1 = (np.array([x["azimuth_rad"] for x in s]) for s in (left,right))
                dirs = [np.array([x["direction"] for x in s]) for s in (left,right)]
                cost = .72*cost+2.4*angles(az0[:,None]-az1[None,:])/np.pi+1.6*(1-dirs[0]@dirs[1].T)/2
            if method in ("R4","ITA-Leaf","ITA-Full"):
                c,d = (np.array([x["confidence"] for x in s]) for s in (left,right))
                dims = [np.array([np.linalg.norm(np.diff(x["bbox_mm"],axis=0)) for x in s]) for s in (left,right)]
                cost = cost*(1.10-.20*np.minimum(c[:,None],d[None,:]))+np.minimum(
                    2., np.abs(np.log((dims[0][:,None]+2.)/(dims[1][None,:]+2.))))
            links = rooted_joint(cost,gate,left,right,history or {}) if method.startswith("ITA-") else ordered(cost,gate)
    return left,right,dict(links),cost


def record_pair(a,b,spec,reg,method,variant,history=None,multiplier=1.):
    left,right,matches,cost = pair(a,b,spec,reg,method,multiplier,history)
    output = []
    new_history = {}
    for i,source in enumerate(left):
        j = matches.get(i)
        target = right[j] if j is not None else None
        value = float(cost[i,j]) if target is not None else None
        if target is not None:
            new_history[target["id"]] = history.get(source["id"],source["azimuth_rad"]) if history else source["azimuth_rad"]
        output.append(dict(plant_id=a["plant"], date_from=a["date"], date_to=b["date"],
                    delta_t_days=days(a["date"],b["date"]), method=method, variant=variant,
                    source_perm_id=source["id"], target_perm_id=target["id"] if target else None,
                    cost=value, confidence=max(0.,1.-value/(spec["gate_mm"]*multiplier)) if value is not None else None))
    return output,new_history


def make_cloud_cache(scans,spec):
    for s in scans:
        s["registration_points"] = sampled(s["cloud"])
        s["fpfh"] = fpfh(s["registration_points"], spec["fpfh_normal_radius_mm"],spec["fpfh_feature_radius_mm"])


def prediction():
    spec = read(PROTOCOL)["E5b"]
    scopes = defaultdict(list)
    for p in sorted(FEATURES.glob("*.json")):
        item = scene(p)
        scopes[item["plant"]].append(item)
    if sum(map(len,scopes.values()))!=spec["annotated_scans"]:
        raise RuntimeError("Missing prepared scans")
    dest = HOME/"predictions"
    main,sensitivity,skip,stress,masks = [],[],[],[],[]
    for plant, scans in sorted(scopes.items()):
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
                                    r.update(target_perm_id=None, confidence=None, cost=None)
                                elif recovered is not None:
                                    covered.add(recovered)
                            stress.extend(older)
        print(plant,"10 natural and 9 skipped calendar windows, 8 methods",flush=True)
    table(dest/"natural"/"natural_predictions.csv",main,sealed=True)
    table(dest/"threshold_sensitivity"/"threshold_predictions.csv",sensitivity,sealed=True)
    table(dest/"controlled_stress"/"masked_and_recovery_predictions.csv",stress,sealed=True)
    table(dest/"controlled_stress"/"masked_leaf_roster.csv",masks,sealed=True)
    table(dest/"controlled_stress"/"skip_predictions.csv",skip,sealed=True)


def key(r):
    return r["plant_id"],r["date_from"],r["date_to"]


def rates(tp,npred,n):
    precision=tp/npred if npred else None
    recall=tp/n if n else None
    return dict(tp=tp,predicted=npred,N=n,precision=precision,recall=recall,
                F1=2*tp/(npred+n) if npred+n and n else None)


def score_leaf():
    path,manifest=verify_seal("e5b")
    scoring=HOME/"unblinded"
    put(scoring/"unblind_started.json",dict(at=now(),seal_sha256=sha(path)))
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
    table(scoring/"e5b_pheno4d_leaf_main_summary.csv",summary)
    table(scoring/"e5b_pheno4d_paired_comparisons.csv",pair_summary)
    table(scoring/"e5b_pheno4d_occlusion_and_skip_recovery.csv",stress_summary)
    table(scoring/"e5b_pheno4d_per_pair_rows.csv",main)
    table(scoring/"e5b_gate_sensitivity.csv",sensitivity)
    put(scoring/"unblind_completed.json",dict(at=now(),seal_sha256=sha(path),
        reference_sha256=sha(reference/"perm_to_published_leaf_ids.csv")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("predict","score"))
    args=parser.parse_args()
    if args.action=="predict":
        prediction()
    else:
        score_leaf()
