"""One formal human reference, three locked prediction versions."""
import argparse
from collections import defaultdict
from datetime import datetime
import os
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

import numpy as np
from scipy.spatial.distance import cdist

from stage7_e5cd_adjudicate_and_score import adjudicate, match_distance, numbers, selftest as consensus_tests
from stage7_v3_e5cd_execution import (
    BOOK, LOG, PILOT, PROTOCOL, ROOT, SEAL, V1, V2, assert_preunblind, locked, now, out, put, read,
    rows, sha, table, verified_protocol, verify_v1, verify_v2, verify_v3,
)

VERSIONS = {"v1_strict":V1,"v2_laser_adapted":V2,"v3_root_fix":out(43).name}
SCAN=("plant_id","date")
WIN=("plant_id","date_from","date_to")
EDGE=(*SCAN,"lower_id","upper_id")
HOME=out(43)/"human_unblinded"
MARKER=LOG/"formal_human_unblind_started.json"
FLAGS=("nodes-round-1","nodes-round-2","center-round-1","center-round-2")


def key(row, fields):
    return tuple(row[k] for k in fields)


def check_files(files, sealed_after, pilot_hashes=()):
    hashes=[sha(p) for p in files]
    if len(set(hashes))!=4 or set(hashes)&set(pilot_hashes):
        raise ValueError("Four distinct human tables are required")
    for file in files:
        if not file.is_relative_to(BOOK) or file.stat().st_mtime<=sealed_after:
            raise ValueError(f"Source must be inside the annotation pack and saved after all three seals: {file}")
    return hashes


def prepare_tables(groups, scans):
    """Accept active rows or explicit unavailable rows for every scan in all four tables."""
    prepared=[]
    scope=[]
    for index,group in enumerate(groups):
        labels=defaultdict(set)
        active=[]
        for row in group:
            ident=key(row,SCAN)
            observer=row.get("observer_id","").strip()
            if ident not in scans:
                raise ValueError(f"Unexpected scan {ident}")
            if observer and ("codex_ai" in observer.lower() or "ai_pilot" in observer.lower()):
                raise ValueError("AI pilot rows are not human annotations")
            if observer:
                active.append(row)
                labels[ident].add("observed")
            elif row.get("exclusion_reason","").strip():
                labels[ident].add("explicitly_missing")
        if set(labels)!=scans:
            raise ValueError(f"Table {index+1} is missing scan dispositions: {sorted(scans-set(labels))}")
        if any(len(states)>1 for states in labels.values()):
            raise ValueError(f"Table {index+1} has a scan marked both observed and missing")
        for (plant,day), states in sorted(labels.items()):
            scope.append(dict(table=FLAGS[index],plant_id=plant,date=day,disposition=next(iter(states))))
        prepared.append(active)
    return prepared,scope


def reference_windows(nodes, chord, arc, windows, scope):
    ids=defaultdict(set)
    for row in nodes:
        ids[key(row,SCAN)].add(row["node_id"])
    span_groups=[]
    for plant,a,b in windows:
        start,stop=(plant,a),(plant,b)
        links=ids[start]&ids[stop]
        e1={k[2:] for k in chord if k[:2]==start}
        e2={k[2:] for k in chord if k[:2]==stop}
        s1={k[2:] for k in arc if k[:2]==start}
        s2={k[2:] for k in arc if k[:2]==stop}
        eligible=sum(r["table"].startswith("nodes") and r["plant_id"]==plant and
                     r["date"] in (a,b) and r["disposition"]=="observed" for r in scope)==4
        span_groups.append(dict(plant_id=plant,date_from=a,date_to=b,dual_round_node_scope=eligible,
                  reference_links=len(links),reference_chord_pairs=len(e1&e2),reference_arc_pairs=len(s1&s2)))
    return span_groups


def xyz(row):
    return [float(row[f"{a}_mm"]) for a in "xyz"]


def metrics_pair(row, version, edge_data):
    if row["status"] not in ("full","local_only"):
        return {}
    if version != "v1_strict":
        return {m:float(row["delta_"+m]) for m in ("S_mm","D_mm","Q_mm") if row.get("delta_"+m) not in (None,"")}
    if row["status"]!="full":
        return {}
    a,b=[edge_data[row[f"{end}_edge"],row["length_method"]] for end in ("source","target")]
    return {m:float(b[f])-float(a[f]) for m,f in (("S_mm","length_mm"),("D_mm","D_mm"),("Q_mm","Q_mm"))
            if a.get(f) not in (None,"") and b.get(f) not in (None,"")}


def compare(version, condition, scans, ref_nodes, chord, arc, windows, bundle, tolerance):
    nodes,edges,associations,growth=bundle
    byscan=defaultdict(list)
    for row in nodes:
        byscan[key(row,SCAN)].append(row)
    win_status={key(r,WIN):r for r in windows}
    matched={}
    meta=dict(version=version,condition=condition)
    daily,nearest,links,spans=[],[],[],[]
    for plant,day in sorted(scans):
        refs=ref_nodes[plant,day]
        guesses=byscan[plant,day]
        matches=match_distance(guesses,refs,tolerance)
        matched[plant,day]={i:j for i,j,_ in matches}
        daily.append(dict(**meta,plant_id=plant,date=day,reference_N=len(refs),candidates=len(guesses),
                          matched=len(matches),hit_rate=len(matches)/len(refs) if refs else None,
                          **numbers([dist for _,_,dist in matches])))
        distances=cdist([xyz(r) for r in refs],[xyz(r) for r in guesses]) if refs and guesses else None
        for i,row in enumerate(refs):
            j=int(np.argmin(distances[i])) if distances is not None else None
            nearest.append(dict(**meta,plant_id=plant,date=day,reference_id=row["node_id"],
                            nearest_id=guesses[j]["node_id"] if j is not None else None,
                            distance_mm=float(distances[i,j]) if j is not None else None))
    for r in associations:
        plant,a,b=key(r,WIN)
        eligible=win_status[plant,a,b]["dual_round_node_scope"]
        source=matched[plant,a].get(r["source_perm_id"])
        target=matched[plant,b].get(r["target_perm_id"])
        links.append(dict(**r,version=version,reference_source=source,reference_target=target,
            in_reference_scope=eligible,matched_correctly=bool(eligible and source is not None and source==target)))
    edge_data={(r["edge_key"],r["method"]):r for r in edges}
    for r in growth:
        p,a,b=key(r,WIN)
        s=tuple(matched[p,a].get(r[f"source_{node}_id"]) for node in ("lower","upper"))
        t=tuple(matched[p,b].get(r[f"target_{node}_id"]) for node in ("lower","upper"))
        value=metrics_pair(r,version,edge_data)
        method=r["length_method"]
        for metric in (("D_mm",) if method=="Chord D" else ("S_mm","D_mm","Q_mm")):
            refs=chord if metric=="D_mm" else arc
            first,second=refs.get((p,a,*s)),refs.get((p,b,*t))
            support=r["status"]
            reference=float(second[metric])-float(first[metric]) if (
                support=="full" and first and second and s==t) else None
            predicted=value.get(metric)
            error=predicted-reference if predicted is not None and reference is not None else None
            spans.append(dict(**r,version=version,metric=metric,domain=support,
                            reference_delta_mm=reference,predicted_delta_mm=predicted,signed_error_mm=error,
                            comparison_state="scored_full" if error is not None else
                            "prediction_only_no_local_reference" if support=="local_only" else "unavailable"))
    return daily,links,spans,nearest


def load_bundle(batch, condition):
    short=out(43,batch)/f"condition_{condition}_predictions"
    long=out("43A",batch)/f"condition_{condition}_predictions"
    return [rows(p) for p in (short/"node_predictions.csv",short/"edge_predictions.csv",
                            short/"association_predictions.csv",long/"longitudinal_growth_predictions.csv")]


def wide(rows_in, groups, columns, roster=None):
    all_rows=defaultdict(list)
    for r in rows_in:
        all_rows[key(r,groups),r["version"]].append(r)
    roster=roster or sorted({k for k,_ in all_rows})
    return [dict(zip(groups,k),**{f"{v}_{name}":value for v in VERSIONS
                   for name,value in columns(k,all_rows[k,v]).items()}) for k in roster]


def score_tables(folder, plan, scans, nodes, edges, arcs, scope, loader=load_bundle, window_scope=None):
    chord={key(r,EDGE):r for r in edges}
    arc={key(r,EDGE):r for r in arcs}
    by_scan=defaultdict(list)
    for r in nodes:
        by_scan[key(r,SCAN)].append(r)
    experiment=plan["E5cd"]
    windows=window_scope if window_scope is not None else reference_windows(
        nodes,chord,arc,[key(r,WIN) for r in experiment["windows"]],scope)
    nd,lk,sp,nn=[],[],[],[]
    for version,batch in VERSIONS.items():
        for condition in ("A","B"):
            groups=compare(version,condition,scans,by_scan,chord,arc,windows,loader(batch,condition),
                           experiment["concordance"]["node_xyz_mm"])
            for destination,group in zip((nd,lk,sp,nn),groups):
                destination.extend(group)
    ref_n=sum(r["reference_links"] for r in windows if r["dual_round_node_scope"])
    def link_metrics(_, group):
        accepted=[r for r in group if r["in_reference_scope"] and r["target_perm_id"]]
        tp=len({(*key(r,WIN),r["reference_source"]) for r in accepted if r["matched_correctly"]})
        return dict(N=ref_n,predicted=len(accepted),TP=tp,precision=tp/len(accepted) if accepted else None,
                    recall=tp/ref_n if ref_n else None,F1=2*tp/(ref_n+len(accepted)) if ref_n else None)
    def error_metrics(_, group):
        error=numbers([r["signed_error_mm"] for r in group if r["signed_error_mm"] is not None])
        return dict(**error,prediction_count=len(group))
    def nearest_metrics(_,group):
        dist=[r["distance_mm"] for r in group if r["distance_mm"] is not None]
        return dict(reference_N=len(group),candidate_available=len(dist),minimum_mm=min(dist,default=None),
                    median_mm=median(dist) if dist else None,
                    p95_mm=float(np.quantile(dist,.95)) if dist else None)
    axes=(("A",),("B",))
    akeys=[(c,m) for (c,) in axes for m in experiment["association_methods"]]
    gkeys=[(c,a,m,k,d) for c,a in akeys for m in experiment["centerline_methods"]
           for k in (("D_mm",) if m=="Chord D" else ("S_mm","D_mm","Q_mm")) for d in ("full","local_only")]
    outputs=[
        ("annotation_scope.csv",scope,("table","plant_id","date","disposition")),
        ("window_reference_scope.csv",windows,WIN),
        ("node_detail.csv",nd,("version","condition",*SCAN)),
        ("node_three_columns.csv",wide(nd,("condition",*SCAN),lambda _,g:
            {k:v for k,v in g[0].items() if k not in ("condition","version",*SCAN)}),("condition",*SCAN)),
        ("association_detail.csv",lk,("version","condition",*WIN)),
        ("association_three_columns.csv",wide(lk,("condition","method"),link_metrics,akeys),("condition","method")),
        ("longitudinal_detail.csv",sp,("version","condition",*WIN,"metric","domain")),
        ("longitudinal_three_columns.csv",wide([r for r in sp if r["domain"] in ("full","local_only")],
          ("condition","association_method","length_method","metric","domain"),error_metrics,gkeys),
          ("condition","association_method","length_method","metric","domain")),
        ("nearest_node_distances.csv",nn,("version","condition",*SCAN)),
        ("nearest_three_columns.csv",wide(nn,("condition",),nearest_metrics,axes),("condition",)),
    ]
    for name,data,fields in outputs:
        table(folder/name,data,fields,sealed=True)
    return dict(reference_nodes=len(nodes),reference_chords=len(edges),reference_arcs=len(arcs),
                fixed_link_N=ref_n,scored_full_rows=sum(r["signed_error_mm"] is not None for r in sp))


def window_preflight(plan,nodes,edges,arcs,scope):
    windows=[key(row,WIN) for row in plan["E5cd"]["windows"]]
    if len(set(windows))!=len(windows) or len(windows)!=plan["scoring"]["registered_windows"]:
        raise ValueError("The preregistered window roster is inconsistent")
    scans={tuple(row) for row in plan["scans"]}
    if any((p,a) not in scans or (p,b) not in scans for p,a,b in windows):
        raise ValueError("A preregistered window endpoint is absent from the scan roster")
    return reference_windows(nodes,{key(r,EDGE):r for r in edges},{key(r,EDGE):r for r in arcs},windows,scope)


def score(files):
    assert_preunblind()
    if MARKER.exists() or HOME.exists():
        raise FileExistsError("Formal scoring was already started")
    prior=[verify_v1("e5cd"),verify_v2("e5cd"),verify_v3(check_baseline=False)]
    stamp=max(datetime.fromisoformat(d["sealed_at"]).timestamp() for _,d in prior)
    # Pilot digests are screened by the parent before entering this isolated scorer.
    hashes=check_files(files,stamp)
    plan=verified_protocol(check_baseline=False)
    scans={tuple(x) for x in plan["scans"]}
    groups,scope=prepare_tables([rows(p) for p in files],scans)
    nodes,edges,arcs,rejected,repeat=adjudicate(*groups,plan["E5cd"]["concordance"])
    window_scope=window_preflight(plan,nodes,edges,arcs,scope)
    if hashes!=[sha(path) for path in files]:
        raise RuntimeError("A human table changed after validation")
    stage=Path(mkdtemp(prefix="formal_",dir=HOME.parent))
    for name, group, fields in (("nodes_consensus.csv",nodes,(*SCAN,"node_id","x_mm","y_mm","z_mm")),
                                 ("chord_consensus.csv",edges,(*EDGE,"D_mm")),
                                 ("arc_consensus.csv",arcs,(*EDGE,"S_mm","D_mm","Q_mm")),
                                 ("reference_exclusions.csv",rejected,("key","reason"))):
        table(stage/name,group,fields,sealed=True)
    table(stage/"window_reference_preflight.csv",window_scope,WIN,sealed=True)
    put(stage/"reference_seal.json",dict(sealed_at=now(),source_hashes=dict(zip(map(str,files),hashes)),
        consensus_hashes={p.name:sha(p) for p in stage.iterdir()},repeatability=repeat,
        node_coordinate=plan["scoring"]["node_reference"]))
    gate=dict(at=now(),prediction_seals={v:sha(p) for v,(p,_) in zip(VERSIONS,prior)},
              reference_sha256=sha(stage/"reference_seal.json"))
    put(MARKER,gate)
    put(stage/"unblind_started.json",gate)
    outcome=score_tables(stage,plan,scans,nodes,edges,arcs,scope,window_scope=window_scope)
    put(stage/"unblind_completed.json",dict(at=now(),status="scored_once_three_versions",**outcome))
    stage.rename(HOME)


def selftest(directory):
    from stage7_v3_e5cd_geometry import test_geometry
    from stage7_v3_e5cd_execution import ADAPTER, program_files
    plan=verified_protocol()
    checks=[*consensus_tests(),*test_geometry(read(ADAPTER)["geometry"])]
    scans={("T01","03-19"),("T01","03-21")}
    base=[dict(plant_id=p,date=d,observer_id="",exclusion_reason="fixture_unobservable") for p,d in sorted(scans)]
    _,scope=prepare_tables([base]*4,scans)
    try:
        prepare_tables([base[:1],base,base,base],scans)
    except ValueError:
        checks.append("missing_scan_disposition_rejected")
    else:
        raise AssertionError("Incomplete fixture accepted")
    def bundle(batch, condition):
        nodes=[dict(plant_id="T01",date=d,node_id=n,x_mm=0.,y_mm=0.,z_mm=z)
               for d in ("03-19","03-21") for n,z in (("1",10.),("2",20.))]
        edges=[dict(edge_key=k,method="PCC",length_mm=l,D_mm=l,Q_mm=0.) for k,l in (("from",10.),("to",12.))]
        a=dict(condition=condition,plant_id="T01",date_from="03-19",date_to="03-21",method="ITA-Full",source_perm_id="1",target_perm_id="1")
        g=dict(condition=condition,plant_id="T01",date_from="03-19",date_to="03-21",association_method="ITA-Full",length_method="PCC",
               source_lower_id="1",source_upper_id="2",target_lower_id="1",target_upper_id="2",
               source_edge="from",target_edge="to",status="full",delta_S_mm=2.,delta_D_mm=2.,delta_Q_mm=0.)
        return nodes,edges,[a],[g,dict(g,status="local_only")]
    p=dict(plan,E5cd=dict(plan["E5cd"],windows=[dict(zip(WIN,("T01","03-19","03-21")))]))
    positive_scope=[dict(r,disposition="observed") for r in scope]
    refs=bundle(V1,"A")[0]
    lengths=[dict(plant_id="T01",date=date,lower_id="1",upper_id="2",D_mm=l,S_mm=l,Q_mm=0.)
             for date,l in (("03-19",10.),("03-21",12.))]
    for name, n, e, a, sc in (("fixture_zero",[],[],[],scope),("fixture_valid",refs,lengths,lengths,positive_scope)):
        folder=directory/name
        result=score_tables(folder,p,scans,n,e,a,sc,loader=bundle)
        actual=0 if name=="fixture_zero" else 18
        assert result["scored_full_rows"]==actual, result
        partial=[r for r in rows(folder/"longitudinal_detail.csv") if r["domain"]=="local_only"]
        assert partial and all(not r["signed_error_mm"] for r in partial)
        assert {r["version"] for r in partial}==set(VERSIONS)
    checks.extend(["three_column_nonempty_metrics","zero_valid_reference_records","local_only_separate"])
    paths=[directory/f"timestamp_fixture_{i}" for i in range(4)]
    for i,file in enumerate(paths):
        file.write_text(f"synthetic {i}\n")
    global BOOK
    original=BOOK
    BOOK=directory
    try:
        check_files(paths,0)
        try:
            check_files(paths,max(q.stat().st_mtime for q in paths))
        except ValueError:
            checks.append("strict_seal_chronology")
        else:
            raise AssertionError("Equal timestamp accepted")
    finally:
        BOOK=original
    from unittest.mock import patch
    with patch("stage7_v3_e5cd_execution.out",lambda *args:directory/"legacy"):
        mark=directory/"legacy/human_unblinded/unblind_started.json"
        mark.parent.mkdir(parents=True)
        mark.write_text("synthetic\n")
        try:
            assert_preunblind()
        except RuntimeError:
            checks.append("legacy_unblind_refused")
        else:
            raise AssertionError("Legacy reveal was missed")
    point=dict(node_id="fixed",x_mm=0.,y_mm=0.,z_mm=0.)
    assert not match_distance([point],[dict(point,z_mm=2.501)],2.5)
    roster={tuple(r) for r in plan["scans"]}
    blanks=[dict(plant_id=p,date=d,observer_id="",exclusion_reason="fixture_missing") for p,d in roster]
    _,statuses=prepare_tables([blanks]*4,roster)
    windows=window_preflight(plan,[],[],[],statuses)
    assert len(windows)==14 and all(not r["dual_round_node_scope"] and not r["reference_links"] for r in windows)
    checks.extend(["over_threshold_node_rejected","fourteen_window_preflight_before_reveal"])
    name="unit_test_receipt_v3_formal_entry.json" if SEAL.is_file() else "unit_test_receipt_v3.json"
    put(out(43)/name,dict(at=now(),passed=True,scope="synthetic_only",
        checks=checks,protocol_sha256=sha(PROTOCOL),program_sha256=program_files()))
    print(f"{len(checks)} synthetic checks passed",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--fixture-directory",type=Path)
    parser.add_argument("--score-in-sandbox",action="store_true",help=argparse.SUPPRESS)
    for tag in FLAGS:
        parser.add_argument("--"+tag,type=Path)
    args=parser.parse_args()
    if args.self_test:
        if args.fixture_directory is None or not args.fixture_directory.resolve().is_relative_to(LOG):
            parser.error("Use a v3 synthetic fixture scratch directory")
        selftest(args.fixture_directory)
        return
    files=[getattr(args,t.replace("-","_")) for t in FLAGS]
    if not all(files):
        parser.error("Four completed human annotation files are required")
    files=[p.resolve() for p in files]
    if args.score_in_sandbox:
        score(files)
    else:
        from stage7_v3_e5cd_execution import run_worker
        assert_preunblind()
        prior=[verify_v1("e5cd"),verify_v2("e5cd"),verify_v3(check_baseline=False)]
        stamp=max(datetime.fromisoformat(d["sealed_at"]).timestamp() for _,d in prior)
        check_files(files,stamp,read(PILOT/"pilot_sha256.json")["files"].values())
        params=[v for flag,src in zip(FLAGS,files) for v in ("--"+flag,src)]
        allocations=[out(i,b)/f"condition_{c}_predictions" for b in VERSIONS.values() for i in (43,"43A") for c in ("A","B")]
        read_files=[ROOT/k for _,d in prior for k in d["files"]]
        extra=list({p.parent for p in read_files if not any(p.is_relative_to(x) for x in allocations)})
        attempt=1
        while (LOG/"workers"/f"formal_human_{attempt}").exists():
            attempt+=1
        run_worker(f"formal_human_{attempt}",Path(__file__).name,["--score-in-sandbox",*params],
              writable=[HOME.parent],readable=[*files,*allocations,*extra,BOOK/"scan_roster.csv"],scoring=True)


if __name__=="__main__":
    main()
