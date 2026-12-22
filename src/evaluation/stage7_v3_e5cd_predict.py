"""Run the registered laser front end with frozen association and paired PCC."""
import argparse
from collections import defaultdict
import math

import numpy as np

from stage5_pcc_v4_treeqsm_adapter import verify
from stage7_leaf_association import days, fit_registration, make_cloud_cache
from stage7_v2_e5b import record_pair
from stage7_v2_e5cd import METHODS, PENDING, co_support
from stage7_v2_geometry import laser_input, measure, normalize_logs, scaled
from stage7_v3_e5cd_execution import ADAPTER, FROZEN, LOG, SOURCE, out, put, read, sha, table, verified_protocol
from stage7_v3_e5cd_geometry import branch_nodes, ground, ground_z, trace, voxel


def fit_internode(path, stem, base, spec, folder, key):
    inputs,radius=laser_input(path,stem,base,spec["r0_quantile"])
    adapted,kappa=scaled(base,spec,radius,inputs[0].length)
    try:
        fits=measure(inputs,radius,adapted,folder,key,mst=True,skip_unsupported_tree=True)
    except RuntimeError:
        selection=folder/"selection.json"
        if not selection.is_file() or read(selection).get("exit_code")!=0:
            raise
        # Repeat only the geometric section fits. All five failed Octave model
        # hypotheses are retained and the native process is not run again.
        from stage7_v2_geometry import endpoint_band, interval_measure, native_spacing, section_profile, spans, station_grid
        axis,points,u,bits=inputs
        step=native_spacing(axis,points,u,bits,adapted)/axis.length
        band=endpoint_band(axis,points,bits,adapted["support"])
        grid=station_grid(step)
        actual=float(grid[0]) if len(grid) else 1.
        fits={}
        for balanced,names in ((False,("independent_spline","MST_sections")),(True,("azimuth_balanced_only","PCC"))):
            sections=section_profile(axis,points,u,bits,grid,adapted,balanced,band)
            support=spans(grid,np.asarray([r["status"]=="supported" for r in sections],dtype=bool),
                          [axis.length],adapted,band)
            for method in names:
                r=dict(status="rejected",reason="insufficient_continuous_support",
                       support_fraction=support["support_fraction"],max_gap_mm=support["max_gap_mm"])
                if support["full"]:
                    try:
                        r.update(interval_measure(method,grid,sections,support["indices"],[0.,1.],
                                                  axis.points[[0,-1]],actual,adapted),status="full",reason="")
                    except ValueError as error:
                        r["reason"]=str(error)
                fits[method]=r
        fits["TreeQSM"]=dict(read(selection),status="treeqsm_invalid_model_hypotheses")
        normalize_logs(folder)
    return inputs,radius,adapted,kappa,fits


def single_graph(plant, day, condition, settings, base, dest):
    ordinal=f"{plant}_{day}"
    s=settings["geometry"]
    spec=settings["frozen_centerline_adapter"]
    raw=np.load(SOURCE/"condition_a_input"/f"{ordinal}.npy",mmap_mode="r",allow_pickle=False)
    if condition=="A":
        coefficients,origin,peak,floor_status=ground(raw,s)
        heights=raw[:,2]-ground_z(raw,coefficients,origin)
        foreground=raw[heights>s["floor_clearance"]]
        reference_floor=float(coefficients[2])
        domain=voxel(foreground,s["voxel"])
        floor_height=domain[:,2]-ground_z(domain,coefficients,origin)
        minimum=s["floor_clearance"]
    else:
        ids=np.load(SOURCE/"condition_b_input"/f"{ordinal}_ids.npy",mmap_mode="r",allow_pickle=False)
        if ids.shape!=(len(raw),):
            raise RuntimeError(f"XYZ and semantic cache differ: {ordinal}")
        foreground=raw[ids>0]
        domain=voxel(raw[ids==1],s["voxel"])
        if not len(domain):
            raise RuntimeError(f"Frozen semantic cache contains no stem class: {ordinal}")
        reference_floor=float(domain[:,2].min())
        floor_height=domain[:,2]-reference_floor
        minimum=0.
        floor_status,peak="semantic_stem_minimum",None
        coefficients,origin=None,None
    cloud=voxel(foreground,s["registration_voxel"])
    if len(cloud)<3:
        raise RuntimeError(f"Empty foreground in sealed source scan: {ordinal} {condition}")
    highest=float(np.max(foreground[:,2]))
    robust_top=float(np.quantile(foreground[:,2],s["upper_extent_quantile"]))
    traced=trace(domain,floor_height,minimum,s)
    nodes,records=[],[]
    stem=domain[:0]
    rejections={}
    if traced:
        nodes,stem,rejections=branch_nodes(domain,traced,condition,s)
    else:
        rejections={"unavailable_axis":1}
    stations=traced.stations if traced else np.array([np.median(cloud,axis=0)])
    zmin,zmax=(float(stations[:,2].min()),float(stations[:,2].max())) if traced else (None,None)
    inversion=sum(a["axis_point_mm"][2]>=b["axis_point_mm"][2] for a,b in zip(nodes,nodes[1:]))
    pred_z=[n["axis_point_mm"][2] for n in nodes]
    quant=np.quantile(pred_z,[0,.25,.5,.75,1.]).tolist() if pred_z else [None]*5
    health=dict(condition=condition,plant_id=plant,date=day,z_soil_plane_mm=reference_floor if condition=="A" else None,
        z_height_baseline_mm=reference_floor,z_plant_max_mm=highest,z_plant_robust_mm=robust_top,
        axis_z_min=zmin,axis_z_max=zmax,axis_height_coverage=(zmax-zmin)/max(1.,robust_top-reference_floor) if traced else 0.,
        axis_terminal=traced.terminal if traced else "no_supported_core_seed",axis_bridges=len(traced.bridges) if traced else 0,
        axis_observed_stations=int(traced.measured.sum()) if traced else 0,
        arc_adjacencies_conflicting_with_z=inversion,n_nodes=len(nodes),
        z_min=quant[0],z_p25=quant[1],z_median=quant[2],z_p75=quant[3],z_max=quant[4],
        candidate_edges=max(0,len(nodes)-1),surface_points=len(stem))
    put(dest/"structure_receipts"/f"{ordinal}.json",dict(health=health,z_soil_peak_mm=peak,floor_status=floor_status,
        soil_coefficients=coefficients.tolist() if coefficients is not None else None,
        floor_xy_origin=origin.tolist() if origin is not None else None,
        stem_axis_mm=stations.tolist() if traced else [],r_local_mm=traced.radii.tolist() if traced else [],
        measured_stations=traced.measured.tolist() if traced else [],bridges=traced.bridges if traced else [],
        rejected_components=rejections,accepted_nodes=nodes))
    graph = dict(plant=plant,date=day,stem_axis_mm=stations,leaves=nodes,cloud=cloud,edges={},health=health)
    for a,b in zip(nodes,nodes[1:]):
        tips=np.array([a["axis_point_mm"],b["axis_point_mm"]])
        u1,u2=a["arc_mm"]/traced.axis.length,b["arc_mm"]/traced.axis.length
        sub=traced.axis.grid[(traced.axis.grid>u1+1e-5)&(traced.axis.grid<u2-1e-5)][::5]
        path=np.vstack((tips[0],traced.axis.curve(sub),tips[1]))
        chord=math.dist(*tips)
        identity=str(a["id"]),str(b["id"])
        key=f"{ordinal}_{identity[0]}_{identity[1]}"
        inputs,r0,adapted,kappa,fits=fit_internode(path,stem,base,spec,dest/"treeqsm_fits"/key,key)
        chord_row=dict(status="full",S_mm=chord,D_mm=chord,Q_mm=0.,endpoints_mm=tips.tolist())
        graph["edges"][identity]=dict(key=key,radius=r0,inputs=inputs,chord=chord_row,tree=fits["TreeQSM"])
        for label, method in METHODS.items():
            data = fits[method] if method else chord_row
            records.append(dict(plant_id=plant,date=day,condition=condition,edge_key=key,lower_id=identity[0],
                upper_id=identity[1],method=label,status=data["status"],D_mm=chord,length_mm=data.get("S_mm"),
                Q_mm=data.get("Q_mm"),support_fraction=data.get("support_fraction",data.get("official_surface_coverage")),
                reason=data.get("reason","" if data["status"]=="full" else data["status"]),
                r0_mm=r0,kappa=kappa,L_axis_mm=inputs[0].length,gap_threshold_mm=adapted["support"]["max_gap_mm"]))
        put(dest/"fit_receipts"/f"{key}.json",dict(key=key,r0_mm=r0,kappa=kappa,tips_mm=tips.tolist(),fits=fits))
    return graph,records


def prediction(condition):
    dest = out(43) / f"condition_{condition}_predictions"
    longitudinal = out("43A") / f"condition_{condition}_predictions"
    contract = verified_protocol(check_baseline=False)
    settings, base = read(ADAPTER), read(FROZEN)
    spec = settings["frozen_centerline_adapter"]
    verify(base["treeqsm"])
    seq = defaultdict(list)
    for r in contract["E5cd"]["windows"]:
        seq[r["plant_id"]].append(r)
    all_nodes, all_edges, matches, growth, daily_summary, pair_summary, health = [], [], [], [], [], [], []
    methods = contract["E5cd"]["association_methods"]
    for plant, windows in sorted(seq.items()):
        graphs = {}
        for day in sorted({r[c] for r in windows for c in ("date_from", "date_to")}):
            graph, records = single_graph(plant, day, condition, settings, base, dest)
            health.append(graph["health"])
            graphs[day] = graph
            all_edges.extend(records)
            for node in graph["leaves"]:
                x,y,z = node["axis_point_mm"]
                all_nodes.append(dict(plant_id=plant, date=day, condition=condition, node_id=node["id"],
                                      x_mm=x, y_mm=y, z_mm=z, confidence=node["confidence"], axis_arc_mm=node["arc_mm"],
                                      branch_count=node["branch_count"]))
            for method in METHODS:
                group = [r for r in records if r["method"] == method]
                daily_summary.append(dict(condition=condition, plant_id=plant, date=day, method=method,
                    predicted_nodes=len(graph["leaves"]), candidate_internodes=len(group),
                    valid_full_lengths=sum(r["status"] == "full" for r in group), scope=PENDING))
            print(f"{condition} {plant} {day}: {len(graph['leaves'])} candidate nodes", flush=True)
        make_cloud_cache(graphs.values(), contract["E5b"])
        history = {}
        for window in windows:
            a, b = (graphs[window[k]] for k in ("date_from", "date_to"))
            registration = fit_registration(a, b, contract["E5b"]) if a["leaves"] and b["leaves"] else None
            for method in methods:
                group = []
                vals, history[method] = record_pair(a, b, contract["E5b"], registration, method,
                                                    "laser_structure", history.get(method))
                matches.extend(dict(r, condition=condition) for r in vals)
                mapped = {str(x["source_perm_id"]):str(x["target_perm_id"])
                          for x in vals if x["target_perm_id"] is not None}
                for (lo, hi), source in a["edges"].items():
                    target = b["edges"].get((mapped.get(lo), mapped.get(hi)))
                    if target is None:
                        receipt = None
                        solve = {name: dict(status="no_valid_adjacent_pair", delta={}, reason="")
                                 for name in METHODS}
                    else:
                        receipt = longitudinal / "paired_fits" / f"{source['key']}__{target['key']}.json"
                        solve = co_support(source, target, base, spec, receipt)
                    for length_method, output in solve.items():
                        delta = output["delta"] if "delta" in output else {}
                        u = output.get("u_interval")
                        row = dict(condition=condition, plant_id=plant, date_from=a["date"], date_to=b["date"],
                            delta_t_days=days(a["date"], b["date"]), association_method=method,
                            length_method=length_method, source_lower_id=lo, source_upper_id=hi,
                            target_lower_id=mapped.get(lo), target_upper_id=mapped.get(hi), source_edge=source["key"],
                            target_edge=target["key"] if target else None, adjacent_pair=int(target is not None),
                            status=output["status"], reason=output["reason"], u_min=u[0] if u else None,
                            u_max=u[1] if u else None, delta_L_mm=delta.get("D_mm" if length_method == "Chord D" else "S_mm"),
                            delta_S_mm=delta.get("S_mm"), delta_D_mm=delta.get("D_mm"), delta_Q_mm=delta.get("Q_mm"),
                            fit_receipt=receipt.name if receipt else None)
                        group.append(row)
                growth.extend(group)
                for length_method in METHODS:
                    items = [r for r in group if r["length_method"] == length_method]
                    pair_summary.append(dict(condition=condition, plant_id=plant, date_from=a["date"], date_to=b["date"],
                        association_method=method, length_method=length_method, candidate_source_edges=len(items),
                        matched_adjacent_pairs=sum(r["adjacent_pair"] for r in items),
                        full=sum(r["status"] == "full" for r in items), local_only=sum(r["status"] == "local_only" for r in items),
                        scope=PENDING))
    table(dest / "node_predictions.csv", all_nodes, ("plant_id","date","condition","node_id"))
    table(dest / "edge_predictions.csv", all_edges, ("plant_id","date","condition","edge_key","method"))
    table(dest / "association_predictions.csv", matches, ("plant_id","date_from","date_to","condition","method"))
    table(dest / "prediction_coverage_summary.csv", daily_summary)
    table(longitudinal / "longitudinal_growth_predictions.csv", growth,
          ("plant_id","condition","status","delta_L_mm"))
    table(longitudinal / "prediction_coverage_summary.csv", pair_summary)
    put(dest / "prediction_completed.json", dict(condition=condition, status=PENDING, adapter_sha256=sha(ADAPTER),
        days=len(daily_summary)//len(METHODS), windows=sum(map(len, seq.values())), pair_evaluator="native evaluate_pair",
        no_manual_reference_access=True))
    table(dest/"structure_health.csv",health)
    put(dest/"input_and_method_scope.json",dict(
        scope=PENDING,condition=condition,association=methods,centerline=list(METHODS),
        node_coordinate="stem axis centre at lateral root, stratified by available measured support",
        axial_adjacency="arc length",association_order="frozen world-Z",leaf_soft_link=False,
        shape_scope="candidate output geometry pending independent human adjudication"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("A", "B"))
    prediction(parser.parse_args().condition)
