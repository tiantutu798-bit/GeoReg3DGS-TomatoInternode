"""Predict main-axis structure and growth from isolated external laser conditions."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from stage7_execution import CONFIG, PROTOCOL, ROOT, now, out, put, read, sha, table
from stage7_e5a_wur import measure_laser
from stage7_leaf_association import days, fit_registration, make_cloud_cache, record_pair

ADAPTER = CONFIG/"stage7_e5cd_laser_adapter_v1.json"
CD = out(43)


def preset():
    put(ADAPTER, dict(registered_at=now(), protocol_sha256=sha(PROTOCOL),
        roles=dict(A="XYZ-only gross axis and lateral tubular supports",
                   B="stem surface plus reindexed leaf geometry"),
        pure_pcc_config="configs/stage5_pcc_preregistration_20261207_v4.json",
        source_linkage=dict(PCC="stage5_pcc_v4_centerline.py", TreeQSM="stage5_pcc_v4_treeqsm_adapter.py",
            R0_R4="stage7_leaf_association.py",
            biological_scope="strictly candidate evaluation pending blinded human reference"),
        medians_mm=dict(slice=2., core_radius=7., local_link=8., node_spacing=5., branch_annulus=[5.,19.]),
        unlabeled_filter=dict(ground_quantile=.75, upper_quantile=.997, voxel_mm=.40,
            min_branch_voxels=7, branch_azimuth_deg=45),
        condition_B_leaf_near_axis_gap_mm=7., voxel_axis_roi_mm=.40,
        centerline_methods=["Chord D","MST","TreeQSM-Stem","Independent Spline","Azimuth-Balanced","PCC"]))


def voxel(points,mm):
    if not len(points):
        return points
    _, index=np.unique(np.floor(points/mm).astype(np.int32),axis=0,return_index=True)
    return points[index].astype(float)


def dense_xy(points,mm):
    cells, inv, n=np.unique(np.floor(points[:,:2]/mm).astype(np.int32),axis=0,return_inverse=True,return_counts=True)
    return np.median(points[inv==np.argmax(n),:2],axis=0)


def modal_axis(points, spec):
    low,high=np.quantile(points[:,2],[spec["unlabeled_filter"]["ground_quantile"],
                                     spec["unlabeled_filter"]["upper_quantile"]])
    if high-low<5.:
        return np.empty((0,3)),np.empty((0,3))
    keep=points[(points[:,2]>low) & (points[:,2]<high+4.)]
    domain=voxel(keep,spec["unlabeled_filter"]["voxel_mm"])
    interval=spec["medians_mm"]["slice"]
    core=spec["medians_mm"]["core_radius"]
    bins=np.floor((domain[:,2]-low)/interval).astype(int)
    base=domain[bins<=max(3,int(.1*(high-low)/interval))]
    if len(base)<10:
        return np.empty((0,3)),domain
    running=dense_xy(base,3.); axis=[]
    gaps=0
    for k in range(int(bins.max())+1):
        slab=domain[bins==k]
        distances=np.linalg.norm(slab[:,:2]-running,axis=1)
        local=slab[distances<=core]
        if len(local)<4:
            gaps+=1
            if gaps>=3 and len(axis)>3:
                break
            continue
        gaps=0
        seed=dense_xy(local,max(1.,core/3.))
        circle=local[np.linalg.norm(local[:,:2]-seed,axis=1)<core*.7]
        center=np.median(circle,axis=0)
        if len(axis) and np.linalg.norm(center[:2]-running)>spec["medians_mm"]["local_link"]:
            break
        running=center[:2]
        axis.append(center)
    return np.asarray(axis).reshape(-1,3),domain


def axial_nodes(axis,domain,spec):
    if len(axis)<3:
        return []
    tree=cKDTree(axis)
    d, j=tree.query(domain)
    low,high=spec["medians_mm"]["branch_annulus"]
    shell=domain[(d>=low)&(d<high)]
    loc=j[(d>=low)&(d<high)]
    vectors=shell-axis[loc]
    phase=(np.arctan2(vectors[:,1],vectors[:,0])+2*np.pi)%(2*np.pi)
    az=np.floor(phase/(np.pi/4)).astype(int)%8
    count=np.zeros((len(axis),8))
    np.add.at(count,(loc,az),1.)
    evidence=np.max(count+np.roll(count,1,axis=1)*.5,axis=1)
    peaks,_=find_peaks(evidence, height=spec["unlabeled_filter"]["min_branch_voxels"],
                       distance=max(2,int(spec["medians_mm"]["node_spacing"]/spec["medians_mm"]["slice"])),
                       prominence=3.)
    found=[]
    for k in peaks:
        sector=int(np.argmax(count[k]))
        mask=(loc==k)&((az==sector)|(az==(sector+1)%8)|(az==(sector-1)%8))
        local=shell[mask]
        if not len(local):
            continue
        anchor=axis[k]
        direction=np.median(local,axis=0)-anchor
        direction/=max(1e-9,np.linalg.norm(direction))
        found.append(dict(id=len(found)+1,attachment_mm=anchor.tolist(),axis_point_mm=anchor.tolist(),
            direction=direction.tolist(),azimuth_rad=float(np.arctan2(direction[1],direction[0])),
            attach_height=k/(len(axis)-1),confidence=float(min(1.,evidence[k]/25.)),
            bbox_mm=[local.min(axis=0).tolist(),local.max(axis=0).tolist()]))
    return found


def semantic_nodes(meta, spec):
    result=[]
    for leaf in sorted(meta["leaves"],key=lambda row: row["axis_point_mm"][2]):
        if leaf["stem_gap_mm"]>spec["condition_B_leaf_near_axis_gap_mm"]:
            continue
        item=dict(leaf,attachment_mm=leaf["axis_point_mm"])
        if result and (item["axis_point_mm"][2]-result[-1]["axis_point_mm"][2])<spec["medians_mm"]["node_spacing"]:
            if item["confidence"]>result[-1]["confidence"]:
                result[-1]=item
        else:
            result.append(item)
    return result


def day_prediction(plant,day,condition,spec,file_root,settings):
    raw=np.load(CD/"condition_a_input"/f"{plant}_{day}.npy",mmap_mode="r",allow_pickle=False)
    ordinal=f"{plant}_{day}"
    if condition=="A":
        axis,domain=modal_axis(raw,spec)
        nodes=axial_nodes(axis,domain,spec)
        cloud=domain
        stem=domain[cKDTree(axis).query(domain)[0]<spec["medians_mm"]["core_radius"]] if len(axis) else domain[:0]
    else:
        folder=CD/"condition_b_input"
        meta=read(folder/f"{ordinal}_features.json")
        ids=np.load(folder/f"{ordinal}_ids.npy",mmap_mode="r",allow_pickle=False)
        axis=np.asarray(meta["stem_axis_mm"])
        nodes=semantic_nodes(meta,spec)
        cloud=voxel(raw[ids>0],3.)
        stem=voxel(raw[ids==1],spec["voxel_axis_roi_mm"])
        del ids
    del raw
    if not len(cloud):
        raise RuntimeError(f"No processed geometry in {plant} {day} {condition}")
    graph=dict(plant=plant,date=day,stem_axis_mm=axis.tolist(),leaves=nodes,
               cloud=cloud if len(axis) else cloud[:max(3,min(len(cloud),20))])
    if not len(axis):
        graph["stem_axis_mm"]=[np.median(graph["cloud"],axis=0).tolist()]
    records=[]
    methods={"MST":"MST_sections","TreeQSM-Stem":"TreeQSM","Independent Spline":"independent_spline",
             "Azimuth-Balanced":"azimuth_balanced_only","PCC":"PCC"}
    for a,b in zip(nodes,nodes[1:]):
        tips=np.array([a["axis_point_mm"],b["axis_point_mm"]])
        local=axis[(axis[:,2]>tips[0,2])&(axis[:,2]<tips[1,2])]
        path=np.vstack((tips[0],local,tips[1]))
        chord=float(np.linalg.norm(tips[1]-tips[0]))
        key=f"{plant}_{day}_{a['id']}_{b['id']}"
        solve=measure_laser(path,stem,settings,file_root/"treeqsm_fits",key,skip_failed_geometry_gate=True)
        for method,data in [("Chord D",dict(status="full",S_mm=chord,Q_mm=0.,endpoints_mm=tips.tolist())),
                             *((name,solve[core]) for name,core in methods.items())]:
            records.append(dict(plant_id=plant,date=day,condition=condition,edge_key=key,
                lower_id=a["id"],upper_id=b["id"],method=method,status=data["status"],D_mm=chord,
                length_mm=data.get("S_mm"),Q_mm=data.get("Q_mm"),support_fraction=data.get("support_fraction"),
                reason=data.get("reason",data["status"] if data["status"]!="full" else "")))
        put(file_root/"fit_receipts"/f"{key}.json",solve)
    return graph,records


def prediction(condition,destination):
    contract=read(PROTOCOL)
    spec=read(ADAPTER)
    if sha(PROTOCOL)!=spec["protocol_sha256"]:
        raise RuntimeError("Laser adapter contract no longer matches the primary protocol")
    cfg=read(ROOT/spec["pure_pcc_config"])
    seq=defaultdict(list)
    for r in contract["E5cd"]["windows"]:
        seq[r["plant_id"]].append(r)
    all_nodes, all_edges, matches, growth, summary=[],[],[],[],[]
    leaf_settings=contract["E5b"]
    for plant,windows in sorted(seq.items()):
        graph_index={}
        for day in sorted({r[c] for r in windows for c in ("date_from","date_to")}):
            graph,records=day_prediction(plant,day,condition,spec,destination,cfg)
            graph_index[day]=graph
            all_edges.extend(records)
            for node in graph["leaves"]:
                all_nodes.append(dict(plant_id=plant,date=day,condition=condition,node_id=node["id"],
                                x_mm=node["axis_point_mm"][0],y_mm=node["axis_point_mm"][1],
                                z_mm=node["axis_point_mm"][2],confidence=node["confidence"]))
            for method in spec["centerline_methods"]:
                group=[r for r in records if r["method"]==method]
                summary.append(dict(condition=condition,plant_id=plant,date=day,method=method,
                    predicted_nodes=len(graph["leaves"]),candidate_internodes=len(group),
                    valid_full_lengths=sum(r["status"]=="full" for r in group),
                    scope="prediction_coverage_without_reference"))
            print(f"{condition} {plant} {day}: {len(graph['leaves'])} candidate nodes",flush=True)
        make_cloud_cache(graph_index.values(),leaf_settings)
        history={}
        edge_index={(r["date"],str(r["lower_id"]),str(r["upper_id"]),r["method"]):r for r in all_edges if r["plant_id"]==plant}
        for w in windows:
            a,b=(graph_index[w[k]] for k in ("date_from","date_to"))
            reg=fit_registration(a,b,leaf_settings)
            for method in contract["E5cd"]["association_methods"]:
                vals,history[method]=record_pair(a,b,leaf_settings,reg,method,"laser_structure",history.get(method))
                matches.extend(dict(r,condition=condition) for r in vals)
                by_source={str(x["source_perm_id"]):str(x["target_perm_id"]) for x in vals if x["target_perm_id"] is not None}
                for (date,lo,hi,length_method), source in edge_index.items():
                    if date!=w["date_from"]:
                        continue
                    target=edge_index.get((w["date_to"],by_source.get(lo),by_source.get(hi),length_method))
                    valid=target is not None and source["status"]==target["status"]=="full"
                    growth.append(dict(condition=condition,plant_id=plant,date_from=a["date"],date_to=b["date"],
                        delta_t_days=days(a["date"],b["date"]),association_method=method,length_method=length_method,
                        source_lower_id=lo,source_upper_id=hi,target_lower_id=by_source.get(lo),target_upper_id=by_source.get(hi),
                        source_edge=source["edge_key"],target_edge=target["edge_key"] if target else None,
                        status="full" if valid else "no_valid_adjacent_pair",
                        delta_L_mm=target["length_mm"]-source["length_mm"] if valid else None))
    table(destination/"node_predictions.csv",all_nodes,("plant_id","date","condition","node_id","x_mm","y_mm","z_mm"))
    table(destination/"edge_predictions.csv",all_edges,
          ("plant_id","date","condition","edge_key","lower_id","upper_id","method","status","length_mm"))
    table(destination/"association_predictions.csv",matches,
          ("plant_id","date_from","date_to","condition","method","source_perm_id","target_perm_id"))
    table(destination/"longitudinal_growth_predictions.csv",growth,("plant_id","condition","status","delta_L_mm"))
    table(destination/"prediction_coverage_summary.csv",summary)
    put(destination/"input_and_method_scope.json",dict(condition=condition, name=spec["roles"][condition],
        site="Pheno4D", status="predictions_without_human_ground_truth", adapter_sha256=sha(ADAPTER),
        available_dates=len(seq)*3, windows=sum(map(len,seq.values())),
        length_change_scope="paired single-date estimates of matched adjacent endpoints; common-window PCC support is not separately validated",
        root_event_modality="sampled raw laser geometry" if condition=="A" else "main-stem semantic and per-date reindexed leaf geometry"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preregister","predict"))
    parser.add_argument("condition",nargs="?",choices=("A","B"))
    parser.add_argument("destination",nargs="?",type=Path)
    args=parser.parse_args()
    if args.action=="preregister":
        preset()
    else:
        prediction(args.condition,args.destination)
