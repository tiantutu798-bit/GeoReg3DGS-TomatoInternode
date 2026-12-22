"""Exercise v7 geometric hypotheses and identity recovery on independent synthetic graphs."""
import argparse
from importlib import import_module

import numpy as np

from ita_common import save

frames = import_module("16_ita_alignment_and_candidates_v7_3")
solver = import_module("18_ita_joint_milp_v7_3")
seq = import_module("19_ita_multiday_recovery_v7_3")


def build(heights, angles, shift=0., yaw=0., low=0., top=72., weak=(), sign=1):
    az = np.deg2rad(yaw)
    r = np.array([[np.cos(az),-np.sin(az)],[np.sin(az),np.cos(az)]])
    def xy(z):
        return (np.array([.13*z+.0014*z*z,.037*z-.001*z*z])@r.T).tolist()
    nodes = []
    for index, (h, angle) in enumerate(zip(heights,angles)):
        visible = index not in weak
        nodes.append(dict(id=f"n{index}", xyz=[*xy(h), sign*(h+shift)], height=h+shift,
                          parent_node=f"n{index-1}" if index else "", axis_order=0, branch_id="main",
                          azimuth=(angle+yaw)%360., confidence=.88 if visible else .20,
                          peak_prominence=.80 if visible else .07, corner_checked_views=6 if visible else 0,
                          track_2d_support_sectors=3 if visible else 1, shell_support=2, views=10))
    edges = [dict(id=f"e{i}",lower=a["id"],upper=b["id"],type="adjacent",azimuth=None,confidence=.8,
                  chord_mm=float(np.linalg.norm(np.subtract(a["xyz"],b["xyz"]))))
             for i,(a,b) in enumerate(zip(nodes,nodes[1:]))]
    stem = [[*xy(z), z+shift] for z in np.arange(low,top+.25,1.)]
    return frames.with_bypass_candidates(dict(nodes=nodes,edges=edges,stem=stem,top=top+shift,
                                               scale_ok=True,pose_ok=True,board_plant_side_z_sign=sign))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    a,m,z = "2025-01-01","2025-01-05","2025-01-10"
    heights = [8.,20.,32.,49.,62.]
    angles = [25.,162.,295.,79.,210.]
    source = build(heights,angles)
    def located(scan):
        for n in scan["nodes"]:
            n["xyz"][0]+=42.
            n["xyz"][1]+=51.
        scan["stem"]=[[x+42.,y+51.,z] for x,y,z in scan["stem"]]
        return scan

    from ita_anchors_v7_3 import board_fit
    for rotation in (90.,180.,-124.):
        p0=located(build(heights,angles))
        p1=located(build(heights,angles,yaw=rotation))
        applied=board_fit(p0,p1,0.)
        assert applied is not None and applied["stem_rmse_mm"]<1e-9
        assert abs((applied["stem_yaw_deg"]-rotation+180.)%360.-180.)<1e-6
        assert np.linalg.norm(applied["translation_xy_mm"])>70.
        assert abs(np.linalg.det(applied["rotation_xy"])-1.)<1e-8
        assert len(seq.ids(solver.joint(p0,p1,frames.alignment(p0,p1,a,m))[0],"node"))==len(heights)

    shifted = build(heights,angles,shift=2.,yaw=11.)
    board = frames.alignment(source,shifted,a,m)
    assert board["ita_mode"] == "overlap_stem_board_rigid", board
    assert abs(board["ita_alignment"]["shift_mm"]-2.) <= 1.
    assert abs(board["ita_alignment"]["yaw_deg"]-11.) <= 6.
    assert len(seq.ids(solver.joint(source,shifted,board)[0],"node")) >= 4

    one = build([20.], [162.])
    one["stem"]=[[42.,51.,z] for _,_,z in one["stem"]]
    one["nodes"][0]["xyz"][:2]=[42.,51.]
    rotated = dict(one,nodes=[dict(one["nodes"][0],azimuth=-18.)])
    invisible = frames.alignment(one,rotated,a,m)
    assert invisible["ita_alignment"]["yaw_deg"] is None
    assert seq.ids(solver.joint(one,rotated,invisible)[0],"node")=={"n0":"n0"}
    sparse = frames.alignment(one, one, a, m)
    assert sparse["ita_mode"] == "overlap_stem_board_rigid"
    assert sparse["ita_alignment"]["shift_mm"] == 0. and sparse["ita_alignment"]["yaw_deg"] is None
    assert seq.ids(solver.joint(one,one,sparse)[0],"node")=={"n0":"n0"}
    unobserved = frames.alignment(one, one, a, z, gap_relocation=True)
    assert unobserved["ita_mode"]=="uncertain_fallback"
    in_epoch = frames.alignment(one, one, a, z, gap_relocation=True, same_board_epoch=True)
    assert in_epoch["ita_mode"]=="overlap_stem_board_rigid"
    absent = frames.alignment(one, dict(one,stem=[]), a, z)
    assert absent["ita_mode"]=="uncertain_fallback"
    assert frames.optional_number("", "  ", None, "0.0", "22") == 0.
    assert frames.optional_number("", "nan", "42.5") == 42.5

    occluded = build(heights[1:]+[77.],angles[1:]+[333.],low=16.,top=90.)
    overlap = frames.alignment(source,occluded,a,m)
    assert overlap["ita_mode"] == "overlap_stem_board_rigid" and abs(overlap["ita_alignment"]["shift_mm"]) <= 1.,overlap

    strong = build([8.,20.,32.],[25.,162.,295.])
    split = build([8.,20.,25.,32.],[25.,162.,230.,295.],weak=(2,))
    assert any(e["type"] == "weak_bypass" and e["interior_nodes"] == ["n2"] for e in split["edges"])
    frame = frames.alignment(strong,split,a,m)
    links = seq.ids(solver.joint(strong,split,frame)[1],"edge")
    assert links["e1"] == "bypass:n1:n3", links
    protected = seq.ids(solver.joint(strong,split,frame,protected_b=("n2",))[1],"edge")
    assert "bypass:n1:n3" not in protected.values()
    shell=dict(split["nodes"][1],prediction_route="shell_first",fragment_views=6,
               effective_modeling_views=8,corner_checked_views=0,shell_support=0)
    assert solver.supported_endpoint(shell)
    assert solver.is_relative_weak([split["nodes"][2]],shell,split["nodes"][3])

    # Gate extension is effective only for certified and finite candidates.
    from unittest.mock import patch
    forced_cost=np.array([[.45]])
    forced_gate=np.array([[.40]])
    with patch.object(solver,"attachment_cost",return_value=(forced_cost.copy(),forced_gate,sparse["ita_alignment"],0)):
        assert not seq.ids(solver.joint(one,one,sparse,node_prior=lambda *_:(-.10,False))[0],"node")
    with patch.object(solver,"attachment_cost",return_value=(forced_cost.copy(),forced_gate,sparse["ita_alignment"],0)):
        links_test,_,audit=solver.joint(one,one,sparse,node_prior=lambda *_:(-.10,True))
        assert seq.ids(links_test,"node")=={"n0":"n0"} and audit["history_opened"]==1

    negative = build([8.,20.,25.,32.],[25.,162.,230.,295.],weak=(2,),sign=-1)
    assert [e["chord_mm"] for e in split["edges"]] == [e["chord_mm"] for e in negative["edges"]]

    replanted = build(heights[1:],angles[1:],shift=-16.,yaw=34.,low=17.,top=69.)
    relative = frames.alignment(source,replanted,a,z)
    fit = relative["ita_alignment"]
    assert relative["ita_mode"] == "salient_axis_alignment", relative
    assert abs(fit["shift_mm"]+16.) <= 1. and abs(fit["yaw_deg"]-34.) <= 2.
    recovered = seq.sequence(dict(dates=[a,z],scans={a:source,z:replanted}),"ITA-Full",whole_scan_gap=True)
    assert seq.ids(recovered["edges"],"edge").get("e2") == "e1"
    masked = seq.withhold_adjacent(source,"e2")
    run = seq.sequence(dict(dates=[a,m,z],scans={a:source,m:masked,z:replanted}),"ITA-Full")
    pid = f"PE:{a}:e2"
    assert all(r["persistent_internode_id"] != pid or not r["edge"] for r in run["edge_tracks"] if r["date"] == m)
    assert any(r["persistent_internode_id"] == pid and r["edge"] == "e1" and r["state"] == "recovered"
               for r in run["edge_tracks"] if r["date"] == z), run["recoveries"]
    uncertain=dict(relative,ita_mode="uncertain_fallback",
                   ita_alignment=dict(fit,converged=False,shift_mm=55.))
    rejected=solver.joint(source,replanted,uncertain,forced=(("n2","n1"),),reject_ambiguity=True)
    assert all(row["status"]=="abstain" and row["reason"]=="abstain_unconverged" for group in rejected[:2] for row in group)
    tested=solver.joint(source,replanted,relative,forced=(("n2","n1"),),reject_ambiguity=True)
    assert all(row["margin"] is not None and row["margin"]>=0 for group in tested[:2] for row in group
               if row["status"]=="matched")
    save(args.output,dict(passed=True, arbitrary_centered_yaw_90_180_negative=True, unobserved_yaw_does_not_reject=True,sparse_board_and_gap_epoch=True,missing_stem_falls_back=True,optional_fields=True,shell_bypass=True,certified_temporal_gate_extension=True,unconverged_abstention=True,prior_anchors_have_finite_margins=True,board_offset=board["ita_alignment"],overlap_with_missing_base=overlap["ita_alignment"],
                          compass_yaw=fit["yaw_deg"],deep_replanting=fit,confirmed_bypass=links["e1"],
                          protected_inside_prevents_bypass=True,signed_board_chord_invariant=True,
                          organ_recovery=True,whole_scan_recovery=True))


if __name__ == "__main__":
    main()
