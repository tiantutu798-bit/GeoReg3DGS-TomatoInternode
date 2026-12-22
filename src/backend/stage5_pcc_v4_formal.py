"""Sign stage-33 contracts and run stage-33A only from verified read-only inputs."""
import os
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import importlib.metadata
from pathlib import Path
import platform
from stat import S_IMODE
import subprocess
import sys

from stage5_pcc_v4_prediction import csv_save, dump, load, rows_csv
from stage5_pcc_bfs_preflight import ROOT,digest
from stage5_pcc_v4_treeqsm_adapter import INSTALL,REPO,RUNTIME,STATS

BATCH="20261207_stage5_pcc_formal_v4"
LOG=ROOT/"logs"/BATCH
CONFIG=ROOT/"configs/stage5_pcc_preregistration_20261207_v4.json"
FREEZE=ROOT/"configs/stage5_pcc_mechanism_e6_frozen_v4_20261207.json"
LOPO=ROOT/"configs/stage5_pcc_3fold_lopo_manifest_v4_20261207.json"
DEVELOPMENT=ROOT/"results/32"/BATCH
MPS = Path(os.environ.get("MPSPLAT_ROOT", str(ROOT / "external/mpsplat")))
FORMAL=ROOT/"results/33A"/BATCH
PARENT=ROOT/"configs/stage5_pcc_mechanism_e6_frozen_v3_20261206.json"
V2_MECHANISM=ROOT/"configs/stage5_pcc_mechanism_e6_frozen_20261206.json"
PARENT_LOPO=ROOT/"configs/stage5_pcc_3fold_lopo_manifest_v3_20261206.json"
PARENT_CONFIG=ROOT/"configs/stage5_pcc_preregistration_20261206_v3.json"
NOTICE="BFS development exposed. CH and BBH blind measurements and labels remain unopened by mechanism and prediction workers."


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def specifications():
    shape={}
    def spec(name,first,second,first_shape=None,second_shape=None):
        return dict(name=name,settings=[first,second],shapes=[first_shape or shape,second_shape or shape])
    fixtures=[
      spec("zero_change",[29.45,.35,.15],[29.45,.35,.15]),
      spec("extension",[33.65,.31,.24],[38.85,.31,.24]),
      spec("pure_bending",[31.3,.30,.16],[31.3,.81,.31]),
      spec("extension_and_bending",[30.85,.28,-.22],[36.15,.75,-.31]),
      spec("rigid_motion",[37.95,.36,.26],[37.95,.36,.26],None,dict(rotate=[-28.,24.,48.],translate=[-15.,25.,6.])),
      spec("nonuniform_azimuth",[28.25,.41,.22],[28.25,.41,.22],None,dict(azimuth_bias=.67)),
      spec("nonuniform_axial_sampling",[34.45,.37,-.21],[34.45,.37,-.21],None,dict(nonuniform=1.52,stride=2)),
      spec("eccentric_shape_and_noise",[32.85,.30,.24],[32.85,.30,.24],dict(ellipse=1.19),
           dict(ellipse=1.39,noise_mm=.082,azimuth_bias=.40)),
      spec("asymmetric_support",[35.85,.36,.16],[35.85,.36,.16],dict(gaps=[[.73,.83]]),
           dict(gaps=[[.20,.35]],stride=2)),
      spec("partial_occlusion",[30.2,.33,-.25],[31.15,.39,-.26],None,dict(gaps=[[.40,.742]])),
      spec("severe_occlusion",[33.9,.39,.26],[33.9,.41,.25],None,dict(gaps=[[.097,.913]])),
      spec("extension_with_coarser_sampling",[27.25,.35,-.28],[32.75,.35,-.28],None,dict(stride=3,nonuniform=1.10))]
    for i,item in enumerate(fixtures):
        item["seeds"]=list(range(6350101+3*i,6350104+3*i))
        item["day2_seeds"]=[seed+5000 for seed in item["seeds"]]
    render=[
      dict(target_mm=15.65,base_mm=5.15,radius_mm=1.34,stem_phase_rad=.09,plant_height_mm=30.65,
           petiole_tip_mm=5.60,petiole_slope=.35,petiole_noise_mm=.085,camera_height_mm=14.1,camera_phase_rad=.07),
      dict(target_mm=13.65,base_mm=3.65,radius_mm=1.17,stem_phase_rad=.20,plant_height_mm=28.1,
           petiole_tip_mm=5.25,petiole_slope=.42,petiole_noise_mm=.104,camera_height_mm=12.4,camera_phase_rad=-.13),
      dict(target_mm=14.85,base_mm=4.2,radius_mm=1.27,stem_phase_rad=.27,plant_height_mm=31.85,
           petiole_tip_mm=5.75,petiole_slope=.39,petiole_noise_mm=.093,camera_height_mm=13.7,camera_phase_rad=.21)]
    assert all(s["petiole_tip_mm"]-s["radius_mm"]>=3.8 and .34<=s["petiole_slope"]<=.43 for s in render)
    return dict(coordinate_scenarios=fixtures,identity_seeds=[6350137,6350138,6350139],
                render_scenarios={str(6350140+i):item for i,item in enumerate(render)})


def arc_error(row):
    return row.get("delta_S_mm", row.get("local_delta_S_mm"))


def check_render(rows,safety,limits):
    if len(rows)!=8 or Counter(r["condition"] for r in rows)!={"clear":4,"axil_occluded":4}:
        raise ValueError("Incomplete 2×4 TJR matrix")
    arms={"Unrefined-Init","T3-Same-Identity","T3-Neighbor-Mismatch","Direct-Mismatch-Endpoint"}
    results={}
    tolerance=limits["stress_and_render_delta_S_mm"]
    for condition,visible_views in (("clear",6),("axil_occluded",2)):
        group={r["arm"]:r for r in rows if r["condition"]==condition}
        same=group["T3-Same-Identity"]
        direct=group["Direct-Mismatch-Endpoint"]
        init=group["Unrefined-Init"]
        arc=arc_error(same)
        initial_arc=arc_error(init)
        measured={"full","local_only"}
        results[condition]=dict(
            all_arms=set(group)==arms and all(r["views"]==6 and r["axil_views"]==visible_views for r in group.values()),
            initial_048_mm=abs(init["axial_junction_error_mm"]-.48)<=1e-9,
            direct_control_3mm=abs(direct["delta_D_endpoint_mm"]-3.)<=1e-9,
            all_arms_measured=all(r["status"] in measured and arc_error(r) is not None for r in group.values()),
            same_identity_tolerance=arc is not None and abs(arc)<=tolerance)
        if condition=="clear":
            results[condition].update(clear_correct_full=same["status"]=="full",
                clear_axial_and_arc_improvements=arc is not None and initial_arc is not None
                and abs(arc)<abs(initial_arc) and abs(same["axial_junction_error_mm"])<abs(init["axial_junction_error_mm"]))
    results["stem_two_view_safety"]=dict(two_cameras=safety["camera_count"]==2,
                                           pcc_rejected=safety["status"]=="rejected")
    return results


def assert_development(cfg):
    coord=DEVELOPMENT/"coordinate/mechanism_run.json"
    render=DEVELOPMENT/"tjr_matrix/tjr_matrix.json"
    checks=load(coord)["controls"]
    assert all(checks[key] for key in ("rigid_integral_pass","identity_gate","scene_gates","official_tqsm_executed"))
    assert checks["official_tree_runtime_errors"]==0
    safety=DEVELOPMENT/"tjr_matrix/stem_two_view_safety/result.json"
    matrix=load(render)
    assert matrix["seed"]==326062
    arms=check_render(matrix["rows"],load(safety),cfg["synthesis"]["formal_thresholds"])
    limit=cfg["v4_amendment"]["extractor"]["reference_day_bias_tolerance_mm"]
    margin={}
    for condition in ("clear","axil_occluded"):
        controls=load(render.parent/condition/"surface_extractor_controls.json")
        arms[condition]["reference_surface_abs_bias_le_015"] = abs(controls["reference_day"]["signed_z_bias_mm"])<=limit
        selected=next(row for row in matrix["rows"] if row["condition"]==condition and row["arm"]=="T3-Same-Identity")
        arc=arc_error(selected)
        margin[condition]=cfg["synthesis"]["formal_thresholds"]["stress_and_render_delta_S_mm"]-abs(arc) if arc is not None else None
    if not all(pass_ for c in arms.values() for pass_ in c.values()):
        raise ValueError(f"TJR development gates failed: {arms}")
    return dict(sha256={str(p.relative_to(ROOT)):digest(p) for p in (coord,render,safety)},TJR=arms,coordinate=checks,development_margin_to_050_mm=margin)


def signatures(cfg):
    scripts=ROOT/"scripts"
    code=ROOT/"scripts"
    names=["13_bfs_gaussians.py","21_ita_synthetic_checks_v7_3.py","ita_common.py","ita_sequence.py",
           "stage5_pcc_synthetic.py","stage5_pcc_mechanism.py","stage5_pcc_bfs_preflight.py",
           "stage5_pcc_bfs_pilot.py","stage5_pcc_b2_projection_probe.py","stage5_pcc_tjr_synthetic.py",
           "stage5_pcc_tjr_render_probe.py"]
    files=[*code.glob("stage5_pcc_v4_*.py"),*LOG.glob("*.sb"),LOG/"run.sh",LOG/"protect.py",LOG/"run_batch.sh",
           *(scripts/n for n in names if (scripts/n).is_file()),*scripts.glob("stage4_tjr_*.py")]
    env=[RUNTIME/"bin/octave-cli",STATS/"pdist2.m",
         INSTALL/"addons-20261206-v2/statistics-1.7.7.tar.gz",
         ROOT/"logs/20261206_stage5_pcc_formal_v1/octave_package_manifest.json",
         Path(sys.executable).resolve(),(MPS/"venv/bin/python").resolve(),
         *(STATS.parents[1]/"python-wheels").glob("*.dist-info/RECORD")]
    for name in ("numpy","scipy","plyfile"):
        distribution=importlib.metadata.distribution(name)
        env.extend(distribution.locate_file(f) for f in (distribution.files or []) if f.name=="RECORD")
    for name in ("torch","numpy","gsplat"):
        env.extend((MPS/"venv/lib/python3.13/site-packages").glob(f"{name}-*.dist-info/RECORD"))
    tree=[p for p in (REPO/"src").rglob("*") if p.is_file()]
    mps_repo=MPS/"mpsplat"
    mps_hash=subprocess.check_output(["git","-C",str(mps_repo),"rev-parse","HEAD"],text=True).strip()
    if mps_hash!="5a6bf1b05f67b055135734db10134ae1caabdab1":
        raise ValueError("Frozen renderer checkout mismatch")
    subprocess.run(["git","-C",str(mps_repo),"diff","--quiet","HEAD","--","gsplat"],check=True)
    mps=[p for p in (mps_repo/"gsplat/mps").rglob("*") if p.suffix in (".py",".metal")]
    return dict(code_sha256={str(p):digest(p) for p in sorted(files)},env_sha256={str(p):digest(p) for p in sorted(env)},
                upstream_sha256={str(p):digest(p) for p in sorted([*tree,*mps])},
                octave_version=subprocess.check_output([str(RUNTIME/"bin/octave-cli"),"--version"],text=True).splitlines()[0],
                statistics_release="1.7.7 (verified official archive; pdist2 via read-only addpath)",
                treeqsm_commit=cfg["treeqsm"]["commit"],gsplat_mps_commit=mps_hash,platform=platform.platform(),
                prediction_python=sys.version.split()[0])


def sign():
    cfg=load(CONFIG)
    if FREEZE.exists() or LOPO.exists():
        raise FileExistsError("A frozen stage 33 contract already exists")
    prior=load(PARENT_CONFIG)
    assert cfg["parent_preregistration"]["sha256"]==digest(PARENT_CONFIG)
    assert cfg["parent_mechanism_sha256"]==digest(PARENT)
    for field in ("support","scale","numerical_tolerance","treeqsm"):
        assert cfg[field]==prior[field]
    for name in ("centerline","prediction","treeqsm_adapter","mechanism"):
        a=(ROOT/"scripts"/f"stage5_pcc_v3_{name}.py").read_text()
        b=(ROOT/"scripts"/f"stage5_pcc_v4_{name}.py").read_text()
        assert a.replace("stage5_pcc_v3_","stage5_pcc_v4_")==b
    assert cfg["synthesis"]["formal_thresholds"]==prior["synthesis"]["formal_thresholds"]
    dev=assert_development(cfg)
    fixtures=specifications()
    draft=dict(batch=BATCH,signed_at=stamp(),preregistration_sha256=digest(CONFIG),
        purpose="Formal independent mechanism E6; BFS real scene qualifies for development coverage only",
        input_isolation=NOTICE,parameters=cfg,evidence=dev,**fixtures,**signatures(cfg),
        rendering_gate="Correct identity full in clear and reduces axial and arc error. All 8 arm/condition cells measurable. Correct identity in each condition within unchanged 0.50 mm tolerance. Six stem cameras in both, six/two axil-visible; direct chord +3 mm; safety rejects stem observed from only two cameras.",
        numerical_pass_thresholds=cfg["synthesis"]["formal_thresholds"],
        branch_qualification={"B1":"BFS comparison only","B2":"BFS primary geometry development only","TJR":"synthetic propagation only",
                              "BBH":"no blind execution","CH":"no blind execution"})
    parent_lopo=load(PARENT_LOPO)
    assert S_IMODE(PARENT_LOPO.stat().st_mode)==0o444 and parent_lopo["e6_contract_sha256"]==digest(PARENT)
    draft_lopo={key:data for key,data in parent_lopo.items() if key not in ("signed_at","e6_contract_sha256")}
    draft_lopo.update(batch=BATCH,parent_manifest_sha256=digest(PARENT_LOPO),
       count_basis="Preserve signed v3 roster hashes and branch/order aggregate counts; no BBH/CH reference rows opened for v4.")
    dump(FREEZE,draft)
    FREEZE.chmod(0o444)
    dump(LOPO,dict(**draft_lopo,signed_at=stamp(),e6_contract_sha256=digest(FREEZE)))
    LOPO.chmod(0o444)
    for path in (FREEZE,LOPO):
        assert S_IMODE(path.stat().st_mode)==0o444
    out=ROOT/"results/33"/BATCH
    out.mkdir(exist_ok=False)
    dump(out/"signed_contracts.json",dict(signed_at=stamp(),mechanism_sha256=digest(FREEZE),lopo_sha256=digest(LOPO),
                                         development=dev,blind_evaluation_started=False))
    FORMAL.mkdir(parents=True,exist_ok=False)


def verified():
    contract,folds=load(FREEZE),load(LOPO)
    assert S_IMODE(FREEZE.stat().st_mode)==S_IMODE(LOPO.stat().st_mode)==0o444
    assert folds["e6_contract_sha256"]==digest(FREEZE)
    assert contract["preregistration_sha256"]==digest(CONFIG)
    assert (ROOT/"results/33"/BATCH/"signed_contracts.json").is_file()
    for group in ("code_sha256","env_sha256","upstream_sha256"):
        for file,signed in contract[group].items():
            if digest(Path(file))!=signed:
                raise ValueError(f"Signed artifact changed: {file}")
    specs=contract["coordinate_scenarios"]
    assert all(len(spec["seeds"])>=3 for spec in specs)
    formal_seeds=[s for spec in specs for s in spec["seeds"]]+contract["identity_seeds"]+list(map(int,contract["render_scenarios"]))
    formal_seeds += [s for spec in specs for s in spec["day2_seeds"]]
    assert sorted(s for spec in specs for s in spec["seeds"])==list(range(6350101,6350137))
    assert sorted(s for spec in specs for s in spec["day2_seeds"])==list(range(6355101,6355137))
    assert len(set(formal_seeds))==len(formal_seeds)
    for parent in (PARENT,V2_MECHANISM):
        used=load(parent)
        old={s for spec in used["coordinate_scenarios"] for s in spec["seeds"]+spec["day2_seeds"]}
        old.update(used["identity_seeds"])
        old.update(map(int,used["render_scenarios"]))
        assert old.isdisjoint(formal_seeds)
    assert all(not low<=seed<=high for low,high in contract["parameters"]["synthesis"]["parent_seed_block_excluded"]
               for seed in formal_seeds)
    assert all(seed>6344136 for seed in formal_seeds)
    return contract


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("sign","coordinate","render"))
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.action=="sign":
        sign()
    elif a.action=="coordinate":
        from stage5_pcc_v4_mechanism import run
        contract=verified()
        run(FORMAL/"coordinate",contract["parameters"],FREEZE,contract,workers=1)
    else:
        from stage5_pcc_v4_tjr_matrix import run
        contract=verified()
        spec=contract["render_scenarios"][str(a.seed)]
        out=FORMAL/f"tjr_seed_{a.seed}"
        rows=run(spec,out,contract["parameters"],a.seed)
        safety=load(out/"stem_two_view_safety/result.json")
        results=check_render(rows,safety,contract["numerical_pass_thresholds"])
        dump(out/"formal_gates.json",dict(contract_sha256=digest(FREEZE),seed=a.seed,gates=results,
                                         passed=all(v for conditions in results.values() for v in conditions.values())))
