"""按封板步骤融合 B2 并完整运行 v7.7 候选通路。"""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import cv2
from stage4_tjr_isolation import audit
from stage4_tjr_preflight import PHASE2,ROOT,project_path
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_2a_protocol import LOG,configure_isolation,load

FUSION=import_module("13_bfs_surface_v7")
BASAL=import_module("13_bfs_surface_v7_3")
HELPER=import_module("13_bfs_surface_v7_2")
D74=import_module("14_bfs_automatic_junctions_v7_4")
D75=import_module("14_bfs_automatic_junctions_v7_5")
D76=import_module("14_bfs_automatic_junctions_v7_6")
D77=import_module("14_bfs_automatic_junctions_v7_7")
BASE=ROOT/"results/12/20261203_bfs_phase2_full11_v7"
CONFIG=LOG/"prediction"/"extraction_inputs.json"


def prepare():
    original=load(ROOT/PHASE2)
    result={}
    for day in original["dates"]:
        frozen=original["scan_inputs"][day]
        tag=f"BFS_2025-{day}"
        scan={k:str(project_path(frozen[k])) for k in ("poses","calibration","masks","ridge_cache")}
        scene=load(scan["poses"])
        images=[x["image"] for x in scene["images"] if x["split"]=="modeling"]
        masks=[project_path(Path(scan["masks"])/"plant_masks"/(n+".png")) for n in images]
        metric=project_path(BASE/tag)
        input_views=[project_path(x) for x in sorted((metric/"training_views").glob("*.npz"))]
        assert len(images)==len(input_views)
        guide=project_path(Path(scan["masks"])/"basal_corridor.json")
        files=[*map(Path,[scan[k] for k in ("poses","calibration","ridge_cache")]),*masks,guide,
               project_path(metric/"initialization.npz"),*input_views]
        scan.update(metric=str(metric),guide=str(guide),exposed_axis=None,basal=None)
        if day=="07-29":
            seed=project_path(Path("results/14/20261203_bfs_phase2_full11_v7")/tag/"b2_attachment/sections.csv")
            basal=project_path(BASE.with_name(BASE.name+"_3")/tag)
            files.extend([seed,project_path(basal/"initialization.npz"),*[project_path(x) for x in sorted((basal/"training_views").glob("*.npz"))]])
            scan.update(exposed_axis=str(seed),basal=str(basal))
        for p in files:
            if not p.is_file():
                raise FileNotFoundError(p)
        scan["files"]=sorted({str(p.resolve()) for p in files})
        result[day]=scan
    write_json(CONFIG,result)


def call(module,*args):
    argv=sys.argv
    try:
        sys.argv=[str(module.__file__),*map(str,args)]
        module.main()
    finally:
        sys.argv=argv


def extract(day,out,oracle):
    configure_isolation(oracle)
    scans=load(CONFIG)
    frozen=scans[day]
    finish=audit([str(CONFIG),*frozen["files"]],out/"opened_extract.json")
    try:
        opts=("--voxel-mm",".45","--min-alpha",".50")
        exposed=out/"surface"
        call(FUSION,frozen["metric"],out,"--output-dir",exposed,*opts)
        surface=exposed/"gaussian_surface_mm.ply"
        if frozen["basal"]:
            sign=load(frozen["calibration"])["board_plant_side_z_sign"]
            basal=out/"surface_basal"
            call(BASAL,frozen["basal"],out,"--output-dir",basal,*opts,
                 "--basal-corridor",frozen["guide"],"--plant-side-sign",sign)
            height=max(x[2] for x in load(frozen["guide"])["centerline_mm"])+3.
            spliced=basal/surface.name
            reconciliation=HELPER.preserve_exposed(spliced,surface,height,sign)
            write_json(basal/"basal_update.json",reconciliation)
            surface=spliced
        common=[surface,*[frozen[k] for k in ("poses","calibration","masks","ridge_cache")]]
        again=("--exposed-axis-seed",frozen["exposed_axis"]) if frozen["exposed_axis"] else ()
        v74,v75,v76,target=(out/k for k in ("extract_v7_4","extract_v7_5","extract_v7_6","b2_attachment"))
        call(D74,*common,v74,*again)
        call(D75,*common,v75,"--frozen-axis",v74/"sections.csv")
        call(D76,*common,v74,v75,v76)
        call(D77,*common,v76,target)
        write_json(out/"extracted.json",dict(surface=str(surface.relative_to(ROOT)),candidate_dir=str(target.relative_to(ROOT)),
                                           origin="v7.4→v7.5→v7.6 ridge-only→v7.7，原表面融合与候选阈值"))
    finally:
        finish()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--oracle",action="store_true")
    p.add_argument("day",nargs="?")
    p.add_argument("output",type=Path,nargs="?")
    a=p.parse_args()
    cv2.setNumThreads(2)
    if a.prepare:
        prepare()
    else:
        extract(a.day,a.output,a.oracle)
