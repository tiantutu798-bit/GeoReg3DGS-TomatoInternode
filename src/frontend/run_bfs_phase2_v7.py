"""Run only the BFS phase-two reconstruction and candidate stages."""
import sys
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess

BATCH = "20261203_bfs_phase2_full11_v7"
EXP = Path(__file__).resolve().parents[1]
ROOT = EXP / "results"
LOG = EXP / "logs" / BATCH
BASE = "20261202_bfs_automatic"
V5 = "20261202_ita_bfs_full11_v5"
V6 = "20261202_ita_bfs_full11_v6"
DAY_INPUTS = {
    "05-08": ("pilot", "pilot", BASE),
    "05-20": ("followup", "followup", "followup"),
    "05-27": ("pilot", "pilot_retry1", "pilot_retry1"),
    "05-29": ("pilot", "pilot", "pilot_retry1"),
    "06-12": ("pilot", "pilot_retry1", "pilot_retry1"),
    "06-17": ("followup", "followup", "followup"),
    "06-20": ("followup", "followup", "followup"),
    "06-24": (V5, V6, V5),
    "06-26": (V5, V6, V5),
    "07-16": (V5, V6, V6),
    "07-21": (V5, V6, V6),
    "07-29": (V5, V6, V6),
}
# The G2 zero-reference control is reconstructed for the pilot protocol,
# but contributes no scan to the ten-date full-growth metrology panel.
DONOR_DAY = "05-08"
G2_AUXILIARY_DAYS = ("05-29",)
ASSESSMENT_DAYS = tuple(d for d in DAY_INPUTS if d not in (DONOR_DAY, *G2_AUXILIARY_DAYS))
TOOLS = Path(os.environ.get("TOOLS_ROOT", str(Path.cwd() / "tools")))
SAM = Path(os.environ.get("SAM2_PYTHON", sys.executable))
TJR = Path(os.environ.get("MPSPLAT_PYTHON", sys.executable))
SKEL = Path(os.environ.get("GEOMETRY_PYTHON", sys.executable))


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def out(stage, scan=""):
    return ROOT/f"{stage:02}"/BATCH/scan


def paths(day):
    tag = f"BFS_2025-{day}"
    pose, cal, mvs = DAY_INPUTS[day]
    expand = lambda name: name if name.startswith("20261202_") else f"20261202_bfs_{name}"
    pose, cal, mvs = map(expand, (pose, cal, mvs))
    baseline = next(p for name in (BASE, V6, V5) if (p := ROOT/"08"/name/tag).is_dir())
    sam = ROOT/"08"/(V5+"_sam" if pose == V5 else pose)/tag
    return dict(sam=sam, baseline=baseline, oldpose=ROOT/"09"/pose/tag/"poses.json",
                oldcal=ROOT/"10"/cal/tag/"calibration.json", mvs=ROOT/"12"/mvs/tag,
                masks=out(8,tag), poses=out(9,tag)/"poses.json", cal=out(10,tag)/"calibration.json",
                metric=out(12,tag), gauss=out(13,tag), nodes=out(14,tag))


def sub(path):
    return "(subpath " + json.dumps(str(path), ensure_ascii=False) + ")"


def profile(whole_middle=None, scoring=False):
    denied = [EXP.parent/"Pheno4D数据集", EXP.parent/"TomatoWUR数据集"]
    if not scoring:
        denied.extend([EXP/"reference", ROOT/"11", EXP.parent/"TomatoPGT数据集"])
    result = ["(version 1)", "(allow default)", "(deny network*)",
              '(deny file-read* (regex #"/BBH" #"/CH_" #"/CH/" #"/BIG_BOY_HYBRID" #"/CHERRY"))',
              "(deny file-read* "+" ".join(map(sub,denied))+")",
              "(deny file-write* "+" ".join(map(sub,[EXP/"reference",EXP/"scripts",EXP/"configs",EXP/"checkpoints",
                                                     EXP/"reports",EXP.parent/"TomatoPGT数据集"]))+")"]
    if whole_middle:
        result.append(f'(deny file-read* (regex #"/BFS_2025-{whole_middle}"))')
    write_stages = (15,) if scoring else (8,9,10,12,13,14,15)
    for root, writable in ((ROOT, [out(s) for s in write_stages]), (EXP/"logs", [LOG])):
        result.append("(deny file-write* (require-all "+sub(root)+
                      " ".join("(require-not "+sub(p)+")" for p in writable)+"))")
    return "\n".join(result)


def run(log, python, script, *args, middle=None, scoring=False):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTORCH_ENABLE_MPS_FALLBACK="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    argv = list(map(str, (python, "-B", EXP/"scripts"/script, *args)))
    print(argv, file=log, flush=True)
    subprocess.run(["/usr/bin/sandbox-exec","-p",profile(middle,scoring),*argv], cwd=EXP, env=env,
                   stdout=log, stderr=subprocess.STDOUT, check=True)


def probe():
    p = paths("06-12")
    examples = {"reference": EXP/"reference/06/20261203_v3_4_final/78条身份裁决与公制资格_v3_4.csv",
                "B0": ROOT/"11/20261202_bfs_followup/BFS_2025-06-12/AI_B0_result/nodes.csv",
                "official_validation": EXP.parent/"TomatoPGT数据集/Zenodo/Validation_per_scan.csv",
                "BFS_model_poses": p["oldpose"]}
    report = {}
    for name, path in examples.items():
        assert path.is_file()
        check = subprocess.run(["/usr/bin/sandbox-exec","-p",profile(),"/usr/bin/head","-c","1",path],
                               capture_output=True)
        report[name] = {"path":str(path), "allowed":check.returncode==0, "stderr":check.stderr.decode().strip()}
        assert report[name]["allowed"] == (name=="BFS_model_poses")
        if not report[name]["allowed"]:
            assert "Operation not permitted" in report[name]["stderr"]
    save(LOG/"sandbox_probes.json",report)


def prepare(day):
    p = paths(day)
    with (LOG/f"prepare_{day}.log").open("a") as log:
        if not (p["masks"]/"quality.csv").is_file():
            run(log,SAM,"08_bfs_mask_refinement_v7.py",p["sam"],p["baseline"],p["oldpose"],p["oldcal"],
                p["mvs"]/"dense.ply",p["masks"])
        for key, old in (("poses","oldpose"),("cal","oldcal")):
            dst = p[key]
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                dst.symlink_to(p[old])
        if not (p["metric"]/"summary.json").is_file():
            run(log,SAM,"12_13_bfs_inputs_v7.py",p["masks"],p["poses"].parent,p["cal"],p["mvs"],p["metric"])
    print("prepared",day,flush=True)


def train(day):
    p = paths(day)
    gauss = p["gauss"]
    gauss.mkdir(parents=True,exist_ok=True)
    train0, trained = gauss/"fit1600", gauss/"fit2600"
    hold = gauss/"holdout_inputs"
    with (LOG/f"b2_{day}.log").open("a") as log:
        common = ["--variant","b2","--crop-to-foreground","--monitor-every","200"]
        if not (trained/"summary.json").exists():
            if not (train0/"summary.json").exists():
                run(log,TJR,"13_bfs_gaussians.py",p["metric"],train0,"--steps","1600",*common)
            run(log,TJR,"13_bfs_gaussians.py",p["metric"],trained,"--steps","2600",*common,
                "--resume-from",train0/"checkpoint.pt")
        if not hold.exists():
            run(log,SAM,"13_bfs_holdout.py","prepare",p["metric"],p["masks"],p["poses"],p["cal"],hold)
        if not (trained/"holdout_metrics.csv").exists():
            run(log,TJR,"13_bfs_holdout.py","evaluate",trained/"checkpoint.pt",hold,trained/"holdout_metrics.csv")
        if not (gauss/"b2"/"surface_summary.json").exists():
            run(log,SAM,"13_bfs_surface_v7.py",p["metric"],trained,"--output-dir",gauss/"b2",
                "--voxel-mm",".45","--min-alpha",".50")
    print("finished B2",day,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train","probe"))
    parser.add_argument("days",nargs="*",choices=None)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    os.chdir(EXP)
    LOG.mkdir(parents=True,exist_ok=True)
    if args.action=="probe":
        probe()
        return
    dates = args.days or list(DAY_INPUTS)[1:]
    if set(dates)-DAY_INPUTS.keys():
        parser.error("Only BFS registered pilot and donor dates are supported")
    with ThreadPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(prepare if args.action=="prepare" else train,day):day for day in dates}
        failures = []
        for job in as_completed(tasks):
            try:
                job.result()
            except Exception as error:
                print(tasks[job],repr(error),flush=True)
                failures.append(tasks[job])
    if failures:
        raise SystemExit(f"Failed dates: {failures}")


if __name__ == "__main__":
    main()
