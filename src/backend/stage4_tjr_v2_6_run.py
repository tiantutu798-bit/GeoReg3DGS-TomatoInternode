"""Schedule independent jobs, verify objective-equivalent reuse, and resume outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
from pathlib import Path

from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v2_6_protocol import (
    ABLATIONS, DIAG, FROZEN_DAYS, GROUPS, INPUTS, LOG, ORACLE, PLANS, ROOT, SAM, acceptance,
    configure, digest, invoke, load, stage,
)

HERE = Path(__file__).resolve()
TRAINER = ROOT / "scripts/stage4_tjr_v2_6_train.py"
POST_LOCK = LOG / "runtime" / "post.lock"



def folder(group, seed, day):
    base = DIAG if group == ORACLE else stage(26)
    return base / "prediction" / group / str(seed) / f"BFS_2025-{day}"


def direct(group, seed, day):
    return dict(group=group, seed=seed, date=day, path=str(folder(group, seed, day)),
                source_group=group, reuse=None)


def build_plan():
    if PLANS.is_file():
        plan = load(PLANS)
        if plan["input_sha256"] != digest(INPUTS):
            raise ValueError("计划和输入 SHA-256 不一致")
        return plan
    spec, data = acceptance(), load(INPUTS)
    main = spec["execution"]["primary_seed"]
    frozen = load(FROZEN_DAYS)
    active = set(frozen["active_dates"])
    entries = []
    for day in spec["dates"]:
        arms = [(g, main) for g in (*GROUPS, "T3-replay", *ABLATIONS)]
        arms.extend((g, seed) for seed in spec["execution"]["repeat_seeds"] for g in ("T2", "T3", "T4"))
        if day in spec["engineering"]["whole_plant_dates"]:
            arms.append(("FULL", main))
        for group, seed in arms:
            row = direct(group, seed, day)
            if group != "T2" and day not in active:
                row = freeze_row(row, frozen["days"][day])
            elif group == "T1":
                row.update(path=str(folder("T0", seed, day)), source_group="T0", reuse="same_checkpoint_R4_only")
            entries.append(row)
    independent = sum(not row["reuse"] for row in entries)
    plan = dict(input_sha256=digest(INPUTS), entries=entries, planned_independent=independent,
                planned_reuse=len(entries)-independent)
    write_json(PLANS, plan)
    print(f"全期 {len(entries)} 个逻辑单元，独立训练 {independent}，冻结继承或逐位复用 {len(entries)-independent}", flush=True)
    return plan


def freeze_row(row, frozen):
    checkpoint = ROOT / frozen["paths"]["checkpoint"]
    return row | dict(path=str(checkpoint.parent), source_group="v7.7", reuse="frozen_fit2600",
                      frozen=True)


def later(path):
    return path.parent / (path.name + "_attempt_" + datetime.now(TZ).strftime("%Y%m%d_%H%M%S_%f"))


def valid_training(path):
    audit = path / "opened_train.json"
    return (all((path / n).is_file() for n in ("checkpoint.pt", "summary.json", "opened_train.json"))
            and load(audit)["passed"])


def train_one(row, mode="prediction"):
    if row.get("frozen"):
        return
    out = Path(row["path"])
    if valid_training(out):
        return
    if out.exists():
        out.rename(later(out))
    g, seed, day = row["group"], row["seed"], row["date"]
    invoke(TRAINER, g, seed, day, out, mode=mode, label=f"train_{g}_{seed}_{day}")
    if not valid_training(out):
        raise RuntimeError(f"训练产物或审计缺失：{out}")


def post_worker(task, day, out, group):
    mode = "oracle-prediction" if group == ORACLE else "prediction"
    if task == "render":
        import stage4_tjr_v2_1_pilot_score as legacy

        legacy.configure_isolation = lambda: configure(mode)
        legacy.MANIFEST = INPUTS
        legacy.render_models(day, out)
    else:
        import stage4_tjr_v1_2a_extract as legacy
        import cv2

        cv2.setNumThreads(2)
        legacy.configure_isolation = lambda oracle: configure(mode)
        legacy.CONFIG = extraction_config()
        legacy.extract(day, out, group == ORACLE)


def extraction_config():
    return ROOT / "logs/20261204_stage4_tjr_bfs_v1_2a/prediction/extraction_inputs.json"


def post_one(row, mode="prediction"):
    if row.get("frozen"):
        return
    out = Path(row["path"])
    g, s, d = row["group"], row["seed"], row["date"]
    if not valid_training(out):
        raise RuntimeError(f"后处理缺少训练完成产物：{out}")
    phases = (("render", None, "rendered.json", "opened_render.json",
               ("modeling_renders", "modeling_monitor.csv", "holdout_metrics.csv")),
              ("extract", SAM, "extracted.json", "opened_extract.json",
               ("surface", "extract_v7_4", "extract_v7_5", "extract_v7_6", "b2_attachment")))
    for step, py, marker, audit, paths in phases:
        if (out / marker).is_file() and (out / audit).is_file() and load(out / audit)["passed"]:
            continue
        leftovers = [out / n for n in (*paths, marker, audit) if (out / n).exists()]
        if leftovers:
            attempt = later(out) / step
            attempt.mkdir(parents=True)
            for partial in leftovers:
                partial.rename(attempt / partial.name)
        kwargs = {"python": py} if py else {}
        invoke(HERE, "post-worker", step, d, out, g, mode=mode, label=f"{step}_{g}_{s}_{d}", **kwargs)
        if not (out / marker).is_file() or not load(out / audit)["passed"]:
            raise RuntimeError(f"后处理未通过：{step} {out}")


def resources(plan):
    cfg = acceptance()
    main = cfg["execution"]["primary_seed"]
    rows = {(r["group"], r["date"]): r for r in plan["entries"] if r["seed"] == main}
    # Train both sides of each comparison serially before concurrent workloads.
    for i, day in enumerate(cfg["engineering"]["whole_plant_dates"]):
        pair = ("T0", "FULL") if i % 2 == 0 else ("FULL", "T0")
        for group in pair:
            train_one(rows[group, day])


def training(plan, workers):
    count = 0
    cfg = acceptance()
    main = cfg["execution"]["primary_seed"]
    rows = [r for r in plan["entries"] if not r["reuse"] and r["group"] != "FULL"]
    priority = {"T3": 0, "T3-replay": 1, "T0": 2, "T2": 3, "T4": 4}
    rows.sort(key=lambda r: (r["seed"] != main, priority.get(r["group"], 5),
                             r["date"], r["group"]))
    # A B2 resource comparison already supplied T0 for the four paired dates.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(train_one, rows):
            count += 1
    print(f"正式训练阶段 {count} 项完成；资源全株对照另存", flush=True)


def render_all(plan, workers):
    rows = [r for r in plan["entries"] if not r["reuse"] and r["group"] != "FULL"]
    with POST_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(post_one, rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "resource", "train", "post", "post-worker"))
    p.add_argument("args", nargs="*")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.mode == "post-worker":
        action, day, out, group = a.args
        post_worker(action, day, Path(out), group)
        return
    plan = build_plan()
    if a.mode == "prepare":
        return
    from stage4_tjr_v2_6_gate import accepted_gradient
    if not accepted_gradient()["test_passed"] or not load(stage(25) / "single_branch_probe.json")["passed"]:
        raise ValueError("本批数值梯度门禁未通过")
    if a.mode == "resource":
        resources(plan)
    if a.mode == "train":
        training(plan, a.workers)
    if a.mode == "post":
        render_all(plan, a.workers)


if __name__ == "__main__":
    main()
