"""Run the registered one-time v2.6 experiment with resumable phase markers."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess

from stage4_tjr_protocol import TZ
from stage4_tjr_v2_6_protocol import INPUTS, LOG, MPS, ROOT, SAM, acceptance, load, sign, stage
from stage4_tjr_v2_6_run import build_plan

STATUS = LOG / "workflow_status.json"
LOCK = LOG / "workflow.lock"
SCRIPTS = ROOT / "scripts"


def status(**updates):
    old = load(STATUS) if STATUS.is_file() else {}
    value = old | updates | {"updated_at": datetime.now(TZ).isoformat()}
    if (stage(26) / "run_plan.json").is_file():
        jobs = load(stage(26) / "run_plan.json")["entries"]
        independent = [r for r in jobs if not r["reuse"]]
        value["planned_independent"] = len(independent)
        value["completed_independent"] = sum((Path(r["path"]) / "opened_train.json").is_file() for r in independent)
    partial = STATUS.with_name(".workflow_status.tmp")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(STATUS)


def worker(script, args, interpreter):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPYCACHEPREFIX=str(LOG / "runtime" / "_pycache"))
    return subprocess.Popen([str(interpreter), "-B", str(SCRIPTS / f"stage4_tjr_v2_6_{script}.py"), *args],
                            cwd=ROOT, env=env)


def run_phase(label, script, args=(), interpreter=MPS):
    status(state="running", phase=label, error=None)
    print(f"进入 {label}", flush=True)
    process = worker(script, args, interpreter)
    while process.poll() is None:
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            status(state="running", phase=label)
    if process.returncode != 0:
        raise RuntimeError(f"{label} 退出 {process.returncode}")
    print(f"{label} 已完成", flush=True)


def main(workers, wait_lock=False):
    sign()
    with LOCK.open("a") as file:
        try:
            if wait_lock:
                print("等待当前 v2.6 控制器释放单次运行锁", flush=True)
            fcntl.flock(file, fcntl.LOCK_EX if wait_lock else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("v2.6 已有活动控制器") from exc
        if (stage(27) / "final_sha256.json").is_file():
            status(state="completed", phase="sealed", error=None)
            return
        acceptance()
        try:
            if not INPUTS.is_file():
                run_phase("冻结轴向先验与靶向 ROI", "inputs", interpreter=SAM)
            build_plan()
            run_phase("G4-b", "gate", ("run",))
            run_phase("四日期串行资源对照", "run", ("resource",))
            run_phase("11期主矩阵、三种子、独立重放及消融训练", "run", ("train", "--workers", str(workers)))
            run_phase("渲染、融合和原生候选重提取", "run", ("post", "--workers", str(workers)))
            if not (stage(25) / "full_replay.json").is_file():
                run_phase("6期独立重放与5期冻结哈希对账", "replay", interpreter=SAM)
            run_phase("原生与统一准入关联", "score", ("all-associate",), SAM)
            run_phase("主表与补充独立评分", "score", ("all-score",), SAM)
            run_phase("参考条件诊断", "oracle", ("run", "--workers", str(workers)), SAM)
            run_phase("实测门禁、交接和封板", "seal")
        except Exception as exc:
            status(state="failed", error=str(exc))
            raise
        status(state="completed", phase="sealed", error=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wait-lock", action="store_true")
    arg = parser.parse_args()
    main(arg.workers, arg.wait_lock)
