"""BFS TJR v2.4 registration, isolated training, and prediction replay."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT, digest, project_path
from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v2_3_protocol import BATCH as PARENT, SPEC as OLD_SPEC, load, stage as old_stage

BATCH = "20261205_stage4_tjr_bfs_v2_4"
LOG = ROOT / "logs" / BATCH
SPEC = ROOT / "configs/stage4_tjr_v2_4_acceptance.json"
SIGNATURE = LOG / "preregistration.json"
PARENT_DIR = ROOT / "logs" / PARENT / "prediction"
PARENT_INPUTS = PARENT_DIR / "training_inputs.json"
CONTROL_INPUTS = LOG / "prediction" / "real_control_inputs.json"
FIXTURE_INPUTS = LOG / "prediction" / "real_control_fixture_inputs.json"
FIXTURE_SPEC = LOG / "technical_fixture_commitment.json"
SAM = Path(os.environ.get("SAM2_PYTHON", sys.executable))
HERE = Path(__file__).resolve()
PREDICTION_FORBIDDEN = tuple(isolation.FORBIDDEN)


def stage(item):
    return ROOT / "results" / str(item) / BATCH


def configure_isolation(scoring=False):
    isolation.BATCH = BATCH
    isolation.FORBIDDEN = list(PREDICTION_FORBIDDEN)
    isolation.RUN_DIRS = [LOG / "prediction", *[stage(n) for n in (24, 25, 26)]]
    if scoring:
        isolation.RUN_DIRS = [stage(27)]
        isolation.FORBIDDEN = [
            p for p in isolation.FORBIDDEN if p not in (ROOT / "reference", ROOT / "results/20")
        ]


def invoke(script, *args, python=None, scoring=False, label=None):
    configure_isolation(scoring)
    for path in isolation.RUN_DIRS:
        path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    command = ["/usr/bin/sandbox-exec", "-p", isolation.profile(),
               str(python or sys.executable), "-B", str(script), *map(str, args)]
    if label is None:
        return subprocess.run(command, cwd=ROOT, env=env, check=True)
    log = LOG / "prediction" / f"{label}.log"
    with log.open("x", encoding="utf-8") as stream:
        output = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if output.returncode:
        raise RuntimeError(f"{label} 失败，详见 {log}")
    print(f"{label} 完成", flush=True)
    return output


def parent_evidence():
    seal = old_stage(27) / "final_sha256.json"
    files = load(seal)["files"]
    if seal.stat().st_mode & 0o222:
        raise ValueError("v2.3 封板主清单应为只读")
    for name, expected in files.items():
        if digest(project_path(name)) != expected:
            raise ValueError(f"v2.3 封板证据变化：{name}")
    return dict(manifest_sha256=digest(seal), records=len(files))


def acceptance():
    commitment = load(SIGNATURE)
    if any(p.stat().st_mode & 0o222 for p in (SPEC, SIGNATURE)):
        raise ValueError("v2.4 预注册应为只读")
    if commitment["acceptance_sha256"] != digest(SPEC):
        raise ValueError("v2.4 预注册哈希不符")
    return load(SPEC)


def sign():
    if SIGNATURE.is_file():
        acceptance()
        return
    parent = parent_evidence()
    spec = load(OLD_SPEC)
    now = datetime.now(TZ).isoformat()
    spec.update(version="v2.4", batch=BATCH, preregistered_at=now)
    spec["lineage"].update(parent=PARENT, development_generation=6,
                           parent_state="小窗轴向收益通过；真实错配不可评")
    spec["repair"] = {
        "replay_dates": ["06-12", "06-17"],
        "replay_runs": ["a", "b"],
        "real_window_selection": "保持 v2.3 预测侧门槛与两负控。按承诺的正窗优先，其余合格窗按日期先后。"
                                 "使用逐端一对一替代并以实际参数梯度复核。候选、训练、评分留痕分开。",
        "control_scope": "真实错配只替换选中目标窗有效候选的轴向伙伴；其余候选及其他分量共享。"
                         "T3-off 按原定义关闭整个目标窗轴向项。T2 使用同一版本的单日结构训练。",
        "grade_rules": "真实错配、单窗消融、两负控、长程复现及同版单日对照同时满足才进入全期。"
                       "两参考节间的失败诊断允许读取冻结参考，训练与候选选择禁止读取参考。",
        "replay_rules": "每日期两个独立 2000 步 MPS 进程；另比较 v2.3 检查点。"
                        "独立渲染与提取，比较参数、候选、邻接、表面、alpha 与深度。",
        "positive_schedule_match": ["T3", "T3-off", "T4-dir", "T4-real"],
        "t2_schedule": "保持原单日候选池；比较预算、图像、ROI、初始化和种子，不要求结构候选序列相同。",
    }
    write_json(SPEC, spec)
    write_json(SIGNATURE, dict(batch=BATCH, signed_at=now, parent=parent,
                               acceptance_sha256=digest(SPEC)))
    for path in (SPEC, SIGNATURE):
        path.chmod(0o444)
    print("已签署 v2.4", parent, flush=True)


def audited_worker(group, day, out, inputs):
    import torch
    import stage4_tjr_v2_1_train as training
    from stage4_tjr_v2_3_losses import window_terms, xday_loss

    configure_isolation()
    out.mkdir(parents=True, exist_ok=False)
    source = load(inputs)
    grad = old_stage(25) / "gradient" / "gradient_evidence.json"
    fixture = source.get("v2_4_control", {}).get("scope") == "negative_window_fixture"
    finish = isolation.audit([*source["files"], inputs, SPEC, SIGNATURE, grad], out / "opened.json")
    try:
        spec = acceptance()
        if fixture:
            spec["finetune_steps"] = load(FIXTURE_SPEC)["steps"]
        if not load(grad)["test_passed"]:
            raise ValueError("共享第25项梯度验收未通过")
        counters = defaultdict(lambda: dict(configured=0, active=0, gradient_samples=[]))

        def measure(means, branch, node, prior, sign, center, settings):
            if "terms" not in prior:
                return xday_loss(means, branch, node, prior, sign, center, settings)
            pieces = window_terms(means, branch, node, prior, sign, center, settings)
            for term in prior["terms"]:
                key = term["window"]
                row = counters[key]
                row["configured"] += int(term["enabled"])
                value = pieces.get(key)
                if value is None or value.detach().item() <= 0:
                    continue
                row["active"] += 1
                if row["active"] == 1 or row["active"] % 100 == 0:
                    gradient = torch.autograd.grad(value, means, retain_graph=True)[0]
                    row["gradient_samples"].append([row["active"], gradient.norm().item()])
            return sum(pieces.values()) if pieces else None

        training.xday_loss = measure
        if group == "T3-off":
            source["plans"][day]["T3"] = source["plans"][day][group]
        training.run(group, spec["execution"]["primary_seed"], day, "pilot", source, spec, out)
        write_json(out / "window_activity.json", dict(windows=dict(sorted(counters.items()))))
    finally:
        finish()


def render(day, out, inputs):
    import stage4_tjr_v2_1_pilot_score as prior

    prior.configure_isolation = configure_isolation
    prior.MANIFEST = inputs
    prior.render_models(day, out)


def extract(day, out):
    import stage4_tjr_v2_2_negative_run as prior

    prior.configure_isolation = configure_isolation
    prior.extract(day, out)


def action(mode, group, day, run, out, inputs):
    label = f"{mode}_{group}_{day}_{run}"
    if mode == "worker":
        args, python, marker = (group, day, out, inputs), None, "window_activity.json"
    elif mode == "render":
        args, python, marker = (day, out, inputs), None, "rendered.json"
    else:
        args, python, marker = (day, out), SAM, "extracted.json"
    if not (out / marker).is_file():
        invoke(HERE, mode, *args, python=python, label=label)
    if not (out / marker).is_file():
        raise RuntimeError(f"{label} 缺少完成标记")


def replay_folder(day, run):
    return stage(25) / "long_replay" / day / run


def replay_train():
    settings = acceptance()["repair"]
    # Serialize restarts per date while each batch runs as separate GPU processes.
    for run in settings["replay_runs"]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = [pool.submit(action, "worker", "T3", day, run, replay_folder(day, run), PARENT_INPUTS)
                     for day in settings["replay_dates"]]
            for future in paths:
                future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sign", "replay-train", "worker", "render", "extract"))
    parser.add_argument("args", nargs="*")
    arg = parser.parse_args()
    if arg.mode == "sign":
        sign()
    elif arg.mode == "replay-train":
        replay_train()
    elif arg.mode == "worker":
        group, day, out, inputs = arg.args
        audited_worker(group, day, Path(out), Path(inputs))
    elif arg.mode == "render":
        day, out, inputs = arg.args
        render(day, Path(out), Path(inputs))
    else:
        day, out = arg.args
        extract(day, Path(out))


if __name__ == "__main__":
    main()
