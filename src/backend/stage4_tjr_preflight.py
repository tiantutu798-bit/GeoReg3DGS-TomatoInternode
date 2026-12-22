"""只读复核 BFS 上游封板、共享检查点与当前进程的 Metal 可用性。"""
import os

import argparse
import ctypes
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import time
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
PHASE2 = "configs/phase2_bfs_v7_7_frozen.json"
STAGE3 = "configs/stage3_bfs_ita_v7_3_frozen.json"
STAGE3_SEAL = "results/21/20261204_stage3_ita_bfs_v7_3_seal/final_sha256.json"
B2_RUN = Path("results/13/20261203_bfs_phase2_full11_v7")
BACKEND = Path(os.environ.get("MPSPLAT_ROOT", str(ROOT / "external/mpsplat")))
DAYS = ("05-20", "05-27", "05-29", "06-12", "06-17", "06-20",
        "06-24", "06-26", "07-16", "07-21", "07-29")
BLIND = re.compile(r"(?:^|[/_.-])(?:BBH|CH)(?=$|[/_.-]|\d)|BIG[_ -]BOY|CELEBRITY", re.I)
SHA256 = re.compile(r"[a-f0-9]{64}")


def project_path(path):
    source = ROOT / path
    if not source.is_relative_to(ROOT) or BLIND.search(str(source.relative_to(ROOT))):
        raise ValueError(f"路径超出 BFS 核验范围：{path}")
    resolved = source.resolve()
    if not resolved.is_relative_to(ROOT) or BLIND.search(str(resolved.relative_to(ROOT))):
        raise ValueError(f"路径目标超出 BFS 核验范围：{path}")
    return source


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(project_path(path).read_bytes())


def hash_records(value):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            yield value["path"], value["sha256"]
        for key, item in value.items():
            if isinstance(item, str) and "/" in key and SHA256.fullmatch(item):
                yield key, item
            elif isinstance(item, (dict, list)):
                yield from hash_records(item)
    elif isinstance(value, list):
        for item in value:
            yield from hash_records(item)


def verify_upstream():
    actual = {}

    def verify(path, expected):
        if path not in actual:
            actual[path] = digest(project_path(path))
        if actual[path] != expected:
            raise ValueError(f"SHA-256 不一致：{path}，期望 {expected}，实际 {actual[path]}")

    verify(STAGE3, load(STAGE3_SEAL)["files"][STAGE3])
    third = load(STAGE3)
    verify(PHASE2, third["upstream_phase2_contract_sha256"])
    second = load(PHASE2)
    sealed = dict(hash_records(third["sealed_batch_evidence"]))
    for record in (third["sealed_batch_evidence"], second, third):
        for path, expected in hash_records(record):
            verify(path, expected)
    second_prediction = f"results/15/{second['batch']}/prediction_freeze.json"
    verify(second_prediction, second["upstream_freeze_sha256"])
    if any(tuple(c["dates"]) != DAYS or (c["plant"], c["year"]) != ("BFS", 2025)
           for c in (second, third)):
        raise ValueError("冻结契约的株号或日期与第四阶段范围不一致")
    return second, dict(unique_paths=len(actual), phase2_sha256=actual[PHASE2],
                        stage3_sha256=actual[STAGE3], sealed_batch_evidence=sealed)


def backend_probe(gsplat, torch):
    imported = Path(gsplat.__file__).resolve()
    if not imported.is_relative_to(BACKEND.resolve()):
        raise ValueError(f"gsplat 未从指定 mpsplat 加载：{imported}")
    git = ["git", "-C", str(BACKEND)]
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    report = dict(gsplat_path=str(imported), gsplat_version=gsplat.__version__,
                  mpsplat_git_commit=subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
                  mpsplat_git_changes=subprocess.check_output([*git, "status", "--porcelain"], text=True).splitlines(),
                  torch_version=torch.__version__, macos_version=platform.mac_ver()[0],
                  architecture=platform.machine(), torch_mps_built=torch.backends.mps.is_built(),
                  torch_mps_available=torch.backends.mps.is_available(),
                  metal_default_device_visible=bool(metal.MTLCreateSystemDefaultDevice()))
    try:
        x = torch.tensor([2.0], device="mps", requires_grad=True)
        x.square().sum().backward()
        torch.mps.synchronize()
        report["mps_tensor_probe_passed"] = x.grad.item() == 4.0
    except RuntimeError as exc:
        report.update(mps_tensor_probe_passed=False, mps_tensor_probe_error=str(exc))
    return report


def checkpoint_inventory(contract, torch):
    fields = {"means": (3,), "colors": (3,), "quats": (4,), "log_scales": (3,), "logits": ()}
    rows = []
    for day in DAYS:
        run = B2_RUN / f"BFS_2025-{day}" / "fit2600"
        path = project_path(run / "checkpoint.pt")
        if not path.is_file():
            resume = project_path(run.parent / "fit1600" / "checkpoint.pt")
            rows.append(dict(date=day, path=str(run / "checkpoint.pt"),
                             status="missing", fit1600_present=resume.is_file()))
            continue
        data = torch.load(path, map_location="cpu", weights_only=True)
        params = data["params"]
        count = len(params["means"])
        if (data["variant"] != "b2" or data["steps"] != 2600 or not count
                or set(params) != set(fields)
                or any(params[k].shape != (count, *shape) for k, shape in fields.items())
                or not all(bool(t.isfinite().all()) for t in params.values())
                or len(data["optimizer"]["state"]) != len(fields)
                or len(data["center_mm"]) != 3):
            raise ValueError(f"检查点字段、步数或参数异常：{path}")
        renders = project_path(run / "modeling_renders")
        surface = contract["scan_inputs"][day]["B2"]
        rows.append(dict(date=day, status="cpu_checkpoint_load_passed",
                         path=str(path.relative_to(ROOT)), resolved_path=str(path.resolve().relative_to(ROOT)),
                         sha256=digest(path), steps=data["steps"], gaussians=count,
                         saved_modeling_views=sum(1 for p in renders.glob("*.npz") if p.is_file()),
                         frozen_surface=surface, frozen_surface_sha256=digest(project_path(surface))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="在第 22 项新批次落盘一次")
    args = parser.parse_args()
    started = time.monotonic()
    contract, hashes = verify_upstream()
    import gsplat
    import torch

    backend = backend_probe(gsplat, torch)
    checkpoints = checkpoint_inventory(contract, torch)
    _, recheck = verify_upstream()
    if recheck != hashes:
        raise ValueError("启动检查前后的上游复核结果不一致")
    result = dict(checked_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  elapsed_seconds=time.monotonic() - started, upstream=hashes,
                  backend=backend, checkpoints=checkpoints,
                  g4_a="pending_render_and_roi_acceptance",
                  checkpoint_render_replay="not_run", surface_geometry_comparison="not_run",
                  roi_byte_freeze_test="not_run", formal_training_started=False)
    if not backend["mps_tensor_probe_passed"]:
        result["g4_a"] = "blocked_mps_device_unavailable"
    if args.record:
        out = project_path("results/22/20261204_stage4_tjr_bfs_v1/backend_init_report.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if backend["mps_tensor_probe_passed"] and all(
        row["status"] == "cpu_checkpoint_load_passed" for row in checkpoints) else 2


if __name__ == "__main__":
    raise SystemExit(main())
