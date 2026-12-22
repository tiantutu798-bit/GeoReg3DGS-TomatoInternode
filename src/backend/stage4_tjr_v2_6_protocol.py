"""Register the BFS-only full verification and separate its execution scopes."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT, digest, load, project_path
from stage4_tjr_protocol import TZ, write_json

BATCH = "20261206_stage4_tjr_bfs_v2_6_g4c_fix"
PARENT = "20261205_stage4_tjr_bfs_v2_5_seal"
LOG = ROOT / "logs" / BATCH
SPEC = ROOT / "configs/stage4_tjr_v2_6_acceptance.json"
SIGNATURE = LOG / "preregistration.json"
SAM = Path.home() / "Documents/开发工具/SAM2.1前景提取/运行环境/bin/python"
MPS = Path.home() / "TJR-M5-Validation/venv/bin/python"
FORBIDDEN = tuple(isolation.FORBIDDEN)
GROUPS = ("T0", "T1", "T2", "T3", "T4")
ABLATIONS = ("T3-no-xday", "T3-no-comp", "T3-no-mv", "T3-single-branch", "T3-with-uv-ridge")
ORACLE = "T3-Oracle-Diag"


def stage(n):
    return ROOT / "results" / str(n) / BATCH


def past(n, tag=PARENT):
    return ROOT / "results" / str(n) / tag


DIAG = stage(27) / "DEV_ORACLE_DIAGNOSTIC_ONLY"
INPUTS = LOG / "prediction" / "training_inputs.json"
PLANS = stage(26) / "run_plan.json"
RUNTIME = LOG / "runtime"
PARENT_INPUTS = ROOT / "logs" / PARENT / "prediction/training_inputs.json"
PRIORS = past(24, "20261205_stage4_tjr_bfs_v2_1") / "prior_qualification.json"
PARTNERS = PRIORS.parent / "supervision_plans.json"
BASELINE = ROOT / "configs/phase2_bfs_v7_7_frozen.json"
FROZEN_DAYS = stage(24) / "frozen_days.json"


def configure(mode="prediction"):
    isolation.BATCH = BATCH
    isolation.FORBIDDEN = list(FORBIDDEN)
    if mode == "prediction":
        isolation.RUN_DIRS = [LOG / "prediction", *(stage(i) for i in (24, 25, 26))]
        isolation.FORBIDDEN.append(DIAG)
    elif mode == "oracle-prediction":
        isolation.RUN_DIRS = [DIAG]
    elif mode in ("score", "oracle-score"):
        isolation.RUN_DIRS = [DIAG if mode == "oracle-score" else stage(27)]
        isolation.FORBIDDEN = [p for p in FORBIDDEN if p not in (ROOT / "reference", ROOT / "results/20")]
        if mode == "score":
            isolation.FORBIDDEN.append(DIAG)
    else:
        raise ValueError(mode)


def cache_env():
    return dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
                PYTHONPYCACHEPREFIX=str(isolation.RUN_DIRS[0] / "_pycache"),
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def invoke(script, *args, python=MPS, mode="prediction", refs=(), label=None):
    configure(mode)
    for folder in isolation.RUN_DIRS:
        folder.mkdir(parents=True, exist_ok=True)
    env = cache_env()
    if mode.endswith("score"):
        from stage4_tjr_v1_2a_finish import score_profile
        profile = score_profile([project_path(p).resolve() for p in refs], isolation.RUN_DIRS)
    else:
        profile = isolation.profile()
    command = ["/usr/bin/sandbox-exec", "-p", profile, str(python), "-B", str(script), *map(str, args)]
    if label is None:
        return subprocess.run(command, cwd=ROOT, env=env, check=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(TZ).strftime("%H%M%S_%f")
    log = RUNTIME / f"{label}_{stamp}.log"
    with log.open("x", encoding="utf-8") as fh:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{label} 退出 {result.returncode}，见 {log}")
    print(f"{label} 完成", flush=True)
    return result


def verify_manifest(path):
    files = load(path)["files"]
    for n, h in files.items():
        if digest(project_path(n)) != h:
            raise ValueError(f"封存文件变动：{n}")
    return dict(file_count=len(files), sha256=digest(path))


def parents():
    studies = (
        past(27) / "final_sha256.json",
        past(27, "20261205_stage4_tjr_bfs_v2_4") / "final_sha256.json",
        past(27, "20261205_stage4_tjr_bfs_v2_4") / "postseal_audit_correction" / "sha256.json",
        past(27, "20261205_stage4_tjr_bfs_v2_3") / "final_sha256.json",
        past(27, "20261205_stage4_tjr_bfs_v2_2") / "final_sha256.json",
    )
    result = {str(p.relative_to(ROOT)): verify_manifest(p) for p in studies}
    for name in ("phase2_bfs_v7_7_frozen.json", "stage3_bfs_ita_v7_3_frozen.json"):
        p = ROOT / "configs" / name
        result[str(p.relative_to(ROOT))] = dict(sha256=digest(p))
    return result


def acceptance():
    if any(p.stat().st_mode & 0o222 for p in (SPEC, SIGNATURE)):
        raise ValueError("预注册权限不符")
    if load(SIGNATURE)["acceptance_sha256"] != digest(SPEC):
        raise ValueError("预注册 SHA-256 不符")
    return load(SPEC)


def sign():
    if SIGNATURE.is_file():
        return acceptance()
    base = ROOT / "configs/stage4_tjr_v2_5_acceptance.json"
    spec = load(base)
    now = datetime.now(TZ).isoformat()
    spec.update(version="v2.6", batch=BATCH, preregistered_at=now, roi_radius_mm=15.)
    for key in ("repair_v2_5", "repair", "ablation_no_xday", "comparison", "negative_pilot"):
        spec.pop(key, None)
    spec["lineage"].update(parent=PARENT, development_generation=8,
                           parent_state="v2.5 工程有条件收口，G4-c 未通过")
    spec["weights"]["mv"] = .01
    spec["identity"].update(use_azimuth=False, fallback_weight_factor=0., high_priority_fraction=1.,
                            minimum_window_matches_above_margin=5, z_deadzone_mm=1.5, z_huber_beta_mm=1.,
                            multiwindow="保留全部达标轴向窗，轴向损失按窗等权，节点置信取最大",
                            loss="0.25 * Huber(ReLU(abs(z-z_pred)-1.5), beta=1.0)，乘原 xday 权重")
    spec["groups"] = dict(T0="激活节点15 mm ROI，只训练图像和信赖损失，使用 R1",
                          T1="逐位复用 T0，使用 R4", T2="11期单日候选15 mm ROI，等权结构和纯深度多视，使用 R4",
                          T3="仅对高支持窗激活节点启用轴向监督，无回退层，使用 R4",
                          T4="与 T3 同支持、预算及权重，以 z_wrong=2*h0-z_true 镜像，使用 R4")
    spec["engineering"].update(whole_plant_dates=["06-12", "06-17", "06-20", "06-26"],
                               roi="T2 同日 allowed 15 mm 并集；其余正式组为预测侧激活节点15 mm并集，未激活日期引用冻结原件",
                               whole_plant_control="同日 T0 ROI 与 FULL 全株串行，2,000 步同相机序列、同初值、同种子",
                               axial_readout="可微叶柄回投轴向高度，禁用方位；T4 按同一15 mm分支支撑的初始高度镜像")
    spec["small_window"].update(date_priority=[["06-12", "06-17"]],
                                xday_fixture="在实际激活ROI内固定候选支撑，+3 mm轴向夹具，方位关闭",
                                selection="分别选择目标窗中最高已冻结边际的合资格候选作为梯度夹具")
    spec["gates"]["G4-c"] = dict(
        strict_improvement_vs_T1_T2_T4="主种子逐组至少严格改善全期或激活域定位 MAE，或主/宽档节间可达，且全期两档可达均不回退",
        three_seed_stability="三个种子均值，T3 激活域或全期 MAE 严格优于 T4，两档可达均值不低于 T2",
        active_windows_no_regression="激活日期去重后合算定位，T3 不高于 T1/T4；合并窗口主/宽档可达不低于 T1/T2/T4。逐个激活窗对 T1/T4 核对定位容差；与某对照相比该档可达严格增加时略过该档定位容差",
        active_window_location_tolerance_mm=.25,
        R4_association_gain="主档节间 F1 及主、宽档节点/节间F1算术均值不低于 T1/T2；ID切换率回退容差 0.02",
        id_switch_tolerance=.02,
        zero_main_wrong_merges="主种子主档 R4 错并为0",
        negative_controls_pass="两个负控窗的主种子 R4 节点和边连接数均逐窗及合计不高于 T1",
        negative_windows=[["05-27","05-29"],["05-29","06-12"]],
        holdout_psnr_drop_db_max=.5)
    spec["v2_6"] = dict(
        activation="预测侧 use_axial 与双向留出改善，拟合 converged 且 matches_above_margin >=5；仅保留已冻结 z 伙伴",
        depth_loss="沿用固定单相机与双线性采样，仅保留着生点和期望深度、有效MVS和期望深度的平滑L1，有效MVS两项等权。",
        old_ridge_control_weight=.05,
        frozen_days="书面登记原始 fit2600 检查点、B2表面、候选、渲染和留出逐文件哈希；零优化，零重提取。",
        scoring="原生主表和独立重新对齐的统一准入附表；激活域定位只计激活日期各一次。Oracle单列。",
        oracle="独立诊断，仅在正式激活日期和相同15 mm ROI内用合法优先候选匹配受限参考，从不用于定版评分。",
        scope_limitation="BFS 正窗无双侧真实同枝邻位一对一替换，移交后续 E6 第32/33A项。镜像仅验证方向效应。",
        release="5/5 才允许 v2.6 T3 与冻结几何双轨对标。PCC 主线照常冻结，本批次不启动 PCC。")
    spec["stop"].update(pilot="梯度或隔离硬门禁失败时停止并诊断；机制子项如实裁决", no_phase5_pcc=True)
    LOG.mkdir(parents=True, exist_ok=True)
    for i in (24,25,26,27):
        stage(i).mkdir(parents=True, exist_ok=True)
    sealed_parents = parents()
    write_json(SPEC, spec)
    write_json(SIGNATURE, dict(batch=BATCH, signed_at=now, acceptance_sha256=digest(SPEC), parents=sealed_parents))
    for p in (SPEC, SIGNATURE):
        p.chmod(0o444)
    print("已签署 v2.6 全期验证", flush=True)
    return spec


if __name__ == "__main__":
    sign()
