"""Sign and enforce the BFS-only v2.1 development protocol."""

from copy import deepcopy
from datetime import datetime
import os
import subprocess
import sys

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT, digest, project_path
from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v2_0_protocol import ALIGNMENTS, MATCHES, LOG as OLD_LOG, SPEC as OLD_SPEC, load, stage as old_stage, verify

BATCH = "20261205_stage4_tjr_bfs_v2_1"
LOG = ROOT / "logs" / BATCH
SPEC = ROOT / "configs/stage4_tjr_v2_1_acceptance.json"
SIGNATURE = LOG / "preregistration.json"
CANDIDATES = str(project_path(ALIGNMENTS).with_name("candidates_frozen.json").relative_to(ROOT))


def stage(item):
    return ROOT / "results" / str(item) / BATCH


def configure_isolation():
    isolation.BATCH = BATCH
    isolation.RUN_DIRS = [LOG / "prediction", *(stage(item) for item in (24, 25, 26)), stage(27) / "prediction"]


def invoke(script, *args, python=None, capture_output=False):
    configure_isolation()
    for path in isolation.RUN_DIRS:
        path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1",
               PYTHONPYCACHEPREFIX=str(LOG/"prediction"/"pycache"),
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    return subprocess.run(["/usr/bin/sandbox-exec", "-p", isolation.profile(), str(python or sys.executable),
                           "-B", str(script), *map(str, args)], cwd=ROOT, env=env,
                          check=False, capture_output=capture_output, text=True)


def acceptance():
    if digest(SPEC) != load(SIGNATURE)["acceptance_sha256"] or SPEC.stat().st_mode & 0o222:
        raise ValueError("v2.1 预注册 SHA-256 或权限不一致")
    return load(SPEC)


def sign():
    if SPEC.exists() or SIGNATURE.exists():
        raise FileExistsError("禁止覆盖已签署的预注册")
    upstream = verify()
    if upstream != load(OLD_LOG / "preregistration.json")["lineage"]:
        raise ValueError("v2.0 与上游签名不一致")
    manifest = old_stage(27) / "final_sha256.json"
    v20 = load(manifest)["files"]
    for name, value in sorted(v20.items()):
        if digest(project_path(name)) != value:
            raise ValueError(f"v2.0 归档 SHA-256 不一致：{name}")
    if manifest.stat().st_mode & 0o222 or OLD_SPEC.stat().st_mode & 0o222:
        raise ValueError("v2.0 只读状态异常")

    now = datetime.now(TZ).isoformat()
    spec = deepcopy(load(OLD_SPEC))
    spec.update(version="v2.1", batch=BATCH, preregistered_at=now)
    spec["lineage"].update(parent="20261205_stage4_tjr_bfs_v2_0", parent_state="步骤 0 中止，未训练",
                           development_generation=3, phase5_pcc_authorized=False)
    spec["groups"].update(T3="沿用 75/25 与原权重。优先层在共享固定探针上仅使用经逐窗核验的轴向或方位先验。",
                          T4="与 T3 同样本、探针、支撑、选通、采样、ROI、步数及权重，仅错配启用的跨日伙伴输入。")
    spec["identity"].update(fusion="主比较固定为单日探针；仅在预测侧方位通过时可单列融合消融。",
                            singleton="保留凿偏 +137.5°（仅启用方位时）及邻日不同高度的最近合法候选位移（仅启用轴向时）。缺少效果明确的同窗错配时，标记该窗不参与机制对照。")
    spec["rotation_check"] = dict(
        criterion="有限且正交的旋转矩阵、前后向回代与校准符号一致，几何错即停。叶柄预测效果逐窗选通。",
        missing_policy="读取 B2 原生方位，缺测禁填 0°",
        axis_roundtrip_atol_mm=1e-8,
    )
    spec["prior_validation"] = dict(
        min_disjoint_pairs=2,
        pairs="预测侧正式 matched 且 margin≥0.05、双端 allowed、主轴节点。排除任何冻结拟合锚点的端点。board_rigid 仅使用超出成熟茎段及下位配对范围的节点。较早冻结流程未充分披露拟合使用配对时保守关闭。候选身份来自同一上游 MILP，报告这一限制。",
        axial="在双向留出配对上比较轴向映射与同高基线的平均绝对误差。两向均严格改善且 converged，才启用。",
        azimuth="两端原生方位都存在且有冻结可观测旋转。留出配对的正向余弦均值严格大于不旋转与反向。两项分别判定，仅用于逐窗选通，不作总体显著性推断。",
        negative_windows=[["05-27","05-29"],["05-29","06-12"]],
        positive_pick="两种先验任一启用，且至少一个两端均合法的正式配对；排除负控窗。按核验配对数降序、窗口时间升序选一个。没有候选仅进行第25项工程验收。",
        july_candidate_search="复查原有建模输入、标注预测侧可独立确认的漏提取脊线。缺证据时沿用原观测、阈值及合法候选。"
    )
    spec["small_window"].update(xday_fixture="在固定默认候选分支上以初始可微节位高度 +3.0 mm 构造轴向活跃项和同位死区项，方位目标为初始叶柄水平指向 +45°。同一损失实现，用于差分及开关，禁止进入训练。若有已通过先验另记录激活短跑。")
    spec["engineering"].update(trust="所有组共享由全部合法候选的冻结正分支支撑并集。支撑内 ReLU(delta-2.5)^2；其余 ROI delta^2。",
                               patch_order="按预置随机序列抽 3 条，最终按观测图名次序串行。")
    spec["stop"] = dict(preflight="坐标变换和封板核验出错立即停止。",
                        short="任一第25项硬门禁失败，禁止多步机制实验。",
                        pilot="T3 相对有效 T4 至少严格改善一个几何主终点且另一项不回退，两个负控窗口逐窗节点及边均不高于 T1。否则停止全量。",
                        no_phase5_pcc=True, negative_results_are_reported=True)
    spec["ablation_no_xday"] = "主比较固定单日探针。保留配额、选通及权重，只消除 L_z 和 L_az。"
    write_json(SPEC, spec)
    files = {path: digest(project_path(path)) for path in (ALIGNMENTS, MATCHES, CANDIDATES)}
    write_json(SIGNATURE, dict(batch=BATCH, signed_at=now, acceptance_sha256=digest(SPEC),
               parent_manifest_sha256=digest(manifest), parent_artifacts=len(v20),
               upstream=upstream, prediction_inputs=files))
    for path in (SPEC, SIGNATURE):
        path.chmod(0o444)
    print("预注册已签署。v2.0 与上游封板复核一致。", flush=True)


if __name__ == "__main__":
    sign()
