"""Preregister the BFS-only axial and candidate-admission experiment."""

from copy import deepcopy
from datetime import datetime
import os
import subprocess
import sys

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT, digest, project_path
from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v2_1_protocol import BATCH as PARENT, LOG as OLD_LOG, SPEC as OLD_SPEC, load, stage as old_stage

BATCH = "20261205_stage4_tjr_bfs_v2_2"
LOG = ROOT/"logs"/BATCH
SPEC = ROOT/"configs/stage4_tjr_v2_2_acceptance.json"
SIGNATURE = LOG/"preregistration.json"
PARENT_FREEZE = ROOT/"configs/stage4_tjr_bfs_v2_1_frozen.json"


def stage(n):
    return ROOT/"results"/str(n)/BATCH


def configure_isolation():
    isolation.BATCH = BATCH
    isolation.RUN_DIRS = [LOG/"prediction",*(stage(n) for n in (24,25,26)),stage(27)/"prediction"]


def invoke(script,*args,python=None,capture_output=False):
    configure_isolation()
    for directory in isolation.RUN_DIRS:
        directory.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,PYTHONHASHSEED="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1",PYTHONPYCACHEPREFIX=str(LOG/"prediction"/"pycache"))
    return subprocess.run(["/usr/bin/sandbox-exec","-p",isolation.profile(),str(python or sys.executable),"-B",
                           str(script),*map(str,args)],cwd=ROOT,env=env,text=True,capture_output=capture_output)


def verify_parent():
    parent = old_stage(27)/"final_sha256.json"
    if any(p.stat().st_mode & 0o222 for p in (parent,PARENT_FREEZE,OLD_SPEC)):
        raise ValueError("v2.1 封板权限异常")
    files = load(parent)["files"]
    for name,expected in sorted(files.items()):
        if digest(project_path(name)) != expected:
            raise ValueError(f"v2.1 SHA-256 不一致：{name}")
    return dict(manifest_sha256=digest(parent),files_checked=len(files),contract_sha256=digest(PARENT_FREEZE))


def acceptance():
    if SPEC.stat().st_mode & 0o222 or digest(SPEC)!=load(SIGNATURE)["acceptance_sha256"]:
        raise ValueError("v2.2 预注册哈希或权限异常")
    return load(SPEC)


def sign():
    parent = verify_parent()
    spec = deepcopy(load(OLD_SPEC))
    now = datetime.now(TZ).isoformat()
    spec.update(version="v2.2",batch=BATCH,preregistered_at=now)
    spec["lineage"].update(parent=PARENT,development_generation=4,parent_state="工程通过，机制小窗中止")
    spec["engineering"]["axial_readout"] = "用可微叶柄回投点 p = c + dot(b-c,d)*d，L_z 只读 p 的轴向世界高度。其它损失几何读出、支撑、参数与采样沿用 v2.1。"
    spec["engineering"]["axial_test"] = dict(positive_window=["06-12","06-17"],synthetic_tilt_deg=[0,5,15],
                    finite_step_mm=.01,float64_atol=1e-8, minimum_analytic_response=1e-6,
                    criterion="叶柄独占支撑沿 z 位移时，自动微分和双边差分均与解析方向导数一致。修复后高度有正响应。正负侧死区外下降方向朝向目标，死区内梯度严格为零。")
    spec["small_window"]["xday_fixture"] = "使用修正后支撑高度构造原有 +3 mm/+45° 固定夹具，真实重放仍只用预测侧先验。"
    spec["prior_validation"]["positive_pick"] = ["06-12","06-17"]
    spec["comparison"] = dict(window=["06-12","06-17"], eligible_donor="冻结正式匹配的真实、已获合法支撑的同窗伙伴，同 axis_order、同 branch_id，排除自身真实伙伴。",
        neighbor_axial_mm=spec["scoring"]["tau_mm"][1],
        residual_bins_mm=[spec["identity"]["z_deadzone_mm"],spec["identity"]["z_deadzone_mm"]+spec["identity"]["z_huber_beta_mm"]],
        assignment="伙伴最多作一次错配，按配对基数最大，再最小化合并前与合并后轴向目标差。同初始残差分层需在目标窗口单独计算和与固定邻窗合并后同时成立。T3 与 T4 无合法错配的正窗项共同关闭。两侧均至少一条可比较的热启动非死区目标才允许裁决 T3 vs T4。禁止合成错配和放宽阈值。",
        neighborhood="候选日对日使用宽档 3.5 mm 作为伙伴高差上限，不超过现有宽档归属距离。",
        scope="正窗机制控制 T3-no-xday 仅关闭目标窗口分量，邻窗输入保持与 T3 等值。独立负控归因使用全部跨日项关闭的同条件 T3-no-xday，不混作正窗对照。",
        sampling="所有版本的候选、支撑、采样、层预算和名义权重固定。单列死区比例、有效步数与梯度范数。")
    spec["candidate_admission"] = dict(correspondence_mm=spec["scoring"]["tau_mm"][0],
        baseline="使用未续训冻结 B2 候选作为全组共同几何基线，一对一对应。",
        evidence="无冻结候选对应时复用冻结阶段四同日建模证据规则。逐视图核验遮罩、两段 RGB 脊线、固定深度一致性和重投影，至少三个独立观测方位。两端各自达标后才向同一 R4 输入边。不得使用评分、负控标签或候选 ID 决定。",
        comparison="全组保留原始和统一准入两套候选与关联，按正窗固定参考分母比较，以识别误删。")
    spec["stop"]["pilot"]="正窗 T3 分别对无窗内先验、有效 T4 至少一项严格改善，定位及主宽档可达均不退；两个负控窗节点与边逐项不高于 T1。不满足或错配不可评，禁止全量。"
    spec["execution"]["oracle"]="沿用 v2.1 隔离诊断，只有全量放行后才启动。"
    write_json(SPEC,spec)
    write_json(SIGNATURE,dict(batch=BATCH,signed_at=now,acceptance_sha256=digest(SPEC),parent=parent))
    for f in (SPEC,SIGNATURE):
        f.chmod(0o444)
    print("v2.2 已签署，v2.1 归档复核",parent["files_checked"],flush=True)


if __name__=="__main__":
    sign()
