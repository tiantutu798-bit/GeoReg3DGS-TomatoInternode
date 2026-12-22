"""复核历次封板，签署最终版 TJR 预注册。"""

from copy import deepcopy
from datetime import datetime

from stage4_tjr_preflight import ROOT, digest, project_path
from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v1_1_protocol import (BATCH as PREVIOUS, SPEC as PREVIOUS_SPEC, V1_OBSERVATIONS, load,
                                      verify_parent as verify_v1)
import stage4_tjr_isolation as isolation

BATCH = "20261204_stage4_tjr_bfs_v1_2"
LOG = ROOT / "logs" / BATCH
SPEC = ROOT / "configs/stage4_tjr_v1_2_acceptance.json"
SIGNATURE = LOG / "preregistration.json"


def stage(item):
    return ROOT / "results" / str(item) / BATCH


def configure_isolation():
    isolation.BATCH = BATCH
    isolation.RUN_DIRS = [LOG, *(stage(i) for i in (24,25,26,27))]


def verify_parent():
    v1 = verify_v1()
    manifest = ROOT / "results/25" / PREVIOUS / "final_sha256.json"
    v11_freeze = ROOT / "configs/stage4_tjr_bfs_v1_1_frozen.json"
    tree = load(manifest)["files"]
    for name, value in tree.items():
        path = project_path(name)
        if digest(path) != value:
            raise ValueError(f"v1.1 封板哈希不一致：{name}")
    if any(p.stat().st_mode & 0o222 for p in (PREVIOUS_SPEC,v11_freeze,manifest)):
        raise ValueError("v1.1 封板权限异常")
    return dict(v1=v1, v1_1_files=len(tree), v1_1_manifest_sha256=digest(manifest),
                v1_1_frozen_sha256=digest(v11_freeze))


def acceptance():
    if load(SIGNATURE)["acceptance_sha256"] != digest(SPEC):
        raise ValueError("v1.2 预注册文件哈希不一致")
    return load(SPEC)


def sign():
    parent = verify_parent()
    previous = load(PREVIOUS_SPEC)
    rows = load(V1_OBSERVATIONS)["dates"]
    distances = sorted(x["nearest_mm"] for day in rows.values() for x in day if x["nearest_mm"] is not None)
    count = len(distances)
    median = (distances[(count-1)//2]+distances[count//2])/2
    now = datetime.now(TZ).isoformat()
    spec = deepcopy(previous)
    spec.update(version="v1.2", batch=BATCH, preregistered_at=now, competition_margin_mm=4.5,
                competition_temperature_mm=.5)
    spec["gates"]["G4-b"]["gradient_norm_min"] = 1e-4
    spec["revision"].update(number=2, authorized_rounds=2, max_versions=3,
                            timing="先查看 v1.1 默认窗梯度诊断及预测侧同日候选间距分布，再预注册；此前没有第26–27项多步训练或参考评分。",
                            authorized_change="仅修订竞争项：困难负候选着生点 detach，并用带偏置 margin 的 Softplus 替换 ReLU。m=4.5 mm，tau_c=0.5 mm。G4-b 最小梯度范数提高到 1e-4，其余门禁、选通与训练设定沿用 v1.1。",
                            prediction_only_neighbors=dict(count=count, minimum_mm=distances[0], median_mm=median,
                                                            below_2mm=sum(x<2 for x in distances), source=str(V1_OBSERVATIONS.relative_to(ROOT))),
                            gate_execution="只在原默认窗进行第25项。全部子项通过后，直接进入第26和27项。任一子项失败，止损并封板。",
                            final_revision=True)
    spec["gate25_implementation"]["competition"] = dict(formula="confidence * visible_fraction * tau_c * softplus((m + d_pos - d_neg)/tau_c)",
                                                        anchor_gradient="困难负候选着生点为已分离的只读张量。有限差分期间两侧固定同一个负锚点，验证同一个停梯度路径。",
                                                        check="实际审计负锚点梯度，以及仅受困难负分支支持的高斯索引上是否出现梯度。")
    spec["stop"].update(final_revision="v1.2", gate_b="第25项任何子项未通过即止损，正式训练和消融均不运行。",
                        next_revision_allowed=False)
    spec["execution"] = dict(primary_seed=792, repeat_seeds=[793,794], repeat_groups=["T2","T3","T4"],
                             same_seed_replay=["T3",792], full_budget_policy="默认日期先计时，≤180 秒时做11期，超过180秒时只跑05-27、05-29、06-20、07-21。",
                             oracle="DEV_ORACLE_DIAGNOSTIC_ONLY，独立于预测隔离及主判定，只能由评分侧产生参考身份诊断输入。",
                             fallback_geometry="configs/phase2_bfs_v7_7_frozen.json", fallback_tracking="configs/stage3_bfs_ita_v7_3_frozen.json")
    old_gates = deepcopy(spec["gates"])
    old_gates["G4-b"]["gradient_norm_min"] = previous["gates"]["G4-b"]["gradient_norm_min"]
    assert old_gates == previous["gates"]
    for key in ("roi_radius_mm","finetune_steps","seeds","weights","learning_rates","small_window","identity",
                "independent_visible_views_min","min_candidate_spacing_mm","control","scoring"):
        assert spec[key] == previous[key]
    write_json(SPEC,spec)
    write_json(SIGNATURE,dict(batch=BATCH, signed_at=now, acceptance_sha256=digest(SPEC), parent=parent))
    SPEC.chmod(0o444)
    SIGNATURE.chmod(0o444)
    print(f"预注册已签署；预测侧间距 {count} 个，最小 {distances[0]:.4f} mm，中位 {median:.4f} mm",flush=True)


if __name__ == "__main__":
    sign()
