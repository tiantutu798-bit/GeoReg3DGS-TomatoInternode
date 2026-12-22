"""Register the BFS-only TJR mechanism iteration and verify its sealed inputs."""

from copy import deepcopy
from datetime import datetime

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT, digest, project_path
from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v1_2a_protocol import BATCH as PARENT, SPEC as PARENT_SPEC, load, verify as verify_parent

BATCH = "20261205_stage4_tjr_bfs_v2_0"
LOG = ROOT / "logs" / BATCH
SPEC = ROOT / "configs/stage4_tjr_v2_0_acceptance.json"
SIGNATURE = LOG / "preregistration.json"
MATCHES = "results/19/20261204_ita_bfs_full11_v7_3/B2/ITA-Full_node_matches.csv"
ALIGNMENTS = "results/16/20261204_ita_bfs_full11_v7_3/B2/cross_day_alignments.csv"


def stage(item):
    return ROOT / "results" / str(item) / BATCH


def configure_isolation(oracle=False):
    isolation.BATCH = BATCH
    isolation.RUN_DIRS = (
        [LOG / "oracle", stage(27) / "DEV_ORACLE_DIAGNOSTIC_ONLY"] if oracle else
        [LOG / "prediction", *(stage(item) for item in (24, 25, 26)), stage(27) / "prediction"]
    )


def acceptance():
    if digest(SPEC) != load(SIGNATURE)["acceptance_sha256"]:
        raise ValueError("v2.0 预注册 SHA-256 不一致")
    return load(SPEC)


def verify():
    inherited = verify_parent()
    parent_manifest = ROOT / "results/27" / PARENT / "final_sha256.json"
    files = load(parent_manifest)["files"]
    for name, expected in sorted(files.items()):
        if digest(project_path(name)) != expected:
            raise ValueError(f"v1.2a 封板 SHA-256 不一致：{name}")
    parent_freeze = ROOT / "configs/stage4_tjr_bfs_v1_2a_frozen.json"
    if any(p.stat().st_mode & 0o222 for p in (PARENT_SPEC, parent_manifest, parent_freeze)):
        raise ValueError("v1.2a 封板权限异常")
    return dict(inherited=inherited, parent_records=len(files), parent_manifest_sha256=digest(parent_manifest),
                parent_freeze_sha256=digest(parent_freeze), prediction_inputs={
                    name: digest(project_path(name)) for name in (ALIGNMENTS, MATCHES)})


def sign():
    if SPEC.exists() or SIGNATURE.exists():
        raise FileExistsError("v2.0 预注册已经存在；运行时应核验，不得覆盖。")
    lineage = verify()
    spec = deepcopy(load(PARENT_SPEC))
    for key in ("revision", "erratum", "gate25_implementation", "stop", "identity", "execution", "engineering", "control"):
        spec.pop(key)
    now = datetime.now(TZ).isoformat()
    spec.update(version="v2.0", batch=BATCH, items=[24, 25, 26, 27], preregistered_at=now)
    spec["lineage"] = dict(parent=PARENT, development_generation=2, scope="BFS 2025 单株开发，BBH/CH 零接触",
                           upstream_geometry="BFS phase2 v7.7", upstream_identity="ITA-Full v7.3",
                           phase5_pcc_authorized=False)
    spec["learning_rates"] = dict(means=.0015, colors=.0010, quats=.0003, log_scales=.0004, logits=.0008)
    spec["weights"].update(xday=.05, trust=.02)
    spec["groups"] = dict(T0="共享 ROI：L_img + L_trust → R1", T1="逐位复用 T0 → R4",
                          T2="所有 allowed 当日候选等权 1.0：junc/comp/mv → R4",
                          T3="75% 跨日组，w_id 权重，junc/comp/mv/xday 及方向融合；25% 单日骨架组，0.25*质量，junc/mv → R4",
                          T4="T3 的节点、步数和权重完全相同；仅使用同窗错配的跨日伙伴 → R4")
    spec["identity"] = dict(matches=MATCHES, alignment=ALIGNMENTS, matched_margin_min=.05,
                            confidence="clip(margin/0.50, 0.25, 1.0)", multiwindow="保留全部伙伴，平均先验、最大置信",
                            high_priority_fraction=.75, fallback_quality_min=.25, fallback_sectors_min=4,
                            fallback_weight_factor=.25, singleton_yaw_offset_deg=137.5,
                            singleton_height_offset="邻日主轴最近不同高度候选的有符号轴向距离；同距以节点 ID 排序",
                            no_pool="一个层为空时使用另一个可用层；两个层均为空时执行基础目标。",
                            axial="h_to = h_from + shift + slope * max(0, h_from-pivot)；逆向分段反解。仅 converged 启用",
                            azimuth="from→to 用 R；to→from 用 R^T。叶柄 yaw 来自冻结旋转或第一阶段旋转自检的同一来源。",
                            fusion="normalize((1-0.5*w_id)*outward_single+0.5*w_id*u_az_xday)",
                            loss="w_id*(1-dot(unit(petiole_xy),u_az_xday)) + 0.25*w_id*Huber(ReLU(abs(z-z_pred)-1.5), beta=1.0)",
                            z_deadzone_mm=1.5, z_huber_beta_mm=1.0, z_component_weight=.25)
    spec["rotation_check"] = dict(
        window_count=10, alpha=.05,
        selection="按冻结 ITA 的方位成本使用 yaw_deg；如同时有可观测茎干矩阵，验证矩阵与 yaw 同向。缺失偏航时用冻结矩阵或单位阵并登记。",
        sample="每窗冻结 anchor_pairs 内两端方位均可用的节点；逐对、逐窗保留三种方向余弦值。",
        criterion="10/10 窗有可评锚点。以窗口平均配对差作独立翻转单位，正向对未旋转及反向的单侧精确符号翻转检验均 p≤0.05 且均值差为正。报告逐窗结果、轴向前后向回代误差。"
    )
    spec["engineering"] = dict(hash_seed=0, sorted_inputs=True, patch_draws=3, patch_pixels=[32, 32],
                               mv_camera_batch_size=1, expected_depth="固定观测顺序，手写四邻域双线性，像素夹到 [0,30.999]",
                               roi="同日全部 allowed 候选的 25 mm 并集，五组及消融共用一套固定索引",
                               lr_schedule="cosine to 0.1x", trust_active_radius_mm=2.5,
                               trust="活跃正分支支撑使用 ReLU(delta-2.5)^2；其他 ROI 使用 delta^2；对 ROI 均值取平均",
                               whole_plant_dates=["05-27", "05-29", "06-20", "07-29"],
                               whole_plant_control="T0 同种子同序列及 2000 步，全株高斯和全图；记录墙钟与 MPS 峰值。")
    spec["small_window"].update(date_priority=[["05-27", "05-29"]], rule="固定窗口及可复现锚点，分别对两端各做每项四个方向的梯度验收。")
    spec["gates"]["G4-b"]["required_losses"] = ["junc", "comp", "mv", "xday"]
    spec["gates"]["G4-b"].update(required_directions=32)
    spec["gates"]["G4-b"]["finite_difference"]["reference"]["xday"] = "CPU float64"
    spec["gates"]["G4-d"]["short_probe"] = dict(date="05-27", group="T3", seed=792, steps=200,
                                               independent_processes=2, all_parameter_max_abs_exclusive=1e-6)
    spec["gates"]["G4-d"]["full_replay"] = "主种子独立重跑 11/11 期，报告五类参数的逐日及全局最大差，并核验候选与渲染。"
    spec["gates"]["G4-c"].update(
        rule="对 T1、T2、T4 各至少严格改善一个定位或可达节间主终点；有跨日监督的窗口内定位和可达节间均不回退。",
        t2_full_localization_exception="仅限全期定位差小于 0.15 mm，且主档可达数严格更高，消除 T2 错合并且满足 R4 关联指标。",
        association="R4 主档错合并为 0；主档节间 F1、主档节点和节间 F1 的均值、宽档同均值分别不低于 T1/T2。",
        negative_control="两负控窗口 R4 节点与边连接各项汇总均不高于 T1；同时保留逐窗分项。",
        id_switch_rate="主、宽档分别比较 id_switches / max(1,id_evaluable)，对 T1 和 T2 的回退容差 0.02。",
    )
    spec["gates"]["G4-e"]["historical_minimum_records"] = 29369
    spec["execution"] = dict(primary_seed=792, repeat_seeds=[793, 794], repeat_groups=["T2", "T3", "T4"],
                             same_seed_replay=["T3", 792], full_dates=11, finetune_steps=2000,
                             oracle="DEV_ORACLE_DIAGNOSTIC_ONLY；BFS 评分侧 12.0 mm 内选最近 allowed 候选，用真实参考伙伴几何；独立沙盒且排除在正式门禁外。")
    spec["ablations"] = ["T3-no-xday", "T3-no-comp", "T3-no-mv", "T3-single-branch", "T3-Oracle-Diag"]
    spec["ablation_no_xday"] = "关闭可微 L_xday，保留跨日配额、选通、权重及融合探针，隔离新增损失的贡献。"
    spec["stop"] = dict(sequence=["预注册及偏航自检", "G4-b 和独立短程 G4-d", "第26项", "第27项", "G4-a~e 封板"],
                        no_formal_training_if="冻结签名不一致、偏航方向自检不满足约定、或第25项任一硬门禁未通过。",
                        no_phase5_pcc=True, negative_results_are_reported=True)
    write_json(SPEC, spec)
    write_json(SIGNATURE, dict(batch=BATCH, signed_at=now, acceptance_sha256=digest(SPEC), lineage=lineage))
    for path in (SPEC, SIGNATURE):
        path.chmod(0o444)
    print(f"已签署 {SPEC.name}，复核 v1.2a {lineage['parent_records']} 条", flush=True)


if __name__ == "__main__":
    sign()
