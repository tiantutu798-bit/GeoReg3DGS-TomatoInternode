"""签署第四阶段预注册。重复执行时只核验已有签署记录。"""

from datetime import datetime
import json
from zoneinfo import ZoneInfo

from stage4_tjr_preflight import DAYS, ROOT, digest, verify_upstream

BATCH = "20261204_stage4_tjr_bfs_v1"
LOG = ROOT / "logs" / BATCH
CONTRACT = ROOT / "configs/stage4_tjr_v1_acceptance.json"
TZ = ZoneInfo("Asia/Shanghai")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def stage_path(step):
    return ROOT / "results" / str(step) / BATCH


def protocol():
    record = json.loads((LOG / "preregistration.json").read_text())
    if digest(CONTRACT) != record["acceptance_sha256"]:
        raise ValueError("第四阶段预注册哈希不一致")
    return json.loads(CONTRACT.read_text())


def main():
    if CONTRACT.exists():
        protocol()
        return
    _, hashes = verify_upstream()
    now = datetime.now(TZ).isoformat()
    specification = dict(
        version="v1", batch=BATCH, plant="BFS", year=2025, dates=DAYS, items=[22, 23, 24, 25, 26, 27],
        preregistered_at=now, roi_radius_mm=25.0, finetune_steps=2000,
        step_range=[1500, 3000], views_per_step=1, render_resolution="B2 modeling 原尺寸，ROI 投影裁剪",
        seeds=[792, 793, 794], learning_rates=dict(means=.0045, colors=.0028, quats=.0006, log_scales=.0008, logits=.0018),
        gradient_clip=5.0, weights=dict(img=1., alpha=.7, mvs=.035, scale=.018, junc=.05, comp=.05, mv=.05),
        competition_margin_mm=1.0, independent_visible_views_min=3, min_candidate_spacing_mm=1.0,
        identity=dict(link_margin_min=.05, confidence_min=.5,
                      rule="冻结 ITA Full 的 matched 边，接收边际截断至 [0,1] 后与候选质量的较小值用于置信选通"),
        groups=dict(T0="共享 T0 检查点 → 图像目标 ROI 续训 → R1",
                    T1="逐位复用 T0 权重 → R4",
                    T2="共享 T0 检查点 → 同预算图像与单日着生、竞争、多视损失 → R4",
                    T3="共享 T0 检查点 → 同预算，冻结 ITA v7.3 选通当日监督 → R4",
                    T4="共享 T0 检查点 → 同预算，同日难度匹配的身份置换 → R4"),
        control=dict(t4_rule="在同日按邻居数量档（2、3–4、至少5）、最近距离档（<3、3–6、>=6 mm）与可见视角档（3–5、6以上）分层，做无固定点的可复现置换。保留原权重与监督总数。无全匹配则先验屏蔽该层跨日身份，只保留同一数量、权重和难度的单日监督，并登记身份屏蔽。",
                     full_plant="图像目标，同预算、同种子、同采样，使用全株高斯和全图像素"),
        small_window=dict(date_priority=[["05-27", "05-29"], *[list(p) for p in zip(DAYS, DAYS[1:]) if p != ("05-27", "05-29")]],
                          rule="依次选相邻日期，优先按较小接受边际从大到小挑共同身份，平局按持久ID。两日均须通过选通且各有两个同日邻近候选。每期取距离最近的两个。",
                          directions=4, finite_difference_step_mm=.015, perturbation="固定观测、分支和 ROI 索引的随机均值方向，整体 L2 范数为 1",
                          on_off_steps=1),
        scoring=dict(denominator=31, july_denominator=17, tau_mm=[2.5, 3.5],
                     primary_geometry=["固定参考交汇的定位距离，含未命中及浓密叶团", "两日期两端可归属且相邻的可达参考节间数"],
                     missing_distance_penalty_mm=25.,
                     primary_association="T0 按设计用 R1。T1–T4 用冻结 R4，同一代码重新关联。R4 将位置和轴拓扑成本与置信、覆盖与低边际历史信息合成，再作有序匹配。",
                     diagnostic="冻结 ITA v7.3 Full 重放，仅报告。两种关联方向相反时记录关联依赖。",
                     metrics=["交汇定位", "可达节间", "节点F1", "节间F1", "ID切换", "错合并", "负控", "L", "ΔL", "mm/d", "留出PSNR", "留出SSIM", "ROI梯度信噪比", "墙钟时间", "峰值内存", "交换空间"]),
        ablations=["关闭竞争项", "关闭多视选通", "单分支骨架", "同日双分支T2", "参考身份开发期Oracle"],
        synthetic_amplitude="待 32/33A",
        gates={
            "G4-a": dict(checkpoints=11, outside_roi_byte_changes=0, max_alpha_error=.001,
                         max_depth_mm_at_alpha_50=.05, max_depth_mm_union_alpha_01=.25,
                         surface_symmetric_p99_mm=.05, surface_max_nn_mm=.45,
                         surface_min_vertex_ratio=.999),
            "G4-b": dict(relative_direction_error_max=.05, sign_agreement=1., gradient_norm_min=1e-10,
                         outside_roi_gradient_indices=0, required_losses=["junc", "comp", "mv"],
                         requirements=["梯度范数", "非零梯度索引均在ROI", "中心有限差分", "单项开关导致参数变化", "深度与回投均有变化", "MPS与进程内存及交换空间实测"]),
            "G4-c": dict(rule="T3 对 T2、T1、T4 每个对照均至少一个几何主终点严格改善且另一个不回退。R4 关联指标不回退，T3 相对 T4 的方向支持真实身份；ITA列仅诊断。",
                         main_wrong_merges_max=0, negative_control="逐窗不高于T1",
                         holdout_psnr_drop_db_max=.5),
            "G4-d": dict(same_seed=True, parameter_max_abs=.01, render_alpha_max_abs=.02,
                         render_depth_mm_p99_at_alpha_50=.2, candidate_mm_max=.5),
            "G4-e": dict(reference_reads=0, blind_accesses=0, sealed_mutations=0,
                         checks=["训练输入白名单", "实际 Python 文件打开审计", "进程沙盒 EPERM 探测", "历史文件 SHA-256 复核"])},
        stop=dict(max_development_revisions=3, revision_sequence=["v1", "v1.1", "v1.2"],
                  immediate=["上游哈希不一致", "T0检查点无法重建", "第25项任一门禁失败", "需要放宽阈值", "需要访问盲株"],
                  gate_b="停止第26–27项以及所有TJR组合，保留失败证据并请用户决策",
                  final_statuses=["放行", "有条件收口", "止损"]),
    )
    write_json(CONTRACT, specification)
    write_json(LOG / "preregistration.json", dict(batch=BATCH, signed_at=now, acceptance_sha256=digest(CONTRACT),
               upstream_phase2_sha256=hashes["phase2_sha256"], upstream_stage3_sha256=hashes["stage3_sha256"]))
    CONTRACT.chmod(0o444)
    (LOG / "preregistration.json").chmod(0o444)


if __name__ == "__main__":
    main()
