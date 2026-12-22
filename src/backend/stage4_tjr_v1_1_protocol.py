"""签署 v1.1 唯一修订，登记小窗运行和固定输入。"""

import copy
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from stage4_tjr_preflight import ROOT, digest, verify_upstream
from stage4_tjr_protocol import TZ, write_json
import stage4_tjr_isolation as isolation

PARENT = "20261204_stage4_tjr_bfs_v1"
BATCH = "20261204_stage4_tjr_bfs_v1_1"
LOG = ROOT / "logs" / BATCH
OUT = ROOT / "results/25" / BATCH
SPEC = ROOT / "configs/stage4_tjr_v1_1_acceptance.json"
SIGNATURE = LOG / "preregistration.json"
V1_CONFIG = ROOT / "configs/stage4_tjr_v1_acceptance.json"
V1_FREEZE = ROOT / "configs/stage4_tjr_bfs_v1_frozen.json"
V1_MANIFEST = ROOT / "results/25" / PARENT / "final_sha256.json"
V1_OBSERVATIONS = ROOT / "results/23" / PARENT / "observations_full.json"
V1_INPUTS = ROOT / "logs" / PARENT / "training_inputs.json"
V1_ROI = ROOT / "results/22" / PARENT / "roi_freeze_full.json"
DATE_PAIR = ("05-27", "05-29")


def load(path):
    return json.loads(Path(path).read_text())


def verify_parent():
    _, upstream = verify_upstream()
    tree = load(V1_MANIFEST)["files"]
    for name, entry in tree.items():
        path = ROOT / name
        is_link = path.is_symlink()
        if is_link != ("link" in entry):
            raise ValueError(f"v1 产物类型变化：{name}")
        value = hashlib.sha256(os.readlink(path).encode()).hexdigest() if is_link else digest(path)
        if value != entry["sha256"]:
            raise ValueError(f"v1 产物 SHA-256 变化：{name}")
    v1 = load(V1_FREEZE)
    assert v1["state"] == "sealed_stop_before_gradient_trials"
    assert v1["acceptance_sha256"] == digest(V1_CONFIG)
    assert V1_FREEZE.stat().st_mode & 0o222 == 0
    return dict(v1_files_checked=len(tree), v1_sha256_manifest=digest(V1_MANIFEST), v1_freeze_sha256=digest(V1_FREEZE),
                acceptance_v1_sha256=digest(V1_CONFIG), upstream=upstream)


def acceptance():
    sign = load(SIGNATURE)
    if digest(SPEC) != sign["acceptance_sha256"]:
        raise ValueError("v1.1 签署哈希异常")
    return load(SPEC)


def configure_isolation():
    isolation.RUN_DIRS = [OUT, LOG]
    isolation.BATCH = BATCH


def sign():
    parent = verify_parent()
    v1 = load(V1_CONFIG)
    now = datetime.now(TZ).isoformat()
    spec = copy.deepcopy(v1)
    spec.update(version="v1.1", batch=BATCH, preregistered_at=now)
    spec["identity"].update(rule="对每个窗口单独以冻结 ITA v7.3 Full 的 matched 边验收。两端使用同一条边的接受边际。接受边际≥0.50；当日 B2 检测分数不参与选通。",
                            competition_weight="沿用原置信与当日可见度乘法形式。边际截断至 [0,1]，乘当日 B2 检测分数连续因子，再乘方位支持覆盖。")
    spec["revision"] = dict(number=1, max_rounds=3,
                            timing="查看 v1 资格分布之后，查看任何 TJR 训练或评分结果之前。v1 未执行真实交汇训练、T组训练或评分。",
                            authorized_change="仅将 0.50 联合门槛改为 0.50 ITA 接受边际门槛。当日 B2 检测分数进入连续损失权重 w 和难度分层。",
                            july_limit="7 月相关窗无合格候选。06-26→07-16 中唯一边际达 0.50 的连接在 07-16 只有 2 个可见方位。7 月内两窗无边际达 0.50 的连接。v1.1 不预期改善 7 月 0/17。",
                            gate_execution="本轮仅运行默认窗 05-27→05-29 的第25项，真实梯度、中心有限差分、单项开关、参数、深度与回投全部通过后才允许启动第26–27项。",
                            on_gate_b_failure="止损并归因到 TJR 机制的实景可微路径，逐项记录。",
                            stage26_stop="T3 在几何主终点上对 T2 与 T4 任一未严格改善，即封板为小窗可行、机制无增益。G4-c 其余 v1 签署规则全部保留。",
                            sensitivity="第26项按窗报告，以及去掉 06-17→06-20 后的敏感性结果。",
                            t4_window="每个窗独立。同窗、同日期、同难度层内才允许身份置换。基于原邻近数量、最近距离和视角层，加上该窗的 B2 检测分数秩次按三分位分层。沿用原无固定点与不可匹配时屏蔽规则。")
    spec["gate25_implementation"] = dict(
        scope="冻结的 v1 相机和 ROI 索引。仅当日观测，双日期分别验收。每期一个正候选和两个最近的同日困难候选。",
        petiole_stem="分支从冻结的 B2 轴和叶柄方向初始化。茎轴支撑使用距节位沿轴上下 2 mm 的两个局部支撑，叶柄支撑使用从表面着生预测沿叶柄方向 1.5/3.5 mm 的两个局部支撑。各支撑用最近 12 个 ROI 高斯，以初始中心距离的高斯核加权，核宽用当日茎半径。",
        multiview="按已登记的全部合格观测计算。彩色与期望深度走相同 gsplat 算子，深度采样采用 ridge 附近的局部像素裁剪。图像对照使用首个合格观测的原分辨率和原图像损失。",
        directions="从主种子的随机序列对固定分支活跃索引取四个单位均值方向。两侧位移均使用 v1 的 0.015 mm。相对误差分母取自动微分和差分绝对值较大者。零梯度时方向不能验收。",
        restart="从相同冻结检查点重新建立 Adam，图像对照与逐个开关均做 v1 规定的一步更新。结构分支、相机、观测、ROI 和其他损失共同固定。")
    for field in ("gates", "seeds", "roi_radius_mm", "finetune_steps", "weights", "learning_rates",
                  "small_window", "min_candidate_spacing_mm", "independent_visible_views_min", "competition_margin_mm"):
        assert spec[field] == v1[field], field
    assert spec["identity"]["confidence_min"] == .50
    write_json(SPEC, spec)
    write_json(SIGNATURE, dict(batch=BATCH, signed_at=now, acceptance_sha256=digest(SPEC), parent=parent))
    SPEC.chmod(0o444)
    SIGNATURE.chmod(0o444)


if __name__ == "__main__":
    sign()
