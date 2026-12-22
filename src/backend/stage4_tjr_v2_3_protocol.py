"""Register v2.3 while preserving both v2.2 seals."""

from copy import deepcopy
from datetime import datetime
import os
import subprocess
import sys

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT,digest,project_path
from stage4_tjr_protocol import TZ,write_json
from stage4_tjr_v2_2_protocol import BATCH as PARENT, SPEC as OLD_SPEC, load, stage as old_stage

BATCH = "20261205_stage4_tjr_bfs_v2_3"
LOG = ROOT/"logs"/BATCH
SPEC = ROOT/"configs/stage4_tjr_v2_3_acceptance.json"
SIGNATURE = LOG/"preregistration.json"
PARENT_CONTRACT = ROOT/"configs/stage4_tjr_bfs_v2_2_frozen.json"


def stage(n):
    return ROOT/"results"/str(n)/BATCH


def configure_isolation():
    isolation.BATCH = BATCH
    isolation.RUN_DIRS = [LOG/"prediction",*(stage(n) for n in (24,25,26)),stage(27)/"prediction"]


def invoke(script,*args,python=None,capture_output=False):
    configure_isolation()
    for d in isolation.RUN_DIRS:
        d.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,PYTHONHASHSEED="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1",PYTHONPYCACHEPREFIX=str(LOG/"prediction/pycache"))
    return subprocess.run(["/usr/bin/sandbox-exec","-p",isolation.profile(),str(python or sys.executable),
                          "-B",str(script),*map(str,args)],cwd=ROOT,env=env,text=True,capture_output=capture_output)


def verify_parent():
    old = old_stage(27)
    main = old/"final_sha256.json"
    supplemental = old/"postseal_audit_correction"/"sha256.json"
    for p in (main,supplemental,PARENT_CONTRACT,OLD_SPEC):
        if p.stat().st_mode & 0o222:
            raise ValueError(f"上游封板权限异常：{p.name}")
    for index,base in ((main,ROOT),(supplemental,supplemental.parent)):
        for name,sha in sorted(load(index)["files"].items()):
            if digest(project_path(base/name))!=sha:
                raise ValueError(f"上游封板 SHA-256 变化：{name}")
    correction = load(supplemental.parent/"g4_e_recheck.json")
    if correction["first_archive_sha256"]!=digest(main) or not correction["rechecked_g4_e_in_executed_scope"]:
        raise ValueError("v2.2 G4-e 更正与封板不匹配")
    return dict(primary=digest(main),supplemental=digest(supplemental),contract=digest(PARENT_CONTRACT),
                primary_records=len(load(main)["files"]),supplemental_records=len(load(supplemental)["files"]))


def acceptance():
    if SPEC.stat().st_mode & 0o222 or digest(SPEC)!=load(SIGNATURE)["acceptance_sha256"]:
        raise ValueError("v2.3 预注册签名异常")
    return load(SPEC)


def sign():
    lineage = verify_parent()
    spec = deepcopy(load(OLD_SPEC))
    now = datetime.now(TZ).isoformat()
    spec.update(version="v2.3",batch=BATCH,preregistered_at=now)
    spec["lineage"].update(parent=PARENT,development_generation=5,parent_state="轴向及负控通过，正窗身份不可评")
    spec["comparison"] = dict(
        window=["06-12","06-17"],channel="axial",
        normalization="每候选先固定原可用跨日窗分量数 N。每窗损失乘固定 1/N。关闭目标窗保持 N、相邻窗目标和名义权重不变。",
        arms={"T3":"冻结真实伙伴轴向目标","T3-off":"只关闭目标窗轴向损失",
              "T4-dir":"目标 z 固定镜像到 2*h0-z。h0 为未续训检查点轴向高度。",
              "T4-real":"同器官类别、同枝、完整预测序列相邻叶位、双端合法的真实错误伙伴。",
              "T3-no-xday":"仅负控归因使用，全关跨日损失。"},
        real_screen=dict(same_class_rank_distance=1, min_effect_strength_ratio=.5, min_relative_gradient_difference=.1,
             criterion="两个端点方向均需有真实伙伴错配，且两种轴向损失均活跃，梯度范数比至少 0.5，梯度向量差范数至少为较大范数的 0.1。每日伙伴一对一。候选为冻结的同日有支撑真节点，排除空间近重复和自身配对。筛查仅使用预测侧。",
             scope="逐一枚举所有已获得任一预测侧资格的窗口，分别汇报可部署轴向对照及方位附属资格；当前正窗只裁决轴向。负控窗不用于几何正窗。"),
        fixture="真实、镜像、关窗比较共用 ROI、损失函数、候选、图像、种子及更新预算。记录目标损失实际活跃步数及梯度，训练前核验相邻窗梯度逐位一致。",
        pilot_geometry="固定正窗两个参考节间。T3 对单窗消融及有效真实错配均需至少严格改善一项主终点，定位、主和宽档可达均不回退。镜像对照的裁决只覆盖方向效应。"
    )
    spec["engineering"]["axial_test"]["positive_window"] = list(spec["comparison"]["window"])
    spec["negative_pilot"] = dict(
        rule="两个负控窗 T3 的节点、边计数分别不高于 T1，原始及统一准入口径均需核验。保留新增、移除、换配逐条记录。",
        reuse="只复用损失定义、热启、输入、ROI、采样均逐位相同的 v2.2 结果；06-12 生产 T3 使用本批新训练，以复测第二负控。",
    )
    spec["stop"].update(pilot="工程门禁、正窗先验收益、有效真实错配身份、双负控均通过方可全量；正窗身份不可评时仍运行方向和关窗小窗。")
    spec["audit_validation"] = "正式运行逐项文件访问审计。已知启动拒绝须确认训练未开始且成功读取全在白名单内，启动失败单列。费尽检查后方签署只读契约。"
    write_json(SPEC,spec)
    write_json(SIGNATURE,dict(batch=BATCH,signed_at=now,acceptance_sha256=digest(SPEC),parent=lineage))
    for path in (SPEC,SIGNATURE):
        path.chmod(0o444)
    print("v2.3 已签署，上游主清单与修正清单通过",lineage["primary_records"],lineage["supplemental_records"],flush=True)


if __name__=="__main__":
    sign()
