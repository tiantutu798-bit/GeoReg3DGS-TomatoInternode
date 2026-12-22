"""签署数值勘误，继承第四阶段 v1.2 的模型与预算。"""

from copy import deepcopy
from datetime import datetime

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT,digest,project_path
from stage4_tjr_protocol import TZ,write_json
from stage4_tjr_v1_2_protocol import BATCH as PARENT, SPEC as PARENT_SPEC, verify_parent as verify_old,load

BATCH="20261204_stage4_tjr_bfs_v1_2a"
LOG=ROOT/"logs"/BATCH
SPEC=ROOT/"configs/stage4_tjr_v1_2a_acceptance.json"
SIGNATURE=LOG/"preregistration_erratum.json"


def stage(n):
    return ROOT/"results"/str(n)/BATCH


def configure_isolation(oracle=False):
    isolation.BATCH=BATCH
    regular=[LOG/"prediction",*(stage(n) for n in (24,25,26)),stage(27)/"prediction"]
    isolation.RUN_DIRS = [stage(27)/"DEV_ORACLE_DIAGNOSTIC_ONLY",LOG/"oracle"] if oracle else regular


def verify():
    previous=verify_old()
    manifest=ROOT/"results/27"/PARENT/"final_sha256.json"
    frozen=ROOT/"configs/stage4_tjr_bfs_v1_2_frozen.json"
    tree=load(manifest)["files"]
    for key, sha in tree.items():
        if digest(project_path(key))!=sha:
            raise ValueError(f"v1.2 归档 SHA-256 异常：{key}")
    assert all(not(p.stat().st_mode&0o222) for p in (manifest,PARENT_SPEC,frozen))
    return dict(previous=previous,files_checked=len(tree),manifest_sha256=digest(manifest),
                v1_2_frozen_sha256=digest(frozen))


def acceptance():
    if digest(SPEC)!=load(SIGNATURE)["acceptance_sha256"]:
        raise ValueError("勘误签署哈希异常")
    return load(SPEC)


def sign():
    lineage=verify()
    parent=load(PARENT_SPEC)
    now=datetime.now(TZ).isoformat()
    spec=deepcopy(parent)
    spec.update(batch=BATCH,version="v1.2a",preregistered_at=now)
    spec["erratum"]=dict(kind="Technical Erratum",model_revision=2,
                         rationale="查看 v1.2 数值诊断后、任何第26–27项训练和参考评分前。05-27 竞争项第4方向接近正交，单精度两侧损失相减放大了前向舍入误差。仅修正差分参考精度与近零容差，不改变模型。",
                         model_changes=False,unchanged_model_source="scripts/stage4_tjr_v1_2_losses.py",
                         alignment="所有方向及初值沿用 v1.2；负锚点在两侧保持固定。")
    spec["gates"]["G4-b"]["finite_difference"]=dict(autograd="MPS float32",reference=dict(junc="CPU float64",comp="CPU float64",mv="MPS float32"),
                atol=5e-5, rtol=.05, test="abs(autograd_fp32 - fd_ref) <= atol + rtol * max(abs(autograd_fp32), abs(fd_ref))")
    spec["engineering"]=dict(speed_probe_steps=50,step_mv_max_observations=4,patch_pixels=[32,32],
        sampler="同一种子同一期共享相机序列及观测抽样序列；每步一个确定性 modeling 视图和一个当日交汇。结构组分配同等预算，可独立关闭目标或在无交汇日期退化。",
        reuse="T1复用T0。无结构时复用经实测一致的同种子T0；先做一个正式2000步组的独立验证。",
        whole_plant_dates=["05-27","05-29","06-20","07-29"],
        final_stop="硬门禁通过后，先导与消融的阴性结果亦完整封板。")
    for k,v in parent.items():
        if k not in ("batch","version","preregistered_at","gates"):
            assert spec[k]==v,k
    verify_gates=deepcopy(spec["gates"])
    verify_gates["G4-b"].pop("finite_difference")
    assert verify_gates==parent["gates"]
    write_json(SPEC,spec)
    write_json(SIGNATURE,dict(batch=BATCH,signed_at=now,acceptance_sha256=digest(SPEC),lineage=lineage,
               loss_code_sha256=digest(ROOT/spec["erratum"]["unchanged_model_source"])))
    SIGNATURE.chmod(0o444)
    SPEC.chmod(0o444)


if __name__=="__main__":
    sign()
