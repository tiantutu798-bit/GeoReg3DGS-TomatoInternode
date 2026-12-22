"""Run the frozen local trainer with the v2.6 single-branch loss route."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from stage4_tjr_losses import LocalParameters, image_loss, junction, junction_loss, weighted_mean
from stage4_tjr_protocol import write_json
from stage4_tjr_roi import sha_bytes
from stage4_tjr_v1_1_gate25 import Memory, branch
from stage4_tjr_v1_2_losses import competition_loss
from stage4_tjr_v1_2a_train import img_view, valid_axis
from stage4_tjr_v2_1_train import PARAMS, choose_items, prepare_observations, schedule
from stage4_tjr_v2_1_losses import serial_mv as ridge_mv, trust_loss, xday_loss as axial_from_node
from stage4_tjr_v2_3_losses import xday_loss
from stage4_tjr_v2_6_losses import serial_mv
from stage4_tjr_v2_6_protocol import INPUTS, ORACLE, DIAG, SIGNATURE, SPEC, acceptance, configure, digest, isolation, load


def stem_node(means, b):
    lo, hi = (weighted_mean(means, *b[k]) for k in ("stem_lower", "stem_upper"))
    axis = F.normalize(hi - lo, dim=0)
    center = (hi + lo) * .5
    return center + torch.dot(b["seed"] - center, axis) * axis


def single_branch_loss(means, b, node, prior, sign, center, settings):
    parts = []
    for term in prior["terms"]:
        z = term["prior"]["z"]
        if term["enabled"] and z is not None:
            parts.append(term["scale"] * axial_from_node(
                means, b, node, dict(z=z, az=None), sign, center, settings))
    return sum(parts) if parts else None


def train(group, seed, day, data, spec, out):
    inputs = data["scans"][day]
    path = Path(inputs["checkpoint"])
    if digest(path)!=inputs["checkpoint_sha256"]:
        raise ValueError("热启动检查点不一致")
    ck = torch.load(path,map_location="cpu",weights_only=True)
    source = {key:ck["params"][key] for key in PARAMS}
    center = np.array(ck["center_mm"])
    steps = spec["finetune_steps"]
    full_plant = group=="FULL"
    roi_key = "t2_roi_indices" if group == "T2" else "roi_indices"
    roi = np.arange(len(source["means"])) if full_plant else np.asarray(inputs[roi_key], dtype=np.int64)
    if not len(roi):
        raise ValueError(f"零扰动日期须由计划直接引用冻结几何：{group}/{day}")
    outside = torch.from_numpy(np.setdiff1d(np.arange(len(source["means"])),roi))
    torch.manual_seed(seed)
    memory = Memory()
    model = LocalParameters(source,roi,spec)
    initial_means = model.local["means"].detach().clone()
    means_cpu = source["means"].numpy()[roi]
    center_key = "t2_roi_centers" if group == "T2" else "roi_centers"
    points = None if full_plant else np.asarray(inputs[center_key]) - center
    views = [img_view(p,points,spec["roi_radius_mm"]) for p in inputs["views"]]
    view_map = {v["name"]:v for v in views}
    plans = data["plans"][day]
    plan_group = "T3" if group.startswith("T3-") and group!="T3-Oracle-Diag" else group
    entries = plans.get(plan_group,[])
    by_node = inputs["rows"]
    support_local = np.zeros(len(roi),dtype=bool)
    positives = {}
    support_nodes = {item["node"] for item in plans["T2"]} if group == "T2" else set(inputs["roi_nodes"])
    if not {item["node"] for item in entries} <= support_nodes:
        raise ValueError("监督节点在预注册 ROI 支撑之外")
    for n in sorted(support_nodes):
        positive, summary = branch(valid_axis(by_node[n]),means_cpu,center)
        positives[n] = positive
        for part in summary.values():
            support_local[part["local_indices"]] = True
    support = torch.as_tensor(support_local,device="mps")
    prepared = {}
    for item in entries:
        n = item["node"]
        row = by_node[n]
        anchors = [valid_axis(by_node[c["node"]]) for c in row["competition"]]
        anchors = [a for a in anchors if a is not None][:2]
        with torch.no_grad():
            negative = torch.stack([junction(initial_means,branch(a,means_cpu,center)[0])[1] for a in anchors])
        prepared[n] = (positives[n],negative,prepare_observations(row,view_map))
    stream = np.random.default_rng(seed)
    order = np.concatenate([stream.permutation(len(views)) for _ in range(1+steps//len(views))])[:steps]
    item_choices = list(choose_items(entries,np.random.default_rng([seed,44]),steps))
    random_obs = np.random.default_rng([seed,71]).random((steps,len(views)))
    schedule_trace = hashlib.sha256()
    camera_trace = hashlib.sha256()
    trace = []
    active = dict(structure=0,xday=0,nonzero_xday=0)
    start = time.monotonic()
    for i, (view_idx, item) in enumerate(zip(order,item_choices)):
        view = views[view_idx]
        current = model.full()
        img,_ = image_loss(current,*(view[k] for k in ("view","intrinsic","rgb","mask","mvs_depth","roi_pixels")),
                           model.indices,spec["weights"])
        total = img + spec["weights"]["trust"]*trust_loss(model.local["means"],initial_means,support,
                                                        spec["engineering"]["trust_active_radius_mm"])
        camera_trace.update(view["name"].encode())
        schedule_trace.update(view["name"].encode())
        xday = None
        if item is not None:
            n = item["node"]
            b, negative, obs = prepared[n]
            if group == "T3-single-branch":
                node = stem_node(model.local["means"], b)
                base = attach = node
                junc = junction_loss(node, b["seed"])
            else:
                base, attach, node = junction(model.local["means"], b)
                junc = junction_loss(base, attach)
            local = spec["weights"]["junc"] * junc
            if item["priority"] and group!="T3-no-comp":
                comp = competition_loss(base,attach,negative,1.,len(obs)/len(views),
                                        spec["competition_margin_mm"],spec["competition_temperature_mm"])
                local = local + spec["weights"]["comp"]*comp
            picks = np.sort(np.argsort(random_obs[i,:len(obs)],kind="stable")[:spec["engineering"]["patch_draws"]])
            if group != "T3-no-mv":
                if group == "T3-with-uv-ridge":
                    mv = ridge_mv(attach, [obs[k] for k in picks], current)
                    local = local + spec["v2_6"]["old_ridge_control_weight"] * mv
                else:
                    mv = serial_mv(attach, [obs[k] for k in picks], current)
                    local = local + spec["weights"]["mv"] * mv
            if group!="T3-no-xday":
                xday = (single_branch_loss if group == "T3-single-branch" else xday_loss)(
                    model.local["means"], b, node, item["prior"], inputs["height_sign"], float(center[2]),
                    spec["identity"])
            if xday is not None:
                local = local + spec["weights"]["xday"]*xday
                active["xday"] += 1
                active["nonzero_xday"] += int(xday.detach().item()>0)
            total = total + item["weight"]*local
            schedule_trace.update(n.encode())
            schedule_trace.update(picks.tobytes())
            active["structure"] += 1
        model.optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(model.local.values()),spec["gradient_clip"],error_if_nonfinite=True)
        schedule(model,spec,i,steps)
        model.optimizer.step()
        if i==0 or (i+1)%100==0 or i+1==steps:
            memory.poll_mps()
            point = dict(step=i+1,loss=total.detach().item(),gradient_norm=norm.item(),
                         image=view["name"],node=item["node"] if item else None,
                         xday=xday.detach().item() if xday is not None else None)
            trace.append(point)
            if i==0 or i+1==steps or (i+1)%500==0:
                memory.swap_mark(f"step-{i+1}")
                print(group,seed,day,i+1,steps,point["loss"],flush=True)
    torch.mps.synchronize()
    wall_train_seconds = time.monotonic()-start
    params = {key:value.detach().cpu() for key,value in model.full().items()}
    outside_zero = all(sha_bytes(params[k][outside])==sha_bytes(source[k][outside]) for k in PARAMS)
    if not outside_zero:
        raise ValueError("ROI 外参数漂移")
    torch.save(dict(params=params,steps=steps,shared_checkpoint_steps=ck["steps"],variant="b2",
                    center_mm=ck["center_mm"]),out/"checkpoint.pt")
    write_json(out/"summary.json",dict(group=group,seed=seed,date=day,steps=steps,state="trained",
               trace=trace,schedule_sha256=schedule_trace.hexdigest(),camera_sha256=camera_trace.hexdigest(),
               active=active,active_xday_steps=active["xday"],
               wall_train_seconds=wall_train_seconds,resource=memory.finish(),zero_outside_roi_drift=outside_zero,
               roi_gaussians=len(roi),gaussians=len(source["means"]),total_views=len(views),
               checkpoint_sha256=inputs["checkpoint_sha256"]))



def worker(group, seed, day, folder):
    mode = "oracle-prediction" if group == ORACLE else "prediction"
    configure(mode)
    data = load(INPUTS)
    cfg = acceptance()
    extra = [DIAG / "supervision.json"] if group == ORACLE else []
    folder.mkdir(parents=True, exist_ok=False)
    finish = isolation.audit([*data["files"], SPEC, SIGNATURE, *extra], folder / "opened_train.json")
    try:
        data = load(INPUTS)
        if extra:
            data["plans"][day][ORACLE] = load(extra[0])["plans"][day]
        train(group, seed, day, data, cfg, folder)
    finally:
        finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("seed", type=int)
    p.add_argument("day")
    p.add_argument("folder", type=Path)
    arg = p.parse_args()
    worker(arg.group, arg.seed, arg.day, arg.folder)
