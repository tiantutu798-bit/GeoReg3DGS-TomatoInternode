"""Train fixed-probe TJR v2.1 and compare independent same-seed MPS runs."""

import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from stage4_tjr_backend import to_mps
from stage4_tjr_isolation import audit
from stage4_tjr_losses import LocalParameters, image_loss, junction, junction_loss
from stage4_tjr_preflight import digest
from stage4_tjr_protocol import write_json
from stage4_tjr_roi import sha_bytes
from stage4_tjr_v1_1_gate25 import Memory, branch
from stage4_tjr_v1_2_losses import competition_loss
from stage4_tjr_v1_2a_train import img_view, valid_axis
from stage4_tjr_v2_1_inputs import MANIFEST
from stage4_tjr_v2_1_losses import serial_mv, trust_loss, xday_loss
from stage4_tjr_v2_1_protocol import acceptance, configure_isolation, invoke, load, stage

PARAMS = ("means","colors","quats","log_scales","logits")
GRADIENT = stage(25)/"gradient"/"gradient_evidence.json"
SHORT = stage(25)/"replay"/"short_replay.json"
PILOT_ACCEPTANCE = stage(27)/"pilot_scoring"/"pilot_acceptance.json"
GROUPS = ("T0","T2","T3","T4","T3-replay","T3-no-xday","T3-no-comp","T3-no-mv","T3-single-branch","FULL")


def target(group, seed, date, phase):
    if phase in ("short-a","short-b"):
        return stage(25)/"replay"/date/phase
    if phase=="pilot":
        return stage(26)/"pilot"/group/str(seed)/f"BFS_2025-{date}"
    item = 27 if group.startswith("T3-no-") or group == "T3-single-branch" else 26
    return stage(item)/"prediction"/group/str(seed)/f"BFS_2025-{date}"


def prepare_observations(row, view_map):
    out = []
    for o in sorted(row["observations"],key=lambda r:r["image"]):
        v = view_map[o["image"]]
        px = np.array(o["pixel"])
        h,w = v["full_shape"]
        top = int(np.clip(np.floor(px[1])-16,0,h-32))
        left = int(np.clip(np.floor(px[0])-16,0,w-32))
        k = v["full_intrinsic"].copy()
        k[:2,2] -= [left,top]
        pixel = (px-[left,top]).tolist()
        depth = o["mvs_depth_mm"]
        out.append(dict(camera=v["view"],intrinsics=to_mps(k),pixel=to_mps(pixel),pixel_uv=pixel,
                        mvs_depth_mm=None if depth is None else to_mps(depth)))
    return out


def choose_items(entries, rng, steps):
    primary = [item for item in entries if item["priority"]]
    fallback = [item for item in entries if not item["priority"]]
    draws = rng.random(steps)
    for idx, val in enumerate(draws):
        pool = ((primary if idx%4<3 else fallback) or (fallback or primary))
        yield pool[int(val*len(pool))] if pool else None


def schedule(model, spec, step, steps):
    coefficient = .1 + .9*.5*(1.+math.cos(math.pi*step/max(steps-1,1)))
    for key, group in zip(model.local,model.optimizer.param_groups):
        group["lr"] = spec["learning_rates"][key]*coefficient


def run(group, seed, day, phase, data, spec, out):
    if phase.startswith("short") and group!="T3":
        raise ValueError("200 步复现仅使用 T3")
    inputs = data["scans"][day]
    path = Path(inputs["checkpoint"])
    if digest(path)!=inputs["checkpoint_sha256"]:
        raise ValueError("热启动检查点不一致")
    ck = torch.load(path,map_location="cpu",weights_only=True)
    source = {key:ck["params"][key] for key in PARAMS}
    center = np.array(ck["center_mm"])
    steps = spec["gates"]["G4-d"]["short_probe"]["steps"] if phase.startswith("short") else spec["finetune_steps"]
    full_plant = group=="FULL"
    roi = np.arange(len(source["means"])) if full_plant else np.asarray(inputs["roi_indices"],dtype=np.int64)
    if not len(roi):
        torch.save(dict(params=source,steps=0,shared_checkpoint_steps=ck["steps"],variant="b2",
                        center_mm=ck["center_mm"]),out/"checkpoint.pt")
        write_json(out/"summary.json",dict(group=group,seed=seed,date=day,state="empty_roi_shared_checkpoint",
                   steps=0,zero_outside_roi_drift=True,active_xday_steps=0,wall_train_seconds=0.))
        return
    outside = torch.from_numpy(np.setdiff1d(np.arange(len(source["means"])),roi))
    torch.manual_seed(seed)
    memory = Memory()
    model = LocalParameters(source,roi,spec)
    initial_means = model.local["means"].detach().clone()
    means_cpu = source["means"].numpy()[roi]
    points = None if full_plant else np.asarray(inputs["roi_centers"])-center
    views = [img_view(p,points,spec["roi_radius_mm"]) for p in inputs["views"]]
    view_map = {v["name"]:v for v in views}
    plans = data["plans"][day]
    plan_group = "T3" if group.startswith("T3-") and group!="T3-Oracle-Diag" else group
    entries = plans.get(plan_group,[])
    by_node = inputs["rows"]
    support_local = np.zeros(len(roi),dtype=bool)
    positives = {}
    for n in sorted({item["node"] for item in plans["T2"]}):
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
        schedule_trace.update(view["name"].encode())
        xday = None
        if item is not None:
            n = item["node"]
            b, negative, obs = prepared[n]
            base, attach, node = junction(model.local["means"],b)
            prior = item["prior"]
            if group=="T3-single-branch":
                base = attach = node
                prior = dict(z=prior["z"],az=None)
                junc = junction_loss(node,b["seed"])
            else:
                junc = junction_loss(base,attach)
            local = spec["weights"]["junc"] * junc
            if item["priority"] and group!="T3-no-comp":
                comp = competition_loss(base,attach,negative,1.,len(obs)/len(views),
                                        spec["competition_margin_mm"],spec["competition_temperature_mm"])
                local = local + spec["weights"]["comp"]*comp
            picks = np.sort(np.argsort(random_obs[i,:len(obs)],kind="stable")[:spec["engineering"]["patch_draws"]])
            if group!="T3-no-mv":
                mv = serial_mv(attach,[obs[k] for k in picks],current)
                local = local + spec["weights"]["mv"]*mv
            if group!="T3-no-xday":
                xday = xday_loss(model.local["means"],b,node,prior,inputs["height_sign"],
                                 float(center[2]),spec["identity"])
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
                print(phase,group,day,i+1,steps,point["loss"],flush=True)
    torch.mps.synchronize()
    wall_train_seconds = time.monotonic()-start
    params = {key:value.detach().cpu() for key,value in model.full().items()}
    outside_zero = all(sha_bytes(params[k][outside])==sha_bytes(source[k][outside]) for k in PARAMS)
    if not outside_zero:
        raise ValueError("ROI 外参数漂移")
    torch.save(dict(params=params,steps=steps,shared_checkpoint_steps=ck["steps"],variant="b2",
                    center_mm=ck["center_mm"]),out/"checkpoint.pt")
    write_json(out/"summary.json",dict(group=group,seed=seed,date=day,steps=steps,state="trained",
               trace=trace,schedule_sha256=schedule_trace.hexdigest(),active=active,active_xday_steps=active["xday"],
               wall_train_seconds=wall_train_seconds,resource=memory.finish(),zero_outside_roi_drift=outside_zero,
               roi_gaussians=len(roi),gaussians=len(source["means"]),total_views=len(views),
               checkpoint_sha256=inputs["checkpoint_sha256"]))


def worker(group,seed,day,phase):
    configure_isolation()
    data = load(MANIFEST)
    out = target(group,seed,day,phase)
    out.mkdir(parents=True,exist_ok=False)
    gates = [GRADIENT] if phase.startswith("short") else [GRADIENT,SHORT]
    if phase=="full":
        gates.append(PILOT_ACCEPTANCE)
    finish = audit([*data["files"],MANIFEST,*gates],out/"opened.json")
    try:
        if not load(GRADIENT)["test_passed"]:
            raise ValueError("第25项梯度门禁未通过")
        if not phase.startswith("short") and not load(SHORT)["passed"]:
            raise ValueError("第25项短程复现门禁未通过")
        if phase=="full" and not load(PILOT_ACCEPTANCE)["passed"]:
            raise ValueError("机制小窗未通过")
        run(group,seed,day,phase,data,acceptance(),out)
    finally:
        finish()


def short():
    spec = acceptance()
    probe = spec["gates"]["G4-d"]["short_probe"]
    seed, date, group = probe["seed"],probe["date"],probe["group"]
    manifest = load(MANIFEST)
    days = [date]
    if not any(r["prior"]["az"] is not None or r["prior"]["z"] is not None for r in manifest["plans"][date]["T3"]):
        dates = [d for d,a in sorted(manifest["plans"].items())
                 if any(r["prior"]["az"] is not None or r["prior"]["z"] is not None for r in a["T3"])]
        days.extend(dates[:1])
    checks = []
    for day in days:
        out = []
        for phase in ("short-a","short-b"):
            result = invoke(__file__,"worker",group,seed,day,phase)
            if result.returncode != 0:
                raise RuntimeError(f"{day} {phase} 训练进程退出 {result.returncode}")
            out.append(target(group,seed,day,phase))
        left,right = [torch.load(p/"checkpoint.pt",map_location="cpu",weights_only=True)["params"] for p in out]
        differences = {key:(left[key]-right[key]).abs().max().item() for key in PARAMS}
        summaries = [load(p/"summary.json") for p in out]
        exact = all(sha_bytes(left[key])==sha_bytes(right[key]) for key in PARAMS)
        schedule_equal = summaries[0]["schedule_sha256"]==summaries[1]["schedule_sha256"]
        passes = (max(differences.values())<probe["all_parameter_max_abs_exclusive"] and schedule_equal and
                  all(s["zero_outside_roi_drift"] and s["active"]["structure"]>0 for s in summaries))
        checks.append(dict(date=day,exact=exact,parameter_max_abs=differences,schedule_equal=schedule_equal,
                           active=[s["active"] for s in summaries], passed=passes))
        print("200 步对账",day,differences,"全部通过",passes,flush=True)
    xday_active = any(all(item["xday"]>0 for item in row["active"]) for row in checks)
    if any(r["prior"]["z"] is not None or r["prior"]["az"] is not None
           for day in manifest["plans"].values() for r in day["T3"]):
        passes = all(row["passed"] for row in checks) and xday_active
    else:
        passes = all(row["passed"] for row in checks)
    write_json(SHORT,dict(passed=passes,probe_steps=probe["steps"],dates=checks,xday_activated=xday_active))
    return 0 if passes else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    sub.add_parser("short")
    trial = sub.add_parser("worker")
    trial.add_argument("group",choices=GROUPS)
    trial.add_argument("seed",type=int)
    trial.add_argument("date")
    trial.add_argument("phase",choices=("short-a","short-b","pilot","full"))
    args = p.parse_args()
    if args.action == "short":
        raise SystemExit(short())
    worker(args.group,args.seed,args.date,args.phase)
