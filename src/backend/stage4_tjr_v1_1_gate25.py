"""在预注册的 BFS 双日期小窗中验收真实可微交汇路径。"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import torch

from stage4_tjr_backend import to_mps
from stage4_tjr_isolation import audit, invoke
from stage4_tjr_losses import LocalParameters, competition_loss, image_loss, junction, junction_loss, multiview_loss, project, render
from stage4_tjr_roi import image_region, sha_bytes
from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v1_1_protocol import (DATE_PAIR, LOG, OUT, SIGNATURE, SPEC, V1_INPUTS, V1_OBSERVATIONS, V1_ROI,
                                      acceptance, configure_isolation, load, verify_parent)

PHASE_INPUTS = LOG / "gate25_inputs.json"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def plan():
    scope = load(V1_INPUTS)
    pr = acceptance()
    observations = load(V1_OBSERVATIONS)["dates"]
    left, right = ({r["node"]: r for r in observations[day]} for day in DATE_PAIR)
    date_from, date_to = (f"2025-{day}" for day in DATE_PAIR)
    qualified = []
    checks = []
    for edge in read_csv(scope["identity"]["matches"]):
        if (edge["date_from"], edge["date_to"], edge["status"]) != (date_from, date_to, "matched"):
            continue
        pair = [left[edge["source_node"]], right[edge["target_node"]]]
        margin = float(edge["margin"])
        reasons = []
        if not pair[0]["persistent_id"] or pair[0]["persistent_id"] != pair[1]["persistent_id"]:
            reasons.append("不同持久ID")
        if margin < pr["identity"]["confidence_min"]:
            reasons.append("接受边际低于0.50")
        for day, row in zip(DATE_PAIR, pair):
            local = [k for k in row["blocked"] if k not in ("ITA_LINK_MISSING_OR_LOW_MARGIN", "LOW_ID_CONFIDENCE")]
            if len(row["competition"]) < 2:
                local.append("不足两个同日困难候选")
            reasons.extend(f"{day} {msg}" for msg in local)
        checks.append(dict(identity=pair[0]["persistent_id"], nodes=[r["node"] for r in pair],
                           margin=margin, date_reasons=reasons))
        if not reasons:
            qualified.append((margin, pair[0]["persistent_id"], pair))
    if not qualified:
        write_json(OUT / "window.json", dict(date_pair=DATE_PAIR, checks=checks, selected=None))
        raise ValueError("默认窗未找到合格候选")
    margin, identity, selected = sorted(qualified, key=lambda v: (-v[0], v[1]))[0]
    snapshot = {r["date"]: r for r in load(V1_ROI)}
    files = [SPEC, SIGNATURE, V1_ROI]
    scans = []
    for day, candidates, row in zip(DATE_PAIR, (left, right), selected):
        data = scope["scans"][day]
        model_files = {Path(p).stem: str(Path(p).resolve()) for p in data["views"]}
        seen = {obs["image"]: model_files[obs["image"]] for obs in row["observations"]}
        used = [candidates[m["node"]] for m in row["competition"][:2]]
        ck = str(Path(data["checkpoint"]).resolve())
        files.extend([ck, *seen.values()])
        scans.append(dict(date=day, selected=row, hard_negatives=used, views=seen, total_views=len(model_files),
                          checkpoint=ck, roi_indices=snapshot[day]["roi_indices"]))
    record = dict(date_pair=DATE_PAIR, identity=identity, margin=margin, checked_candidates=checks, scans=scans,
                  files=sorted(set(map(str, files))))
    write_json(PHASE_INPUTS, record)
    write_json(OUT / "window.json", dict(date_pair=DATE_PAIR, selected=identity, selected_margin=margin, checks=checks,
               scans=[dict(date=s["date"], node=s["selected"]["node"], neighbors=[v["node"] for v in s["hard_negatives"]],
                           supported_views=len(s["views"]), visible_sectors=s["selected"]["visibility_sectors"],
                           b2_score=s["selected"]["candidate_quality"],
                           competition_weight=margin * s["selected"]["candidate_quality"] * len(s["views"])/s["total_views"])
                      for s in scans]))


def branch(row, means, center):
    seed = np.asarray(row["xyz_mm"]) - center
    axis = np.asarray(row["axis_xyz_mm"])
    axis = axis[np.argsort(axis[:,2])]
    tangent = axis[-1] - axis[0]
    tangent /= np.linalg.norm(tangent)
    angle = np.radians(row["petiole_azimuth_deg"])
    outward = np.array([np.cos(angle), np.sin(angle), 0.])
    radius = row["stem_radius_mm"]
    heading = outward + [0., 0., row["petiole_slope"]]
    heading /= np.linalg.norm(heading)
    surface = seed + radius * outward
    probes = dict(stem_lower=seed-2*tangent, stem_upper=seed+2*tangent,
                  petiole_near=surface+1.5*heading, petiole_far=surface+3.5*heading)
    values = {}
    summary = {}
    for label, point in probes.items():
        distance = np.linalg.norm(means - point, axis=1)
        ids = np.argsort(distance, kind="stable")[:12]
        squared = (distance[ids]/radius)**2
        # 减去最小值只改变归一化前的公共尺度。
        kernels = np.exp(-.5*(squared-squared[0]))
        values[label] = (torch.as_tensor(ids, device="mps"), to_mps(kernels))
        summary[label] = dict(local_indices=ids.tolist(), nearest_mm=float(distance[ids[0]]),
                              farthest_mm=float(distance[ids[-1]]))
    return dict(values, seed=to_mps(seed), outward=to_mps(outward), radius_mm=radius, back_projection_mm=1.5), summary


class Memory:
    def __init__(self):
        self.started = time.monotonic()
        self.mps_peak = 0
        self.swap = []
        self.swap_mark("start")

    def poll_mps(self):
        self.mps_peak = max(self.mps_peak, torch.mps.driver_allocated_memory())

    def swap_mark(self, phase):
        status = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True).strip()
        self.swap.append(dict(phase=phase, status=status))

    def finish(self):
        self.poll_mps()
        self.swap_mark("finish")
        return dict(wall_seconds=time.monotonic()-self.started, process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    sampled_peak_mps_driver_allocated_bytes=self.mps_peak, system_swap_samples=self.swap)


class Trial:
    def __init__(self, scan, spec, margin, memory):
        self.scan, self.spec, self.margin, self.memory = scan, spec, margin, memory
        self.roi = np.asarray(scan["roi_indices"], dtype=np.int64)
        checkpoint = torch.load(scan["checkpoint"], weights_only=True, map_location="cpu")
        self.start = checkpoint["params"]
        self.center = np.array(checkpoint["center_mm"])
        self.initial_means = self.start["means"].numpy()[self.roi]
        self.outside = torch.from_numpy(np.setdiff1d(np.arange(len(self.start["means"])), self.roi))
        self.branch, summary = branch(scan["selected"], self.initial_means, self.center)
        self.negatives, support_info = [], {scan["selected"]["node"]: summary}
        for item in scan["hard_negatives"]:
            neg, summarized = branch(item, self.initial_means, self.center)
            self.negatives.append(neg)
            support_info[item["node"]] = summarized
        self.support_info = support_info
        self.active = np.unique([idx for n in support_info.values() for label in n.values() for idx in label["local_indices"]])
        self.model = LocalParameters(self.start, self.roi, spec)
        self.obs = []
        self.base_view = None
        for x in scan["selected"]["observations"]:
            with np.load(scan["views"][x["image"]]) as parts:
                m, k = to_mps(parts["view"]), to_mps(parts["intrinsics"])
                if self.base_view is None:
                    self.base_view = (m, k, to_mps(parts["rgb"])/255, to_mps(parts["mask"]), to_mps(parts["z_mm"]))
                shape = parts["mask"].shape
            px = np.asarray(x["pixel"])
            # 深度采样位置取原图中同一像素，裁剪仅减少显存。
            w, h = min(32,shape[1]), min(32,shape[0])
            left = int(np.clip(np.floor(px[0])-w//2,0,shape[1]-w))
            top = int(np.clip(np.floor(px[1])-h//2,0,shape[0]-h))
            offset = np.array([left,top])
            kc = k.clone()
            kc[:2,2] -= to_mps(offset)
            d = x["mvs_depth_mm"]
            self.obs.append(dict(image=x["image"], camera=m, intrinsics=kc, full_intrinsics=k,
                                 pixel=to_mps(px-offset), w=w, h=h,
                                 mvs_depth_mm=None if d is None else to_mps(d), crop_offset=offset.tolist()))
        m, k, _, mask, _ = self.base_view
        target = to_mps([np.asarray(scan["selected"]["xyz_mm"]) - self.center])
        self.pixels = image_region(m,k,target,spec["roi_radius_mm"],*mask.shape)
        self.mvs_count = sum(obs["mvs_depth_mm"] is not None for obs in self.obs)

    def target(self, model):
        return junction(model.local["means"], self.branch)

    def loss(self, name, model):
        base, attach, _ = self.target(model)
        if name == "junc":
            return junction_loss(base, attach)
        if name == "comp":
            other = torch.stack([junction(model.local["means"], n)[1] for n in self.negatives])
            weight = min(1.,max(self.margin,0.)) * self.scan["selected"]["candidate_quality"]
            return competition_loss(base, attach, other, weight, len(self.obs)/self.scan["total_views"],
                                    self.spec["competition_margin_mm"])
        whole = model.full()
        def predict(obs):
            result = render(whole, obs["camera"],obs["intrinsics"],obs["w"],obs["h"],"b2")
            self.memory.poll_mps()
            return result
        return multiview_loss(attach, self.obs, predict)

    @torch.no_grad()
    def geometry(self, model):
        base, pos, node = self.target(model)
        negatives = [junction(model.local["means"], n)[1] for n in self.negatives]
        dp = (base-pos).norm().item()
        dn = [(base-x).norm().item() for x in negatives]
        return dict(d_positive_mm=dp, d_negative_mm=dn, raw_hinge_mm=self.spec["competition_margin_mm"]+dp-min(dn),
                    node_centered_mm=node.cpu().tolist(), attachment_centered_mm=pos.cpu().tolist(),
                    petiole_base_centered_mm=base.cpu().tolist())

    def differential(self, name):
        config = self.spec["small_window"]
        epsilon = config["finite_difference_step_mm"]
        n = config["directions"]
        seed = self.spec["seeds"][0]
        param = list(self.model.local.values())
        baseline = self.model.local["means"].detach().clone()
        raw = self.loss(name, self.model)
        grad = torch.autograd.grad(raw, param, allow_unused=True)
        self.memory.poll_mps()
        gradient = {}
        for (key, _), value in zip(self.model.local.items(), grad):
            if value is None:
                gradient[key] = dict(norm=0., gaussian_indices=[])
                continue
            cpu = value.detach().cpu().numpy()
            indices = np.flatnonzero((cpu.reshape(len(cpu),-1)!=0).any(axis=1))
            gradient[key] = dict(norm=float(value.norm().item()), gaussian_indices=self.roi[indices].tolist())
        grad_norm = float(np.linalg.norm([v["norm"] for v in gradient.values()]))
        perturb = np.random.default_rng(seed).normal(size=(n,len(self.active),3))
        directions = []
        with torch.no_grad():
            try:
                for number, sample in enumerate(perturb):
                    direction = np.zeros_like(self.initial_means)
                    direction[self.active] = sample/np.linalg.norm(sample)
                    offset = to_mps(direction)
                    autodiff = (grad[0]*offset).sum().item() if grad[0] is not None else 0.
                    self.model.local["means"].copy_(baseline+epsilon*offset)
                    hi = self.loss(name, self.model).item()
                    self.model.local["means"].copy_(baseline-epsilon*offset)
                    lo = self.loss(name, self.model).item()
                    fd = (hi-lo)/(2*epsilon)
                    denominator = max(abs(fd),abs(autodiff))
                    error = abs(fd-autodiff)/denominator if denominator else None
                    directions.append(dict(direction=number, positive_loss=hi, negative_loss=lo, autograd=autodiff,
                                           finite_difference=fd, relative_error=error, sign_matches=autodiff*fd>0))
            finally:
                self.model.local["means"].copy_(baseline)
        gate = self.spec["gates"]["G4-b"]
        errors = [d["relative_error"] for d in directions]
        outside_indices = sorted({i for values in gradient.values() for i in values["gaussian_indices"]} - set(self.roi.tolist()))
        sign_fraction = sum(r["sign_matches"] for r in directions)/n
        passed = (grad_norm >= gate["gradient_norm_min"] and not outside_indices and
                  all(x is not None and x <= gate["relative_direction_error_max"] for x in errors)
                  and sign_fraction == gate["sign_agreement"])
        return dict(loss=name, loss_value=raw.item(), gradient_norm=grad_norm, gradient=gradient,
                    outside_gradient_indices=outside_indices, directions=directions, sign_fraction=sign_fraction,
                    max_relative_error=max((x for x in errors if x is not None), default=None), passed=passed)

    def update(self, name=None):
        torch.manual_seed(self.spec["seeds"][0])
        model = LocalParameters(self.start,self.roi,self.spec)
        m,k,rgb,mask,mvs = self.base_view
        for _ in range(self.spec["small_window"]["on_off_steps"]):
            img, _ = image_loss(model.full(),m,k,rgb,mask,mvs,self.pixels,model.indices,self.spec["weights"])
            total = img if name is None else img + self.spec["weights"][name]*self.loss(name,model)
            model.optimizer.zero_grad()
            total.backward()
            self.memory.poll_mps()
            torch.nn.utils.clip_grad_norm_(list(model.local.values()),self.spec["gradient_clip"],error_if_nonfinite=True)
            model.optimizer.step()
            torch.mps.synchronize()
        return model

    @torch.no_grad()
    def compare_updates(self, test, control):
        m,k,_,mask,_ = self.base_view
        test_full, control_full = test.full(), control.full()
        yt, at, _ = render(test_full,m,k,mask.shape[1],mask.shape[0],"b2")
        yc, ac, _ = render(control_full,m,k,mask.shape[1],mask.shape[0],"b2")
        keep = self.pixels & (torch.minimum(at,ac)>.20)
        depth_max = (yt[...,3]-yc[...,3]).abs()[keep].max().item()
        a = self.target(test)[1]
        b = self.target(control)[1]
        uv_delta = max((project(a,o["camera"],o["full_intrinsics"])[0]-
                        project(b,o["camera"],o["full_intrinsics"])[0]).norm().item() for o in self.obs)
        changed = {k:int((p.detach()!=control.local[k].detach()).count_nonzero().item()) for k,p in test.local.items()}
        max_delta = {k:(p.detach()-control.local[k].detach()).abs().max().item() for k,p in test.local.items()}
        from_checkpoint = {k:int((p.detach().cpu()!=self.start[k][self.roi]).count_nonzero()) for k,p in test.local.items()}
        frozen = all(sha_bytes(p.detach().cpu()[self.outside])==sha_bytes(self.start[k][self.outside])
                     for k,p in test_full.items())
        self.memory.poll_mps()
        return dict(changed_scalars_vs_off=changed, max_parameter_abs_delta=max_delta,
                    changed_vs_initial=from_checkpoint, depth_max_change_mm=depth_max,
                    depth_comparison_pixels=int(keep.count_nonzero().item()), reprojection_max_change_px=uv_delta,
                    outside_byte_identical=frozen,
                    passed=bool(sum(changed.values()) and sum(from_checkpoint.values()) and depth_max>0 and uv_delta>0 and frozen))


def run():
    inputs = load(PHASE_INPUTS)
    configure_isolation()
    finish = audit(inputs["files"], OUT / "opened_gate25.json")
    spec = acceptance()
    memory = Memory()
    report = dict(date_pair=inputs["date_pair"], identity=inputs["identity"], margin=inputs["margin"],
                  started_at=datetime.now(TZ).isoformat(), losses={},
                  operator="stage4_tjr_losses → 13_bfs_gaussians.render → gsplat.rasterization(render_mode=RGB+ED)",
                  test_passed=False, resource=None)
    try:
        for data in inputs["scans"]:
            day = data["date"]
            trial = Trial(data,spec,inputs["margin"],memory)
            control = trial.update()
            run = dict(node=data["selected"]["node"], hard_negatives=[x["node"] for x in data["hard_negatives"]],
                       roi_count=len(trial.roi), visible_view_count=len(trial.obs), mvs_depth_observations=trial.mvs_count,
                       branch_support=trial.support_info, active_direction_gaussian_indices=trial.roi[trial.active].tolist(),
                       initial_geometry=trial.geometry(trial.model), losses={})
            report["losses"][day] = run
            for name in spec["gates"]["G4-b"]["required_losses"]:
                diff = trial.differential(name)
                test = trial.update(name)
                comparison = trial.compare_updates(test,control)
                run["losses"][name] = dict(differential=diff, switch=comparison,
                                           passed=diff["passed"] and comparison["passed"])
                print(day,name,diff["loss_value"],diff["gradient_norm"],diff["max_relative_error"],
                      comparison["depth_max_change_mm"],comparison["reprojection_max_change_px"],
                      run["losses"][name]["passed"],flush=True)
                memory.swap_mark(f"{day}/{name}")
            del trial, control, test
            torch.mps.empty_cache()
        report["test_passed"] = all(x["passed"] for d in report["losses"].values() for x in d["losses"].values())
    except Exception as exc:
        report["runtime_exception"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        report["resource"] = memory.finish()
        write_json(OUT / "gradient_evidence.json",report)
        finish()
    return 0 if report["test_passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "start", "run"))
    args = parser.parse_args()
    if args.action == "prepare":
        verify_parent()
        plan()
    elif args.action == "start":
        configure_isolation()
        try:
            invoke(sys.executable,__file__,"run")
        except subprocess.CalledProcessError as exc:
            return exc.returncode
    else:
        return run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
