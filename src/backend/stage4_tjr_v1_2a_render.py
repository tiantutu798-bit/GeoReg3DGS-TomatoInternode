"""从续训权重重放全部 modeling 视图并评价独立留出视图。"""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_backend import to_mps
from stage4_tjr_isolation import audit
from stage4_tjr_losses import render
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_2a_inputs import MANIFEST
from stage4_tjr_v1_2a_protocol import configure_isolation,load

holdout=import_module("13_bfs_holdout")


def export(day,out,oracle):
    configure_isolation(oracle)
    inputs=load(MANIFEST)
    scan=inputs["scans"][day]
    finish=audit([*inputs["files"],str(MANIFEST)],out/"opened_render.json")
    try:
        ck=torch.load(out/"checkpoint.pt",weights_only=True,map_location="cpu")
        params={k:v.to("mps") for k,v in ck["params"].items()}
        models=out/"modeling_renders"
        models.mkdir(exist_ok=False)
        with torch.no_grad():
            for view in scan["views"]:
                with np.load(view) as a:
                    h,w=a["mask"].shape
                    output,alpha,_=render(params,to_mps(a["view"]),to_mps(a["intrinsics"]),w,h,"b2")
                    np.savez_compressed(models/Path(view).name,alpha=alpha.cpu().numpy(),
                                        z_mm=output[...,3].cpu().numpy(),
                                        rgb=output[...,:3].cpu().numpy().astype(np.float16))
        holdout.evaluate(out/"checkpoint.pt",Path(scan["holdout"][0]).parent,out/"holdout_metrics.csv")
        assert len(list(models.glob("*.npz")))==len(scan["views"])
        write_json(out/"rendered.json",dict(modeling_views=len(scan["views"]),holdouts=len(scan["holdout"])))
    finally:
        finish()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day")
    p.add_argument("output",type=Path)
    p.add_argument("--oracle",action="store_true")
    a=p.parse_args()
    export(a.day,a.output,a.oracle)
