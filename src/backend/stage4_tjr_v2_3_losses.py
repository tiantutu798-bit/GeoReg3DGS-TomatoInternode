"""Compose cross-day terms without renormalizing surviving windows."""

from stage4_tjr_v2_2_losses import xday_loss as single_window_loss


def window_terms(means, branch, node, prior, sign, center_z, identity):
    terms = {}
    for entry in prior["terms"]:
        if entry["enabled"]:
            value = single_window_loss(means,branch,node,entry["prior"],sign,center_z,identity)
            if value is not None:
                terms[entry["window"]] = entry["scale"]*value
    return terms


def xday_loss(means, branch, node, prior, sign, center_z, identity):
    if "terms" not in prior:
        return single_window_loss(means,branch,node,prior,sign,center_z,identity)
    values = window_terms(means,branch,node,prior,sign,center_z,identity)
    return sum(values.values()) if values else None
