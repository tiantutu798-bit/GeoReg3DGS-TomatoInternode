"""Project the differentiable petiole base onto the frozen-support stem axis."""

from torch.nn import functional as F

from stage4_tjr_losses import weighted_mean
from stage4_tjr_v2_1_losses import xday_loss as previous


def axial_projection(means, branch):
    lo, hi, near, far = (weighted_mean(means,*branch[k])
                         for k in ("stem_lower","stem_upper","petiole_near","petiole_far"))
    d = F.normalize(hi-lo,dim=0)
    c = (hi+lo)*.5
    b = near-branch["back_projection_mm"]*F.normalize(far-near,dim=0)
    return c+((b-c)*d).sum()*d


def xday_loss(means, branch, node, prior, height_sign, center_z, identity):
    if prior.get("z") is not None:
        node = axial_projection(means,branch)
    return previous(means,branch,node,prior,height_sign,center_z,identity)
