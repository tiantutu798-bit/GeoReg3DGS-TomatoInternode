"""只读困难负候选与平滑竞争损失。"""

from torch.nn import functional as F


def competition_loss(base, attachment, negative_attachments, confidence, visible_fraction, margin, temperature):
    positive = (base - attachment).norm()
    negative = (base[None] - negative_attachments.detach()).norm(dim=1).min()
    return confidence * visible_fraction * temperature * F.softplus((margin + positive - negative) / temperature)
