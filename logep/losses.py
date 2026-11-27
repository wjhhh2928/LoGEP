
"""Masked multitask and phenotype distance losses."""

import torch
from torch import nn
from torch.nn import functional as F


class DynamicMultiTaskLoss(nn.Module):
    def __init__(self, tasks):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(tasks))

    def forward(self, predictions, targets):
        valid = torch.isfinite(targets)
        safe_targets = torch.where(valid, targets, predictions.detach())
        elementwise = F.smooth_l1_loss(predictions, safe_targets, reduction="none")
        counts = valid.sum(dim=0)
        huber = (elementwise * valid).sum(dim=0) / counts.clamp_min(1)
        log_vars = self.log_vars.clamp(-5, 5)
        return ((torch.exp(-log_vars) * huber + 0.5 * log_vars) * (counts > 0)).sum()


def triplet_pairs(targets):
    valid = torch.isfinite(targets)
    observed = torch.where(valid, targets, 0)
    shared = valid[:, None] & valid[None, :]
    counts = shared.sum(dim=-1)
    distances = ((observed[:, None] - observed[None, :]).abs() * shared).sum(dim=-1)
    distances = distances / counts.clamp_min(1)
    candidates = (counts > 0) & ~torch.eye(len(targets), device=targets.device, dtype=torch.bool)
    anchors = torch.where(candidates.sum(dim=1) >= 2)[0]
    rows = distances[anchors]
    allowed = candidates[anchors]
    positives = rows.masked_fill(~allowed, torch.inf).argmin(dim=1)
    negatives = len(targets) - 1 - rows.masked_fill(~allowed, -torch.inf).flip(1).argmax(dim=1)
    return anchors, positives, negatives, distances


def trait_triplet(features, targets, margin_scale):
    if len(features) < 3:
        return features.sum() * 0
    anchors, positives, negatives, distances = triplet_pairs(targets)
    if anchors.numel() == 0:
        return features.sum() * 0
    embeddings = features.float()
    near = (embeddings[anchors] - embeddings[positives]).norm(dim=1)
    far = (embeddings[anchors] - embeddings[negatives]).norm(dim=1)
    margin = (distances[anchors, negatives] - distances[anchors, positives]) * margin_scale
    return F.softplus(near - far + margin).mean()
