"""gaussian: a number at the row, predicted as N(mean, sigma^2). A perfect prediction scores 0.
    fixed sigma (default)  L = 1/2 ((y - mean) / std_train)^2, R_bar = 1/2, so L / R = 1 - R^2
    learned sigma          L = -log(density x resolution), log sigma kept in
                           [log resolution - 1/2 log 2 pi, log 2 std_train], R_bar = 1/2 log(2 pi e) + log std_train - log resolution
    spec["learned_sigma"] (default False), spec["resolution"] (required when learned_sigma)"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from ...model import heads
from .base import LossKind, row_mean, train_values

HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def resolution_of(name, spec):
    """The learned sigma target's resolution in stored units."""
    if spec.get("resolution") is None:
        raise ValueError(f"{name}: learned_sigma needs a resolution (e.g. 0.1 for a log1p target)")
    return spec["resolution"]


class Gaussian(LossKind):
    value_dtype = np.float32

    def build_head(self, spec, d_model, transform, stats):
        return heads.GaussianHead(d_model, stats["std"], transform, learned_sigma=spec.get("learned_sigma", False))

    def loss(self, model, name, spec, view, batch, details, latent_candidate_emb=None):
        head = model[spec["head"]][name]
        pred = head(view).float()                     # [n_rows, 2] = (mean, raw log sigma), or [n_rows, 1] = (mean)
        if details is not None:
            details["n_rows"] = pred.shape[0] # for eval
        target = batch["targets"][name]
        if not spec.get("learned_sigma", False):
            return row_mean(0.5 * ((target - pred[:, 0]) * torch.exp(-head.train_log_std)) ** 2)
        mean, raw_log_std = pred.unbind(-1)
        log_resolution = math.log(resolution_of(name, spec))
        floor = log_resolution - HALF_LOG_2PI
        log_std = (floor + F.softplus(raw_log_std - floor)).clamp(max=head.train_log_std + math.log(2))
        return row_mean(0.5 * ((target - mean) * torch.exp(-log_std)) ** 2 + log_std + HALF_LOG_2PI - log_resolution)

    def reference(self, stats, name, spec, batch):
        target, mean, std = batch["targets"][name], stats["mean"], stats["std"]
        half_z2 = 0.5 * ((target - mean) / std) ** 2
        if not spec.get("learned_sigma", False):
            return row_mean(half_z2)
        return row_mean(half_z2 + math.log(std) + HALF_LOG_2PI - math.log(resolution_of(name, spec)))

    def reference_global(self, name, spec, context, chunk=4_000_000):
        """mean, std;  reference = 1/2 (fixed sigma), or the train spread's entropy in resolution-wide cells."""
        values = train_values(spec, context)
        total = total_sq = 0.0
        for start in range(0, len(values), chunk):
            part = np.asarray(values[start:start + chunk], dtype=np.float64)
            total, total_sq = total + part.sum(), total_sq + np.square(part).sum()
        mean = total / len(values)
        std = math.sqrt(max(total_sq / len(values) - mean ** 2, 1e-12))
        if not spec.get("learned_sigma", False):
            return {"mean": mean, "std": std, "reference": 0.5}
        resolution = resolution_of(name, spec)
        assert std > resolution, f"{name}: train std {std:.4g} is below its resolution {resolution}"
        return {"mean": mean, "std": std,
                "reference": 0.5 * math.log(2 * math.pi * math.e) + math.log(std) - math.log(resolution)}

    @torch.no_grad()
    def init_head(self, model, name, spec, stats, weight_scale):
        """bias = (mean, the raw log std that gives the train std), or (mean); weight times weight_scale."""
        head = model[spec["head"]][name]
        if spec.get("learned_sigma", False):
            floor = math.log(resolution_of(name, spec)) - HALF_LOG_2PI
            raw_log_std = floor + math.log(math.expm1(math.log(stats["std"]) - floor))
            head.linear.bias.copy_(torch.tensor([stats["mean"], raw_log_std]))
        else:
            head.linear.bias.copy_(torch.tensor([stats["mean"]]))
        head.linear.weight.mul_(weight_scale)
