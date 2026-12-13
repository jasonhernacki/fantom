"""velocity_projection: the card's transaction count or log1p spend over the next T seconds, one prediction per
horizon, as log2 count bins or HL-Gauss amount bins. The batch entries come from horizons.velocity_batch.
    L = cross entropy of the target's bin (counts) or soft label (amounts), over the observed (row, horizon) pairs
    R = the same under the train bin frequencies per horizon"""
import math

import numpy as np
import torch

from ...model import heads
from .. import horizons
from .base import LossKind, add_rows

AMOUNT_TOP_QUANTILE = 0.999  # the amount bins reach this quantile of each horizon's values


def _amount_label(value, sigma, n_bins):
    """HL-Gauss soft labels [n, H, bins] (Imani & White 2018): bin 0 = no transactions (value <= 0); bins 1.. split
    (0, 1] evenly and take the mass of N(value, (sigma * bin width)^2), tails folded into the end bins."""
    # 2 conceptually okay just not implemented rn. 
    assert n_bins >= 3, f"the velocity amount loss needs amount_bins >= 3 (bin 0 = no spend, then 2 or more amount bins), got {n_bins}"
    width = 1 / (n_bins - 1)
    edges = torch.arange(1, n_bins - 1, device=value.device) * width                    # inner edges [bins - 2]
    cdf = 0.5 * (1 + torch.erf((edges - value[..., None]) / (sigma * width * math.sqrt(2))))
    mass = torch.cat([cdf, torch.ones_like(cdf[..., :1])], -1) - torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    zero = (value <= 0)[..., None]
    return torch.cat([zero.float(), mass * ~zero], -1)


def _binned_rows(spec, target, log_p):
    """Per (row, h): the cross entropy under log_p."""
    if spec["stat"] == "count":
        return -log_p.gather(-1, target["value"][..., None]).squeeze(-1)
    return -(_amount_label(target["value"], spec["sigma"], spec["n_bins"]) * log_p).sum(-1)


class VelocityProjection(LossKind):
    batch_builder = staticmethod(horizons.velocity_batch)
    performance_name = "top bin accuracy"

    def build_head(self, spec, d_model, transform, stats): 
        return heads.TargetHead(d_model, len(spec["horizons"]) * spec["n_bins"], transform)

    def loss(self, model, name, spec, view, batch, details, latent_candidate_emb=None):
        """Mean cross entropy over the observed (row, h) pairs."""
        target = batch["targets"][name]
        head = model[spec["head"]][name]
        states = view.index_select(0, target["query"])
        shape = (states.shape[0], len(spec["horizons"]), spec["n_bins"])
        valid_mask = target["observed_mask"].float()

        log_p = torch.log_softmax(head(states).float().view(shape), -1)
        ce = _binned_rows(spec, target, log_p)

        if details is not None:
            details |= {"n_rows": states.shape[0], "ce_h": (ce * valid_mask).sum(0).detach(), "n_h": valid_mask.sum(0),
                        "top_bin": log_p.argmax(-1)}
        return (ce * valid_mask).sum() / valid_mask.sum().clamp_min(1)

    def reference(self, stats, name, spec, batch):
        target = batch["targets"][name]
        valid_mask = target["observed_mask"].float()
        # expand repeats the reference for every row
        ce = _binned_rows(spec, target, stats["log_pi"].expand(len(target["observed_mask"]), -1, -1))
        return (ce * valid_mask).sum() / valid_mask.sum().clamp_min(1)

    def reference_global(self, name, spec, context, chunk=1_000_000):
        """pi_h over the train rows whose horizon ends before the train split end (chosen on time only, so unbiased).
        Both stats sum each observed row's label per horizon, then add 1/2 to every bin: counts as a one-hot bin,
        amounts as the HL-Gauss label with top = the AMOUNT_TOP_QUANTILE of the positive values. Streamed in chunks."""
        train = context["train"]
        horizon_sec, n_h, device = np.asarray(spec["horizons"]), len(spec["horizons"]), context["device"]
        n_rows = len(train["txn_time"])

        def pieces(): # (values [m, H] float64, observed [m, H]) per chunk
            for lo in range(0, n_rows, chunk):
                values = np.asarray(train[spec["source"][0]][lo:lo + chunk][:, spec["columns"]], dtype=np.float64)
                yield values, np.asarray(train["txn_time"][lo:lo + chunk])[:, None] + horizon_sec[None] < context["split_end"]["train"]

        top = np.ones(n_h) # amounts only: the amount bins' upper edge per horizon
        if spec["stat"] != "count":
            positives = [[] for _ in range(n_h)]               # the exact quantile needs each column whole
            for values, observed in pieces():
                for h in range(n_h):
                    positives[h].append(values[observed[:, h] & (values[:, h] > 0), h])
            for h in range(n_h):
                column = np.concatenate(positives[h])
                if len(column):
                    top[h] = max(np.quantile(column, AMOUNT_TOP_QUANTILE), 1e-3)
            del positives
        top_t = torch.tensor(top, dtype=torch.float32, device=device)
        total = np.zeros((n_h, spec["n_bins"]))               # each horizon's labels summed over its observed rows
        for values, observed in pieces():
            if spec["stat"] == "count":                        # one-hot labels: the sum is each bin's row count
                bins = horizons.count_bin(values, spec["n_bins"]) + np.arange(n_h) * spec["n_bins"]   # index in [H * bins]
                total += np.bincount(bins[observed], minlength=n_h * spec["n_bins"]).reshape(n_h, spec["n_bins"])
            else:
                label = _amount_label(torch.tensor(values, dtype=torch.float32, device=device) / top_t,
                                      spec["sigma"], spec["n_bins"])
                total += (label * torch.as_tensor(observed, device=device)[..., None]).sum(0).double().cpu().numpy()
        pi =(total + 0.5) / (total.sum(1, keepdims=True) + 0.5 * spec["n_bins"])
        stats = {"log_pi": torch.tensor(np.log(pi), dtype=torch.float32, device=device),
                 "reference": float(-(pi * np.log(pi)).sum(1).mean())}

        if spec["stat"] != "count":
            stats["top"] = top.astype(np.float32)
        return stats

    @torch.no_grad()
    def init_head(self, model, name, spec, stats, weight_scale):
        """bias = log pi_h, weight times weight_scale."""
        linear = model[spec["head"]][name].linear
        linear.bias.copy_(stats["log_pi"].reshape(-1))
        linear.weight.mul_(weight_scale)

    def add_batch_sums(self, running_sums, loss, reference, details, batch, name, spec, stats):
        """Per horizon: gain, rows and performance (share of rows whose top bin is the true bin, next to the same for
        the most common train bin)."""
        add_rows(running_sums, loss, reference, details["n_rows"], details["n_h"].sum())  # per observed (row, h)
        target = batch["targets"][name]
        # the reference per horizon, the train frequencies' cross entropy on the same rows
        ref_ce = _binned_rows(spec, target, stats["log_pi"].expand(len(target["observed_mask"]), -1, -1))
        valid_mask = target["observed_mask"].float()
        ref_h = (ref_ce * valid_mask).sum(0)
        # the bin the true value falls in. Amounts (in units of top): bin 0 = no spend, then even bins up to 1
        true_bin = target["value"]
        if spec["stat"] != "count":
            true_bin = torch.ceil(true_bin * (spec["n_bins"] - 1)).clamp(0, spec["n_bins"] - 1).long()
        hits = ((details["top_bin"] == true_bin) * valid_mask).sum(0)
        reference_hits = ((stats["log_pi"].argmax(-1) == true_bin) * valid_mask).sum(0)
        for h in range(len(spec["horizons"])):
            running_sums[f"ce_{h}"] += details["ce_h"][h].double()
            running_sums[f"ref_{h}"] += ref_h[h].double()
            running_sums[f"n_{h}"] += details["n_h"][h].double()
            running_sums[f"hits_{h}"] += hits[h].double()
            running_sums[f"reference_hits_{h}"] += reference_hits[h].double()

    def report_stats(self, running_sums, spec): 
        row = super().report_stats(running_sums, spec)                           # means over the observed (row, h) pairs
        for h, horizon in enumerate(spec["horizons"]):
            label = f"{horizon}s"                                    # 86400 -> "1d", 3600 -> "1h", 90 -> "90s"
            for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
                if horizon >= size and horizon % size == 0:
                    label = f"{horizon // size}{unit}"
                    break
            n_h = running_sums[f"n_{h}"]
            row[f"gain@{label}"] = (running_sums[f"ref_{h}"] - running_sums[f"ce_{h}"]) / n_h if n_h else math.nan
            row[f"loss_ratio@{label}"] = self.loss_ratio(running_sums[f"ce_{h}"], running_sums[f"ref_{h}"]) if n_h else math.nan
            row[f"n@{label}"] = n_h
            row[f"performance@{label}"] = running_sums[f"hits_{h}"] / n_h if n_h else math.nan
            row[f"performance_reference@{label}"] = running_sums[f"reference_hits_{h}"] / n_h if n_h else math.nan
        return row
