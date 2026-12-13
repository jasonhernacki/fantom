"""
Unvalidated Claude code

Training log and alarms.

Each step adds every target's loss and reference into GPU sums (log_step). Every log_every steps collect_log reads them
back together with the router's state and running statistics in one transfer, the loop's only host sync. Rows are
wide (one column per target and statistic, and one per pair of losses) and appended to CSV (append_csv), so a crash
loses at most the rows since the last write.

Alarms fire when a condition holds for `persist` consecutive checks: WASTE, CONFLICT,
NOISE and BLOW_UP at each collect_log, NOT_LEARNING at each validation pass. Thresholds (ALARM_DEFAULTS, overridable)
are relative or scale-free.
"""
import math
from pathlib import Path

import pandas as pd
import torch

from ..losses.kinds import kind_of
from .diagnostics import derived_stats

ALARM_DEFAULTS = dict(
    persist=3,                       # consecutive checks before an alarm fires
    waste=0.5,                       # WASTE: |u|^2 / sum_k |c_k g_k|^2 < 0.5 (over half the combined push cancels)
    not_learning=0.98,               # NOT_LEARNING: validation L_k / R_k > 0.98 (still at the dumb guess), not in NOISE
    warmup=0.2,                      # ... and off for the first 20% of the phase's epochs
    conflict=0.5,                    # CONFLICT: (<u, p_k> / |p_k|) / |p_k| < 0.5 (the step serves < half its ask)
    noise_floor_x=2.0,               # NOISE: snr_k < 2 x its noise floor ...
    noise_gain=0.005,                # ... and the train gain rose by < 0.005 x R_k over the router's noise_window steps
    noise_persist=6,                 # ... for 6 checks in a row: it caps the loss's balance scale
    blow_up=2.0,                     # BLOW_UP: a non-finite train loss, or train L_k / R_k > 2; fires at once
)

# each alarm's numbers in the printout: kind -> fn(the value stored at its last check) -> short text
ALARM_STATS = {
    "WASTE": lambda v: f"{v:.0%} of the push kept",
    "NOT_LEARNING": lambda v: f"best {v:.1%} of the reference",
    "CONFLICT": lambda v: f"{v:.0%} of its ask served",
    "NOISE": lambda v: f"snr {v:.1f}x floor",
    "BLOW_UP": lambda v: f"{v:.3g}x the reference",
}


def new_log(names, device):
    """Zeroed GPU sums for one log interval."""
    return {"names": list(names), "loss": torch.zeros(len(names), device=device),
            "reference": torch.zeros(len(names), device=device), "steps": 0}


def log_step(log, losses, references):
    """Add one step's losses and references (device tensors; no sync)."""
    log["loss"] += torch.stack([losses[name].detach().float() for name in log["names"]])
    log["reference"] += torch.stack([references[name].float() for name in log["names"]])
    log["steps"] += 1


def collect_log(log, router, targets, step, epoch):
    """One host sync: the interval's mean loss, reference and gain per target, the router's shares and balance scale,
    and the running statistics, including the cosine of every pair of losses ("a|b/cos"). Returns the row and
    resets the log."""
    names, steps = log["names"], max(log["steps"], 1)
    n_losses = len(router.names) if router.enabled else 0          # the losses that get the router's columns
    pieces = {"loss": log["loss"] / steps, "reference": log["reference"] / steps}
    if n_losses:
        assert names[:n_losses] == router.names, "the log's names must start with the router's"
        raw = router.stats()
        stats = derived_stats(raw)
        # sent, delivered and served, with p_k = w_k s_k g_k the push loss k sends and u
        # the step taken (the pushes after the conflict rule, added up)
        #   sent       loss k's share of the push put in: its size w_k s_k m_k over every loss's
        #   movement   <u, p_k> / |p_k|: how far the step goes in loss k's direction (w_k s_k cancels)
        #   served     movement_k / |p_k|: the movement as a share of the push it sent (1 = all of it)
        #   delivered  sent * served: the movement as a share of every loss's push put in, so it reads against sent
        #              and asked. Over the losses it adds up to the sent-weighted mean of served, not to 1
        push_size = router.weight * router.scale * router.running_norm
        sent = push_size / push_size.sum().clamp_min(1e-30)
        served = raw["grad_dot_push_per_coef"] / raw["gram"].diagonal().clamp_min(1e-30)
        pieces |= {"weight": router.weight, "scale": router.scale,
                   "sent_share": sent, "delivered_share": sent * served, "served": served,
                   "delta": stats["delta"], "snr": stats["snr"],
                   "push_kept": stats["push_kept"], "snr_floor": stats["snr_floor"],   # one number each, not one per loss
                   "cos": stats["cos"], "g_clip": router.g_clip}                     # g_clip: the anomaly clip
    values = torch.cat([piece.flatten().float() for piece in pieces.values()]).cpu().numpy()    # the one sync
    unpacked, offset = {}, 0
    for key, piece in pieces.items():
        unpacked[key] = values[offset:offset + piece.numel()].reshape(piece.shape)
        offset += piece.numel()
    row = {"step": step, "epoch": epoch}
    if n_losses:
        row |= {"push_kept": float(unpacked["push_kept"]), "snr_floor": float(unpacked["snr_floor"])}
        weight_total = unpacked["weight"].sum()
    for k, name in enumerate(names):
        loss, reference = float(unpacked["loss"][k]), float(unpacked["reference"][k])
        row |= {f"{name}/loss": loss, f"{name}/reference": reference, f"{name}/gain": reference - loss,
                f"{name}/loss_ratio": kind_of(targets[name]).loss_ratio(loss, reference)}
        if k >= n_losses:                                         # a monitored loss, or the router is off
            continue
        row[f"{name}/weight_share"] = float(unpacked["weight"][k] / weight_total)
        row |= {f"{name}/{key}": float(unpacked[key][k])
                for key in ("sent_share", "delivered_share", "served", "delta", "snr", "g_clip")}
        row[f"{name}/scale"] = float(unpacked["scale"][k])
    for j in range(n_losses):
        for k in range(j + 1, n_losses):
            row[f"{names[j]}|{names[k]}/cos"] = float(unpacked["cos"][j, k])
    log["loss"].zero_()
    log["reference"].zero_()
    log["steps"] = 0
    return row


def append_csv(path, rows):
    """Append rows (dicts with the same keys) to a CSV, writing the header only when the file is new."""
    if rows:
        path = Path(path)
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def new_alarm_state(names, settings=None):
    settings = settings or {}
    unknown = sorted(set(settings) - set(ALARM_DEFAULTS))
    assert not unknown, f"unknown alarm settings {unknown}, the settings are {sorted(ALARM_DEFAULTS)}"
    return {"names": list(names), "settings": ALARM_DEFAULTS | settings, "counts": {}, "active": set(), "values": {},
            "gains": {name: [] for name in names}, "best_val_ratio": {name: math.inf for name in names}}


def _hold(state, key, hit, persist, value=None):
    """Count consecutive hits of one alarm; True when it is (still) active. value: its numbers for the printout
    (ALARM_STATS), kept from the latest check while active."""
    state["counts"][key] = state["counts"].get(key, 0) + 1 if hit else 0
    active = state["counts"][key] >= persist
    if active:
        state["active"].add(key)
    else:
        state["active"].discard(key)
    if active and value is not None:
        state["values"][key] = value
    return active


def check_train_alarms(state, row, router):
    """WASTE, CONFLICT, NOISE and BLOW_UP on one collect_log row (ALARM_DEFAULTS); sets the router's NOISE flags.
    With the gradient statistics off (router.grad_sample_every = 0) only BLOW_UP is checked: the others read them.
    Returns the alarms that just fired."""
    settings, before = state["settings"], set(state["active"])
    persist, measured = settings["persist"], router.grad_sample_every > 0
    window_start = row["step"] - router.noise_window
    if measured:
        _hold(state, ("WASTE", "all"), row["push_kept"] < settings["waste"], persist, row["push_kept"])
    for name in state["names"]:
        if measured:
            served = row[f"{name}/served"]
            _hold(state, ("CONFLICT", name), served < settings["conflict"], persist, served)
            # NOISE's stall: the gain now against the latest gain from before the window (only that one is kept,
            # with the gains inside it), measured in the fixed, unit-free reference R_k
            gains = state["gains"][name]
            gains.append((row["step"], row[f"{name}/gain"]))
            while len(gains) > 1 and gains[1][0] <= window_start:
                del gains[0]
            gain_step, gain_before = gains[0]
            stalled = (gain_step <= window_start
                       and row[f"{name}/gain"] - gain_before < settings["noise_gain"] * router.references[name])
            snr, snr_floor = row[f"{name}/snr"], row["snr_floor"]
            _hold(state, ("NOISE", name), snr < settings["noise_floor_x"] * snr_floor and stalled,
                  settings["noise_persist"], snr / max(snr_floor, 1e-30))
        loss_ratio = row[f"{name}/loss_ratio"]
        _hold(state, ("BLOW_UP", name), not math.isfinite(row[f"{name}/loss"]) or loss_ratio > settings["blow_up"], 1,
              loss_ratio)
    router.noise.copy_(torch.tensor([("NOISE", name) in state["active"] for name in state["names"]]))
    return sorted(state["active"] - before)


def check_val_alarms(state, val_row, progress):
    """NOT_LEARNING on one validation pass. progress = the share of the phase done; it does not fire
    before settings["warmup"]. Returns the alarms that just fired."""
    settings, before = state["settings"], set(state["active"])
    late = progress > settings["warmup"]
    for name in state["names"]:
        best = min(state["best_val_ratio"][name], val_row[f"{name}/loss_ratio"])
        state["best_val_ratio"][name] = best
        _hold(state, ("NOT_LEARNING", name), late and ("NOISE", name) not in state["active"]
              and best > settings["not_learning"], settings["persist"], best)
    return sorted(state["active"] - before)


def alarm_text(state, keys):
    """'NOISE system_flag (snr 1.3x floor), CONFLICT mcc (31% of its ask served)'"""
    def one(kind, name):
        value = state["values"].get((kind, name))
        return f"{kind} {name}" + ("" if value is None else f" ({ALARM_STATS[kind](value)})")
    return ", ".join(one(*key) for key in keys) or "none"


def alarm_counts(keys):
    """'CONFLICT x3, NOISE x1' for a set of alarm keys (kind, name): the compact form for the training printout;
    alarm_text gives the names and numbers."""
    counts = {}
    for kind, _ in sorted(keys):
        counts[kind] = counts.get(kind, 0) + 1
    return ", ".join(f"{kind} x{n}" for kind, n in counts.items()) or "none"
