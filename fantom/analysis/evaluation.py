"""
Unvalidated Claude code
"""
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ..losses.kinds import batch_references, kind_of
from ..training.batching import prefetched

@torch.no_grad()
def evaluate(model, encode, make_batch, windows, batch_size, amp=False, label_targets=None,
             compute_loss=None, loss_inputs=None, seed=None, rows_on_device=1_000_000):
    """One pass over `windows` in order: each batch is built ahead on the CPU, encoded once, and gives the loss stats
    and the label probabilities from the same states.
    -> (target_stats {f"{name}/{stat}": value}, probabilities {name: P(class 1) per scored row, as numpy})
      make_batch(windows, rng) -> batch on the device. rng = np.random.default_rng(seed + the batch's first window),
          so every pass over the same windows draws the same negatives and horizons; None when seed is None
      encode(model, batch) -> states, under autocast when amp: the pass when there are no losses
      label_targets {name: head slot}: current-row categorical targets scored on every scored row, in
          scored_row_index(windows) order. The logits are fp32 outside autocast: ranking metrics are sensitive to
          bf16 ties
      compute_loss(model, batch, loss_inputs, details) -> (total, {name: loss}): the training forward
          pass; it puts its encoder states in details["states"], so the probabilities come from the same pass.
          None = no loss stats (target_stats is {})
      rows_on_device: the probabilities wait on the device and are copied to the CPU every rows_on_device rows"""
    label_targets = label_targets or {}
    names = [] if compute_loss is None else [*model["router"].names, *loss_inputs.get("monitors", ())]
    running_sums = {name: defaultdict(float) for name in names}
    waiting, on_cpu, n_waiting = {name: [] for name in label_targets}, {name: [] for name in label_targets}, 0

    def build(start):
        rng = None if seed is None else np.random.default_rng(seed + start)
        return make_batch(windows[start:start + batch_size], rng)

    for _, batch in prefetched(range(0, len(windows), batch_size), build):
        device_type = batch["valid_mask"].device.type
        if names:
            details = {}
            _, losses = compute_loss(model, batch, loss_inputs, details)
            states = details["states"]
        else:
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp):
                states = encode(model, batch)

        # the loss stats: every target's kind adds the batch's sums
        if names:
            targets, reference_global_stats = loss_inputs["targets"], loss_inputs["reference_global_stats"]
            references = batch_references(batch, names, targets, reference_global_stats)
            for name in names:
                kind_of(targets[name]).add_batch_sums(running_sums[name], losses[name], references[name], details[name],
                                                      batch, name, targets[name], reference_global_stats[name])

        # the label probabilities on the scored rows
        if label_targets:
            scored_states = states.flatten(0, 1).index_select(0, batch["rows"]["current"]).float()
            with torch.autocast(device_type=device_type, enabled=False):    # inside autocast .float() would not help
                for name, slot in label_targets.items():
                    logits = model[slot][name](scored_states) @ model["tables"][name].weight.float().T
                    waiting[name].append(torch.softmax(logits, -1)[:, 1].float())
            n_waiting += scored_states.shape[0]
            if n_waiting >= rows_on_device:
                for name in label_targets:
                    on_cpu[name].append(torch.cat(waiting[name]).cpu().numpy())
                    waiting[name] = []
                n_waiting = 0

    # the device sums (add_batch_sums) to floats in one transfer
    sums_on_device = [(name, key) for name in names for key, value in running_sums[name].items() if torch.is_tensor(value)]
    if sums_on_device:
        values = torch.stack([running_sums[name][key] for name, key in sums_on_device]).tolist()
        for (name, key), value in zip(sums_on_device, values):
            running_sums[name][key] = value
    target_stats = {}
    for name in names:
        row = kind_of(loss_inputs["targets"][name]).report_stats(running_sums[name], loss_inputs["targets"][name])
        target_stats |= {f"{name}/{key}": value for key, value in row.items()}
    probabilities = {}
    for name in label_targets:
        if waiting[name]:
            on_cpu[name].append(torch.cat(waiting[name]).cpu().numpy())
        probabilities[name] = np.concatenate(on_cpu[name]) if on_cpu[name] else np.zeros(0, dtype=np.float32)
    return target_stats, probabilities


def scored_row_index(windows):
    """Flat row indices of the windows' scored rows (windows: batching.cut_windows rows), in evaluate's order
    (windows in order, rows in order)."""
    # every window's scored row range, laid end to end
    starts, lengths = windows[:, 3], windows[:, 2] - windows[:, 3]
    # the subtraction tells us how many scored rows to skip 
    # and the repeat stretches it out for the arange
    return np.repeat(starts - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())


FRAUD_SLICE_ARRAYS = ("card_row_index", "prior_fraud")


def fraud_slices(card, fraud):
    """Generates columns for evaluation use
    Per row: card_row_index = its position in the card's history (0 = the card's first ever transaction), and
    prior_fraud = the card had a fraud row before this one"""
    first = np.r_[True, card[1:] != card[:-1]] # card change ind
    starts = np.flatnonzero(first) # card start indices
    start_of_row = starts[np.cumsum(first) - 1] # the start of each row repeated for the given card
    fraud = np.asarray(fraud) > 0
    before = np.cumsum(fraud, dtype=np.int64) - fraud # indicates if a fraud before occured
    # card_row_index (this nparange calc) just give a running arange reset every card ex [0, 1, 2, 0, 1, 0]
    return (np.arange(len(card)) - start_of_row).astype(np.int32), \
            (before - before[start_of_row]) > 0 # resets the cumsum to check current card for prior fraud


def fraud_slice_masks(split_data, rows, y_true, cold_start_rows):
    """Row masks of the fraud PR-AUC slices for scored rows `rows` (scored_row_index) with labels y_true; {} when
    preprocessing wrote no fraud slices.
      first fraud   non-fraud rows plus each card's first fraud
      subsequent    non-fraud rows plus fraud after an earlier one
      cold start    the card's first cold_start_rows rows"""
    if "prior_fraud" not in split_data:
        return {}
    prior, negative = split_data["prior_fraud"][rows], y_true == 0
    return {"first fraud": negative | ~prior, "subsequent": negative | prior,
            "cold start": split_data["card_row_index"][rows] < cold_start_rows}

LABEL_METRICS = ("pr_auc", "roc_auc", "first_fraud_pr_auc")


def label_metrics(y_true, y_score, slices=None):
    """PR-AUC (average precision) and ROC-AUC of one split's scores, plus first_fraud_pr_auc when `slices` holds a
    "first fraud" mask with a positive."""
    out = {"pr_auc": average_precision_score(y_true, y_score), "roc_auc": roc_auc_score(y_true, y_score)}
    first = (slices or {}).get("first fraud")
    if first is not None and y_true[first].sum() > 0:
        out["first_fraud_pr_auc"] = average_precision_score(y_true[first], y_score[first])
    return out


def slice_table_rows(y_true, y_score, slices):
    """{slice: {pr_auc, positives, rows, rate}} for "all" and every slice with at least one positive."""
    out = {}
    for name, keep in ({"all": np.ones_like(y_true, dtype=bool)} | slices).items():
        if y_true[keep].sum() > 0:
            out[name] = {"pr_auc": average_precision_score(y_true[keep], y_score[keep]), "positives": int(y_true[keep].sum()),
                         "rows": int(keep.sum()), "rate": float(y_true[keep].mean())}
    return out
