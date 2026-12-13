"""Learning-rate schedules: a multiplier of the base LR per optimizer step, picked by name from LR_SCHEDULES.

    rule(step, total_steps, warmup_steps, min_ratio) -> multiplier      step = optimizer steps taken so far, from 0

make_scheduler wraps a rule in torch's LambdaLR; the training loop calls scheduler.step() once per optimizer step.
The lr is set as a Python float, so there is no host sync.
"""
import math

import torch


def _constant(step, total_steps, warmup_steps, min_ratio):
    """The base LR throughout."""
    return 1.0


def _warmup_constant(step, total_steps, warmup_steps, min_ratio):
    """Linear warm-up over warmup_steps, then the base LR."""
    return min(1.0, (step + 1) / warmup_steps) if warmup_steps > 0 else 1.0


def _warmup_cosine(step, total_steps, warmup_steps, min_ratio):
    """Linear warm-up over warmup_steps, then cosine decay to min_ratio * LR at total_steps, held after."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


LR_SCHEDULES = {"constant": _constant, "warmup_constant": _warmup_constant, "warmup_cosine": _warmup_cosine}


def make_scheduler(optimizer, name, total_steps, warmup_steps=0, min_ratio=0.0):
    """torch LambdaLR over LR_SCHEDULES[name]; the param groups start at the step-0 multiplier."""
    rule = LR_SCHEDULES[name]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: rule(step, total_steps, warmup_steps, min_ratio))
