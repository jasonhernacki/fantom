import math

import torch
import torch.nn.functional as F
from torch import nn

N_FOURIER = 4                                                    # log-T features: sin / cos at 4 frequencies
INIT_SCALE = 10.0                                                # a learned scale alpha = exp(log_scale) at init
MAX_LOG_SCALE = math.log(50.0)                                   # ... and its cap, 50


# The base every had is built on
class TargetHead(nn.Module):
    """transform, then one Linear to the head's width. transform = None ("linear") or fn(d_model) -> a module."""
    def __init__(self, d_model, d_out, transform=None):
        super().__init__()
        self.transform = None if transform is None else transform(d_model)
        self.linear = nn.Linear(d_model, d_out)

    def forward(self, states):
        return self.linear(states if self.transform is None else self.transform(states))


# adds a residual MLP when desired
class ResidualMLP(nn.Module):
    def __init__(self, d_model, d_hidden=64):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_hidden)
        self.w2 = nn.Linear(d_hidden, d_model)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, states):
        return states + self.w2(F.gelu(self.w1(states)))

TRANSFORMS = {"linear": None, "mlp": ResidualMLP}


#############
# Heads
#############

# Numerics
class GaussianHead(TargetHead):
    """(mean, raw log std), or (mean); train_log_std = log of the train std."""
    def __init__(self, d_model, train_std, transform=None, learned_sigma=False):
        super().__init__(d_model, 2 if learned_sigma else 1, transform)
        self.register_buffer("train_log_std", torch.tensor(math.log(train_std)))


# Cats, InfoNCE and Mixed cats
class QueryHead(TargetHead):
    """A query vector [d_model]
    horizon_bounds   (lo, hi) seconds when the target's T is drawn per row: the query gets a term for T, a Linear
                     over Fourier features of log T that starts at zero (the query starts horizon-blind)
    learned_scale    a learned scale for the scores, read with scale()"""
    def __init__(self, d_model, transform=None, horizon_bounds=None, learned_scale=False):
        super().__init__(d_model, d_model, transform)
        self.horizon_bounds = horizon_bounds
        self.horizon_proj = None
        if horizon_bounds is not None:
            self.horizon_proj = nn.Linear(2 * N_FOURIER, d_model, bias=False)
            nn.init.zeros_(self.horizon_proj.weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(INIT_SCALE))) if learned_scale else None

    def forward(self, states, log_t=None):
        q = super().forward(states)
        if self.horizon_proj is not None:
            # Fourier features [..., 2 N_FOURIER] of log T, normalised to [0, 1] over the (lo, hi) seconds
            lo, hi = math.log(self.horizon_bounds[0]), math.log(self.horizon_bounds[1])
            u = ((log_t.float() - lo) / max(hi - lo, 1e-6))[..., None]
            angle = u * math.pi * torch.arange(1, N_FOURIER + 1, device=log_t.device)
            features = torch.cat([angle.sin(), angle.cos()], dim=-1)
            q = q + self.horizon_proj(features.to(q.dtype))
        return q

    def scale(self):
        return self.log_scale.clamp(max=MAX_LOG_SCALE).exp()


class CandidateMLP(nn.Sequential):
    """input encoder head for latent loss candidates"""
    def __init__(self, d_model):
        super().__init__(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
