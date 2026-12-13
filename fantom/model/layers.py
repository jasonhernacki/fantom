"""Building blocks shared across layers: the embedding tables, per-variable (stacked) linears and the GRN."""
import math

import torch
import torch.nn.functional as F
from torch import nn


_DEVICE_CONSTANTS = {}


def device_constant(values, device):
    """Avoiding host syncing issues between GPU and CPU usage, 
    this is simply value storage so its not reinstantiated if exists. 
    this could indirecly blow up memory if not handled correctly"""
    key = (tuple(values), str(device))
    if key not in _DEVICE_CONSTANTS:
        _DEVICE_CONSTANTS[key] = torch.tensor(values, dtype=torch.long, device=device)
    return _DEVICE_CONSTANTS[key]


def take(x, index, dim):
    """Gets the chunks of the weight matrices, either narrow which follows pytorchs view logic or
        given gaps in folding dynamic indexes w/ index select"""
    if not index or list(index) == list(range(index[0], index[0] + len(index))):
        return x.narrow(dim, index[0] if index else 0, len(index))
    return x.index_select(dim, device_constant(index, x.device))


def make_tables(names, vocab_size, d_model):
    """model["tables"]: name -> nn.Embedding(vocab_size[name], d_model) for every categorical, in one ModuleDict.
    The only place tables are created or initialised. They double as output projections, so they start at
    std d_model**-0.5, which gives logits of order 1."""
    assert len(names) == len(set(names)), f"duplicate table names: {sorted(n for n in set(names) if names.count(n) > 1)}"
    tables = nn.ModuleDict({name: nn.Embedding(vocab_size[name], d_model) for name in names})
    for table in tables.values():
        nn.init.normal_(table.weight, std=d_model ** -0.5) # Given its use in dot product loss's, 
                                                        # not 100% optimal given how the output head 
                                                        # does its initialization but good enough
    return tables


class StackedLinear(nn.Module):
    """One independent Linear per variable in a single einsum: x [..., n_vars, d_in] -> [..., n_vars, d_out].
    fields: a subset of the variables (only their weights are used)."""
    def __init__(self, n_vars, d_in, d_out, bias=True):
        super().__init__()
        bound = 1 / math.sqrt(d_in)                                       # same init as nn.Linear
        self.weight = nn.Parameter(torch.empty(n_vars, d_in, d_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_vars, d_out).uniform_(-bound, bound)) if bias else None

    def forward(self, x, fields=None):
        weight = self.weight if fields is None else take(self.weight, fields, 0)
        out = torch.einsum("...vi,vio->...vo", x, weight)
        if self.bias is not None:
            out = out + (self.bias if fields is None else take(self.bias, fields, 0))
        return out


class StackedLayerNorm(nn.Module):
    """LayerNorm over the last dim with its own gain and bias per variable: x [..., n_vars, d]."""
    def __init__(self, n_vars, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_vars, d))
        self.bias = nn.Parameter(torch.zeros(n_vars, d))

    def forward(self, x, fields=None):
        weight, bias = (self.weight, self.bias) if fields is None else (take(self.weight, fields, 0), take(self.bias, fields, 0))
        return F.layer_norm(x, x.shape[-1:]) * weight + bias


def _apply(layer, x, fields):
    """Call a layer, a stacked one on its variable subset when fields is given."""
    return layer(x) if fields is None else layer(x, fields)


class GRN(nn.Module):
    """Gated Residual Network (TFT, Lim et al. 2021, Eq. 2-5):
        out = LayerNorm(skip(a) + GLU(dropout(W1 ELU(W2 a + W3 c))))      GLU(g) = sigmoid(W4 g) * (W5 g)
    c is an optional context. skip is the identity when d_in == d_out, else a linear projection.
    n_vars: one independent GRN per variable, applied together on [..., n_vars, d_in] (TFT Eq. 7); takes no context."""
    def __init__(self, d_in, d_hidden, d_out, d_context=None, dropout=0.0, n_vars=None):
        super().__init__()
        linear = nn.Linear if n_vars is None else (lambda d_in, d_out: StackedLinear(n_vars, d_in, d_out))
        self.w2 = linear(d_in, d_hidden)
        self.w3 = None if d_context is None else nn.Linear(d_context, d_hidden, bias=False)
        self.w1 = linear(d_hidden, d_hidden)
        self.gate = linear(d_hidden, 2 * d_out)                           # W4 and W5 in one matmul
        self.skip = None if d_in == d_out else linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out) if n_vars is None else StackedLayerNorm(n_vars, d_out)
        self.dropout = nn.Dropout(dropout)
        assert n_vars is None or d_context is None, "per-variable GRNs take no context"

    def forward(self, a, context=None, fields=None):
        skip = a if self.skip is None else _apply(self.skip, a, fields)
        return self.finish(_apply(self.w2, a, fields), skip, context, fields)

    def finish(self, w2_a, skip, context=None, fields=None):
        """The GRN after W2 a and skip(a), for callers that compute those two from a folded lookup (TFT selection)."""
        hidden = w2_a if context is None or self.w3 is None else w2_a + self.w3(context)
        eta1 = _apply(self.w1, F.elu(hidden), fields)
        value, gate = _apply(self.gate, self.dropout(eta1), fields).chunk(2, dim=-1)
        return _apply(self.norm, skip + torch.sigmoid(gate) * value, fields)
