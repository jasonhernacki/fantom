"""Concatenated input module: concat the feature vectors, then an MLP"""
from torch import nn

from .common import concat_linear


class ConcatenatedInput(nn.Module):
    """row = (Linear -> GELU -> Dropout) x n_layers over
    concat(table_1[code_1], ..., table_k[code_k], num_proj(num)).
    """
    def __init__(self, cat_names, num_names, d_model, n_layers=3, dropout=0.0):
        super().__init__()
        self.cat_names, self.num_names = list(cat_names), list(num_names)
        self.num_proj = nn.Linear(len(self.num_names), d_model)
        layers = []
        for layer_idx in range(n_layers):
            in_width = d_model * (len(self.cat_names) + 1) if layer_idx == 0 else d_model   # first layer sees the concat
            layers += [nn.Linear(in_width, d_model), nn.GELU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, cat_codes, num_values, tables, context=None):
        cat_tables = [tables[name] for name in self.cat_names]
        first = self.mlp[0]
        hidden = concat_linear(cat_tables, cat_codes, self.num_proj(num_values), first.weight, first.bias)
        return self.mlp[1:](hidden)
