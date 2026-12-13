"""Summed input module: the row is the plain sum of its feature vectors (no MLP)."""
from torch import nn

from .common import per_field_sum


class SummedInput(nn.Module):
    """row = Dropout(LayerNorm(table_1[code_1] + ... + table_k[code_k] + num_proj(num))),
    inspired by how BERT sums its input embeddings.
    """
    def __init__(self, cat_names, num_names, d_model, layer_norm=True, dropout=0.0):
        super().__init__()
        self.cat_names, self.num_names = list(cat_names), list(num_names)
        self.num_proj = nn.Linear(len(self.num_names), d_model)
        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, cat_codes, num_values, tables, context=None):
        out = self.num_proj(num_values)                                   # [..., d_model]
        if self.cat_names:
            out = out + per_field_sum([tables[name] for name in self.cat_names], cat_codes)
        return self.dropout(self.norm(out))
