import torch
import torch.nn.functional as F

from ..layers import device_constant, take


def split_fold(tables, codes, fold=None):
    """2 lists of indices, saying if its folded (transformed at embedding level not row level) or not"""
    n_rows = codes[..., 0].numel() if tables else 0
    folded = [fold if fold is not None else table.num_embeddings < n_rows for table in tables]
    return ([f for f, is_folded in enumerate(folded) if is_folded],
            [f for f, is_folded in enumerate(folded) if not is_folded])


def table_starts(tables, fold_idx):
    """Row offset of each folded table when their rows are laid end to end."""
    starts = [0]
    for f in fold_idx[:-1]:
        starts.append(starts[-1] + tables[f].num_embeddings)
    return starts


def concat_linear(tables, codes, extra, weight, bias=None):
    """breaks the weight matrix into each inputs chunk to be summed in the end
     for folded hits the vocab tables with the calc, then indixes what it needs
     for non-folded it just hits it with its weight matrix(s)"""
    d = tables[0].embedding_dim if tables else 0
                          # the cats,            the numerics
    blocks = weight.split([d] * len(tables) + [weight.shape[1] - d * len(tables)], dim=1)
    out = F.linear(extra, blocks[-1], bias) # first block for the numerics
    fold_idx, plain_idx = split_fold(tables, codes) # locate the columns to fold
    if fold_idx:
        # matrix multiply against the Vocab of each table
        projected = torch.cat([tables[f].weight @ blocks[f].T for f in fold_idx]) # [sum V_f, d_out]
        # shift the codes to the concatenated table of vocabs
        rows = (take(codes, fold_idx, -1) + device_constant(table_starts(tables, fold_idx), 
                                                            codes.device)).reshape(-1, len(fold_idx))
        out = out + F.embedding_bag(rows, projected, mode="sum").view(out.shape).to(out.dtype)
    if plain_idx:
        looked_up = torch.cat([tables[f](codes[..., f]) for f in plain_idx], dim=-1)
        out = out + looked_up @ torch.cat([blocks[f] for f in plain_idx], dim=1).T
    return out


def size_groups(sizes):
    """Groups values if grouping and padding doesnt have more padding than real 
    output looks like [[0], [4, 2], [3, 1, 5, 6]], the embeddings indices across vocab sizes"""
    groups = []
    for f in sorted(range(len(sizes)), key=lambda f: sizes[f]):
        group = groups[-1] if groups else []
        padded_rows = sizes[f] * (len(group) + 1)           
        real_rows = sum(sizes[g] for g in group) + sizes[f]
        if group and padded_rows <= 2 * real_rows: # if padded sizes isnt double the real ones group it
            group.append(f)
        else:
            groups.append([f])
    return groups


def folded_rows(tables, fold_idx, transform):
    """for the embeddings to be folded, group them in like sizes, pad hte groups, 
    transform them and then concatenate the results, maintaining an index to look up a specific group"""
    to_be_folded = [tables[f] for f in fold_idx]
    flat_start_idxs = table_starts(tables, fold_idx)
    if transform is None:
        return torch.cat([table.weight for table in to_be_folded]), flat_start_idxs
    
    rows = [None] * len(to_be_folded)
    for group in size_groups([table.num_embeddings for table in to_be_folded]):
        longest = max(to_be_folded[g].num_embeddings for g in group)
        padded = torch.stack([F.pad(to_be_folded[g].weight, # padding is (left, right, up, down) so this is adding down
                                    (0, 0, 0, longest - to_be_folded[g].num_embeddings)) for g in group], dim=1)
        out = transform(padded, [fold_idx[g] for g in group])          # [longest, len(group), d_out]
        for position, g in enumerate(group):
            rows[g] = out[:to_be_folded[g].num_embeddings, position]          # drop the padding

    return torch.cat(rows), flat_start_idxs


def per_field_sum(tables, codes, transform=None, weights=None, fold=None):
    """find the embeddings to be split folded (ran on the vocab), and sum them all together
        - folded first creates padded groups of the vocab size embedding tables and transforms them,
            then 
        - non folded or plain just gets stacked, transformed and summed 
    """
    fold_idx, plain_idx = split_fold(tables, codes, fold)
    out = 0
    if fold_idx:
        #transform and concatenate
        stacked, starts = folded_rows(tables, fold_idx, transform)
        # project codes onto the concatenated transformed embeddings,       batch_size*seq_len x n_folded_cols
        rows = (take(codes, fold_idx, -1) + device_constant(starts, codes.device)).reshape(-1, len(fold_idx)) 
        # get the weights if there are 
        sample_weights = None if weights is None else take(weights, fold_idx, -1).reshape(-1, len(fold_idx)).to(stacked.dtype)
        out = F.embedding_bag(rows, stacked, per_sample_weights=sample_weights, mode="sum").view(*codes.shape[:-1], -1)
    if plain_idx:
        plain = torch.stack([tables[f](codes[..., f]) for f in plain_idx], dim=-2)
        plain = plain if transform is None else transform(plain, plain_idx)
        out = out + (plain.sum(dim=-2) if weights is None else (take(weights, plain_idx, -1)[..., None] * plain).sum(dim=-2))
    return out


def per_field(tables, codes, transform):
    """transform applied to every categorical's vector: codes [..., n_cat] -> [..., n_cat, d_out].
    transform(x [..., n_fields, d], fields) -> [..., n_fields, d_out] must depend only on (field, code): no dropout,
    no context, so running it on table rows gives the same numbers as on looked-up rows."""
    fold_idx, plain_idx = split_fold(tables, codes)
    outputs = [None] * len(tables)
    if fold_idx:                                                          # one lookup serves every folded table
        stacked, starts = folded_rows(tables, fold_idx, transform)
        looked_up = F.embedding(take(codes, fold_idx, -1) + device_constant(starts, codes.device), stacked)
        for position, f in enumerate(fold_idx):
            outputs[f] = looked_up[..., position, :]
    if plain_idx:
        plain = transform(torch.stack([tables[f](codes[..., f]) for f in plain_idx], dim=-2), plain_idx)
        for position, f in enumerate(plain_idx):
            outputs[f] = plain[..., position, :]
    return torch.stack(outputs, dim=-2)
