import numpy as np

# the preprocessing arrays each loss family needs; training checks its selection against meta["prepared_losses"]

FAMILY_ARRAYS = {
    "velocity": ("txn_time", "velocity_count", "velocity_amount"),
    "latent_next": ("txn_time",), 
    "latent_future": ("txn_time",), 
    "future_mix": ("txn_time",)
                 }
COUNT_SATURATION = np.iinfo(np.uint16).max # max size of a uint16, 65k


def future_velocity(card, time, amount, split_end, horizons):
    """For every transaction horizon combination this calculates how many transactions after it in a given horizon
    and the dollar amount in the given horizon range.
    Each card's transactions are in seconds and projected to their own unique range via the key. boundary searched for the
    index that bounds the rows in the current horizon.
    This is coded for speed and to be able to inject production time delays later on if needed for past representations,
    a rolling window sql calc would need to consider such a delay as well"""
    card = card.astype(np.int64)
    time_since_start = time - int(time.min())  # set baseline 0
    t_max = int(time_since_start.max())
    stride = t_max + 1

    assert (int(card.max()) + 1) * stride < 2 ** 62, "card x time key overflows int64: code needs rework"

    # per row time since start projected into its own range for each card: [card * stride, card * stride + t_max]
    key = card * stride + time_since_start

    def boundary(t_bound, side):
        """Position of the card's first row at or after t_bound ("left"), or one past its last row at or before ("right")."""
        return np.searchsorted(key, card * stride + np.clip(t_bound, 0, t_max), side)

    amount_before = np.r_[0.0, np.cumsum(amount, dtype=np.float64)]
    row = np.arange(len(time))
    count = np.empty((len(time), len(horizons)), dtype=np.uint16)
    total = np.empty((len(time), len(horizons)), dtype=np.float16)

    for h, horizon_length in enumerate(horizons):
        #min is dont run into the next split
        stop = boundary(np.minimum(time_since_start + horizon_length, split_end - int(time.min()) - 1), "right") 
        n = stop - row - 1  # Upper boundary row for time window - Current row's index (arange: index + 1) - current row (1)
        amt = amount_before[stop] - amount_before[row + 1]

        count[:, h] = np.minimum(n, COUNT_SATURATION)
        total[:, h] = np.log1p(np.maximum(amt, 0))
    return count, total


#   dict(rule="step", k=1)                the next row (latent_next)
#   dict(rule="window", T=..., K=...)     every row within T seconds after this one, up to K rows. Each row's T is
#                                         fixed, or drawn per row (HORIZON_SAMPLERS)
# a window's T: a fixed number of seconds, or one loguniform draw per row
HORIZON_SAMPLERS = {"fixed": lambda spec, n, rng: np.full(n, float(spec[1])),
                    "loguniform": lambda spec, n, rng: np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]), n))}


# determines if the horizon is a range or a set value
def horizon_bounds(horizon):
    value = horizon.get("T")
    if isinstance(value, tuple) and value[0] == "loguniform":
        return float(value[1]), float(value[2])
    return None


def max_offset(horizon, own=0):
    """How many rows past a row a rule can reach, plus `own` extra rows: the max_look_ahead it needs on the ext.
    Stops on a rule that is not built."""
    if horizon["rule"] == "step" and horizon["k"] == 1:
        return 1 + own
    if horizon["rule"] == "window":
        return horizon["K"] + own
    raise NotImplementedError(f"horizon {horizon} is not built. The built rules: dict(rule='step', k=1) (the next row) "
                              f"and dict(rule='window', T=..., K=...)")


# ---- the batch side
def scored_row_starts(sequences):
    #Ex. three sequences with 5, 0 and 4 scored rows: [0, 5, 5, 9].
    #  sequences   [n_seq, 4] rows of (card, first_row, end_row, first_scored_row)
    return np.concatenate([[0], np.cumsum(sequences[:, 2] - sequences[:, 3])])


def _gather(array, source):
    """array[source], with -1 entries giving zeros."""
    out = array[np.maximum(source, 0)]
    out[source < 0] = 0
    return out


def count_bin(count, n_bins):
    """log2 bins of a count: 0, 1, 2-3, 4-7, ... with everything >= 2^(n_bins - 2) in the last bin.
    Ex. n_bins = 5: the counts 0, 1, 3, 4, 7, 8, 100 go to the bins 0, 1, 2, 3, 3, 4, 4."""
    count = np.asarray(count, dtype=np.int64)
    bin_if_positive = np.floor(np.log2(np.maximum(count, 1))).astype(np.int64) + 1        # 1 -> 1, 2-3 -> 2, 4-7 -> 3
    return np.where(count == 0, 0, np.minimum(bin_if_positive, n_bins - 1))


def velocity_batch(split_data, windows, rows, padded_len, targets, names, split_end, rng, train, settings,
                   horizon_override=None):

    seq, step = np.divmod(rows["current"], padded_len)  # recreate the current is scorable table row and col indexs
    data_idx = windows[seq, 1] + step                           # converting windows to set of scorable indices
    row_time = split_data["txn_time"][data_idx]
    out = {"targets": {}}
    for name in names:
        spec = targets[name]
        observed = row_time[:, None] + np.asarray(spec["horizons"])[None] < split_end  # if the horizon is visible history, [n_current, H]
        use = observed.any(1)
        query = np.flatnonzero(use)
        stored_rows = data_idx[query]

        array_name, columns = spec["source"][0], spec["columns"] # velocity data names and row_idx from preprocessing
        stored = split_data[array_name][stored_rows][:, columns] # get the raw data itself
        if spec["stat"] == "count":
            value = count_bin(stored, spec["n_bins"])
        else:
            value = (stored / settings["amount_top"][name][None, :]).astype(np.float32)

        entry = {"observed_mask": observed[query], # indicator for if its valid for loss use (within time)
                 "query": query, # indicator for rows with any usable values, otherwise no data is gathered 
                 "value": value}
        out["targets"][name] = entry
    return out


def ext_batch(split_data, windows, rows, padded_len, targets, names, 
              split_end, #time the split ends in seconds
              rng, train, settings,
              horizon_override=None):
 
    max_look_ahead = settings["max_look_ahead"]
    max_len = padded_len + max_look_ahead
    next_seq, next_step = rows["next_seq"], rows["next_step"] # the rows and cols of the next txn scorable mask
    n_next = len(next_seq)
    kind = {name: targets[name]["kind"] for name in names}
    out = {"targets": {}}


    sequence, first_rows, end_rows = windows[:, 0], windows[:, 1], windows[:, 2] #batches start and end
    card, sequence_end = split_data["sequences"][sequence, 0], split_data["sequences"][sequence, 2] # the cards id and true end
    new_len = np.minimum(end_rows + max_look_ahead, sequence_end) - first_rows # new lengths
    position = np.arange(max_len)[None, :]
    source_indices = np.where(position < new_len[:, None], first_rows[:, None] + position, -1) #-1 forward padded for smaller horizons
    cats, txn_time = _gather(split_data["dyn_cat"], source_indices), _gather(split_data["txn_time"], source_indices)

    # Get the negative samples
    if "latent_nce" in kind.values():
        out["ext"] = {"dyn_cat": cats.astype(np.int64), "dyn_num": _gather(split_data["dyn_num"], source_indices)}

        starts = split_data["scored_row_starts"] #cumsum of scored rows
        n_other = settings["other_card_negative_rows"]                     # get negatives count
        draw = rng.integers(0, starts[-1], n_other)                        
        other_sequence = np.searchsorted(starts, draw, "right") - 1        # the sequence that owns the negative
        other_row = split_data["sequences"][other_sequence, 3] + (draw - starts[other_sequence])   # idx from start + where in searchsorted it calls
        other_card = split_data["sequences"][other_sequence, 0] # static data is easy, no hunt just cardid 
        out["other_cards"] = {"dyn_cat": split_data["dyn_cat"][other_row].astype(np.int64),
                       "dyn_num": split_data["dyn_num"][other_row], "card": other_card} # other cards for negative sampling

        sorted_card = np.sort(other_card)
        # # of times a window card belong to a other_card/negative card
        own_card_draws = np.searchsorted(sorted_card, card, "right") - np.searchsorted(sorted_card, card, "left")
        n_other_valid = n_other - own_card_draws[next_seq] # available n_negatives for a given row


    caps = settings["query_rows"] if train else {} # downsampled counts allowed in family
    row_cap = {name: caps.get(kind[name], 0) for name in names} # get the caps at a colname level
    priority = rng.random(n_next) if any(row_cap.values()) else None #rng 0-1 for each row
    groups = {} # (horizon, row cap) -> the targets that share them
    for name in names:
        groups.setdefault((repr(targets[name]["horizon"]), row_cap[name]), []).append(name)
    # Loop through each horizon type with row_cap info(max allowed samples)
    for (_, query_cap), group in groups.items():
        horizon = targets[group[0]]["horizon"]
        rule, max_positives = horizon["rule"], max_offset(horizon) 

        if rule == "step":
            horizon_seconds = np.zeros(n_next)
        elif horizon_override is not None:
            horizon_seconds = np.full(n_next, float(horizon_override)) # for eval
        else:
            sampler = horizon["T"] if isinstance(horizon["T"], tuple) else ("fixed", horizon["T"])
            horizon_seconds = HORIZON_SAMPLERS[sampler[0]](sampler, n_next, rng) # draw a horizon from the sampler

        #Observed is a mask that shows if there is work to do for this row or if its ignored
        if rule == "step":
            observed = np.ones(n_next, dtype=bool) # creation of next_seq/step making this not have a 0 case
        else:
            now = txn_time[next_seq, next_step] # get the times for the values that have future trainable losses
            horizon_inside_split = now + horizon_seconds < split_end # make sure its future window is within the split
            next_row_within_horizon = txn_time[next_seq, next_step + 1] - now <= horizon_seconds  # at least one positive
            observed = horizon_inside_split & next_row_within_horizon

        # Downsamples the observed rows
        query = np.flatnonzero(observed) 
        if query_cap and len(query) > query_cap: # downsample
            # argpart gets the query_cap (ex. 5) smallest values in the rngs indices. only partially sorting the list
            # then gets the downsampled query from that and resorts the remaining.
            query = np.sort(query[np.argpartition(priority[query], query_cap)[:query_cap]])
        seq, step = next_seq[query], next_step[query]         # remake the next_ matrix downsampled

        # time to get the positives
        after = step[:, None] + np.arange(1, max_positives + 1) # every trainable row gets length max_positives, its future rows idxs (step)
        if rule == "step":
            n_pos = np.ones(len(query), dtype=np.int64)
        else:
            # time since each future and initial row of interest
            gap = txn_time[seq[:, None], np.minimum(after, max_len - 1)] - txn_time[seq, step][:, None]
            # future row is within new length allowed (card ran out of future history) and gap is not too far in future
            n_pos = ((after < new_len[seq, None]) & (gap <= horizon_seconds[query, None])).sum(1) 
        is_pos = np.arange(max_positives)[None, :] < n_pos[:, None]
        # so each row sums to one regardless of future rows available
        pos_weight = (is_pos / np.maximum(n_pos[:, None], 1)).astype(np.float32) 

        # get the col name and data source idx
        mix_columns = sorted({targets[name]["source"][1] for name in group if kind[name] == "future_mix"})

        # get mix cols future cat data
        if mix_columns:

            flat = seq[:, None] * max_len + after #flatten the seq, step matrix thats been stretched via after
            planes = cats.transpose(2, 0, 1)[mix_columns].reshape(len(mix_columns), -1)  # flatten cats (n_cat_fields, batch * seq_len)
            #get all the cats values that are in flat (each rows futures till max_positives) 
            # that are also is_pos (not too far in future) based on the dowsnampled seq, len
            # is_pos makes invalides 0 which is also missing so there's overlap that pos_weights accounts for
            mix_cats = {column: planes[idx][flat].astype(np.int64) * is_pos for idx, column in enumerate(mix_columns)}

        log_T = np.log(np.maximum(horizon_seconds[query], 1.0)).astype(np.float32)
        for name in group:
            spec = targets[name]
            entry = {"query": query, #valid usable rows from the next_ matrix
                     "log_T": log_T} # time window for every row
            if kind[name] == "future_mix":
                values = mix_cats[spec["source"][1]]
                entry |= {"values": values, 
                          "weights": pos_weight}
            elif kind[name] == "latent_nce":
                own = spec["own"]
                offset = np.arange(1, max_positives + own + 1)[None, :]
                exists = step[:, None] + offset < new_len[seq, None]
                candidate_mask = exists & (offset <= n_pos[:, None] + own) # everything used by the loss
                band_weight = np.zeros((len(seq), max_positives + own), dtype=np.float32)
                band_weight[:, :max_positives] = pos_weight
                entry |= {"seq": seq, # The filtered down version of next_seq
                          "step": step, # same but next_step
                          "candidate_mask": candidate_mask, # mask for everything usable by the loss
                          "weight": band_weight, # weights assigned to positive samples
                          "n_other_valid": n_other_valid[query], 
                          "card": card[seq]}
            else:
                raise NotImplementedError(f"ext_batch builds no entry for loss kind {kind[name]!r} (target "
                                          f"{name!r}): add its branch here")
            out["targets"][name] = entry
    return out
