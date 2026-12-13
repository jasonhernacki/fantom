import numpy as np
import torch

from ..losses.kinds import kind_of, loss_view
from ..losses.kinds.base import source_column


def scored_rows(target_mask, chunk=16384):
    seq_len = target_mask.shape[1]
    next_mask = np.zeros_like(target_mask)
    next_mask[:, :-1] = target_mask[:, 1:]
    union_mask = (target_mask | next_mask).reshape(-1)
    position = np.cumsum(union_mask) - 1  # runnint total of loss states to be had
    current, next_rows, n_union = np.flatnonzero(target_mask), np.flatnonzero(next_mask), int(union_mask.sum())
    next_seq, next_step = np.divmod(next_rows, seq_len) # gives the rows (seq/card) and cols (step/txn) of the next mask
    current_in_union, next_in_union = position[current], position[next_rows] # of those loss states, which are being used
    starts = np.arange(0, n_union + chunk, chunk).clip(max=n_union)                       # 0, chunk, ..., n_union
    bounds = [np.searchsorted(positions, starts) for positions in (current_in_union, next_in_union)] # # of idx's smaller than starts bound
    chunks = tuple((int(starts[i]), int(starts[i + 1]), int(bounds[0][i]), int(bounds[0][i + 1]), int(bounds[1][i]),
                    int(bounds[1][i + 1])) for i in range(len(starts) - 1))
    return {"current": current, # current row is scored indices
            "next": next_rows, # if the next row is scorable indices
            "next_seq": next_seq, # the sequence of the next scorable row
            "next_step": next_step, # the step/txn of the next scorable row (grid style so within a seequence)
            "next_grid": next_seq * (seq_len - 1) + next_step, # for infoNCE, next_mask T/1 values layed out
            "current_in_union": current_in_union, # Gives the loss state positions of each current looking loss
            "next_in_union": next_in_union, # Gives the loss state positions of each future looking loss
            "chunks": chunks} # union is a chunk (union_lo, union_hi, current_lo, current_hi, next_lo, next_hi)
                              # this is for the router to see which loss are hitting at a certain point and calculate any conflicts


def batch_targets(padded, rows, targets):
    values = {}
    for name, spec in targets.items():
        kind = kind_of(spec)
        
        if kind.batch_builder is not None:
            continue

        column_values = source_column(padded, spec["source"])                                # [B, L]
        if loss_view(spec) == "grid":
            values[name] = column_values[:, 1:].astype(kind.value_dtype)
            continue
        flat_rows = rows["current"] if spec["rows"] == "current" else rows["next"] + 1      # next txn = the row after
        values[name] = column_values.reshape(-1)[flat_rows].astype(kind.value_dtype)

    return values


def builder_targets(split_data, windows, rows, padded_len, targets, split_end, rng, train, settings,
                    horizon_override=None):
    """For more difficult losses that build their own targets and needed data"""
    needs_building = {}
    for name, spec in targets.items():
        builder = kind_of(spec).batch_builder
        if builder is not None:
            needs_building.setdefault(builder, []).append(name)

    out = {"targets": {}}
    for builder, builder_names in needs_building.items():
        built = builder(split_data, windows, rows, padded_len, targets, builder_names, split_end, rng, train, settings,
                        horizon_override)
        out["targets"] |= built.pop("targets")
        out |= built                                          # the batch-level keys ("ext", "other_cards")
    return out


def as_tensors(tree):
    """numpy leaves of a nested dict as tensors; any other leaf is kept as it is."""
    return {key: as_tensors(value) if isinstance(value, dict)
            else torch.from_numpy(np.ascontiguousarray(value)) if isinstance(value, np.ndarray) else value
            for key, value in tree.items()}


_COPY_STREAMS = {}                                           # one side copy stream per device


def to_device(tree, device):
    """The batch dict on the device. All tensor leaves are packed into one pinned buffer per dtype and sent in one
    copy each, on a side stream so the transfer overlaps the GPU's current step; leaves that share storage (the mix
    targets' query rows and weights) are sent once and come back as one device
    view. Each leaf is a view of its dtype's buffer at a 64-byte-aligned offset. Nothing mutates a batch tensor in
    place, so the shared views are safe."""
    if device.type != "cuda":
        return tree
    flat = []                                                # every tensor leaf, in traversal order

    def collect(node):
        for value in node.values():
            if isinstance(value, dict):
                collect(value)
            elif torch.is_tensor(value):
                flat.append(value)
    collect(tree)
    first_of, source, groups = {}, [], {}                    # leaf -> the first leaf with its storage
    for i, value in enumerate(flat):
        same = (value.data_ptr(), value.dtype, tuple(value.shape), value.stride())
        if same not in first_of:
            first_of[same] = i
            groups.setdefault(value.dtype, []).append(i)
        source.append(first_of[same])
    placed = {}
    copy_stream = _COPY_STREAMS.setdefault(device, torch.cuda.Stream(device))
    for dtype, members in groups.items():
        align = max(1, 64 // flat[members[0]].element_size())
        offsets, total = [], 0
        for i in members:
            offsets.append(total)
            total += -(-flat[i].numel() // align) * align
        host = torch.empty(total, dtype=dtype, pin_memory=True)
        for i, offset in zip(members, offsets):
            host[offset:offset + flat[i].numel()].view(flat[i].shape).copy_(flat[i])
        with torch.cuda.stream(copy_stream):
            on_device = host.to(device, non_blocking=True)
        on_device.record_stream(torch.cuda.current_stream(device))   # used on the compute stream
        for i, offset in zip(members, offsets):
            placed[i] = on_device[offset:offset + flat[i].numel()].view(flat[i].shape)
    torch.cuda.current_stream(device).wait_stream(copy_stream)
    position = iter(source)

    def rebuild(node):
        return {key: rebuild(value) if isinstance(value, dict) else placed[next(position)] if torch.is_tensor(value)
                else value for key, value in node.items()}
    on_device_tree = rebuild(tree)
    del collect, rebuild
    return on_device_tree


def make_batch(split_data, windows, *, row_arrays, targets, special, device, builder_settings=None,
               split_end=None, train=False, rng=None, unk_rate=0.0, unk_generator=None, horizon_override=None):

    sequence_id, seq_starts, seq_ends, first_scored = windows.T
    cards = split_data["sequences"][sequence_id, 0]
    lengths = seq_ends - seq_starts
    batch_size, padded_len = len(windows), int(lengths.max())

    # add the statics
    batch = {"static_cat": torch.from_numpy(split_data["static_cat"][cards].astype(np.int64)),
             "static_num": torch.from_numpy(split_data["static_num"][cards])}

    # add the dynamic rows padded
    padded = {}
    for name in row_arrays:
        feat_vector = split_data[name]
        padded[name] = np.zeros((batch_size, padded_len, *feat_vector.shape[1:]), dtype=feat_vector.dtype)
        for seq in range(batch_size):
            padded[name][seq, :lengths[seq]] = feat_vector[seq_starts[seq]:seq_ends[seq]]
    batch["dyn_num"] = torch.from_numpy(padded["dyn_num"])
    dyn_cat = torch.from_numpy(padded["dyn_cat"]).long()

    # masks for not padded and scored
    position = np.arange(padded_len)[None, :]
    valid_mask = position < lengths[:, None]
    target_mask = valid_mask & (position >= (first_scored - seq_starts)[:, None])
    batch["valid_mask"] = torch.from_numpy(valid_mask)

    if unk_rate > 0:
        unk_index, n_special = special["unk"], special["n_special"]
        assert unk_generator is not None, "unk_rate > 0 needs its own unk_generator (torch.Generator)"
        to_unk = (torch.rand(batch["static_cat"].shape, generator=unk_generator) < unk_rate) & (batch["static_cat"] >= n_special)
        batch["static_cat"] = batch["static_cat"].masked_fill(to_unk, unk_index)
        to_unk = (torch.rand(dyn_cat.shape, generator=unk_generator) < unk_rate) & (dyn_cat >= n_special)
        dyn_cat = dyn_cat.masked_fill(to_unk, unk_index)
    batch["dyn_cat_in"] = dyn_cat

    rows = scored_rows(target_mask) # get target/loss masking information
    batch["rows"] = as_tensors(rows)
    batch["targets"] = as_tensors(batch_targets(padded, rows, targets))

    built = builder_targets(split_data, windows, rows, padded_len, targets, split_end, rng, train, builder_settings,
                            horizon_override)
    if built["targets"]:
        batch["targets"] |= as_tensors(built.pop("targets"))
        batch |= as_tensors(built)

    # the infonce negatives, drawn after the builders' draws
    batch["negatives"] = as_tensors({name: rng.integers(spec["vocab_size"], size=spec["num_negatives"])
                                     for name, spec in targets.items() if spec["kind"] == "infonce"})
    return to_device(batch, device)


def cut_windows(sequences, max_len, rng=None, max_per_sequence=None):
    """Cut every sequence into windows the model can read: at most max_len rows each.

    Assume we have 3 sequences [0, 0, 10, 0], [1, 10, 30, 15], [2, 30, 36, 34]. with max_len 4
        - Score values length: [10, 15, 2] (scored_length)
        - Assuming rng none first windows are normal starting lengths [4, 4, 2], 
            rng changes the length of the first window shifting everything for training purposes
        - Score len - first window len gives us [6, 11, 0]
        - total window counts are then [3, 4, 1]

        For efficiency instead of per card we will be making a stretched vector
        - starting with getting
            - starting positions if the window counts were stretched out into a long vector [0, 3, 7] (seq_window_start_stretch)
            - then stretching that out fully [0, 0, 0, 1, 1, 1, 1, 2] (sequence) this becomes our indexer.
                this gives us the length we need to make the final n_sequences table
        - this also lets us calculate a restarting count for each sequence [0, 1, 2, 0, 1, 2, 3, 0] (place)

        With that we can calculate:
        - the row each sequence will end at, sequence tells us what sequence we're working on. we can take that,
            the starting idx for this sequence, add first_window_length expanded out for each window in each sequence
            and adding its relative index (place)*seq_length(max_len) which gives us the starting spot and the scaler to shift it
            creating (end_row)
        - to get the first scored row, end row already shifted us to the scored rows. so except for the start of each sequence the
            start is the end of the prior. for the start of each new sequence its the start of the scored values.
            seq_window_start_stretch tracks the start and seq_first_scored gives us that sequence start. so rolling the end_row and 
            replacing the starts gives us first_scored_row [ 0,  4,  8, 15, 19, 23, 27, 34]
        - the first row is either the max length or seq_first_row the original starter if its shorter than full history here

        After that we simply shuffle the keys within with lexsort if desired to pick max_per_sequence sequences then sort them
        by sequence length

      sequences          [n_seq, 4] rows of (card, first_row, end_row, first_scored_row), as preprocessing writes them
      rng                None, or a numpy Generator: it moves the brackets (above), picks for max_per_sequence and
                         shuffles the windows of equal length
      max_per_sequence   keep at most this many windows per sequence, picked at random (needs rng). None keeps all.
                         Without it a card with 100x the rows gets 100x the windows.
    Returns [n_windows, 4] rows of (sequence, first_row, end_row, first_scored_row), shortest window first:
    sequence = the row of `sequences` it was cut from, first_row:end_row = the rows it reads,
    first_scored_row:end_row = the rows it scores."""
    assert max_per_sequence is None or rng is not None, "max_per_sequence picks at random: pass rng"
    seq_first_row, seq_end_row, seq_first_scored = sequences[:, 1], sequences[:, 2], sequences[:, 3]
    scored_length = seq_end_row - seq_first_scored

    first_window_len = np.minimum(scored_length, max_len)
    if rng is not None:
        needs_cutting = scored_length > max_len
        first_window_len[needs_cutting] = rng.integers(1, max_len + 1, int(needs_cutting.sum()))
    remaining_length = scored_length - first_window_len              # scored rows left for the windows after the first
    n_windows = 1 + (remaining_length + max_len - 1) // max_len      # the first + remaining_length / max_len, rounded up
                                                                     # (max_len - 1 makes it round up)

    seq_window_start_stretch = np.cumsum(n_windows) - n_windows
    sequence = np.repeat(np.arange(len(sequences)), n_windows)
    place = np.arange(len(sequence)) - seq_window_start_stretch[sequence]

    end_row = np.minimum((seq_first_scored + first_window_len)[sequence] + place * max_len, seq_end_row[sequence])
    first_scored_row = np.roll(end_row, 1)                            # where the window before it ended
    first_scored_row[seq_window_start_stretch] = seq_first_scored

    first_row = np.maximum(end_row - max_len, seq_first_row[sequence])
    windows = np.stack([sequence, first_row, end_row, first_scored_row], 1)

    if max_per_sequence is not None:
        random_order = np.lexsort((rng.random(len(sequence)), sequence))
        kept = random_order[place < max_per_sequence]
        windows = windows[np.sort(kept)]                              # back in the order they were cut

    if rng is not None:
        windows = windows[rng.permutation(len(windows))]              # equal lengths get new neighbours on every call
    n_rows = windows[:, 2] - windows[:, 1]
    return windows[np.argsort(n_rows, kind="stable")]                 # shortest first, equal lengths in the order above


def fixed_windows(n_seq, n_windows, seed):
    return np.sort(np.random.default_rng(seed).choice(n_seq, size=min(n_windows, n_seq), replace=False))


def prefetched(items, build, depth=2):
    """Not reviewed"""
    import queue
    import threading
    slots, stop = queue.Queue(maxsize=depth), threading.Event()

    def work():
        try:
            for item in items:
                if stop.is_set():
                    return
                slots.put((item, build(item)))
        except BaseException as error:                       # re-raised in the consuming loop
            slots.put(error)
        slots.put(None)
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        while (got := slots.get()) is not None:
            if isinstance(got, BaseException):
                raise got
            yield got
    finally:
        stop.set()
        while worker.is_alive():                             # unblock a worker waiting on a full queue
            try:
                slots.get_nowait()
            except queue.Empty:
                worker.join(0.01)


def epoch_batches(n_seq, rng, batch_size, bucket=True, bucket_pool=2):
    """The training batches (sorted window indices) for one epoch of n_seq windows."""
    if not bucket:                                            # random batches, each padded to its longest window
        order = rng.permutation(n_seq)
        return [np.sort(order[start:start + batch_size]) for start in range(0, n_seq, batch_size)]

    # How many neighboring batches to be shuffled together in a 'pool'
    pool = batch_size * bucket_pool
    order = np.concatenate([start + rng.permutation(min(pool, n_seq - start)) for start in range(0, n_seq, pool)])
    batches = [np.sort(order[start:start + batch_size]) for start in range(0, n_seq, batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]
