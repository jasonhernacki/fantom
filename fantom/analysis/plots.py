"""
Unvalidated Claude code

"""
import math
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, precision_recall_curve

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# the palette
TRAIN, VAL, TEST = "#2a78d6", "#eb6834", "#1baf7a"
DIVERGING = [[0.0, "#eb6834"], [0.5, "#f0efec"], [1.0, "#2a78d6"]]
SUBTITLE_CHARS = 110                                                       # subtitle wrap width (a ~900 px notebook cell)
MAX_POINTS = 40

def _style(fig, title, subtitle, height):
    """Shared layout: title, wrapped subtitle, legend band and panel titles stacked in pixels so nothing overlaps.
    height = the figure height with a 96 px header; the header is resized to its text and the panels keep their size."""
    lines = [line for part in subtitle.split("\n") for line in textwrap.wrap(part, SUBTITLE_CHARS)]   # \n = new line
    head = 24 + 21 * (1 + len(lines)) + 8                                  # pad + title and subtitle lines
    top = head + 30 + 28                                                   # + legend band + panel titles
    total = height - 96 + top
    text = title + "".join(f"<br><span style='font-size:12px;color:{MUTED}'>{line}</span>" for line in lines)
    fig.update_layout(template="none", height=total, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", size=12, color=INK_2),
                      title=dict(text=text, x=0, xref="paper", xanchor="left", y=1 - 24 / total, yref="container",
                                 yanchor="top", font=dict(size=16, color=INK), automargin=False),
                      margin=dict(l=56, r=24, t=top, b=48), hovermode="x unified",
                      legend=dict(orientation="h", x=0, xref="paper", y=1 - head / total, yref="container",
                                  yanchor="top"))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=AXIS, color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, color=MUTED, automargin=True)
    fig.update_annotations(font=dict(size=12, color=INK_2))
    return fig

SHARE_SCALE = [[0.0, "#dbe8f9"], [1.0, TRAIN]]                             # a loss's share of the push: one hue, light to dark


def plot_run_plan(lr_epoch, lr, names, phases, n_epochs):
    """What a run is about to do, drawn before it trains. Top: the learning rate over the epochs. Bottom: one row
    per loss and one column per epoch. A cell is blue while the loss is trained (darker = a larger share of the
    push), grey while it is only monitored and empty while it is not computed; every block carries its share as text.
    lr_epoch, lr   the schedule sampled along the run, on an epoch axis where epoch e covers e - 0.5 to e + 0.5
    phases         [(first_epoch, last_epoch, {trained loss: share}, [monitored losses])]: the burn in when the run has
                   one, then the epochs after it"""
    share = np.full((len(names), n_epochs), np.nan)
    monitored = np.full((len(names), n_epochs), np.nan)
    row_height = 22
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[150, row_height * len(names)])
    fig.add_trace(go.Scatter(x=lr_epoch, y=lr, mode="lines", line=dict(color=TRAIN, width=2), showlegend=False,
                             hovertemplate="epoch %{x:.1f} · learning rate %{y:.2e}<extra></extra>"), 1, 1)
    for first, last, shares, monitoring in phases:
        for i, name in enumerate(names):
            if name in shares:
                share[i, first - 1:last] = shares[name]
            elif name in monitoring:
                monitored[i, first - 1:last] = 1
            else:
                continue
            fig.add_annotation(x=(first + last) / 2, y=name, text=f"{shares[name]:.1%}" if name in shares else "monitored",
                               showarrow=False, row=2, col=1)
        if first > 1:                                                      # where the burn in ends
            fig.add_vline(x=first - 0.5, line=dict(color=INK_2, width=1, dash="dot"))
    epochs = np.arange(1, n_epochs + 1)
    fig.add_trace(go.Heatmap(z=monitored, x=epochs, y=names, colorscale=[[0, GRID], [1, GRID]], showscale=False,
                             xgap=2, ygap=2, hoverongaps=False,
                             hovertemplate="%{y} · epoch %{x}: monitored, not trained<extra></extra>"), 2, 1)
    fig.add_trace(go.Heatmap(z=share, x=epochs, y=names, zmin=0, zmax=float(np.nanmax(share)), colorscale=SHARE_SCALE,
                             xgap=2, ygap=2, hoverongaps=False,
                             colorbar=dict(title="share", thickness=10, tickformat=".0%", len=0.6, y=0.3),
                             hovertemplate="%{y} · epoch %{x}: %{z:.1%} of the push<extra></extra>"), 2, 1)
    fig = _style(fig, "Run Plan", "", 150 + row_height * len(names) + 150)
    fig.update_annotations(font=dict(size=11, color=INK))
    # no legend and no panel titles here, so the band _style keeps for them is given back
    fig.update_layout(hovermode="closest", height=fig.layout.height - 44, margin_t=fig.layout.margin.t - 44)
    fig.update_yaxes(title=dict(text="learning rate", font=dict(size=11, color=MUTED)), tickformat=".1e",
                     rangemode="tozero", row=1, col=1)
    fig.update_yaxes(autorange="reversed", showgrid=False, row=2, col=1)
    fig.update_xaxes(title=dict(text="epoch", font=dict(size=11, color=MUTED)), range=[0.5, n_epochs + 0.5], row=2, col=1)
    return fig


# loss groups for the per-target plots, in display order: fn(spec) -> True when the target belongs to the group
LOSS_GROUPS = {"fraud & signals": lambda spec: spec["rows"] == "current" and spec["kind"] in ("categorical", "gaussian"),
               "next-transaction fields": lambda spec: spec["kind"] in ("categorical", "infonce", "gaussian"),
               "velocity": lambda spec: spec["kind"] == "velocity_projection",
               "latent": lambda spec: spec["kind"] == "latent_nce",
               "field mix": lambda spec: spec["kind"] == "future_mix"}


def loss_groups(names, targets):
    """{group: [target names]}: each target in its first matching LOSS_GROUPS entry, unmatched ones under "other"."""
    groups = {}
    for name in names:
        group = next((group for group, member in LOSS_GROUPS.items() if member(targets[name])), "other")
        groups.setdefault(group, []).append(name)
    return {group: groups[group] for group in list(LOSS_GROUPS) + ["other"] if group in groups}


def _panels(names, cols=5, row_height=260):
    """One panel per name, `cols` per row: (figure, cols, the height to pass to _style)."""
    rows = math.ceil(len(names) / cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=names, horizontal_spacing=0.04,
                        vertical_spacing=min(0.16, 70 / (row_height * rows)))
    return fig, cols, row_height * rows + 80


def _cell(i, cols):
    """(row, col) of panel i, 1-based."""
    return i // cols + 1, i % cols + 1


def _average(train_log, max_points):
    """A train log with epochs_done, the epochs completed at each row's flush (2.25 = a quarter into epoch 3, so an
    epoch's last row sits on its epoch number like the validation dots; the first epoch counts from step 0),
    averaged down to at most max_points rows. Consecutive rows fall into max_points even bins; each value is its
    bin's mean weighted by the steps each row covers (a row at an epoch end can cover only a few), over the rows that
    have it. step, epoch and epochs_done are the bin's last, where its last flush was. A short log is not averaged."""
    if train_log is None:
        return None
    epoch_end = train_log.groupby("epoch")["step"].max()                     # the step each epoch ends at
    end = train_log["epoch"].map(epoch_end)
    start = train_log["epoch"].map(epoch_end.shift(1)).fillna(0)             # the previous epoch's end
    epochs_done = (train_log["epoch"] - 1 + (train_log["step"] - start) / (end - start)).rename("epochs_done")
    train_log = pd.concat([train_log, epochs_done], axis=1)
    if len(train_log) <= max_points:
        return train_log
    bins = np.arange(len(train_log)) * max_points // len(train_log)
    steps = train_log["step"].diff().bfill()                                # steps since the previous flush
    values = train_log.select_dtypes("number").drop(columns=["step", "epoch", "epochs_done"])
    means = values.mul(steps, axis=0).groupby(bins).sum() / values.notna().mul(steps, axis=0).groupby(bins).sum()
    return pd.concat([train_log[["step", "epoch", "epochs_done"]].groupby(bins).last(), means], axis=1)


def _axis_titles(fig, n_panels, cols, x_title, y_title):
    """Axis titles on the small multiples: y on the first column, x on the bottom panel of every column."""
    rows = math.ceil(n_panels / cols)
    for i in range(n_panels):
        r, c = _cell(i, cols)
        if c == 1:
            fig.update_yaxes(title=dict(text=y_title, font=dict(size=11, color=MUTED)), row=r, col=c)
        if r == rows or i + cols >= n_panels:
            fig.update_xaxes(title=dict(text=x_title, font=dict(size=11, color=MUTED)), row=r, col=c)


# max_points: the train line is averaged (_average), the validation dots are sampled; x = epochs
def plot_loss_ratios(train_log, val_log, names, targets, group=None, max_points=MAX_POINTS):
    """What every target has learned over the run, one panel per target: its loss_ratio = loss / reference (each loss
    kind's loss_ratio, fantom/losses/kinds/), 1 = the reference (the best guess that ignores the card's history) down
    to 0 = a perfect prediction; for a fixed sigma gaussian 1 - R^2. Against the epochs done. Line: train, one point
    per log flush, averaged to at most max_points points (_average). Dots: validation, one per epoch at its end, at
    most max_points evenly spaced ones, the first and the last kept. The hover adds the gain = reference - loss in
    nats and x sharper = e^gain. A panel's title ends with the target's latest validation loss_ratio (its latest train
    loss_ratio when there is no validation log). targets: {name: spec}. group: a title suffix."""
    train_log = _average(train_log, max_points)
    if val_log is not None and len(val_log) > max_points:
        val_log = val_log.iloc[np.unique(np.linspace(0, len(val_log) - 1, max_points).round().astype(int))]
    logs = [log for log in (train_log, val_log) if log is not None and len(log)]
    titles = []
    for name in names:
        latest = [log[f"{name}/loss_ratio"].dropna() for log in reversed(logs) if f"{name}/loss_ratio" in log]
        latest = [loss_ratios.iloc[-1] for loss_ratios in latest if len(loss_ratios)]
        titles.append(f"{name} · {latest[0]:.0%}" if latest else name)
    fig, cols, height = _panels(titles)
    for i, name in enumerate(names):
        r, c = _cell(i, cols)
        fixed_sigma = targets[name]["kind"] == "gaussian" and not targets[name].get("learned_sigma", False)
        left = "ref variance left" if fixed_sigma else "ref uncertainty left"
        hover = f"%{{y:.1%}} {left} · gain %{{customdata[0]:.4f}} nats · %{{customdata[1]:.3f}}× sharper"
        for log, x, label, look in ((train_log, "epochs_done", "train", dict(mode="lines", line=dict(color=TRAIN, width=2))),
                                    (val_log, "epoch", "validation", dict(mode="markers", marker=dict(
                                        color=VAL, size=8, line=dict(color=SURFACE, width=2))))):
            if log is not None and f"{name}/loss_ratio" in log:
                gain = log[f"{name}/gain"]
                fig.add_trace(go.Scatter(x=log[x], y=log[f"{name}/loss_ratio"], name=label, showlegend=i == 0,
                                         legendgroup=label, customdata=np.stack([gain, np.exp(gain)], 1),
                                         hovertemplate=f"{label}: {hover}<extra></extra>", **look), r, c)
        fig.add_hline(y=1, line=dict(color=AXIS, width=1), row=r, col=c)               # the reference
        fig.add_hline(y=0, line=dict(color=AXIS, width=1, dash="dot"), row=r, col=c)   # perfect
    _axis_titles(fig, len(names), cols, "epoch", "loss / reference")
    return _style(fig, "Loss against Reference" + (f" · {group}" if group else ""),
                  "loss / reference: 100% = the reference (ignores the card's history), 0% = perfect. \n"
                  "Fixed sigma (gaussian) losses: 1 - R². Hover: gain = ref - loss in nats, × sharper = e^gain", height)


def plot_shares(train_log, names, max_points=MAX_POINTS):
    """What each loss asks for, puts in and gets out, as shares, one panel per loss. With p_k the push loss k sends
    and u the step taken (fantom.training.tracking.collect_log):
      asked      its weight share
      sent       its share of the push put in, |p_k| over every loss's. Below asked = the balance could not give it
                 its weight (cap, rate limit, noise rule)
      delivered  sent * served: how far the step goes in its direction, as a share of every loss's push put in.
                 On sent = the step holds all of its push, below = part of it was cancelled, above = the other
                 losses push its way too
    The delivered lines do not add up to 1 over the losses: above 1 in total = the losses help each other, below 1 =
    they cancel."""
    train_log = _average(train_log, max_points)
    fig, cols, height = _panels(names)
    for i, name in enumerate(names):
        r, c = _cell(i, cols)
        for key, label, line in (("weight_share", "asked", dict(color=MUTED, width=1, dash="dash")),
                                 ("sent_share", "sent", dict(color=TRAIN, width=2)),
                                 ("delivered_share", "delivered", dict(color=VAL, width=2))):
            fig.add_trace(go.Scatter(x=train_log["epochs_done"], y=train_log[f"{name}/{key}"], name=label, mode="lines",
                                     line=line, hovertemplate=f"{label}: %{{y:.2%}}<extra></extra>",
                                     showlegend=i == 0, legendgroup=key), r, c)
    _axis_titles(fig, len(names), cols, "epoch", "share")
    return _style(fig, "Push per loss: asked, sent, delivered", "", height)


def _log_ticks(fig, low, high):
    """Log y axes with every tick written in full (0.2, 0.5, 1, 2, 5), where plotly's own log ticks write only the
    digit (2, 5). low, high: the range drawn. Ticks at 1, 2, 5 per decade up to three decades, at the tens beyond."""
    decades = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
    steps = (1, 2, 5) if len(decades) <= 4 else (1,)
    ticks = [step * 10.0 ** decade for decade in decades for step in steps]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{tick:g}" for tick in ticks])


def plot_balance(train_log, names, cap, ref_scales, max_points=MAX_POINTS):
    """The balance scale s_k of each loss, one panel per loss, on a log axis, against its reference scale ref_k
    (solid line: the scale that puts every loss on its reference, the router's ref_scale). cap: the balance_cap
    setting, drawn as dashed lines at ref_k x cap and ref_k / cap, where the balance is stopped; None = no cap.
    ref_scales: {name: ref_k}."""
    train_log = _average(train_log, max_points)
    # each panel's title gives the cap range [ref_k / cap, ref_k x cap]
    fig, cols, height = _panels([f"{name} [{ref_scales[name] / cap:.3g}, {ref_scales[name] * cap:.3g}]" if cap else name
                                 for name in names])
    for i, name in enumerate(names):
        r, c = _cell(i, cols)
        ref_scale = ref_scales[name]
        fig.add_trace(go.Scatter(x=train_log["epochs_done"], y=train_log[f"{name}/scale"], name="scale", mode="lines",
                                 line=dict(color=TRAIN, width=2),
                                 customdata=train_log[f"{name}/scale"] / ref_scale,
                                 hovertemplate="scale: %{y:.3g} · %{customdata:.2f}× its reference scale<extra></extra>",
                                 showlegend=i == 0, legendgroup="scale"), r, c)
        fig.add_hline(y=ref_scale, line=dict(color=AXIS, width=2.5), row=r, col=c)
        for level in ((ref_scale * cap, ref_scale / cap) if cap else ()):
            fig.add_hline(y=level, line=dict(color=MUTED, width=1, dash="dash"), row=r, col=c)
    scales = train_log[[f"{name}/scale" for name in names]].to_numpy()
    refs = np.array([ref_scales[name] for name in names])
    _log_ticks(fig, min(np.nanmin(scales), refs.min() / (cap or 1)), max(np.nanmax(scales), refs.max() * (cap or 1)))
    _axis_titles(fig, len(names), cols, "epoch", "balance scale")
    cap_text = (f"dashed lines = reference scale × and ÷ balance_cap ({cap:g}), where the balance is stopped" if cap
                else "no balance_cap: the scale moves freely")
    return _style(fig, "Balance scale per loss", f"solid line = the reference scale · {cap_text}", height)


def plot_anomaly_clip(train_log, names, anomaly_cap, max_points=MAX_POINTS):
    """The anomaly clip per loss, one panel per loss, for a run with anomaly_cap set: the size the loss counts with
    in G over its real size, on a log axis. 1 = untouched, below 1 = larger than anomaly_cap x the median size and
    counted as smaller, above 1 = smaller than the median / anomaly_cap and counted as larger."""
    train_log = _average(train_log, max_points)
    fig, cols, height = _panels(names)
    for i, name in enumerate(names):
        r, c = _cell(i, cols)
        fig.add_trace(go.Scatter(x=train_log["epochs_done"], y=train_log[f"{name}/g_clip"], name="anomaly clip", mode="lines",
                                 line=dict(color=TRAIN, width=2), hovertemplate="counted in G at %{y:.2f}× its size<extra></extra>",
                                 showlegend=i == 0, legendgroup="clip"), r, c)
        fig.add_hline(y=1, line=dict(color=AXIS, width=1), row=r, col=c)
    clip = train_log[[f"{name}/g_clip" for name in names]].to_numpy()
    _log_ticks(fig, min(np.nanmin(clip), 1), max(np.nanmax(clip), 1)) 
    _axis_titles(fig, len(names), cols, "epoch", "size in G / real size")
    return _style(fig, "Anomaly clip per loss", f"the size a loss counts with in G over its real size · 1 = untouched, "
                  f"below 1 = above anomaly_cap ({anomaly_cap:g}) x the median size and counted as smaller, above 1 = "
                  "below the median / anomaly_cap and counted as larger", height)


def plot_conflict(train_log, names, max_points=MAX_POINTS):
    """Left: the running cosine between every pair of losses at the last log row. Right: delta per loss over
    training, the cosine between its descent direction and the combined push (< 0: the update moves that loss
    backwards)."""
    last = train_log.iloc[-1]
    train_log = _average(train_log, max_points)
    cos = np.eye(len(names))
    for j in range(len(names)):
        for k in range(j + 1, len(names)):
            cos[j, k] = cos[k, j] = last[f"{names[j]}|{names[k]}/cos"]
    delta = np.array([train_log[f"{name}/delta"].to_numpy() for name in names])
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58], horizontal_spacing=0.05,
                        subplot_titles=[f"pairwise cosine at epoch {int(last['epoch'])}", "δ: each loss vs the combined push"])
    fig.add_trace(go.Heatmap(z=cos, x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING, showscale=False,
                             hovertemplate="%{y} · %{x}: %{z:.3f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Heatmap(z=delta, x=train_log["epochs_done"], y=names, zmin=-1, zmax=1, colorscale=DIVERGING,
                             colorbar=dict(title="cos", thickness=10), hovertemplate="%{y} · epoch %{x:.2f}: %{z:.3f}<extra></extra>"), 1, 2)
    fig.update_yaxes(autorange="reversed")                                  # same row order in both panels: the
    fig.update_yaxes(showticklabels=False, row=1, col=2)                    # left panel's names label the right's rows
    fig.update_xaxes(tickangle=-40, row=1, col=1)
    fig = _style(fig, "Gradient agreement between losses", "running averages over all scored rows · orange = "
                 "pushing against each other, blue = together", 520)
    fig.update_layout(hovermode="closest")
    return fig


# the fraud figures' splits, in display order: (split key, label, colour)
SERIES = (("train", "Train", TRAIN), ("val", "Validation", VAL), ("test", "Test", TEST))


def plot_horizons(table):
    """Each horizon loss at each horizon T (log axis), one row of panels per loss, one line per split. Left: its
    loss_ratio = loss / reference, 1 = the reference, 0 = perfect (hover adds the gain in nats). Right: its
    performance, dotted = the reference's performance.
    table: a DataFrame with split, loss, T (seconds), loss_ratio, gain, performance, performance_reference, measure
    (what the loss's performance measures), rows; points with no scored rows are left out."""
    table = table[table["rows"] > 0]
    measure = dict(zip(table["loss"], table["measure"]))                     # loss -> what its performance measures
    fig, _, height = _panels([title for name in measure for title in (f"{name} · loss / reference",
                                                                      f"{name} · {measure[name]}")], cols=2)
    for i, name in enumerate(measure):
        for split, label, color in SERIES:
            part = table[(table["loss"] == name) & (table["split"] == split)].sort_values("T")
            rows_and_gain = np.stack([part["rows"], part["gain"]], 1)
            for col, column, dash, hover in (
                    (1, "loss_ratio", "solid", "%{y:.1%} of the reference · gain %{customdata[1]:.4f} nats"),
                    (2, "performance", "solid", "%{y:.4f}"),
                    (2, "performance_reference", "dot", "%{y:.4f}")):
                solid = dash == "solid"
                fig.add_trace(go.Scatter(x=part["T"] / 86400, y=part[column], mode="lines+markers" if solid else "lines",
                                         name=label if solid else f"{label} reference",
                                         line=dict(color=color, width=2 if solid else 1.5, dash=dash),
                                         marker=dict(size=7, color=color, line=dict(color=SURFACE, width=2)),
                                         customdata=rows_and_gain, legendgroup=split if solid else f"{split} reference",
                                         showlegend=i == 0 and column != "loss_ratio",
                                         hovertemplate=f"{hover} · rows %{{customdata[0]:,.0f}}"), i + 1, col)
        fig.add_hline(y=1, line=dict(color=AXIS, width=1), row=i + 1, col=1)                # the reference
        fig.add_hline(y=0, line=dict(color=AXIS, width=1, dash="dot"), row=i + 1, col=1)    # perfect
        fig.update_yaxes(range=[0, 1.02], row=i + 1, col=2)
    # one tick per scored horizon, named in hours under a day and in days from a day
    ticks = sorted(table["T"].unique())
    fig.update_xaxes(type="log", tickvals=[T / 86400 for T in ticks],
                     ticktext=[f"{T / 3600:g}h" if T < 86400 else f"{T / 86400:g}d" for T in ticks])
    return _style(fig, "Loss against Reference by horizon",
                  "left: loss / reference, 100% = the reference, 0% = perfect · hover: gain = ref - loss in nats\n"
                  "right: performance, 1 = always right, dotted = the reference's (train frequencies or a random candidate)",
                  height)


def _fraud_layout(fig, title, subtitle, height, x_axis, y_title):
    """The layout the fraud PR-AUC and precision-recall figures share: title over a subtitle, the legend above the
    plot, room on the right for the direct labels, a hover line down from the x axis and a 0 to 1 y axis.
    x_axis: what the figure's own x axis adds (its title, range, tick format)."""
    fig.update_layout(
        template="none", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", size=12, color=INK_2),
        title=dict(text=title, x=0, xanchor="left", xref="paper", y=0.97, yanchor="top", yref="container",
                   font=dict(size=16, color=INK), subtitle=dict(text=subtitle, font=dict(size=12, color=MUTED))),
        legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", font=dict(color=INK_2)),
        margin=dict(l=64, r=150, t=110, b=56), hovermode="x unified",
        xaxis=dict(showgrid=False, zeroline=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, color=MUTED,
                   showspikes=True, spikemode="across", spikethickness=1, spikecolor=AXIS, spikedash="solid") | x_axis,
        yaxis=dict(title=y_title, range=[0, 1.02], tickformat=".1f", gridcolor=GRID, gridwidth=1, zeroline=False,
                   linecolor=AXIS, color=MUTED),
    )
    return fig


def plot_pr_auc(history, best_epoch, scored_rows, split_rows, series=SERIES):
    """Fraud PR-AUC per epoch for each split in series, end labels kept apart, the kept epoch marked. history: the
    per-epoch metrics, columns <split>_pr_auc and (when preprocessing wrote fraud slices) <split>_first_fraud_pr_auc,
    dashed. scored_rows: {split: rows scored each epoch}, split_rows: {split: the split's scored rows}; the subtitle
    reads e.g. "train: 1,000,000 sample, val: 971,061 full"."""
    fig = go.Figure()
    for key, label, color in series:
        if f"{key}_first_fraud_pr_auc" in history:
            fig.add_trace(go.Scatter(x=history["epoch"], y=history[f"{key}_first_fraud_pr_auc"], name=f"{label} first fraud",
                                     mode="lines", line=dict(color=color, width=1.5, dash="dash"), connectgaps=True,
                                     hovertemplate=f"{label} first fraud: %{{y:.4f}}<extra></extra>"))
    for key, label, color in series:
        fig.add_trace(go.Scatter(x=history["epoch"], y=history[f"{key}_pr_auc"], name=label, mode="lines+markers",
                                 line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(color=SURFACE, width=2)),
                                 connectgaps=True,                                   # train is scored every few epochs
                                 hovertemplate=f"{label}: %{{y:.3f}}<extra></extra>"))

    # end labels: value order, at least 0.055 apart, centred on the values
    last_epoch = history.ffill().iloc[-1]
    labelled = [one for one in series if not np.isnan(last_epoch[f"{one[0]}_pr_auc"])]
    end_values = np.array([last_epoch[f"{key}_pr_auc"] for key, _, _ in labelled])
    label_y = end_values.copy()
    order = np.argsort(end_values)
    for lower, upper in zip(order[:-1], order[1:]):
        label_y[upper] = max(label_y[upper], label_y[lower] + 0.055)
    label_y += end_values.mean() - label_y.mean()
    label_y -= max(0.0, label_y.max() - 1.0)
    for (key, label, _), label_pos in zip(labelled, label_y):
        fig.add_annotation(x=last_epoch["epoch"], y=label_pos, text=f"{label} {last_epoch[f'{key}_pr_auc']:.3f}", showarrow=False,
                           xanchor="left", xshift=12, font=dict(color=INK_2, size=12))
    fig.add_vline(x=best_epoch, line=dict(color=AXIS, width=1))
    fig.add_annotation(x=best_epoch, y=1.0, yanchor="top", text=f"best validation · epoch {best_epoch}", showarrow=False,
                       xanchor="right", xshift=-6, font=dict(color=MUTED, size=11))
    scored = ", ".join(f"{split}: {n_rows:,} {'full' if n_rows >= split_rows[split] else 'sample'}"
                       for split, n_rows in scored_rows.items())
    return _fraud_layout(fig, "Fraud-risk PR-AUC by epoch",
                         scored,
                         height=460, x_axis=dict(title="Epoch", range=[0.5, len(history) + 0.5]), y_title="PR-AUC")


def pr_curve_on_grid(y_true, y_score, n_points=201):
    """The precision-recall curve resampled on a recall grid: at grid recall r, the precision and threshold of the
    highest threshold whose recall is still >= r. {recall, precision, threshold, ap}."""
    recall_grid = np.linspace(0, 1, n_points)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]          # drop the (recall 0, precision 1) end point
    grid_idx = np.clip(np.searchsorted(-recall, -recall_grid, side="right") - 1, 0, len(recall) - 1)
    return {"recall": recall_grid, "precision": precision[grid_idx], "threshold": thresholds[grid_idx],
            "ap": average_precision_score(y_true, y_score)}


def plot_pr_curves(curves, series=SERIES):
    """Fraud precision-recall curves, one per split, labelled in AP order.
    curves: {split: pr_curve_on_grid(...)}."""
    pr_fig = go.Figure()
    for key, label, color in series:
        curve = curves[key]
        pr_fig.add_trace(go.Scatter(x=curve["recall"], y=curve["precision"], customdata=curve["threshold"],
                                    name=f"{label} · AP {curve['ap']:.3f}", mode="lines", line=dict(color=color, width=2, shape="hv"),
                                    hovertemplate=f"{label}: precision %{{y:.3f}} · threshold %{{customdata:.3f}}<extra></extra>"))
    # direct labels just right of the curves, ordered by AP (highest on top)
    levels = dict(zip(sorted(curves, key=lambda split: -curves[split]["ap"]), (0.66, 0.55, 0.44)))
    for key, label, _ in series:
        label_pos = levels[key]
        right_edge = max(curve["recall"][curve["precision"] >= label_pos].max(initial=0) for curve in curves.values())
        pr_fig.add_annotation(x=right_edge, y=label_pos, text=f"{label} · AP {curves[key]['ap']:.3f}", showarrow=False,
                              xanchor="left", xshift=10, font=dict(color=INK_2, size=12))
    return _fraud_layout(pr_fig, "Fraud-risk precision-recall curves", "", height=520, x_axis=dict(title="Recall", range=[0, 1.0], tickformat=".1f"), y_title="Precision")

def plot_fraud_slices(table):
    """Fraud PR-AUC per slice and split; the hover shows each slice's positive rate (what random scoring gets).
    table: a DataFrame indexed by (split, slice) with pr_auc, positives, rate."""
    colors = {"train": TRAIN, "val": VAL, "test": TEST}
    fig = go.Figure()
    for split in table.index.get_level_values(0).unique():
        part = table.loc[split]
        fig.add_trace(go.Bar(x=list(part.index), y=part["pr_auc"], name=split, marker_color=colors.get(split, MUTED),
                             customdata=np.stack([part["positives"], part["rate"]], 1),
                             hovertemplate=f"{split} · %{{x}}: PR-AUC %{{y:.3f}} · %{{customdata[0]:,.0f}} positives · "
                                           "random ≈ %{customdata[1]:.2%}<extra></extra>"))
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.02], title_text="PR-AUC"))
    return _style(fig, "Fraud PR-AUC by slice",
                  "all = every scored row\n"
                  "first fraud = each card's first fraud row vs every non-fraud row\n"
                  "subsequent = a card's fraud rows after its first fraud vs every non-fraud row\n"
                  "cold start = every row among a card's first cold_start_rows rows", 420)


def plot_latent_groups(val_log, names, max_points=MAX_POINTS):
    """Forecasting vs card recognition per latent target, per validation pass: the gain against the card's own later
    rows only (gain_own) and against other cards' rows only (gain_other_cards). gain_other_cards rising while gain_own
    stays <= 0 = won by recognising the card."""
    if len(val_log) > max_points:
        val_log = val_log.iloc[np.unique(np.linspace(0, len(val_log) - 1, max_points).round().astype(int))]
    fig, cols, height = _panels(names, cols=2, row_height=300)
    series = (("gain", "all candidates", INK_2), ("gain_other_cards", "other cards only", VAL),
              ("gain_own", "own later rows only", TRAIN))
    for i, name in enumerate(names):
        r, c = _cell(i, cols)
        for key, label, color in series:
            if f"{name}/{key}" in val_log:
                fig.add_trace(go.Scatter(x=val_log["epoch"], y=val_log[f"{name}/{key}"], name=label, mode="lines+markers",
                                         line=dict(color=color, width=2), marker=dict(size=6),
                                         hovertemplate=f"{label}: %{{y:.4f}} nats<extra></extra>",
                                         showlegend=i == 0, legendgroup=key), r, c)
        fig.add_hline(y=0, line=dict(color=AXIS, width=1), row=r, col=c)
    _axis_titles(fig, len(names), cols, "epoch", "gain, nats per prediction")
    return _style(fig, "Latent targets: own-card forecasting vs card recognition", "gain = reference − loss, nats per "
                  "prediction, on the validation batches, with each candidate group against its own uniform reference",
                  height)
