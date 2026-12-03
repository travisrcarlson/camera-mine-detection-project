"""Figures for the paper, in one style: three categorical colours in fixed order (darker steps of the
reference palette's first three hues, so every mark has at least 3:1 contrast on white and every pair
stays apart under colour-vision deficiency, checked with both validators), line styles and markers as
a second encoding, direct labels beside every legend, recessive grids and axes, and text in text inks.
A chart never carries more than three series; a fourth goes to its own figure. Each figure gets an
alt-text file beside it (``<name>.alt.txt``) and its numbers are saved as a table by the notebook.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#257de0", "#c4501a", "#00876c"]
STYLES, MARKERS = ["-", "--", "-."], ["o", "s", "^"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _alt(path, text: str) -> None:
    Path(path).with_suffix("").with_suffix(".alt.txt").write_text(text.strip() + "\n", encoding="utf-8")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def recall_fppi(curves: dict, path, title: str, marks=(0.1, 1.0)):
    """Recall against false flags per image (log scale), one line per entry of ``curves`` (at most three)."""
    if len(curves) > 3:
        raise ValueError("at most three series on one chart; put the rest in another figure")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ends = []
    for k, (label, c) in enumerate(curves.items()):
        c = c[(c.fppi > 0) & c.recall.notna()].sort_values("fppi")
        if c.empty:
            continue
        ax.plot(c.fppi, c.recall, STYLES[k], color=SERIES[k], linewidth=2, marker=MARKERS[k], markersize=7,
                markevery=max(1, len(c) // 8), label=label)
        ends.append([c.fppi.iloc[-1], c.recall.iloc[-1], label])
    ends.sort(key=lambda e: e[1])                       # direct labels, nudged apart so they never collide
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.06)
    for x, y, label in ends:
        ax.annotate(label, (x, y), xytext=(6, 0), textcoords="offset points", color=TEXT, fontsize=8, va="center")
    for m in marks:
        ax.axvline(m, color=AXIS, linewidth=1, linestyle=":")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("False flags per image (log scale)", color=TEXT2)
    ax.set_ylabel("Recall (share of items found)", color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=min(3, max(1, len(ends))))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    at = []
    for label, c in curves.items():
        ok = c[(c.fppi <= 1.0) & c.recall.notna()]
        at.append(f"{label}: recall {ok.recall.max():.2f} at up to 1 false flag per image" if len(ok) else f"{label}: no point")
    _alt(path, f"Line chart, {title}. Recall (0 to 1) against false flags per image on a log scale, one line per "
               f"system, with reference lines at 0.1 and 1 false flags per image. " + "; ".join(at) + ".")


def matrix(values, rows, cols, path, title: str, label: str = "Recall at 1 false flag per image"):
    """A train-on, test-on grid in one blue ramp, each cell labelled with its value."""
    v = np.asarray(values, float)
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(cols), 1.2 + 0.7 * len(rows)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    im = ax.imshow(np.nan_to_num(v, nan=0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    halo = [pe.withStroke(linewidth=3, foreground="#ffffff")]       # dark text on a white halo reads on any cell
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            txt = "n/a" if np.isnan(v[i, j]) else f"{v[i, j]:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=TEXT, path_effects=halo)
    for side in ax.spines.values():
        side.set_color(AXIS)
    ax.set_xticks(range(len(cols)), cols, color=TEXT2, fontsize=8)
    ax.set_yticks(range(len(rows)), rows, color=TEXT2, fontsize=8)
    ax.set_xlabel("Tested on", color=TEXT2)
    ax.set_ylabel("Trained on", color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    bar = fig.colorbar(im, ax=ax, fraction=0.04)
    bar.set_label(label, color=TEXT2, fontsize=8)
    bar.ax.tick_params(colors=TEXT2, labelsize=8)
    bar.outline.set_edgecolor(AXIS)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    cells = "; ".join(f"{r.replace(chr(10), ' ')} on {c.replace(chr(10), ' ')}: "
                      + ("n/a" if np.isnan(v[i, j]) else f"{v[i, j]:.2f}")
                      for i, r in enumerate(rows) for j, c in enumerate(cols))
    _alt(path, f"Heat map, {title}: {label}, rows the training data and columns the test sets. {cells}.")


def intervals(labels, est, low, high, path, title: str, xlabel: str = "Recall at 1 false flag per image",
              bar: float | None = 0.80):
    """Estimates with 95% intervals, one row per group, in one colour; an optional reference line."""
    fig, ax = plt.subplots(figsize=(6.4, 0.6 + 0.32 * len(labels)))
    y = np.arange(len(labels))
    est, low, high = (np.asarray(a, float) for a in (est, low, high))
    ax.errorbar(est, y, xerr=[est - low, high - est], fmt="o", color=SERIES[0], ecolor=SERIES[0], elinewidth=2,
                capsize=0, markersize=6)
    for yi, e in zip(y, est):
        if not np.isnan(e):
            ax.annotate(f"{e:.2f}", (high[list(y).index(yi)] if not np.isnan(high[list(y).index(yi)]) else e, yi),
                        xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=7, color=TEXT)
    if bar is not None:
        ax.axvline(bar, color=AXIS, linestyle="--", linewidth=1)
        ax.annotate(f"bar {bar:.2f}", (bar, len(labels) - 0.5), xytext=(3, 0), textcoords="offset points",
                    fontsize=7, color=TEXT2)
    ax.set_yticks(y, labels, fontsize=8, color=TEXT2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    _style(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    rows = "; ".join(f"{l}: {e:.2f} (95% interval {lo:.2f} to {hi:.2f})" for l, e, lo, hi in zip(labels, est, low, high))
    _alt(path, f"Dot plot with 95% intervals, {title}. {xlabel}" + (f", with the bar at {bar:.2f}" if bar else "")
         + f". {rows}.")


def frame_with_flags(image, items, flags, hits, path, title: str):
    """A frame with its items (solid box: found; dashed: missed) and flags (circle: hit; cross: false)."""
    fig, ax = plt.subplots(figsize=(7, 7 * image.shape[0] / image.shape[1]))
    ax.imshow(image[..., :3])
    halo = [pe.withStroke(linewidth=3.5, foreground="#ffffff")]       # marks stay visible on grass and soil
    for (x1, y1, x2, y2), found in zip(items[["x1", "y1", "x2", "y2"]].to_numpy(), hits):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=SERIES[0], linewidth=1.5,
                                   linestyle="-" if found else "--", path_effects=halo))
    if len(flags):
        hit = flags.hit.to_numpy(bool)
        ax.scatter(flags.x[hit], flags.y[hit], s=70, facecolors="none", edgecolors=SERIES[1], linewidths=2,
                   label="flag on an item", path_effects=halo)
        ax.scatter(flags.x[~hit], flags.y[~hit], s=70, marker="x", color=SERIES[1], linewidths=2, label="false flag",
                   path_effects=halo)
    ax.plot([], [], color=SERIES[0], linewidth=1.5, label="item found")
    ax.plot([], [], color=SERIES[0], linewidth=1.5, linestyle="--", label="item missed")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9, labelcolor=TEXT)
    ax.set_axis_off()
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    n_hit = int(np.sum(hits))
    n_false = int((~flags.hit.to_numpy(bool)).sum()) if len(flags) else 0
    _alt(path, f"Drone frame, {title}. {len(items)} items are outlined: {n_hit} found (solid boxes) and "
               f"{len(items) - n_hit} missed (dashed boxes); {len(flags)} flags, {n_false} of them false (crosses).")


def tradeoff(table, chosen: dict, path, title: str, cap: float = 1.0):
    """Detection rate against false stops per 1,000 frames for each (threshold, k, n), one series per k."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for j, (k, g) in enumerate(sorted(table.groupby("k"), key=lambda kv: kv[0])[:3]):
        ax.scatter(g.false_per_1000, g.pd, s=36, color=SERIES[j], marker=MARKERS[j], label=f"k = {k}", alpha=0.9,
                   edgecolors="#ffffff", linewidths=0.5)
    ax.axvline(cap, color=AXIS, linestyle="--", linewidth=1)
    ax.annotate(f"cap: {cap:g} per 1,000", (cap, 0.02), xytext=(4, 0), textcoords="offset points", fontsize=7, color=TEXT2)
    ax.scatter([chosen["false_per_1000"]], [chosen["pd"]], s=140, facecolors="none", edgecolors=TEXT, linewidths=1.5)
    ax.annotate(f"chosen: threshold {chosen['threshold']:.3f}, {chosen['k']} of {chosen['n']}",
                (chosen["false_per_1000"], chosen["pd"]), xytext=(8, -12), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False stops per 1,000 frames", color=TEXT2)
    ax.set_ylabel("Share of item encounters with a STOP", color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _alt(path, f"Scatter plot, {title}: the share of item encounters with a STOP against false stops per 1,000 "
               f"frames, one point per threshold and k-of-n setting, marked by k, with the cap at {cap:g}. The chosen "
               f"setting (threshold {chosen['threshold']:.3f}, {chosen['k']} of {chosen['n']}) reaches "
               f"{chosen['pd']:.2f} at {chosen['false_per_1000']:.2f} false stops per 1,000 frames.")
