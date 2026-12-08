"""Draw the paper's figures from a results folder, for one language model.

    uv run python scripts/make_figures.py [results] [--model Qwen__Qwen4-35B-A3B] [--out figures]

`results` (default: outputs/) holds rsa/, msa-*/<model>/, lm-*/<model>/ and analysis/<model>/,
as written by scripts/cannon/steps.sh. Figures in the style of Wong et al. (2025), Figs. 6-7,
plus one for politeness:

  scatter_<model>.png    people vs. each reasoner, one point per condition (their Fig. 6)
  scatter_compact_<model>.png  the same, one column per reasoner and one row per experiment
  r2_<model>.png         R^2 between every pair of reasoners (their Fig. 7A-C)
  wd_<model>.png         Wasserstein distance to people, with 95% intervals (their Fig. 7D-F)
  state_<model>.png      inferred feeling by word and goal (Yoon et al.'s Fig. 3)

Colors follow one fixed order of a palette that passes colorblind checks for adjacent bars,
and every figure has a legend or direct labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from politeness_msa import analysis, data, paths  # noqa: E402

# Reasoners shown, in palette order (checked for adjacent colorblind separation).
REASONERS = ["Human", "MSA (held-out)", "LM-CoT", "LM-RSA", "Fitted RSA", "LM-Direct"]
COLORS = dict(zip(REASONERS, ["#257de0", "#f47230", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17"]))
# The compact scatter plot's columns: fitted model first, then the reasoners not fit to people.
COMPACT = ["Fitted RSA", "LM-RSA", "MSA (held-out)", "LM-Direct", "LM-CoT"]
SHORT = {"Human": "Hu", "MSA (held-out)": "MSA", "LM-RSA": "LM-RSA",
         "Fitted RSA": "Fit", "LM-Direct": "LMd", "LM-CoT": "LMc"}
INK, MUTED, RULE = "#191919", "#666666", "#d9d9d9"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
GOAL_COLORS = {"honest": "#257de0", "nice": "#f47230", "mean": "#00b894"}  # three slots, checked all-pairs
GOAL_MARKERS = {"honest": "o", "nice": "s", "mean": "D"}
# Panels: state inference, and goal inference split by the goal being rated.
PANELS = [("state", "hearts", "State inference"), ("goal", "honest", "Goal: honest"),
          ("goal", "nice", "Goal: nice"), ("goal", "mean", "Goal: mean")]
RANGE = {"state": (1, 5), "goal": (0, 1)}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": RULE, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 220,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def load(root: Path, model: str) -> pd.DataFrame:
    files = [root / "rsa" / "samples.csv", *sorted(root.glob(f"*/{model}/samples.csv"))]
    return data.read_samples([f for f in files if f.exists()])


def item_stats(df: pd.DataFrame | None, experiment: str, human: bool = False):
    """Mean and standard deviation over participants, per item."""
    r = analysis.to_responses(data.human(experiment) if human else df, experiment)
    with np.errstate(all="ignore"):
        return np.nanmean(r.mean, 0), np.nanstd(r.mean, 0)


def _panel_mask(experiment: str, query: str) -> np.ndarray:
    return np.array([it[4] == query for it in analysis.items(experiment)])


def _style(ax, lo, hi):
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, zorder=0)
    ax.grid(color=RULE, lw=0.5, zorder=-1)


def scatter(df: pd.DataFrame, model: str, out: Path, reasoners: list[str]):
    fig, axes = plt.subplots(len(reasoners), len(PANELS), figsize=(2.3 * len(PANELS), 2.35 * len(reasoners)), squeeze=False)
    for i, r in enumerate(reasoners):
        sub = df[df["reasoner"] == r]
        for j, (e, q, title) in enumerate(PANELS):
            ax = axes[i, j]
            lo, hi = RANGE[e]
            _style(ax, lo, hi)
            keep = _panel_mask(e, q)
            hm, hs = item_stats(None, e, human=True)
            mm, ms = item_stats(sub, e)
            ok = keep & ~np.isnan(mm)
            if ok.sum() > 2:
                x, y = mm[ok], hm[ok]
                ax.errorbar(x, y, xerr=ms[ok], yerr=hs[ok], fmt="none", ecolor=COLORS[r], alpha=0.35, lw=0.8, zorder=1)
                ax.scatter(x, y, s=22, color=COLORS[r], edgecolor="white", linewidth=0.8, zorder=3)
            if ok.sum() > 2 and np.ptp(mm[ok]) == 0:
                ax.set_title("no spread in predictions", fontsize=8, color=MUTED, pad=3)
            elif ok.sum() > 2:
                b, a = np.polyfit(x, y, 1)
                xs = np.linspace(x.min(), x.max(), 50)
                boot = [np.polyval(np.polyfit(x[k], y[k], 1), xs) for k in
                        (np.random.default_rng(s).integers(len(x), size=len(x)) for s in range(300)) if np.ptp(x[k]) > 0]
                ax.fill_between(xs, *np.percentile(boot, [2.5, 97.5], axis=0), color=COLORS[r], alpha=0.15, lw=0)
                ax.plot(xs, b * xs + a, color=COLORS[r], lw=1.5)
                r2 = np.corrcoef(x, y)[0, 1] ** 2
                ax.set_title(f"$R^2$ = {r2:.2f}", fontsize=9, color=INK, pad=3)
            else:
                ax.set_title("too few conditions", fontsize=8, color=MUTED, pad=3)
            if i == 0:
                ax.annotate(title, (0.5, 1.22), xycoords="axes fraction", ha="center", fontsize=10, weight="bold")
            if j == 0:
                ax.set_ylabel("People")
                ax.annotate(r, (-0.48, 0.5), xycoords="axes fraction", ha="center", va="center", rotation=90, fontsize=10, weight="bold")
            ax.set_xlabel(SHORT[r] if r in SHORT else r, color=MUTED)
    fig.suptitle(f"People vs. each reasoner, one point per condition ({_pretty(model)})", y=1.0, fontsize=11)
    fig.text(0.5, -0.01, "Error bars: standard deviation over people (vertical) and simulated participants (horizontal). "
             "Line: least-squares fit with 95% bootstrap band. Grey: identity.", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def scatter_compact(df: pd.DataFrame, model: str, out: Path, reasoners: list[str]):
    """People vs. each reasoner: one column per reasoner, rows for state and goal inference.

    In the goal row, the marker shows which goal was rated.
    """
    rows = [("state", "State inference (hearts)"), ("goal", "Goal inference (0-1)")]
    fig, axes = plt.subplots(len(rows), len(reasoners), figsize=(1.95 * len(reasoners), 2.05 * len(rows)), squeeze=False)
    for j, r in enumerate(reasoners):
        sub = df[df["reasoner"] == r]
        for i, (e, label) in enumerate(rows):
            ax = axes[i, j]
            lo, hi = RANGE[e]
            _style(ax, lo, hi)
            hm, _ = item_stats(None, e, human=True)
            mm, _ = item_stats(sub, e)
            ok = ~np.isnan(mm)
            if e == "state":
                ax.scatter(mm[ok], hm[ok], s=20, color=COLORS[r], edgecolor="white", linewidth=0.7, zorder=3)
            else:
                for g in data.GOALS:
                    k = ok & _panel_mask(e, g)
                    ax.scatter(mm[k], hm[k], s=18, color=COLORS[r], marker=GOAL_MARKERS[g], edgecolor="white",
                               linewidth=0.6, zorder=3, label=f"rated {g}")
            r2 = np.corrcoef(mm[ok], hm[ok])[0, 1] ** 2 if ok.sum() > 2 and np.ptp(mm[ok]) > 0 else np.nan
            ax.text(0.96, 0.04, f"$R^2$ = {r2:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=5)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title("MSA" if r.startswith("MSA") else r, fontsize=9, weight="bold")
            if j == 0:
                ax.set_ylabel(f"People\n{label}", fontsize=8)
            if i == len(rows) - 1:
                ax.set_xlabel("Reasoner", fontsize=8, color=MUTED)
    handles = [plt.Line2D([], [], ls="", marker=GOAL_MARKERS[g], color=MUTED, label=f"rated {g}") for g in data.GOALS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def r2_matrix(df: pd.DataFrame, experiment: str, query: str, reasoners: list[str]) -> np.ndarray:
    keep = _panel_mask(experiment, query)
    means = [item_stats(None, experiment, human=True)[0] if r == "Human" else item_stats(df[df["reasoner"] == r], experiment)[0]
             for r in reasoners]
    out = np.full((len(reasoners), len(reasoners)), np.nan)
    for a in range(len(reasoners)):
        for b in range(len(reasoners)):
            ok = keep & ~np.isnan(means[a]) & ~np.isnan(means[b])
            if ok.sum() > 2 and means[a][ok].std() > 0 and means[b][ok].std() > 0:
                out[a, b] = np.corrcoef(means[a][ok], means[b][ok])[0, 1] ** 2
    return out


def r2_heatmaps(df: pd.DataFrame, model: str, out: Path, reasoners: list[str]):
    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.7 * len(PANELS), 3.8))
    fig.subplots_adjust(wspace=0.45)
    for ax, (e, q, title) in zip(axes, PANELS):
        m = r2_matrix(df, e, q, reasoners)
        im = ax.imshow(m, cmap=BLUES, vmin=0, vmax=1)
        labels = [SHORT[r] for r in reasoners]
        ax.set_xticks(range(len(reasoners)), labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(reasoners)), labels, fontsize=8)
        for a in range(len(reasoners)):
            for b in range(len(reasoners)):
                if not np.isnan(m[a, b]):
                    ax.text(b, a, f"{m[a, b]:.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if m[a, b] > 0.55 else INK)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02)
    cb.set_label("$R^2$")
    cb.outline.set_visible(False)
    fig.suptitle(f"$R^2$ between condition means of every pair of reasoners ({_pretty(model)})", fontsize=11)
    fig.text(0.45, -0.06, "  ·  ".join(f"{SHORT[r]} = {r}" for r in reasoners), ha="center", color=MUTED, fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def wd_bars(comparison: pd.DataFrame, model: str, out: Path, reasoners: list[str]):
    groups = [("state", "all", "State inference", "hearts"), ("goal", None, "Goal inference", "0-1 slider")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(width_ratios=[1, 3]))
    for ax, (e, cond, title, unit) in zip(axes, groups):
        conds = [cond] if cond else list(data.GOALS)
        width = 0.8 / len(reasoners)
        handles = []
        for k, r in enumerate(reasoners):
            name = analysis.CEILING if r == "Human" else r
            rows = [comparison.query("experiment == @e and conditions == @c and reasoner == @name") for c in conds]
            ys = np.array([x["wd"].iloc[0] if len(x) else np.nan for x in rows])
            lo = np.array([x["wd_lo"].iloc[0] if len(x) else np.nan for x in rows])
            hi = np.array([x["wd_hi"].iloc[0] if len(x) else np.nan for x in rows])
            xs = np.arange(len(conds)) + (k - (len(reasoners) - 1) / 2) * width
            handles.append(ax.bar(xs, ys, width * 0.9, color=COLORS[r], zorder=2))
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=INK, lw=0.8, capsize=1.5, zorder=3)
        ax.set_xticks(range(len(conds)), ["all conditions"] if cond else [f"rating: {g}" for g in conds])
        ax.set_title(title, fontsize=10, weight="bold")
        ax.set_ylabel(f"Wasserstein distance ({unit})")
        ax.grid(axis="y", color=RULE, lw=0.5, zorder=0)
        ax.tick_params(axis="x", length=0)
    fig.legend(handles, [analysis.CEILING if r == "Human" else r for r in reasoners], ncol=len(reasoners),
               loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=8, handlelength=1.2)
    fig.suptitle(f"Distance between response distributions and people's ({_pretty(model)}); lower is better", fontsize=11)
    fig.text(0.5, -0.13, "Error bars: 95% bootstrap intervals. Human: one half of the participants vs. the other (noise ceiling).",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def state_curves(df: pd.DataFrame, model: str, out: Path):
    present = set(df["reasoner"])
    panels = [r for r in ["Human", "Fitted RSA", "LM-RSA", "MSA (held-out)"] if r == "Human" or r in present]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3), sharey=True)
    its = analysis.items("state")
    for ax, r in zip(axes, panels):
        res = analysis.to_responses(data.human("state") if r == "Human" else df[df["reasoner"] == r], "state")
        with np.errstate(all="ignore"):
            mean = np.nanmean(res.mean, 0)
            se = np.nanstd(res.mean, 0) / np.sqrt(np.maximum((~np.isnan(res.mean)).sum(0), 1))
        ends = {}
        for g in data.GOALS:
            idx = [its.index(("state", w, g, 0, "hearts")) for w in data.WORDS]
            ax.errorbar(range(5), mean[idx], yerr=1.96 * se[idx], color=GOAL_COLORS[g], marker=GOAL_MARKERS[g], ms=5,
                        lw=1.6, capsize=0, mec="white", mew=0.8, label=f"wanted to be {g}")
            ends[g] = mean[idx][-1]
        for g, y in _spread(ends, gap=0.28).items():
            ax.annotate(g, (4.15, y), color=INK, fontsize=8, va="center")
        ax.set_xticks(range(5), data.WORDS, rotation=30)
        ax.set_xlim(-0.3, 4.9)
        ax.set_ylim(1, 5)
        ax.set_title(r if r != "Human" else "People", fontsize=10, weight="bold")
        ax.grid(axis="y", color=RULE, lw=0.5)
    axes[0].set_ylabel("Inferred feeling (hearts)")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.12, 1), fontsize=8)
    fig.suptitle(f"State inference: how the speaker felt, given their goal and word ({_pretty(model)})", fontsize=11)
    fig.text(0.5, -0.06, "Error bars: 95% intervals over participants (people) or simulated participants (models). "
             "Fitted RSA is a single prediction.", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _spread(ys: dict, gap: float) -> dict:
    """Move label positions apart until neighbours are at least `gap` apart, keeping their order."""
    order = sorted(ys, key=ys.get)
    pos = [ys[k] for k in order]
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                d = (gap - (pos[i] - pos[i - 1])) / 2
                pos[i - 1] -= d
                pos[i] += d
                moved = True
        if not moved:
            break
    return dict(zip(order, pos))


def _pretty(model: str) -> str:
    return model.split("__")[-1]


def make_all(root: Path, model: str, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    df = load(root, model)
    shown = [r for r in REASONERS if r == "Human" or r in set(df["reasoner"])]
    tag = _pretty(model)
    made = [out / f"{k}_{tag}.png" for k in ("scatter", "r2", "wd", "state", "scatter_compact")]
    scatter(df, model, made[0], [r for r in shown if r != "Human"])
    scatter_compact(df, model, made[4], [r for r in COMPACT if r in shown])
    r2_heatmaps(df, model, made[1], shown)
    wd_bars(pd.read_csv(root / "analysis" / model / "comparison.csv"), model, made[2], shown)
    state_curves(df, model, made[3])
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="?", type=Path, default=paths.OUTPUTS)
    ap.add_argument("--model", default="Qwen__Qwen4-35B-A3B", help="folder name of the model under each run")
    ap.add_argument("--out", type=Path, default=paths.PROJECT_ROOT / "figures")
    args = ap.parse_args(argv)
    for f in make_all(args.results, args.model, args.out):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
