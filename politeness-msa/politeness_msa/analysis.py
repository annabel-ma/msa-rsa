"""Compare reasoners with people.

A reasoner is a table of samples (`data.FIELDS`). Each simulated participant counts
equally. For every reasoner we report, per experiment:

  r2       squared correlation of condition means with people's
  rmse     the typical error of those means, in hearts or on the 0-1 slider. Unlike r2 it
           penalises predictions that are ordered correctly but too extreme or too flat
  wd       Wasserstein distance between response distributions, averaged over items, in the
           same units (hearts in five bins of 1; sliders in five bins of 0.2)

with 95% intervals from resampling people and simulated participants. "Human split-half"
compares random halves of the participants, which is the MSA paper's noise ceiling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data

CEILING = "Human split-half"
BIN_WIDTH = {"state": 1.0, "goal": 1 / len(data.BINS)}

# The conditions where Yoon et al. say their model fails.
TARGETS = {
    "sarcasm": [("state", "amazing", "mean", 0, "hearts")],
    "linked goals": [("goal", w, "", s, g) for w, s in (("amazing", 5), ("terrible", 1)) for g in data.GOALS],
}


def items(experiment: str) -> list[tuple]:
    return [(*(c[k] for k in data.CELL), q) for c in data.cells(experiment) for q in data.queries(experiment)]


@dataclass
class Responses:
    """Participants x items. Missing answers (failed programs) are NaN."""
    mean: np.ndarray  # P x I
    hist: np.ndarray  # P x I x K

    def pooled(self, who=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(invalid="ignore"):
            n = (~np.isnan(self.mean[who])).sum(0)
            mean = np.where(n > 0, np.nansum(self.mean[who], 0) / np.maximum(n, 1), np.nan)
            hist = np.where(n[:, None] > 0, np.nansum(self.hist[who], 0) / np.maximum(n, 1)[:, None], np.nan)
        return mean, hist


def to_responses(df: pd.DataFrame, experiment: str) -> Responses:
    df = df[df["experiment"] == experiment]
    idx = {it: i for i, it in enumerate(items(experiment))}
    if df.empty:  # a reasoner with no answers: one participant who answered nothing
        return Responses(np.full((1, len(idx)), np.nan), np.full((1, len(idx), 5), np.nan))
    people = {p: i for i, p in enumerate(sorted(df["participant"].unique()))}
    it = np.array([idx[k] for k in df[data.ITEM].itertuples(index=False, name=None)])
    p = df["participant"].map(people).to_numpy()
    v, w = df["value"].to_numpy(), df["weight"].to_numpy()
    b = np.clip(np.floor(v + 0.5).astype(int) - 1, 0, 4) if experiment == "state" else data.rating_bin(v)
    total, mean = np.zeros((2, len(people), len(idx)))
    hist = np.zeros((len(people), len(idx), 5))
    np.add.at(total, (p, it), w)
    np.add.at(mean, (p, it), w * v)
    np.add.at(hist, (p, it, b), w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return Responses(np.where(total > 0, mean / total, np.nan), np.where(total[..., None] > 0, hist / total[..., None], np.nan))


def _metrics(a, b, experiment: str, keep: np.ndarray) -> np.ndarray:
    """(r2, rmse, wd) between pooled (mean, hist) pairs on the items in `keep`."""
    ok = keep & ~np.isnan(a[0]) & ~np.isnan(b[0])
    x, y = a[0][ok], b[0][ok]
    if len(x) == 0:
        return np.full(3, np.nan)
    varies = len(x) > 2 and x.std() > 1e-9 and y.std() > 1e-9
    r2 = np.corrcoef(x, y)[0, 1] ** 2 if varies else np.nan
    cdf = np.abs(np.cumsum(a[1][ok] - b[1][ok], -1)[:, :-1])
    return np.array([r2, np.sqrt(np.mean((x - y) ** 2)), cdf.sum(-1).mean() * BIN_WIDTH[experiment]])


def groups(experiment: str) -> dict[str, np.ndarray]:
    its = items(experiment)
    col = 2 if experiment == "state" else 4  # the described goal, or the goal being rated
    return {"all": np.ones(len(its), bool), **{g: np.array([i[col] == g for i in its]) for g in data.GOALS}}


def compare(df: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0, reference: str | None = None) -> pd.DataFrame:
    """One row per experiment, group of conditions and reasoner.

    With a `reference` reasoner, `rmse_vs_ref` is the difference in rmse (negative means closer
    to people than the reference), with an interval from the same resampled people.
    """
    rows = []
    for e in data.EXPERIMENTS:
        human = to_responses(data.human(e), e)
        n = len(human.mean)
        reasoners = {r: to_responses(g, e) for r, g in df[df["experiment"] == e].groupby("reasoner", sort=False)}
        rng = np.random.default_rng(seed)
        people = rng.integers(n, size=(n_boot, n))
        human_boot = [human.pooled(i) for i in people]
        sims = {r: ([x.pooled(rng.integers(len(x.mean), size=len(x.mean))) for _ in range(n_boot)]
                    if len(x.mean) > 1 else [x.pooled()] * n_boot) for r, x in reasoners.items()}
        halves = []
        for _ in range(min(n_boot, 500)):
            perm = rng.permutation(n)
            halves.append((human.pooled(perm[: n // 2]), human.pooled(perm[n // 2:])))
        for name, keep in groups(e).items():
            split = np.array([_metrics(a, b, e, keep) for a, b in halves])
            rows.append(_row(e, name, CEILING, split.mean(0), split, int(keep.sum())))
            boots = {r: np.array([_metrics(m, h, e, keep) for m, h in zip(sims[r], human_boot)]) for r in reasoners}
            for r, x in reasoners.items():
                mean = x.pooled()
                row = _row(e, name, r, _metrics(mean, human.pooled(), e, keep), boots[r], int((keep & ~np.isnan(mean[0])).sum()))
                if reference in reasoners and r != reference:
                    d = boots[r][:, 1] - boots[reference][:, 1]
                    ref = _metrics(reasoners[reference].pooled(), human.pooled(), e, keep)[1]
                    row |= dict(rmse_vs_ref=row["rmse"] - ref, rmse_vs_ref_lo=np.percentile(d, 2.5), rmse_vs_ref_hi=np.percentile(d, 97.5))
                rows.append(row)
    return pd.DataFrame(rows)


def _row(e, group, reasoner, point, boot, n_items) -> dict:
    def pct(col, q):
        return np.nan if np.isnan(col).all() else np.nanpercentile(col, q)

    out = dict(experiment=e, conditions=group, reasoner=reasoner, n_items=n_items)
    for i, m in enumerate(("r2", "rmse", "wd")):
        out |= {m: point[i], f"{m}_lo": pct(boot[:, i], 2.5), f"{m}_hi": pct(boot[:, i], 97.5)}
    return out


def item_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean answer to every item, people and reasoners side by side."""
    out = []
    for e in data.EXPERIMENTS:
        cols = {"Human": to_responses(data.human(e), e).pooled()[0]}
        cols |= {r: to_responses(g, e).pooled()[0] for r, g in df[df["experiment"] == e].groupby("reasoner", sort=False)}
        out.append(pd.DataFrame(items(e), columns=data.ITEM).assign(**cols))
    return pd.concat(out, ignore_index=True)


def targets(df: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """The conditions where the original model fails: each reasoner's mean and its distance from people's."""
    rng, rows = np.random.default_rng(seed), []
    for name, its in TARGETS.items():
        e = its[0][0]
        pos = [items(e).index(i) for i in its]
        human = to_responses(data.human(e), e).mean[:, pos]
        boot = np.array([human[rng.integers(len(human), size=len(human))].mean(0) for _ in range(n_boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        reasoners = {r: to_responses(g, e) for r, g in df[df["experiment"] == e].groupby("reasoner", sort=False)}
        for k, it in enumerate(its):
            base = dict(target=name, **dict(zip(data.ITEM, it)), human=human[:, k].mean(), human_lo=lo[k], human_hi=hi[k])
            for r, x in reasoners.items():
                m = x.pooled()[0][pos[k]]
                rows.append(dict(base, reasoner=r, mean=m, abs_error=abs(m - human[:, k].mean()), n_simulated=int((~np.isnan(x.mean[:, pos[k]])).sum())))
    return pd.DataFrame(rows)
