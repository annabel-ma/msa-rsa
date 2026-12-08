"""Compare people and models the way the paper does.

Input: long-format CSVs (see results.py); human data uses reasoner "Human" and
one `participant` id per person, with each of their 5 clicks as a row of
weight 0.2.

For every (scenario, query) "item", judgments are pooled across participants
(each participant contributes equal mass) and:

* R^2: squared Pearson correlation between the human and model mean judgment,
  across items, within each sport x query type (paper Fig. 6/7A-C).
* Wasserstein distance (WD): values are bucketed into 10 bins over 0-100, and
  WD is computed between the binned human and model distributions, in units of
  bins. Item WDs are averaged within query type, then across query types
  (paper Fig. 7D-F). Total variation distance (TVD) is reported the same way.
* Error bars: 95% CI over 1000 bootstrap resamples of human participants
  (with replacement). Human-human: 1000 random 50/50 splits of participants.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_BINS = 10
QTYPES = ("constant", "temporal", "prediction")


def load(paths_: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, dtype={"participant": str}) for p in paths_], ignore_index=True)
    df["participant"] = df["participant"].astype(str)
    df["item"] = df["scenario"] + "#q" + df["query"].astype(str)
    df["bin"] = np.clip((df["value"] // (100 / N_BINS)).astype(int), 0, N_BINS - 1)
    return df


@dataclass
class Tensor:
    """Per-participant binned judgments for one reasoner: H[p, i, b], mean M[p, i], presence P[p, i]."""
    participants: list[str]
    items: list[str]
    H: np.ndarray
    M: np.ndarray
    P: np.ndarray

    def pooled(self, counts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        c = np.ones(len(self.participants)) if counts is None else counts
        mass = np.einsum("p,pi->i", c, self.P)
        hist = np.einsum("p,pib->ib", c, self.H)
        with np.errstate(invalid="ignore", divide="ignore"):
            hist = hist / mass[:, None]
            mean = np.einsum("p,pi->i", c, self.M * self.P) / mass
        return hist, mean


def build_tensor(df: pd.DataFrame, items: list[str]) -> Tensor:
    parts = sorted(df["participant"].unique())
    pi = {p: k for k, p in enumerate(parts)}
    ii = {it: k for k, it in enumerate(items)}
    H = np.zeros((len(parts), len(items), N_BINS))
    S = np.zeros((len(parts), len(items)))
    W = np.zeros((len(parts), len(items)))
    d = df[df["item"].isin(ii)]
    for p, it, b, v, w in zip(d["participant"], d["item"], d["bin"], d["value"], d["weight"]):
        H[pi[p], ii[it], b] += w
        S[pi[p], ii[it]] += w * v
        W[pi[p], ii[it]] += w
    with np.errstate(invalid="ignore", divide="ignore"):
        H = H / np.where(W > 0, W, 1)[:, :, None]
        M = np.where(W > 0, S / np.where(W > 0, W, 1), 0)
    return Tensor(parts, items, H, M, (W > 0).astype(float))


def wd_bins(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """1-D Wasserstein distance between histograms on bins 0..N-1 (row-wise)."""
    return np.abs(np.cumsum(h1, axis=-1) - np.cumsum(h2, axis=-1)).sum(axis=-1)


def tvd(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(h1 - h2).sum(axis=-1)


def r2(x: np.ndarray, y: np.ndarray) -> float:
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2)


def _aggregate(per_item: np.ndarray, item_qtype: np.ndarray, qtypes: list[str]) -> dict[str, float]:
    out = {q: float(np.nanmean(per_item[item_qtype == q])) for q in qtypes}
    out["all"] = float(np.nanmean([out[q] for q in qtypes]))
    return out


def compare(df: pd.DataFrame, *, n_boot: int = 1000, seed: int = 0, human: str = "Human") -> pd.DataFrame:
    """One row per (experiment, sport, reasoner, qtype) incl. qtype='all' and the human split-half ceiling."""
    rng = np.random.default_rng(seed)
    rows = []
    for (exp, sport), g in df.groupby(["experiment", "sport"]):
        hum = g[g["reasoner"] == human]
        if hum.empty:
            continue
        items = sorted(set(hum["item"]))
        item_qtype = np.array([hum.loc[hum["item"] == it, "qtype"].iloc[0] for it in items])
        qtypes = [q for q in QTYPES if q in set(item_qtype)]
        H = build_tensor(hum, items)
        h_hist, h_mean = H.pooled()

        for reasoner, gm in g[g["reasoner"] != human].groupby("reasoner"):
            T = build_tensor(gm, items)
            m_hist, m_mean = T.pooled()
            wd_point = _aggregate(wd_bins(h_hist, m_hist), item_qtype, qtypes)
            tv_point = _aggregate(tvd(h_hist, m_hist), item_qtype, qtypes)
            boots_wd, boots_r2 = [], []
            for _ in range(n_boot):
                counts = np.bincount(rng.integers(0, len(H.participants), len(H.participants)),
                                     minlength=len(H.participants)).astype(float)
                bh, bm = H.pooled(counts)
                boots_wd.append(_aggregate(wd_bins(bh, m_hist), item_qtype, qtypes))
                boots_r2.append({q: r2(bm[item_qtype == q], m_mean[item_qtype == q]) for q in qtypes})
            for q in qtypes + ["all"]:
                sel = item_qtype == q if q != "all" else np.ones(len(items), bool)
                wds = [b[q] for b in boots_wd]
                r2s = [b[q] for b in boots_r2] if q != "all" else []
                rows.append(dict(
                    experiment=exp, sport=sport, reasoner=reasoner, qtype=q, n_items=int(sel.sum()),
                    r2=r2(h_mean[sel], m_mean[sel]),
                    r2_ci_lo=np.nanpercentile(r2s, 2.5) if r2s else np.nan,
                    r2_ci_hi=np.nanpercentile(r2s, 97.5) if r2s else np.nan,
                    wd=wd_point[q], wd_ci_lo=np.nanpercentile(wds, 2.5), wd_ci_hi=np.nanpercentile(wds, 97.5),
                    tvd=tv_point[q],
                ))

        # Human-human split-half ceiling.
        n = len(H.participants)
        if n >= 4:
            split_wd, split_tv, split_r2 = [], [], []
            for _ in range(n_boot):
                perm = rng.permutation(n)
                a = np.zeros(n); a[perm[: n // 2]] = 1
                b = 1 - a
                ha, ma = H.pooled(a)
                hb, mb = H.pooled(b)
                split_wd.append(_aggregate(wd_bins(ha, hb), item_qtype, qtypes))
                split_tv.append(_aggregate(tvd(ha, hb), item_qtype, qtypes))
                split_r2.append({q: r2(ma[item_qtype == q], mb[item_qtype == q]) for q in qtypes}
                                | {"all": r2(ma, mb)})
            for q in qtypes + ["all"]:
                wds = [s[q] for s in split_wd]
                r2s = [s[q] for s in split_r2]
                rows.append(dict(
                    experiment=exp, sport=sport, reasoner="Human split-half", qtype=q,
                    n_items=int((item_qtype == q).sum()) if q != "all" else len(items),
                    r2=float(np.nanmean(r2s)), r2_ci_lo=np.nanpercentile(r2s, 2.5), r2_ci_hi=np.nanpercentile(r2s, 97.5),
                    wd=float(np.nanmean(wds)), wd_ci_lo=np.nanpercentile(wds, 2.5), wd_ci_hi=np.nanpercentile(wds, 97.5),
                    tvd=float(np.nanmean([s[q] for s in split_tv])),
                ))
    return pd.DataFrame(rows)


def cross_reasoner_r2(df: pd.DataFrame) -> pd.DataFrame:
    """R^2 between every pair of reasoners' mean judgments (paper Fig. 7A-C heatmaps)."""
    rows = []
    for (exp, sport, qtype), g in df.groupby(["experiment", "sport", "qtype"]):
        means = (g.assign(wv=g["value"] * g["weight"])
                   .groupby(["reasoner", "item"])[["wv", "weight"]].sum())
        means = (means["wv"] / means["weight"]).unstack("item")
        for a in means.index:
            for b in means.index:
                x, y = means.loc[a].to_numpy(float), means.loc[b].to_numpy(float)
                rows.append(dict(experiment=exp, sport=sport, qtype=qtype, a=a, b=b, r2=r2(x, y)))
    return pd.DataFrame(rows)


def item_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD across participants' means per item and reasoner, for scatterplots (Fig. 6)."""
    d = df.assign(wv=df["value"] * df["weight"])
    per_p = d.groupby(["experiment", "sport", "qtype", "item", "reasoner", "participant"])[["wv", "weight"]].sum()
    per_p = (per_p["wv"] / per_p["weight"]).rename("mean").reset_index()
    pooled = d.groupby(["experiment", "sport", "qtype", "item", "reasoner"])[["wv", "weight"]].sum()
    pooled = (pooled["wv"] / pooled["weight"]).rename("pooled_mean")
    sd = per_p.groupby(["experiment", "sport", "qtype", "item", "reasoner"])["mean"].std().rename("sd_over_participants")
    return pd.concat([pooled, sd], axis=1).reset_index()


PAPER_FIG7 = Path(__file__).resolve().parent.parent / "resources" / "paper-fig7-r2.csv"


def paper_check(df: pd.DataFrame, paper: pd.DataFrame | None = None, *, n_boot: int = 500, seed: int = 0,
                tol: float = 0.05) -> pd.DataFrame:
    """Compare our cross-reasoner R^2 with the values printed in the paper's Fig. 7A-B.

    For every (experiment, sport, query type, pair of reasoners) cell in the paper that we
    have both reasoners for, report our R^2 and a 95% interval from resampling each
    reasoner's participants (simulated or human) with replacement. That interval only
    covers our sampling noise, not the paper's own, so it is a strict test.

    verdict = "agrees" when the paper's value is inside our interval or within `tol` of
    ours (near R^2 = 1 the interval can be tiny, so a gap of 0.02 would otherwise count as
    a disagreement), otherwise "differs".
    """
    paper = pd.read_csv(PAPER_FIG7) if paper is None else paper
    paper = paper[paper["a"] != paper["b"]]
    rng = np.random.default_rng(seed)
    d = df.assign(wv=df["value"] * df["weight"])
    pm = d.groupby(["experiment", "sport", "qtype", "reasoner", "item", "participant"])[["wv", "weight"]].sum()
    pm = (pm["wv"] / pm["weight"]).rename("m").reset_index()
    rows = []
    for (exp, sport, qtype), g in pm.groupby(["experiment", "sport", "qtype"]):
        cells = paper[(paper["experiment"] == exp) & (paper["sport"] == sport) & (paper["qtype"] == qtype)]
        have = set(g["reasoner"])
        cells = cells[cells["a"].isin(have) & cells["b"].isin(have)]
        if cells.empty:
            continue
        items = sorted(g["item"].unique())
        # items x participants matrix per reasoner (NaN where a participant didn't answer an item)
        mats = {r: gg.pivot(index="item", columns="participant", values="m").reindex(items).to_numpy()
                for r, gg in g.groupby("reasoner")}
        with np.errstate(all="ignore"):
            point = {r: np.nanmean(m, axis=1) for r, m in mats.items()}
            boots = {r: np.stack([np.nanmean(m[:, rng.integers(0, m.shape[1], m.shape[1])], axis=1)
                                  for _ in range(n_boot)]) for r, m in mats.items()}
        for c in cells.itertuples():
            bs = np.array([r2(boots[c.a][k], boots[c.b][k]) for k in range(n_boot)])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            ours = r2(point[c.a], point[c.b])
            inside = lo <= c.r2 <= hi
            rows.append(dict(experiment=exp, sport=sport, qtype=qtype, a=c.a, b=c.b, paper=c.r2, ours=ours,
                             lo=lo, hi=hi, diff=ours - c.r2,
                             n_items=int(np.sum(~np.isnan(point[c.a]) & ~np.isnan(point[c.b]))),
                             verdict="agrees" if inside or abs(ours - c.r2) <= tol else "differs"))
    return pd.DataFrame(rows)
