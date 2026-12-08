"""Human data from Yoon, Tessler, Goodman & Frank (2016).

The authors' repository (github.com/ejyoon/polgrice) has no license, so the CSVs
are downloaded at a pinned commit rather than copied into this repository.

Experiments, as this code names them:
  literal  Exp. 1: does word w describe a feeling of s hearts? (yes/no)
  state    Exp. 2: given the speaker's goal and word, how did they feel? (1-5 hearts)
  goal     Exp. 3: given the feeling and word, how likely is each goal? (0-1 sliders)

Every reasoner, people included, is stored in one long table (`FIELDS`), with one
row per sample. `weight` sums to 1 within each (cell, query, participant), so each
participant counts equally.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from functools import cache

import numpy as np
import pandas as pd

from . import paths

COMMIT = "91c7d26ac8c1b6c3e146eb5de3a3b2f586534212"
URL = f"https://raw.githubusercontent.com/ejyoon/polgrice/{COMMIT}/experiment/data_analysis/data/"
FILES = {
    "literalSemantics.csv": "c0cc5dad28a448a4848a215a5d18bf42791b77aa05a3b286822bbe5b126f8dd0",
    "state_sites.csv": "2ce3571c7bae52e88125dcf4a910109dfea67bc49e7d9df51157ed058850719f",
    "goal_sites.csv": "65bb40d49e5163fd2b200819a9a37d3d83a9f3655c848034c6a303b98837e65b",
}

WORDS = ("terrible", "bad", "okay", "good", "amazing")
HEARTS = (1, 2, 3, 4, 5)
GOALS = ("honest", "nice", "mean")
EXPERIMENTS = ("state", "goal")
# The goal weights Yoon et al.'s model considers (weightBins), also the five bins of slider ratings.
BINS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])


def rating_bin(values) -> np.ndarray:
    """Bin index for 0-1 slider ratings. Ratings are multiples of 1/40, so 0.2 goes to the 0.2-0.4 bin."""
    return np.minimum(np.floor(np.asarray(values, float) * len(BINS) + 1e-9).astype(int), len(BINS) - 1)

# `goal` is the described goal in the state experiment ("" in the goal experiment);
# `hearts` is the known feeling in the goal experiment (0 in the state experiment).
# `query` is "hearts" in the state experiment and a goal name in the goal experiment.
CELL = ["experiment", "word", "goal", "hearts"]
ITEM = CELL + ["query"]
FIELDS = ["reasoner", *ITEM, "participant", "value", "weight"]


def fetch(force: bool = False) -> None:
    paths.DATA.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = paths.DATA / name
        if path.exists() and not force:
            continue
        with urllib.request.urlopen(URL + name, timeout=60) as r:
            raw = r.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError(f"{name} does not match the expected checksum")
        path.write_bytes(raw)


def _read(name: str) -> pd.DataFrame:
    path = paths.DATA / name
    if not path.exists():
        fetch()
    return pd.read_csv(path, dtype={"subid": str})


def _split_shared_ids(df: pd.DataFrame, item: list[str]) -> pd.Series:
    """Participant ids, giving each complete set of trials its own id.

    In every file one id has exactly two complete sets of trials. They are two people:
    the raw files have 35 (state) and 45 (goal) distinct workers, as in the paper.
    """
    nth = df.groupby(["subid", *item]).cumcount()
    return df["subid"] + nth.map(lambda k: "" if k == 0 else f"-{k + 1}")


@cache
def literal_counts() -> tuple[np.ndarray, np.ndarray]:
    """(yes, n) arrays, words x hearts, from Exp. 1."""
    df = _read("literalSemantics.csv")
    yes, n = np.zeros((5, 5)), np.zeros((5, 5))
    for (w, s), g in df.groupby(["utterance", "state"])["judgment"]:
        yes[WORDS.index(w), int(s) - 1] = g.sum()
        n[WORDS.index(w), int(s) - 1] = len(g)
    return yes, n


def literal_meaning() -> np.ndarray:
    """P(word describes s hearts), words x hearts.

    The posterior mean under a uniform prior, (yes + 1) / (n + 2). The authors'
    fitting code also puts a uniform prior on each probability. Unlike the raw
    proportion it is never exactly 0, so no word has a utility of -infinity.
    """
    yes, n = literal_counts()
    return (yes + 1) / (n + 2)


@cache
def human(experiment: str, site: str = "US", as_published: bool = False) -> pd.DataFrame:
    """Human responses in the shared long format (one response per participant and item).

    The public goal-inference CSV has a labelling error. Two people share id 22, and
    the second one's sliders were labelled with the first one's (randomised) order,
    which swaps their "nice" and "mean" ratings. The authors' raw files confirm this
    (`tests/test_private_data.py`). We swap them back unless `as_published` is set.
    """
    if experiment == "state":
        df = _read("state_sites.csv").query("site == @site")
        out = pd.DataFrame(dict(
            word=df["utterance"], goal=df["goal"], hearts=0, query="hearts",
            participant=_split_shared_ids(df, ["utterance", "goal"]), value=df["state"].astype(float),
        ))
    elif experiment == "goal":
        df = _read("goal_sites.csv").query("site == @site")
        out = pd.DataFrame(dict(
            word=df["utterance"], goal="", hearts=df["true_state"].astype(int), query=df["goal"],
            participant=_split_shared_ids(df, ["utterance", "true_state", "goal"]),
            value=df["goal_prob"].astype(float),
        ))
        if site == "US" and not as_published:
            who = out["participant"] == "22-2"
            out.loc[who, "query"] = out.loc[who, "query"].replace({"nice": "mean", "mean": "nice"})
    else:
        raise ValueError(experiment)
    return out.assign(reasoner="Human", experiment=experiment, weight=1.0)[FIELDS].reset_index(drop=True)


def human_by_context(experiment: str) -> pd.DataFrame:
    """Human responses with the scenario (`context`) each one was about.

    Only the authors' raw per-participant files record this. They were shared for
    this project and must not be redistributed, so they live in `data/private/`
    (git-ignored). Everything else in the project runs on the public CSVs.
    """
    root = paths.DATA / "private" / "hashed" / f"{experiment}_inference_data" / "production-results"
    files = sorted(root.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No raw participant files in {root} (see README, 'Private data')")
    rows = []
    for f in files:
        rec = json.loads(f.read_text())
        d, pid = rec["answers"]["data"], rec["WorkerId"]
        for i, (context, word) in enumerate(zip(d["domain"], d["utterance"])):
            base = dict(reasoner="Human", experiment=experiment, word=word, participant=pid, weight=1.0, context=context)
            if experiment == "state":
                rows.append(dict(base, goal=d["goal"][i], hearts=0, query="hearts", value=d["judgment"][i] / 20))
            else:
                rows += [dict(base, goal="", hearts=int(d["state"][i].removeprefix("heart")), query=d[f"goal{k}"],
                              value=float(d[f"goalProb{k}"][i])) for k in range(3)]
    return pd.DataFrame(rows)[[*FIELDS, "context"]]


def cells(experiment: str) -> list[dict]:
    """The 15 (state) or 25 (goal) conditions."""
    if experiment == "state":
        return [dict(experiment="state", word=w, goal=g, hearts=0) for g in GOALS for w in WORDS]
    return [dict(experiment="goal", word=w, goal="", hearts=s) for s in HEARTS for w in WORDS]


def queries(experiment: str) -> list[str]:
    return ["hearts"] if experiment == "state" else list(GOALS)


def read_samples(paths_: list) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, keep_default_na=False, dtype={"participant": str}) for p in paths_],
                   ignore_index=True)
    return df.astype({"hearts": int, "value": float, "weight": float})[FIELDS]
