"""Yoon, Tessler, Goodman & Frank's (2016) politeness model and data analysis, run as the
authors wrote them (see yoon/README.md for the sources and every change made to them).

  pRSA.wppl        the model (listener0, speaker1, listener1)
  bda_state.wppl   Bayesian data analysis of state inference (Experiment 2)
  bda_goal.wppl    Bayesian data analysis of goal inference (Experiment 3)

Python only passes data in, as rwebppl did (`dataFromR`), and reads the results back.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from msa_core.webppl import webppl_command

from . import data

HERE = Path(__file__).parent / "yoon"
# The model's names for the goals, by the experiments' names (goalDictionary in the authors' code).
GOAL_KEY = {"honest": "honesty", "nice": "kindness", "mean": "meanness"}
# Iterations reported in the paper: "2 MCMC chains for 100,000 iterations, discarding the first
# 50,000" (state) and "for 40,000 iterations, discarding the first 20,000" (goals).
PAPER_MCMC = {"state": dict(samples=50_000, burn=50_000), "goal": dict(samples=20_000, burn=20_000)}
# Prior ranges in the authors' code: bda_state.wppl (alpha 0-5) and bda_goal.wppl (alpha 0-10).
RANGES = {"speakerOptimality": (0, 20), "alpha": (0, 5)}


def literal_semantics() -> dict:
    """The `literalSemantics` table the model reads: P(word is true of s hearts), s = 1..5.

    The authors' notebook passes a point estimate per word and state from their Binomial model
    with a uniform prior. We pass that posterior's mean, (yes + 1) / (n + 2), because its mode,
    yes / n, is exactly 0 for three cells, which would make words people said impossible.
    """
    m = data.literal_meaning()
    return {"state": list(data.HEARTS), **{w: m[i].tolist() for i, w in enumerate(data.WORDS)}}


def _program(payload: dict, files: list[str], tail: str) -> str:
    head = f"var dataFromR = JSON.parse({json.dumps(json.dumps(payload))});\n"
    return head + "\n".join((HERE / f).read_text() for f in files) + "\n" + tail


def _run(program: str, *, seed: int = 0, timeout: float | None = None):
    with tempfile.NamedTemporaryFile("w", suffix=".wppl", delete=False) as f:
        f.write(program)
    try:
        proc = subprocess.run([*webppl_command(), f.name, "--random-seed", str(seed)],
                              capture_output=True, text=True, timeout=timeout)
    finally:
        Path(f.name).unlink(missing_ok=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise RuntimeError(f"WebPPL failed:\n{(proc.stderr or proc.stdout)[-3000:]}")


# ---------------------------------------------------------------- predictions

_PREDICT = """
var answers = map(function(c){
  var d = listener1(c.exptCondition, c.rsaParameters);
  return c.exptCondition.state ?
    _.fromPairs(map(function(g){
      var m = marginalize(d, g);
      return [g, map(function(v){ return [v, Math.exp(m.score(v))] }, m.support())];
    }, ["honesty", "kindness", "meanness"])) :
    map(function(v){ return [v, Math.exp(d.score(v))] }, d.support());
}, dataFromR.conditions);
console.log("RESULT " + JSON.stringify(answers));
"""


def condition(experiment: str, word: str, hearts: int = 0, weights: dict | None = None) -> dict:
    """An `exptCondition` for listener1. State inference needs the speaker's goal weights."""
    if experiment == "state":
        return {"state": False, "utterance": word, "goalWeights": {GOAL_KEY[g]: weights[g] for g in data.GOALS}}
    return {"state": hearts, "utterance": word, "goalWeights": False}


def predict(conds: list[dict], params: list[dict], *, seed: int = 0) -> list[dict]:
    """listener1's answer for each (exptCondition, {speakerOptimality, alpha}) pair.

    State inference: {"hearts": {hearts: p}}. Goal inference: {goal: {weight: p}} per goal.
    """
    if not conds:
        return []
    payload = {"literalSemantics": literal_semantics(),
               "conditions": [{"exptCondition": c, "rsaParameters": p} for c, p in zip(conds, params)]}
    out = []
    for c, a in zip(conds, _run(_program(payload, ["pRSA.wppl"], _PREDICT), seed=seed)):
        if c["state"]:
            out.append({g: {float(v): p for v, p in a[GOAL_KEY[g]]} for g in data.GOALS})
        else:
            out.append({"hearts": {float(v): p for v, p in a}})
    return out


# ---------------------------------------------------------------- fitting

_FIT = """
var r = Infer({method: "MCMC", samples: dataFromR.samples, burn: dataFromR.burn, model: dataAnalysis});
var keep = function(s){
  return _.fromPairs(filter(function(kv){ return kv[0].indexOf("posteriorPredictive") != 0 }, _.toPairs(s)));
};
console.log("RESULT " + JSON.stringify(map(function(s){ return [keep(s), Math.exp(r.score(s))] }, r.support())));
"""


def _fit_data(experiment: str) -> list[dict]:
    """Participants' answers in the form the authors' analysis code reads."""
    h = data.human(experiment)
    if experiment == "state":  # state_sites.csv: goal, utterance, state
        return [dict(goal=r.goal, utterance=r.word, state=int(r.value)) for r in h.itertuples()]
    # goal_unknown_rounded.csv: true_state, utterance, goal, roundval (rating rounded to a weight bin)
    return [dict(true_state=int(r.hearts), utterance=r.word, goal=r.query, roundval=float(data.BINS[b]))
            for r, b in zip(h.itertuples(), data.rating_bin(h["value"]))]


def run_chain(experiment: str, *, samples: int, burn: int, seed: int) -> pd.DataFrame:
    """One MCMC chain of the authors' data analysis: posterior samples of the parameters."""
    payload = {"literalSemantics": literal_semantics(), "data": _fit_data(experiment), "samples": samples, "burn": burn}
    res = _run(_program(payload, ["pRSA.wppl", f"bda_{experiment}.wppl"], _FIT), seed=seed)
    df = pd.DataFrame([s for s, _ in res])
    # Repeated states (rejected proposals) are merged by WebPPL; expand them back into a chain.
    counts = np.rint(np.array([p for _, p in res]) * samples).astype(int)
    return df.loc[df.index.repeat(counts)].reset_index(drop=True)


def fit(experiment: str, *, chains: int = 2, samples: int | None = None, burn: int | None = None,
        seed: int = 0) -> pd.DataFrame:
    """Independent chains run in parallel. Returns their samples with a `chain` column."""
    mc = PAPER_MCMC[experiment] | {k: v for k, v in dict(samples=samples, burn=burn).items() if v is not None}
    with ThreadPoolExecutor(chains) as pool:
        runs = list(pool.map(lambda c: run_chain(experiment, seed=seed + c, **mc), range(chains)))
    return pd.concat([r.assign(chain=c) for c, r in enumerate(runs)], ignore_index=True)


def _hdi(x: np.ndarray, mass: float = 0.95) -> tuple[float, float]:
    x = np.sort(x)
    k = int(np.floor(mass * len(x)))
    i = np.argmin(x[k:] - x[: len(x) - k])
    return float(x[i]), float(x[i + k])


def rhat(chains: list[np.ndarray]) -> float:
    """Split R-hat across chains of equal length."""
    n = min(map(len, chains)) // 2
    parts = np.array([c[s * n:(s + 1) * n] for c in chains for s in (0, 1)])
    within, between = parts.var(1, ddof=1).mean(), n * parts.mean(1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * within + between / n) / within))


def summary(experiment: str, posterior: pd.DataFrame) -> pd.DataFrame:
    """Per parameter: MAP (posterior density mode), 95% HDI as in the paper, and R-hat."""
    from scipy.stats import gaussian_kde

    rows = []
    for col in [c for c in posterior.columns if c != "chain"]:
        x = posterior[col].to_numpy(float)
        grid = np.linspace(x.min(), x.max(), 512)
        lo, hi = _hdi(x)
        rows.append(dict(experiment=experiment, parameter=col, map=float(grid[gaussian_kde(x)(grid).argmax()]),
                         hdi_lo=lo, hdi_hi=hi, mean=float(x.mean()),
                         rhat=rhat([g[col].to_numpy(float) for _, g in posterior.groupby("chain")])))
    return pd.DataFrame(rows)


def _rsa_params(row) -> dict:
    """speakerOptimality and alpha from a posterior sample (keys like `alpha_NA_NA`)."""
    return {k: float(next(v for c, v in row.items() if c.split("_")[0] == k)) for k in RANGES}


def posterior_predictive(experiment: str, posterior: pd.DataFrame, *, draws: int = 500, seed: int = 0,
                         reasoner: str = "Fitted RSA") -> pd.DataFrame:
    """Predicted answers averaged over `draws` posterior samples, as rows of the shared table."""
    pick = posterior.sample(min(draws, len(posterior)), random_state=seed)
    conds, params, keys = [], [], []
    for _, row in pick.iterrows():
        rsa = _rsa_params(row)
        for cell in data.cells(experiment):
            if experiment == "state":
                weights = {g: float(row[f"weight{k}_{cell['goal']}_NA"])
                           for g, k in (("honest", "Honest"), ("nice", "Kind"), ("mean", "Mean"))}
                conds.append(condition("state", cell["word"], weights=weights))
            else:
                conds.append(condition("goal", cell["word"], cell["hearts"]))
            params.append(rsa)
            keys.append(cell)
    total: dict = {}
    for cell, ans in zip(keys, predict(conds, params, seed=seed)):
        for q, dist in ans.items():
            for v, p in dist.items():
                k = (*(cell[c] for c in data.CELL), q, v)
                total[k] = total.get(k, 0.0) + p / len(pick)
    rows = [dict(reasoner=reasoner, **dict(zip(data.CELL, k[:4])), query=k[4], participant="0", value=k[5], weight=p)
            for k, p in total.items()]
    return pd.DataFrame(rows, columns=data.FIELDS)
