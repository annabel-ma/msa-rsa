"""Do the terms MSA adds to its programs improve Yoon et al.'s model?

The main comparison uses only Yoon et al.'s model as a baseline. Its extensions (irony,
linked goals) are reported here, next to evidence that MSA's programs add the same
terms, so that adding a term to Yoon's model is justified by what MSA did.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import data

# Where each term should matter: (experiment, condition names) as in stimuli.Scenario.name
WHERE = {
    "irony": ("state", ["state-mean-amazing", "state-mean-good"]),
    "linked_goals": ("goal", ["goal-5-amazing", "goal-1-terrible"]),
    "separate_meanness": ("state", ["state-mean-amazing", "state-mean-terrible"]),
}
EXTENSION = {"irony": "base+irony", "linked_goals": "base+linked"}


def _labels(run: Path) -> pd.DataFrame:
    df = pd.read_csv(run / "labels.csv")
    df[["condition", "participant"]] = df["program"].str.extract(r"^(.+)/p(\d+)$")
    df["experiment"] = df["condition"].str.split("-").str[0]
    return df


def term_rates(runs: list[Path]) -> pd.DataFrame:
    """How often programs contain each term: overall, in the relevant experiment, and where it should matter."""
    rows = []
    for run in runs:
        df = _labels(run)
        for term, (exp, where) in WHERE.items():
            in_exp, at = df[df["experiment"] == exp], df[df["condition"].isin(where)]
            rows.append(dict(run=run.parent.name, term=term, programs=len(df), share=df[term].mean(),
                             share_in_experiment=in_exp[term].mean(), where_it_matters=", ".join(where),
                             share_where_it_matters=at[term].mean(), n_where_it_matters=len(at)))
    return pd.DataFrame(rows)


def irony_and_answers(runs: list[Path]) -> pd.DataFrame:
    """Mean hearts for a mean "amazing", in programs with and without an irony term."""
    rows = []
    for run in runs:
        lab = _labels(run).query("condition == 'state-mean-amazing'")
        s = data.read_samples([run / "samples.csv"]).query("experiment == 'state' and goal == 'mean' and word == 'amazing'")
        means = s.assign(x=s["value"] * s["weight"]).groupby("participant")["x"].sum()
        lab = lab.assign(hearts=lab["participant"].map(means))
        for has, g in lab.groupby("irony"):
            rows.append(dict(run=run.parent.name, irony=bool(has), programs=len(g), mean_hearts=g["hearts"].mean()))
    return pd.DataFrame(rows)


def extension_fits(rsa_dir: Path) -> pd.DataFrame:
    """Held-out fit of each extension relative to Yoon et al.'s model (from `polite rsa`)."""
    cv = pd.read_csv(rsa_dir / "model_comparison.csv")
    return cv[cv["model"] != "base"].reset_index(drop=True)


def report(runs: list[Path], rsa_dir: Path) -> dict[str, pd.DataFrame]:
    out = {"term_rates": term_rates(runs), "irony_and_answers": irony_and_answers(runs)}
    if (rsa_dir / "model_comparison.csv").exists():
        out["extension_fits"] = extension_fits(rsa_dir)
    return out



