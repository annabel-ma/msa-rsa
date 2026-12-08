import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance

from politeness_msa import analysis, data, label, yoon
from politeness_msa.offline import OfflineBackend


def _people_as(name):
    return pd.concat([data.human(e) for e in data.EXPERIMENTS]).assign(reasoner=name)


def test_people_match_themselves_and_a_constant_does_not():
    flat = _people_as("flat")
    flat["value"] = flat.groupby("experiment")["value"].transform("mean")
    c = analysis.compare(pd.concat([_people_as("copy"), flat]), n_boot=50, reference="flat").set_index(["experiment", "conditions", "reasoner"])
    for e in data.EXPERIMENTS:
        copy = c.loc[(e, "all", "copy")]
        assert copy["r2"] == pytest.approx(1) and copy["rmse"] == pytest.approx(0) and copy["wd"] == pytest.approx(0)
        assert copy["rmse_vs_ref"] < 0
        assert np.isnan(c.loc[(e, "all", "flat"), "r2"])  # a constant prediction has no correlation
        assert 0.8 < c.loc[(e, "all", analysis.CEILING), "r2"] < 1


def test_wasserstein_matches_scipy():
    a, b = np.array([[0.2, 0.3, 0.1, 0.4, 0.0]]), np.array([[0.1, 0.1, 0.1, 0.1, 0.6]])
    got = analysis._metrics((np.zeros(1), a), (np.zeros(1), b), "state", np.array([True]))[2]
    assert got == pytest.approx(wasserstein_distance(range(5), range(5), a[0], b[0]))


def test_the_authors_state_fit_runs_and_fits_people():
    """A short run of Yoon et al.'s data analysis (the paper reports r2 = 0.91 for its full run)."""
    post = yoon.fit("state", chains=2, samples=300, burn=300, seed=1)
    assert len(post) == 600 and {"speakerOptimality_NA_NA", "alpha_NA_NA", "weightKind_nice_NA"} <= set(post.columns)
    assert post["alpha_NA_NA"].between(0, 5).all() and post["speakerOptimality_NA_NA"].between(0, 20).all()
    s = yoon.posterior_predictive("state", post, draws=50)
    assert np.allclose(s.groupby(data.ITEM)["weight"].sum(), 1)
    c = analysis.compare(s, n_boot=20).query("experiment == 'state' and conditions == 'all' and reasoner == 'Fitted RSA'").iloc[0]
    assert c["r2"] > 0.8 and c["n_items"] == 15
    assert set(yoon.summary("state", post)["parameter"]) == set(post.columns) - {"chain"}


def test_the_authors_goal_fit_runs():
    post = yoon.fit("goal", chains=1, samples=3, burn=0)
    assert len(post) == 3 and set(post.columns) == {"speakerOptimality_NA_NA_NA", "alpha_NA_NA_NA", "chain"}
    s = yoon.posterior_predictive("goal", post, draws=2)
    assert np.allclose(s.groupby(data.ITEM)["weight"].sum(), 1) and set(s["query"]) == set(data.GOALS)


def test_missing_conditions_are_reported_not_filled_in():
    df = _people_as("partial").query("word != 'amazing'")
    c = analysis.compare(df, n_boot=20).query("experiment == 'state' and conditions == 'all' and reasoner == 'partial'").iloc[0]
    assert c["n_items"] == 12 and c["r2"] == pytest.approx(1)
    t = analysis.targets(df, n_boot=20)
    assert t.query("target == 'sarcasm'")["mean"].isna().all()


def test_target_human_means():
    t = analysis.targets(_people_as("copy"), n_boot=50)
    assert t.query("target == 'sarcasm'")["human"].iloc[0] == pytest.approx(2.2)
    assert (t["abs_error"] < 1e-9).all()


def test_labelling(tmp_path):
    for p in ("a/p0", "a/p1", "b/p0"):
        (tmp_path / p).mkdir(parents=True)
        (tmp_path / p / "model.wppl").write_text("var model = ...")
    assert len(label.label(tmp_path, OfflineBackend(), log=lambda *_: None)) == 3
    out = label.sheet(tmp_path, 2)
    hand = pd.read_csv(out / "labels.csv", dtype=str)
    hand[list(label.LABELS)] = [["1", "0", "0"], ["0", "0", "0"]]
    hand.to_csv(out / "labels.csv", index=False)
    a = label.agreement(tmp_path).set_index("label")
    assert a.loc["irony", "agreement"] == 0.5 and a.loc["linked_goals", "agreement"] == 1
    with pytest.raises(SystemExit):
        label.sheet(tmp_path, 2)


def test_discovery_report(tmp_path):
    from politeness_msa import discovery
    from politeness_msa.application import Politeness
    from msa_core.pipeline import MSAConfig, run_msa
    run = tmp_path / "msa"
    cells = [data.cells("state")[14], data.cells("goal")[24]]
    run_msa(Politeness(), cells, OfflineBackend(), MSAConfig(n_participants=2, k_background=1), run, log=lambda *_: None)
    label.label(run, OfflineBackend(), log=lambda *_: None)
    lab = pd.read_csv(run / "labels.csv")
    lab.loc[lab["program"] == "state-mean-amazing/p0", "irony"] = True
    lab.to_csv(run / "labels.csv", index=False)
    rsa_dir = tmp_path / "rsa"
    rsa_dir.mkdir()
    pd.DataFrame(dict(experiment=["state", "state"], model=["base", "base+irony"], vs_base=[0, 4.6])).to_csv(rsa_dir / "model_comparison.csv", index=False)
    r = discovery.report([run], rsa_dir)
    irony = r["term_rates"].set_index("term").loc["irony"]
    assert irony["share_where_it_matters"] == 0.5 and irony["n_where_it_matters"] == 2
    assert set(r["irony_and_answers"]["irony"]) == {True, False}
    assert list(r["extension_fits"]["model"]) == ["base+irony"]


def test_figures_render(tmp_path):
    import importlib.util

    from msa_core.pipeline import MSAConfig, run_msa

    from politeness_msa import baselines, paths
    spec = importlib.util.spec_from_file_location("make_figures", paths.PROJECT_ROOT / "scripts" / "make_figures.py")
    plots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plots)
    from politeness_msa.application import Politeness
    model = "offline"
    cells = [data.cells("state")[14], data.cells("state")[4], data.cells("state")[9], data.cells("goal")[24],
             data.cells("goal")[0], data.cells("goal")[12]]
    run = tmp_path / "msa-held-out" / model
    run_msa(Politeness(), cells, OfflineBackend(), MSAConfig(n_participants=2, k_background=1), run, log=lambda *_: None)
    baselines.run("direct", cells, OfflineBackend(), tmp_path / "lm-direct" / model, participants=2, log=lambda *_: None)
    df = plots.load(tmp_path, model)
    (tmp_path / "analysis" / model).mkdir(parents=True)
    analysis.compare(df, n_boot=20).to_csv(tmp_path / "analysis" / model / "comparison.csv", index=False)
    made = plots.make_all(tmp_path, model, tmp_path / "figures")
    assert {p.name for p in made} == {f"{k}_{model}.png" for k in ("scatter", "r2", "wd", "state", "scatter_compact")}
    assert all(p.stat().st_size > 10_000 for p in made)
