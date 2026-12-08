import numpy as np
import pytest
from msa_core.pipeline import MSAConfig, run_msa

from politeness_msa import application, baselines, data, examples, stimuli, yoon
from politeness_msa.offline import OfflineBackend

QUIET = dict(log=lambda *_: None)
CELLS = [data.cells("state")[14], data.cells("goal")[0]]


def test_scenarios_can_be_read_back():
    for e in data.EXPERIMENTS:
        for c in data.cells(e):
            for explicit in (False, True):
                s = stimuli.make(c, 3, explicit)
                assert stimuli.parse(s.block()) == s


def test_explicit_version_only_adds_the_description():
    for c in data.cells("state")[:3] + data.cells("goal")[:3]:
        story, explicit = stimuli.make(c, 5).text(), stimuli.make(c, 5, True).text()
        assert explicit.replace("\n" + stimuli.EXPLICIT, "") == story
    for word in ("iron", "sarcas", "opposite"):
        assert word not in stimuli.EXPLICIT.lower()


@pytest.mark.parametrize("example_set,description", [("held-out", "story"), ("held-out", "explicit")])
def test_msa_runs_end_to_end(tmp_path, example_set, description):
    app = application.Politeness(example_set, description)
    jobs = run_msa(app, CELLS, OfflineBackend(), MSAConfig(n_participants=2, k_background=2), tmp_path, **QUIET)
    assert all(j.ok for j in jobs)
    df = data.read_samples([tmp_path / "samples.csv"])
    assert set(df["reasoner"]) == {app.reasoner}
    assert ("explicit" in app.reasoner) == (description == "explicit")
    assert (stimuli.EXPLICIT in app.scenario_block(CELLS[0], 0)) == (description == "explicit")
    sums = df.groupby([*data.ITEM, "participant"])["weight"].sum()
    assert len(sums) == 2 * (1 + 3) and np.allclose(sums, 1)


def test_the_prompts_contain_the_helper_and_the_scenario():
    app = application.Politeness()
    assert "literal_meaning" in app.system_prompt()
    for word in ("ironic", "sarcas", "nice", "polite"):
        assert word not in application.EXTRA_INSTRUCTIONS.lower()


@pytest.mark.parametrize("kind", baselines.KINDS)
@pytest.mark.parametrize("explicit", [False, True])
def test_baselines_run_end_to_end(tmp_path, kind, explicit):
    df = baselines.run(kind, CELLS, OfflineBackend(), tmp_path, participants=2, explicit=explicit, **QUIET)
    assert set(df["reasoner"]) == {baselines.REASONER[kind] + (" (explicit)" if explicit else "")}
    assert (stimuli.EXPLICIT in (tmp_path / "prompt_example.txt").read_text()) == explicit
    assert np.allclose(df.groupby([*data.ITEM, "participant"])["weight"].sum(), 1)
    assert set(df["query"]) == {"hearts", *data.GOALS}


def test_lm_rsa_runs_yoons_model_with_the_chosen_parameters():
    ss = [stimuli.make(data.cells("state")[3], 0), stimuli.make(data.cells("goal")[7], 0)]
    ps = [dict(rationality=2.0, heart_value=1.5, honest=0.2, nice=0.9, mean=0.1), dict(rationality=2.0, heart_value=1.5)]
    got = baselines.rsa_answers(ss, ps)
    expected = yoon.predict([yoon.condition("state", ss[0].word, weights=dict(honest=0.2, nice=0.9, mean=0.1)),
                             yoon.condition("goal", ss[1].word, ss[1].hearts)],
                            [dict(speakerOptimality=2.0, alpha=1.5)] * 2)
    assert got == expected
    assert set(got[0]) == {"hearts"} and set(got[1]) == set(data.GOALS)


def test_the_baseline_prompt_is_the_msa_template_with_one_answer_per_question():
    from msa_core import lm_only
    for c in (data.cells("state")[0], data.cells("goal")[0]):
        s = stimuli.make(c, 0)
        prompt = baselines.judgment_prompt(s, cot=False)
        assert prompt.startswith(baselines.INSTRUCTIONS[s.experiment]) and s.background in prompt
        assert "0-100" not in prompt and "RESPONSE5" not in prompt and lm_only.COT_SENTENCE not in prompt
        assert lm_only.COT_SENTENCE in baselines.judgment_prompt(s, cot=True)
        for i, q in enumerate(s.questions, 1):
            assert f"Query {i}: {q}" in prompt and f'"query{i}": RESPONSE' in prompt


def test_reading_judgments():
    p = baselines.parse_judgment
    assert p('I think {"query1": 2}. No: {"query1": "4",}', "state") == {"hearts": 4.0}
    assert p('{"query1": [3]}', "state") == {"hearts": 3.0}
    assert p('{"query1": 7}', "state") is None
    assert p('{"query1": 0.2, "query2": 0.9, "query3": 1}', "goal") == {"honest": 0.2, "nice": 0.9, "mean": 1.0}
    assert p('{"query1": 20, "query2": 90, "query3": 1}', "goal") is None
    assert p("no answer", "goal") is None


def test_reading_rsa_parameters():
    ok = '{"rationality": 3, "heart_value": 2, "honest": 0.1, "nice": 0, "mean": 1}'
    assert baselines.parse_rsa("so\n```json\n" + ok + "\n```", "state")["mean"] == 1
    assert baselines.parse_rsa(ok.replace("3,", "30,"), "state") is None
    assert baselines.parse_rsa(ok.replace('"heart_value": 2', '"heart_value": 7'), "state") is None  # alpha is 0-5
    assert baselines.parse_rsa('{"rationality": 3, "heart_value": 2}', "goal") == {"rationality": 3.0, "heart_value": 2.0}
    assert baselines.parse_rsa('{"rationality": 3, "heart_value": 2}', "state") is None


def test_direct_without_a_forced_start_asks_for_json_only(tmp_path):
    seen = []
    class NoPrefill(OfflineBackend):
        supports_prefill = False
        def _generate(self, requests):
            seen.extend(requests)
            return super()._generate(requests)
    baselines.run("direct", CELLS, NoPrefill(), tmp_path, participants=1, **QUIET)
    assert all(r.prefill is None and baselines.JSON_ONLY in r.user and r.max_tokens == 64 for r in seen)
    seen.clear()
    class WithPrefill(NoPrefill):
        supports_prefill = True
    baselines.run("direct", CELLS, WithPrefill(), tmp_path, participants=1, **QUIET)
    assert all(r.prefill and baselines.JSON_ONLY not in r.user for r in seen)
