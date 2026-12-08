import random

import numpy as np
import pytest

from politeness_msa import data, examples, programs, stimuli

LAM, ALPHA = 2.0, 1.5  # the values written in the worked example


def _exact(name):
    """An example's posterior by exhaustive enumeration, as {query: {value: probability}}."""
    from collections import defaultdict

    from msa_core import webppl
    code = examples._ours(name).block("<START_WEBPPL_MODEL>", "<END_WEBPPL_MODEL>")
    res = webppl.run_program(webppl.prepare_program(code, samples=1, method="enumerate").replace(", samples: 1}", "}"), timeout=120)
    assert res.ok, res.error
    out = defaultdict(lambda: defaultdict(float))
    for s, p in zip(res.support, res.probs):
        for k, v in s.items():
            out[k][float(v)] += p
    return out


def test_reference_game_is_exactly_right():
    # Frank & Goodman's Figure 1 with a uniform prior and alpha = 1: P("blue") is 1/2 for the blue square and
    # 1/3 for the blue circle, so hearing "blue" the listener gives them 0.6 and 0.4.
    q = _exact("reference-game")
    assert q["query1"][1.0] == pytest.approx(0.6) and q["query2"][1.0] == pytest.approx(0.4)


def test_some_apples_is_exactly_right():
    # Values from an independent Python version of the book's Goodman & Stuhlmuller model.
    q = _exact("some-apples")
    assert dict(q["query1"]) == pytest.approx({1.0: 0.0795, 2.0: 0.4241, 3.0: 0.4963}, abs=1e-4)
    assert dict(q["query2"]) == pytest.approx({1.0: 0.3314, 2.0: 0.3976, 3.0: 0.2710}, abs=1e-4)


def test_examples_cite_their_source_and_keep_the_code_verbatim():
    for name, chapter in (("reference-game", "01-introduction"), ("some-apples", "02-pragmatics")):
        text = examples._ours(name).text
        assert f"https://www.problang.org/chapters/{chapter}.html" in text and "without changes" in text


def test_no_example_gives_the_answer_away():
    for name in examples.SETS:
        for experiment in data.EXPERIMENTS:
            text = " ".join(e.text.lower() for e in examples.example_set(name, experiment, random.Random(0)))
            for word in ("ironic", "irony", "sarcas", "goodwill"):
                assert word not in text
            if name == "held-out":
                for word in ("nice", "polite", "kind ", "literal_meaning", "hearts"):
                    assert word not in text, word


def test_answers_are_checked():
    with pytest.raises(ValueError, match="between 1 and 5"):
        programs.read_answers([{"query1": 0.3}], [1.0], "state")
    with pytest.raises(ValueError, match="missing"):
        programs.read_answers([{"query1": 0.3}], [1.0], "goal")
    vals, rescaled = programs.read_answers([{"query1": 80, "query2": True, "query3": 0.25}], [1.0], "goal")
    assert vals == {"honest": {0.8: 1.0}, "nice": {1.0: 1.0}, "mean": {0.25: 1.0}} and rescaled == ("honest",)


def test_caching_something_uncertain_does_not_leak_between_situations():
    code = """
var hearts_felt = mem(function({speaker}) { return uniformDraw([1, 2, 3, 4, 5]) });
var word_choice = cache(function(args) {
  var hearts = hearts_felt({speaker: args.speaker});
  return Infer({method: 'enumerate', model: function() { return flip(hearts / 5) ? 'good' : 'bad' }});
});
var model = function() {
  observe(word_choice({speaker: 'bob'}), 'good')
  return {query1: hearts_felt({speaker: 'bob'})}
}"""
    res = programs.run(code, particles=8000, seed=1)
    values, _ = programs.read_answers(res.support, res.probs, "state")
    assert np.allclose([values["hearts"].get(float(h), 0) for h in data.HEARTS], np.arange(1, 6) / 15, atol=0.03)


def test_mismatched_argument_names_are_caught():
    ok = "var g = mem(function({speaker, goal}) { return goal == 'nice' });\nvar model = function() { return {query1: g({speaker: 'a', goal: 'nice'})} }"
    assert programs.mismatched_arguments(ok) is None
    bad = ok.replace("{speaker, goal}", "{speaker, goal_name}")
    assert "goal_name" in programs.mismatched_arguments(bad)
    assert not programs.run(bad, particles=10).ok
    nested = "var f = function({x}) { return x }; // f({z: 1})\nvar g = function({y}) { return f({x: f({x: y})}) }"
    assert programs.mismatched_arguments(nested) is None
    for name in examples.HELD_OUT:
        assert programs.mismatched_arguments(examples._ours(name).text) is None
