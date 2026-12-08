"""The pipeline on a two-line toy application, with a scripted LLM. Doubles as a minimal usage example."""
import json

import pytest

from msa_core import webppl
from msa_core.application import Application, Outcome
from msa_core.examples import load_example
from msa_core.llm import CachedBackend
from msa_core.pipeline import MSAConfig, run_msa
from msa_core.sampling import sample_until_parsed

GOOD = "<START_WEBPPL_MODEL>\nvar model = function() { return {query1: flip(0.5) ? 1 : 0} }\nvar posterior = Infer({model: model, method: 'MCMC'});\nviz(posterior);\n<END_WEBPPL_MODEL>"
BAD = GOOD.replace("flip(0.5)", "undefined_function()")


class Coin(Application):
    def tag(self, item): return f"coin|{item}"
    def dir_name(self, item): return item
    def scenario_block(self, item, participant): return f"<START_SCENARIO>\nA {item} coin. Is it heads?\n<END_SCENARIO>"
    def examples(self, item, participant): return [load_example("e1-e2", "diving")]

    def run_program(self, item, code, *, seed, cfg):
        res = webppl.run_model(code, samples=cfg.samples or 200, random_seed=seed)
        if not res.ok:
            return Outcome(error=res.error, program=res.program)
        return Outcome(sum(p * s["query1"] for s, p in zip(res.support, res.probs)), program=res.program)

    def save(self, jobs, out_dir):
        (out_dir / "answers.json").write_text(json.dumps({j.tag: j.outcome.answers for j in jobs if j.ok}))


class Scripted(CachedBackend):
    name = fingerprint = "scripted"

    def _generate(self, requests):
        out = []
        for r in requests:
            if r.user.startswith("You are given a scenario"):
                out.append("Rating: 7/10")
            elif "Write a world model in WebPPL" in r.user:
                out.append(BAD if r.sample_id.endswith("model0") else GOOD)
            elif "Write a natural language description" in r.user:
                out.append("<START_SCRATCHPAD>\nA coin.\n<END_SCRATCHPAD>")
            else:
                out.append("<START_LANGUAGE_TO_WEBPPL_CODE>\nheads()\n<END_LANGUAGE_TO_WEBPPL_CODE>")
        return out


def test_pipeline_runs_an_application_and_resamples_broken_programs(tmp_path):
    jobs = run_msa(Coin(), ["fair"], Scripted(), MSAConfig(n_participants=2, k_background=2), tmp_path, log=lambda *_: None)
    assert all(j.ok and len(j.attempts) == 1 for j in jobs)
    assert (tmp_path / "fair" / "p0" / "failed_model_0.wppl").exists()
    answers = json.loads((tmp_path / "answers.json").read_text())
    assert answers["coin|fair|p0"] == pytest.approx(0.5, abs=0.15)
    assert [j["failed_attempts"] for j in json.loads((tmp_path / "summary.json").read_text())["jobs"]] == [1, 1]


def test_repair_shows_the_last_program_and_error(tmp_path):
    seen = []
    class Recording(Scripted):
        def _generate(self, requests):
            seen.extend(r for r in requests if "|model" in r.sample_id)
            return super()._generate(requests)
    for repair in (False, True):
        seen.clear()
        run_msa(Coin(), ["fair"], Recording(), MSAConfig(n_participants=1, k_background=1, repair=repair), tmp_path, log=lambda *_: None)
        first, second = seen
        assert "did not work" not in first.user
        assert ("undefined_function is not defined" in second.user) == repair


def test_error_summary_quotes_the_line():
    res = webppl.run_model("var model = function() {\n  var x = 0\n  x = 1\n  return {query1: x}\n}", samples=5)
    msg = webppl.error_summary(res.error, res.program)
    assert "Did you mean var x" in msg and msg.endswith("x = 1") and "node_modules" not in msg


NESTED = """
var listener = function(x) {
  return Infer({method: 'enumerate', model: function() { return flip(x) }}); // don't remove this one
}
var model = function() { observe(listener(0.9), true); return {query1: flip(0.25) ? 1 : 0} }
"""


@pytest.mark.parametrize("ending", ["", "var posterior = Infer({model: model, method: 'SMC', particles: 5});\nviz(posterior);"])
def test_nested_inference_survives(ending):
    res = webppl.run_model(NESTED + ending, samples=5000, method="SMC", random_seed=1)
    assert res.ok, res.error
    assert sum(p * s["query1"] for s, p in zip(res.support, res.probs)) == pytest.approx(0.25, abs=0.03)


def test_extra_helpers_are_available():
    res = webppl.run_model("var model = function() { return {query1: twice(2)} }", samples=5,
                           helpers="var twice = function(x) { return 2 * x }")
    assert res.ok and res.support == [{"query1": 4}]


def test_sampling_retries_only_unreadable_replies():
    class LLM(CachedBackend):
        name = fingerprint = "x"
        def _generate(self, reqs): return [r.sample_id for r in reqs]
    from msa_core.llm import Request
    asked = []
    def request(job, attempt):
        asked.append((job, attempt))
        return Request("", sample_id=f"{job}{attempt}")
    got, failed = sample_until_parsed(LLM(), ["a", "b", "c"], request, lambda j, t: {"a0": 1, "b1": 2}.get(t),
                                      max_attempts=2, log=lambda *_: None)
    assert got == {"a": (1, "a0"), "b": (2, "b1")} and failed == {"c": "c1"}
    assert asked == [("a", 0), ("b", 0), ("c", 0), ("b", 1), ("c", 1)]


def test_stray_block_tags_are_removed():
    code = "<START_WEBPPL_MODEL>\nvar model = function() { return {query1: 1} }\n</START_WEBPPL_MODEL>\n<END_WEBPPL_MODEL>"
    res = webppl.run_model(code, samples=5)
    assert res.ok, res.error
