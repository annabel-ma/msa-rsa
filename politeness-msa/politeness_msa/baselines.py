"""Language-model baselines.

  LM-Direct   the model answers the questions in a single reply
  LM-CoT      the model may reason first
  LM-RSA      Yoon et al.'s model (yoon/pRSA.wppl), with its parameters chosen by the language
              model from the scenario. It has the same information as the MSA but cannot change
              the model's structure, so the difference between them is the benefit of synthesis.

LM-Direct and LM-CoT use the MSA authors' LM-only prompt (msa_core.lm_only), filled with the
instructions and answer scales of Yoon et al.'s experiments. Our one change to that template:
every simulated participant gives one answer per question on the scale people used, as people
did, instead of five answers from 0 to 100. The LM-RSA prompt is ours; nothing like it is
published.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from msa_core import lm_only
from msa_core.llm import CachedBackend, Request
from msa_core.sampling import sample_until_parsed

from . import data, stimuli, yoon

# The opening instructions of the authors' experiments, verbatim (polgrice repo,
# experiment/exp_versions/6_L2_S/polgrice_L2_S.html and 5_L2_G/polgrice_L2_G.html).
INSTRUCTIONS = {
    "state": "In this experiment, you will read hypothetical interactions between you and someone else. Your job is "
             "to judge what their actions or comments mean. You will see something they did or said, and a possible "
             "interpretation of that. Then you will be asked to indicate how likely it is that the interpretation is true.",
    "goal": "In this experiment, you will read hypothetical interactions between people. Your job is to judge what "
            "their actions or comments mean. You will see something they did or said, and a possible interpretation "
            "of that. Then you will be asked to indicate how likely it is that the interpretation is true.",
}
# The answer scales, in the template's format. People rated hearts with a 1-5 heart widget, and
# goals with a slider labelled, from the top, Extremely likely, Very Likely, Neutral, Not very
# likely, Impossible (the same HTML files).
SCALE_LABELS = {
    "state": "1 = 1 heart\n2 = 2 hearts\n3 = 3 hearts\n4 = 4 hearts\n5 = 5 hearts",
    "goal": "0 = Impossible\n0.25 = Not very likely\n0.5 = Neutral\n0.75 = Very Likely\n1 = Extremely likely",
}
# Our one change to the MSA authors' template: each participant gives one answer per question on
# the scale people used, instead of five answers from 0 to 100 (people answered each question once).
RANGE = {"state": "1-5", "goal": "0-1"}


def _objects(text: str) -> list[dict]:
    """JSON objects in a reply, last first, tolerating trailing commas."""
    out = []
    for raw in reversed(re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", text, flags=re.S)):
        try:
            obj = json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _number(x, lo: float, hi: float) -> float | None:
    if isinstance(x, list) and len(x) == 1:
        x = x[0]
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if lo <= x <= hi else None


# For LM-Direct with models whose reply can't be forced to start with the answer (see KINDS).
JSON_ONLY = "Reply with only this JSON object, and nothing before or after it."


def _template(experiment: str, n_queries: int) -> str:
    """The authors' template with the response format changed to one answer per question."""
    t, r = lm_only.template(), RANGE[experiment]
    whole = "whole " if experiment == "state" else ""
    form = "{" + ", \n".join(f'"query{i}": RESPONSE' for i in range(1, n_queries + 1)) + "}"
    for old, new in {
        "You will answer each query by providing 5 numbers,each on a scale of 0-100 for that query.":
            f"You will answer each query by providing 1 number, on a scale of {r} for that query.",
        t[t.index('{"query1": [RESPONSE1'):t.index('"query8": [RESPONSE1')] + '"query8": [RESPONSE1, RESPONSE2... RESPONSE5]}':
            form,
        "Each response MUST be a number between 0-100.": f"Each response MUST be a {whole}number between {r}.",
        "following scale from 0 to 100:": f"following scale from {r.replace('-', ' to ')}:",
        "you may answer with any number between 0-100.": f"you may answer with any {whole}number between {r}.",
    }.items():
        if old not in t:
            raise ValueError(f"template text not found: {old!r}")
        t = t.replace(old, new)
    return t


def judgment_prompt(s: stimuli.Scenario, cot: bool, json_only: bool = False) -> str:
    """The MSA authors' LM-only prompt for this scenario (see `_template` for our change to it)."""
    e = s.experiment
    scales = f"***\n\n{s.questions[0]}\n\n{SCALE_LABELS[e]}\n***"  # the template shows one question with its scale
    prompt = lm_only.fill(
        instructions=INSTRUCTIONS[e], domain="", scales=scales,
        scenario="\n".join(["BACKGROUND", s.background, "", "CONDITIONS", *s.conditions]),
        questions="\n".join(f"Query {i}: {q}" for i, q in enumerate(s.questions, 1)),
        cot=cot, text=_template(e, len(s.questions)))
    return prompt + ("\n\n" + JSON_ONLY if json_only and not cot else "")


def parse_judgment(text: str, experiment: str) -> dict[str, float] | None:
    names = data.queries(experiment)
    lo, hi = (1, 5) if experiment == "state" else (0, 1)
    for obj in _objects(text):
        vals = [_number(obj.get(f"query{i}"), lo, hi) for i in range(1, len(names) + 1)]
        if None not in vals:
            return {n: float(round(v)) if experiment == "state" else v for n, v in zip(names, vals)}
    return None


# What the language model is told about the 2016 model. It describes the parameters, not their fitted values.
RSA_INTRO = """Cognitive scientists have a model of how people choose words when they comment on someone else's work, and how listeners interpret them. Your job is to set the model's parameters for one particular scenario, so that the model interprets what was said in the way that people would.

In the model, the speaker has a feeling between 1 and 5 hearts and picks one of five words: terrible, bad, okay, good, or amazing. How well each word describes each number of hearts has already been measured by asking people, and is fixed. The speaker weighs three goals:
- honest: choosing words that lead the listener to the speaker's actual feeling
- nice: choosing words that make the listener feel good, by suggesting more hearts
- mean: choosing words that make the listener feel bad, by suggesting fewer hearts

The parameters are:
- "rationality", from 0 to 20: how reliably the speaker picks the word that best serves their goals. At 0 they pick words at random, around 1 to 3 they often pick a good word but are noisy, and at 10 or more they almost always pick the best word.
- "heart_value", from 0 to 5: how much each additional heart matters to how the listener feels, compared with how much accuracy matters. At 0 feelings do not matter. Larger numbers make being nice or mean count for more relative to being honest."""

RSA_ASK = {
    "state": """- "honest", "nice", and "mean", each from 0 to 1: how much each goal matters to the speaker in this scenario.

Think about the scenario, and briefly explain your choices. Then end your reply with the parameters in exactly this form, with numbers filled in:

{"rationality": NUMBER, "heart_value": NUMBER, "honest": NUMBER, "nice": NUMBER, "mean": NUMBER}""",
    # In goal inference the model itself works out the goals from what was said, starting from
    # equal chances of each goal mattering 0.1, 0.3, 0.5, 0.7 or 0.9 (as in the authors' code).
    "goal": """The model will work out the speaker's goals from what they said.

Think about the scenario, and briefly explain your choices. Then end your reply with the parameters in exactly this form, with numbers filled in:

{"rationality": NUMBER, "heart_value": NUMBER}""",
}


def rsa_prompt(s: stimuli.Scenario) -> str:
    return f"{RSA_INTRO}\n{RSA_ASK[s.experiment]}\n\nHere is the scenario:\n\n{s.text()}"


def parse_rsa(text: str, experiment: str) -> dict | None:
    for obj in _objects(text):
        out = {"rationality": _number(obj.get("rationality"), *yoon.RANGES["speakerOptimality"]),
               "heart_value": _number(obj.get("heart_value"), *yoon.RANGES["alpha"])}
        if experiment == "state":
            out |= {g: _number(obj.get(g), 0, 1) for g in data.GOALS}
        if None not in out.values():
            return out
    return None


def rsa_answers(scenarios: list[stimuli.Scenario], params: list[dict]) -> list[dict[str, dict[float, float]]]:
    """Answers of Yoon et al.'s model (yoon/pRSA.wppl) with the parameters the language model chose."""
    conds = [yoon.condition(s.experiment, s.word, s.hearts, p if s.experiment == "state" else None)
             for s, p in zip(scenarios, params)]
    return yoon.predict(conds, [{"speakerOptimality": p["rationality"], "alpha": p["heart_value"]} for p in params])


# Long enough for the model to finish reasoning: cutting replies off and resampling would favour short ones.
REASONING_TOKENS = 12000

KINDS = {
    # name: (default participants, temperature, max tokens, forced start of the reply)
    # The reply is forced to start with the answer, so that the model answers without reasoning first. Where a
    # model can't take a forced start (Qwen4), the prompt asks for only the JSON instead, and the short token
    # limit cuts off any reasoning, so those replies are resampled.
    "direct": (None, 1.0, 64, '{"query1":'),
    "cot": (None, 1.0, REASONING_TOKENS, None),
    "rsa": (10, 0.5, REASONING_TOKENS, None),  # the temperature at which the MSA proposes background knowledge
}
REASONER = {"direct": "LM-Direct", "cot": "LM-CoT", "rsa": "LM-RSA"}
HUMAN_N = {"state": 35, "goal": 45}


def run(kind: str, cells: list[dict], llm: CachedBackend, out_dir: Path, *, participants: int | None = None,
        explicit: bool = False, max_attempts: int = 5, log=print) -> pd.DataFrame:
    """`participants` defaults to as many as there were people (direct, cot) or 10 (rsa).
    `explicit` adds the description of speakers' goals to every scenario."""
    default_n, temperature, max_tokens, prefill = KINDS[kind]
    json_only = kind == "direct" and not llm.supports_prefill
    if json_only:
        prefill = None
    reasoner = REASONER[kind] + (" (explicit)" if explicit else "")
    scenario = {}  # (condition name, participant) -> Scenario
    for c in cells:
        for p in range(participants or default_n or HUMAN_N[c["experiment"]]):
            s = stimuli.make(c, p, explicit)
            scenario[s.name, p] = s
    ids = list(scenario)

    def request(job, attempt):
        s = scenario[job]
        prompt = rsa_prompt(s) if kind == "rsa" else judgment_prompt(s, kind == "cot", json_only)
        return Request(prompt, temperature=temperature, max_tokens=max_tokens, prefill=prefill,
                       sample_id=f"polite|{reasoner}|{job[0]}|p{job[1]}|a{attempt}")

    def parse(job, text):
        e = scenario[job].experiment
        return parse_rsa(text, e) if kind == "rsa" else parse_judgment(text, e)

    got, failed = sample_until_parsed(llm, ids, request, parse, max_attempts=max_attempts, label=reasoner, log=log)
    done = [job for job in ids if job not in failed]
    if kind == "rsa":
        answers = dict(zip(done, rsa_answers([scenario[j] for j in done], [got[j][0] for j in done])))
    else:
        answers = {j: {q: {v: 1.0} for q, v in got[j][0].items()} for j in done}
    rows = []
    for job in ids:
        s = scenario[job]
        d = out_dir / job[0]
        d.mkdir(parents=True, exist_ok=True)
        if job in failed:
            (d / f"p{job[1]}.unparsed.txt").write_text(failed[job])
            continue
        (d / f"p{job[1]}.txt").write_text(got[job][1])
        rows += [dict(reasoner=reasoner, **s.cell, query=q, participant=str(job[1]), value=v, weight=w)
                 for q, dist in answers[job].items() for v, w in dist.items()]
    df = pd.DataFrame(rows, columns=data.FIELDS)
    df.to_csv(out_dir / "samples.csv", index=False)
    (out_dir / "prompt_example.txt").write_text(request(ids[0], 0).user)
    (out_dir / "summary.json").write_text(json.dumps(dict(model=llm.name, kind=kind, answered=len(got), asked=len(ids))))
    log(f"[{reasoner}] {len(got)}/{len(ids)} participants answered -> {out_dir}")
    return df
