"""What did each synthesized program add to the 2016 model?

A language model labels every program, seeing only the code and not how well it fits
people. `sheet` writes a random subset for a person to label blind, and `agreement`
compares the two, since a language model's labels should not be trusted unchecked.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from msa_core.llm import CachedBackend, Request
from msa_core.sampling import sample_until_parsed

from .baselines import REASONING_TOKENS, _objects

LABELS = {
    "irony": "The speaker can be ironic or sarcastic: the program has a variable or branch under which what the speaker says "
             "is meant as the opposite of, or very different from, its literal meaning. A speaker who simply lies, exaggerates or insults does not count.",
    "linked_goals": "Caring about one goal (such as honesty) makes the speaker more or less likely to care about a different one (such as niceness), "
                    "because the program says that these goals go together or against each other, for example through a personality trait such as being "
                    "a warm person. It does not count if the program only picks one main goal for the speaker and gives every other goal a low weight or none, "
                    "or if nice and mean are just opposites of each other.",
    "separate_meanness": "Being mean is more than the negative of being nice: it has its own term or rule, rather than entering only as a "
                         "nice weight minus a mean weight (or a single nice-to-mean scale).",
}

PROMPT = """You are labelling a program written in WebPPL. The program models a speaker who comments on someone's work, and a listener who works out how the speaker really felt or what their goals were.

Decide whether each of the following is true of the program. Judge only what the code does, not what its comments say it does.

{labels}

Also note in a few words any other factor the program includes that affects what the speaker says, beyond how they felt, the literal meaning of the words, and the goals of being honest, nice and mean. If there is none, use an empty string.

Program:

```
{code}
```

You may first think it through. Then end your reply with your answer in exactly this form:

{{"irony": true or false, "linked_goals": true or false, "separate_meanness": true or false, "other": "..."}}"""


def programs_in(run_dir: Path) -> dict[str, str]:
    """{"<condition>/p<k>": code} for every program in an MSA run that worked."""
    return {str(p.parent.relative_to(run_dir)): p.read_text() for p in sorted(run_dir.glob("*/p*/model.wppl"))}


def _parse(text: str) -> dict | None:
    for obj in _objects(text):
        if all(isinstance(obj.get(k), bool) for k in LABELS):
            return {**{k: obj[k] for k in LABELS}, "other": str(obj.get("other") or "")}
    return None


def label(run_dir: Path, llm: CachedBackend, log=print) -> pd.DataFrame:
    code = programs_in(run_dir)
    listing = "\n".join(f'- "{k}": {v}' for k, v in LABELS.items())

    def request(job, attempt):
        # The program's comments quote the scenario, which is fine; its path and fit are not shown.
        return Request(PROMPT.format(labels=listing, code=code[job]), temperature=0.0 if attempt == 0 else 0.7,
                       max_tokens=REASONING_TOKENS, sample_id=f"polite|label|{job}|a{attempt}")

    got, failed = sample_until_parsed(llm, list(code), request, lambda _, t: _parse(t), label="label", log=log)
    df = pd.DataFrame([dict(program=j, **got[j][0]) for j in code if j in got], columns=["program", *LABELS, "other"])
    df.to_csv(run_dir / "labels.csv", index=False)
    log(f"[label] {len(got)}/{len(code)} programs labelled -> {run_dir / 'labels.csv'}")
    return df


def sheet(run_dir: Path, n: int, seed: int = 0) -> Path:
    """Numbered programs and an empty table for a person to fill in (1 or 0), without model labels or conditions in the names."""
    code = programs_in(run_dir)
    chosen = random.Random(seed).sample(sorted(code), min(n, len(code)))
    out = run_dir / "hand-labels"
    out.mkdir(exist_ok=True)
    if (out / "labels.csv").exists():
        raise SystemExit(f"{out / 'labels.csv'} already exists; move it first so your labels aren't overwritten")
    for i, p in enumerate(chosen, 1):
        (out / f"{i:03d}.wppl").write_text(code[p])
    (out / "key.json").write_text(json.dumps({f"{i:03d}": p for i, p in enumerate(chosen, 1)}, indent=1))
    pd.DataFrame(dict(id=[f"{i:03d}" for i in range(1, len(chosen) + 1)], **{k: "" for k in LABELS}, other="")).to_csv(out / "labels.csv", index=False)
    (out / "README.txt").write_text("Fill in labels.csv with 1 or 0 before opening key.json.\n\n" + "\n\n".join(f"{k}: {v}" for k, v in LABELS.items()) + "\n")
    return out


def agreement(run_dir: Path) -> pd.DataFrame:
    """Cohen's kappa between the language model's labels and a person's."""
    out = run_dir / "hand-labels"
    key = json.loads((out / "key.json").read_text())
    hand = pd.read_csv(out / "labels.csv", dtype={"id": str}).assign(program=lambda d: d["id"].map(key))
    both = hand.merge(pd.read_csv(run_dir / "labels.csv"), on="program", suffixes=("_hand", "_lm"))
    rows = []
    for k in LABELS:
        d = both.dropna(subset=[f"{k}_hand"])
        a, b = d[f"{k}_hand"].astype(float).astype(bool), d[f"{k}_lm"].astype(bool)
        if len(d) == 0:
            continue
        agree, chance = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
        rows.append(dict(label=k, n=len(d), hand_yes=int(a.sum()), lm_yes=int(b.sum()), agreement=agree,
                         kappa=(agree - chance) / (1 - chance) if chance < 1 else float("nan")))
    return pd.DataFrame(rows)
