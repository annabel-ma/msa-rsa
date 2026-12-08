"""The MSA authors' prompt for the LM-only baselines (LM-Direct and LM-CoT).

The template is `lm-only-baseline-prompts/lm-only-baseline-prompt` in their data release.
It has placeholders for the experiment's instructions, background, scenario and questions,
an example rating scale to be replaced by the experiment's own, and a closing sentence that
is kept only for chain-of-thought. This module fills it; applications supply the text.
"""
from __future__ import annotations

import re
from functools import cache

from .paths import DATA_ROOT

TEMPLATE = DATA_ROOT / "lm-only-baseline-prompts" / "lm-only-baseline-prompt"
COT_FOOTER = "#If using Chain-of-Thought:"
COT_SENTENCE = "You may first write out your thoughts and then provide your responses."


@cache
def template() -> str:
    return TEMPLATE.read_text()


def fill(*, instructions: str, domain: str, scales: str, scenario: str, questions: str, cot: bool,
         text: str | None = None) -> str:
    """The filled-in prompt. `scales` replaces the template's example scale (the text between
    "# Example scale shown below." and the closing ***). `text` overrides the template text,
    for applications that must change other parts of it."""
    t = template() if text is None else text
    start = t.index("# Example scale shown below.")
    first_star = t.index("***", start)
    end = t.index("***", first_star + 3) + 3
    t = t[:start] + scales + t[end:]
    for placeholder, value in {
        "[Insert Experiment Instructions]": instructions,
        "[Insert Domain background Information]": domain,
        "[Insert Scenario]": scenario,
        "[Insert 8 Questions]": questions,
    }.items():
        if placeholder not in t:
            raise KeyError(placeholder)
        t = t.replace(placeholder, value)
    head, _, _ = t.partition(COT_FOOTER)
    t = head.rstrip() + ("\n\n" + COT_SENTENCE if cot else "")
    return re.sub(r"\n{3,}", "\n\n", t).strip()
