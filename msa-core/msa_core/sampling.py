"""Ask an LLM for answers directly, resampling replies that can't be read."""
from __future__ import annotations

from typing import Callable, Hashable, TypeVar

from .llm import CachedBackend, Request

J = TypeVar("J", bound=Hashable)


def sample_until_parsed(llm: CachedBackend, jobs: list[J], request: Callable[[J, int], Request],
                        parse: Callable[[J, str], object | None], *, max_attempts: int = 5,
                        label: str = "LM", log=print) -> tuple[dict[J, tuple[object, str]], dict[J, str]]:
    """Returns ({job: (parsed answer, reply)}, {job: last unreadable reply}).

    `request(job, attempt)` builds the prompt and `parse(job, reply)` returns None for an
    unreadable reply. Every attempt is one batch.
    """
    todo, got, failed = list(jobs), {}, {}
    for attempt in range(max_attempts):
        if not todo:
            break
        outs = llm.generate([request(j, attempt) for j in todo])
        still = []
        for j, text in zip(todo, outs):
            parsed = parse(j, text)
            if parsed:
                got[j] = (parsed, text)
                failed.pop(j, None)
            else:
                failed[j] = text
                still.append(j)
        log(f"[{label}] attempt {attempt + 1}: {len(todo) - len(still)}/{len(todo)} parsed")
        todo = still
    return got, failed
