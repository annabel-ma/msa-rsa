"""Long-format judgment tables shared by people, the MSA and the baselines.

One row per sample:

    reasoner, experiment, scenario, sport, query, qtype, participant, value, weight

`value` is on the 0-100 response scale. `weight` is the sample's probability
mass within its (reasoner, scenario, query, participant) group: 1/5 for each of
a person's 5 clicks, the posterior probability for an MSA sample, and so on.
Each participant therefore counts equally when groups are pooled.
"""
from __future__ import annotations

import csv
from pathlib import Path

FIELDS = ["reasoner", "experiment", "scenario", "sport", "query", "qtype", "participant", "value", "weight"]


def write_rows(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})


def rows_for(reasoner: str, scenario, participant, query_values: dict[int, tuple[list[float], list[float]]]) -> list[dict]:
    qtypes = {q.index: q.qtype for q in scenario.queries}
    rows = []
    for qi, (values, weights) in sorted(query_values.items()):
        total = sum(weights) or 1.0
        for v, w in zip(values, weights):
            rows.append(dict(
                reasoner=reasoner, experiment=scenario.experiment, scenario=scenario.name, sport=scenario.sport,
                query=qi, qtype=qtypes.get(qi, "unknown"), participant=participant, value=v, weight=w / total,
            ))
    return rows
