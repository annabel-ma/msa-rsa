"""Load Model Olympics vignettes.

A vignette file has three sections, each introduced by a line containing only
its name:

    BACKGROUND
    <background paragraphs>

    CONDITIONS
    In the first race, Avery and Peyton beat Val and Casey.
    ...

    QUERIES
    Query 1: Out of 100 random athletes, where do you think Avery ranks ...
    ...

Exp. 3 vignettes are not in the release. To run Exp. 3, write files in this same
format with the participant commentary added as an extra line under CONDITIONS
and point the CLI at that directory (`--scenarios-dir`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import paths

SPORTS = ("tug-of-war", "canoe-racing", "biathlon")

# Filename prefixes used in the release (note the authors' "biathalon" spelling).
_FILENAME_SPORT = {"tug-of-war": "tug-of-war", "canoe-race": "canoe-racing", "biathalon": "biathlon"}

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7}


@dataclass
class Query:
    index: int  # 1-based, as in the stimulus ("Query 1")
    text: str  # without the "Query k:" prefix
    qtype: str  # "constant" | "temporal" | "prediction"

    @property
    def line(self) -> str:
        return f"Query {self.index}: {self.text}"


@dataclass
class Scenario:
    name: str
    sport: str
    experiment: str
    background: str
    conditions: list[str]
    queries: list[Query]
    path: Path | None = None
    meta: dict = field(default_factory=dict)

    def text(self) -> str:
        return "\n".join(
            [
                "BACKGROUND",
                self.background,
                "",
                "CONDITIONS",
                *self.conditions,
                "",
                "QUERIES",
                *[q.line for q in self.queries],
            ]
        )

    def block(self) -> str:
        """Scenario wrapped in the tags used by the few-shot examples."""
        return f"<START_SCENARIO>\n{self.text()}\n<END_SCENARIO>"

    @property
    def motif(self) -> str:
        m = re.search(r"_team-(.+?)-dec_", self.name)
        return m.group(1) if m else self.name


def classify_query(text: str) -> str:
    t = text.lower()
    if "who would win" in t:
        return "prediction"
    if "intrinsic strength" in t or "how strong" in t:
        return "constant"
    if "effort" in t or "accura" in t:
        return "temporal"
    raise ValueError(f"Cannot classify query: {text!r}")


def detect_sport(name: str, background: str) -> str:
    for prefix, sport in _FILENAME_SPORT.items():
        if name.startswith(prefix):
            return sport
    b = background.lower()
    if "tug-of-war" in b or "tug of war" in b:
        return "tug-of-war"
    if "canoe" in b:
        return "canoe-racing"
    if "biathlon" in b or "biathalon" in b:
        return "biathlon"
    raise ValueError(f"Cannot detect sport for {name}")


def parse_scenario_text(text: str, name: str, experiment: str, path: Path | None = None) -> Scenario:
    sections: dict[str, list[str]] = {}
    current = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.strip() in ("BACKGROUND", "CONDITIONS", "QUERIES"):
            current = line.strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    missing = {"BACKGROUND", "CONDITIONS", "QUERIES"} - sections.keys()
    if missing:
        raise ValueError(f"{name}: missing sections {missing}")

    background = "\n".join(sections["BACKGROUND"]).strip()
    # Collapse the trailing-whitespace-only lines the release has in places.
    background = re.sub(r"\n[ \t]+\n", "\n\n", background)
    conditions = [l.strip() for l in sections["CONDITIONS"] if l.strip()]
    queries = []
    for l in sections["QUERIES"]:
        m = re.match(r"\s*Query\s+(\d+):\s*(.+?)\s*$", l)
        if m:
            queries.append(Query(int(m.group(1)), m.group(2), classify_query(m.group(2))))
    return Scenario(
        name=name,
        sport=detect_sport(name, background),
        experiment=experiment,
        background=background,
        conditions=conditions,
        queries=queries,
        path=path,
    )


def load_scenario(path: Path, experiment: str) -> Scenario:
    return parse_scenario_text(path.read_text(), path.stem, experiment, path)


def scenarios_dir(experiment: str) -> Path:
    return paths.HUMAN_EXPERIMENT / experiment / "scenarios"


def load_all(experiment: str, directory: Path | None = None) -> list[Scenario]:
    d = directory or scenarios_dir(experiment)
    return [load_scenario(p, experiment) for p in sorted(d.glob("*.txt"))]


def load_batch(experiment: str, directory: Path | None = None) -> list[Scenario]:
    """The vignettes listed in `<experiment>/cogsci-batch` (the ones actually run)."""
    batch_file = paths.HUMAN_EXPERIMENT / experiment / "cogsci-batch"
    names = [n.strip() for n in batch_file.read_text().splitlines() if n.strip()]
    d = directory or scenarios_dir(experiment)
    return [load_scenario(d / f"{n}.txt", experiment) for n in names]


# --- Structured view of the templated match sentences -----------------------

_MATCH_RE = re.compile(
    r"^In the (\w+) (match|race|round), (.+?) (beat|lost to) (.+?)\.\s*$"
)


@dataclass
class Match:
    index: int
    unit: str  # "match" | "race" | "round"
    team1: list[str]
    team2: list[str]
    team1_won: bool


def _split_team(s: str) -> list[str]:
    return [n.strip().lower() for n in re.split(r",\s*|\s+and\s+", s) if n.strip()]


def parse_match(sentence: str) -> Match | None:
    m = _MATCH_RE.match(sentence.strip())
    if not m or m.group(1) not in ORDINALS:
        return None
    return Match(
        index=ORDINALS[m.group(1)],
        unit=m.group(2),
        team1=_split_team(m.group(3)),
        team2=_split_team(m.group(5)),
        team1_won=m.group(4) == "beat",
    )


def check_scenario(s: Scenario) -> list[str]:
    """Flag questions about an athlete who did not play in the match asked about.

    The paper drops one vignette for exactly this error; this finds candidates.
    """
    problems = []
    matches = {m.index: m for m in map(parse_match, s.conditions) if m}
    everyone = {a for m in matches.values() for a in m.team1 + m.team2}
    for q in s.queries:
        name_m = re.search(r"think (\w+) (?:ranks|put|was)", q.text)
        if not name_m:
            continue
        athlete = name_m.group(1).lower()
        if q.qtype == "constant" and athlete not in everyone:
            problems.append(f"Q{q.index}: {athlete} never competes")
        if q.qtype == "temporal":
            ord_m = re.search(r"in(?:to)? the (\w+) (?:match|race|round)", q.text)
            k = ORDINALS.get(ord_m.group(1)) if ord_m else None
            if k is None or k not in matches:
                problems.append(f"Q{q.index}: refers to a match that is not described")
            elif athlete not in matches[k].team1 + matches[k].team2:
                problems.append(f"Q{q.index}: {athlete} did not compete in match {k}")
    return problems
