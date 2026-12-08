"""The scenarios participants read, as text a language model can use.

Wording follows the authors' experiment code (`exp_versions/6_L2_S` for state
inference, `5_L2_G` for goal inference). Two things differ from what people saw:
the heart picture becomes "2 out of 5 hearts", and one sentence states the heart
scale and the five possible words, which participants learned from the display
and from seeing many trials.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from . import data

# context: (what the listener did, what the speaker had just done, question, the thing judged)
CONTEXTS = {
    "presentation": ("just gave a presentation", "seen {L}'s presentation", "How was my presentation?", "presentation"),
    "cookie": ("baked some cookies", "tasted {L}'s cookie", "How did my cookie taste?", "cookie"),
    "poem": ("wrote a poem", "read {L}'s poem", "How was my poem?", "poem"),
    "cake": ("baked a cake", "tasted {L}'s cake", "How did my cake taste?", "cake"),
    "song": ("composed a song", "heard {L}'s song", "How was my song?", "song"),
    "film": ("filmed a movie", "seen {L}'s movie", "How was my movie?", "movie"),
    "solo": ("played a cello solo part at a concert", "heard {L}'s solo", "How was my solo?", "solo"),
    "dance": ("gave a tap dance performance", "seen {L}'s dance", "How was my dance?", "dance"),
    "painting": ("drew a painting", "seen {L}'s painting", "How was my painting?", "painting"),
    "monologue": ("gave a monologue during a school play", "heard {L}'s monologue", "How was my monologue?", "monologue"),
    "app": ("designed a mobile app", "looked at {L}'s mobile app", "How was my app?", "app"),
    "review": ("wrote a review for a book", "read {L}'s review", "How was my review?", "review"),
    "recital": ("had a piano recital", "attended {L}'s recital", "How was my recital performance?", "recital performance"),
}

# The explicit description level adds this to the background, mirroring the MSA paper's
# Exp. 1, where the background spells out what matters. It describes the goals the
# 2016 model assumes and how they shape what people say. It says nothing about irony.
EXPLICIT = (
    "When people tell someone what they thought of their work, they balance different goals. Being honest means "
    "choosing words that tell the person how good the work really was. Being nice means choosing words that make the "
    "person feel good about it. Sometimes people want to be mean instead, and choose words that make the person feel bad. "
    "How much each of these goals matters differs from person to person and from situation to situation, so what "
    "someone says depends both on how they actually felt and on which goals mattered to them."
)
DESCRIPTIONS = ("story", "explicit")

NAMES = [
    ("John", "Bob"), ("Hailey", "Mika"), ("Karen", "Jenny"), ("Kyle", "James"), ("Sean", "Chris"),
    ("Lucy", "Sarah"), ("Bill", "Tom"), ("Heather", "Grace"), ("Jake", "Kevin"), ("Ann", "Diana"),
    ("George", "Henry"), ("Nathan", "Patrick"), ("Wendy", "Emma"), ("Stephanie", "Barbara"),
    ("Oliver", "Robert"), ("Matt", "Larry"), ("Steven", "Zack"), ("Fiona", "Yvonne"), ("Rebecca", "Cheryl"),
    ("Victoria", "Jasmine"), ("Albert", "Frank"), ("Greg", "Colin"), ("Ed", "Peter"), ("Molly", "Kara"),
    ("Justine", "Kelly"),
]


@dataclass(frozen=True)
class Scenario:
    experiment: str  # "state" or "goal"
    word: str
    goal: str  # described goal ("" in the goal experiment)
    hearts: int  # known feeling (0 in the state experiment)
    context: str
    speaker: str
    listener: str
    explicit: bool = False  # add EXPLICIT to the background

    @property
    def cell(self) -> dict:
        return dict(experiment=self.experiment, word=self.word, goal=self.goal, hearts=self.hearts)

    @property
    def name(self) -> str:
        return f"{self.experiment}-{self.goal or self.hearts}-{self.word}"

    @property
    def thing(self) -> str:
        return CONTEXTS[self.context][3]

    @property
    def query_names(self) -> list[str]:
        return data.queries(self.experiment)

    @property
    def background(self) -> str:
        did, had, question, thing = CONTEXTS[self.context]
        s, l = self.speaker, self.listener
        return (
            f"Imagine that {l} {did}, but {l} had no idea what people thought about it. "
            f"{l} approached {s}, who had just {had.format(L=l)}, and asked \"{question}\"\n"
            f"How {s} actually felt about the {thing} can be described on a scale from 1 heart (worst) to 5 hearts (best). "
            f"{s} could say that the {thing} was terrible, bad, okay, good, or amazing."
            + (f"\n{EXPLICIT}" if self.explicit else "")
        )

    @property
    def conditions(self) -> list[str]:
        s, l = self.speaker, self.listener
        said = f"\"Your {self.thing} was {self.word},\" {s} said to {l}."
        if self.experiment == "state":
            return [f"{s} wanted to be {self.goal}.", said]
        return [f"{s} actually felt that {l}'s {self.thing} deserved {self.hearts} out of 5 hearts.", said]

    @property
    def questions(self) -> list[str]:
        s, l = self.speaker, self.listener
        if self.experiment == "state":
            return [f"On a scale from 1 to 5 hearts, how do you think {s} actually felt about {l}'s {self.thing}?"]
        return [f"Based on what {s} said, how likely do you think it is that {s}'s goal was to be {g}? "
                "(from 0 = impossible to 1 = extremely likely)" for g in data.GOALS]

    def text(self) -> str:
        return "\n".join([
            "BACKGROUND", self.background, "", "CONDITIONS", *self.conditions, "", "QUERIES",
            *(f"Query {i}: {q}" for i, q in enumerate(self.questions, 1)),
        ])

    def block(self) -> str:
        return f"<START_SCENARIO>\n{self.text()}\n<END_SCENARIO>"


def parse(text: str) -> Scenario:
    """Recover a Scenario from its text (used by the offline stand-in for the LLM)."""
    text = text.replace("<START_SCENARIO>", "").replace("<END_SCENARIO>", "").strip()
    m = re.search(r'"Your (.+) was (\w+)," (\w+) said to (\w+)\.', text)
    thing, word, speaker, listener = m.groups()
    goal = re.search(rf"{speaker} wanted to be (\w+)\.", text)
    hearts = re.search(r"deserved (\d) out of 5 hearts", text)
    context = next(k for k, v in CONTEXTS.items() if v[3] == thing)
    s = Scenario("state" if goal else "goal", word, goal.group(1) if goal else "", int(hearts.group(1)) if hearts else 0,
                 context, speaker, listener, EXPLICIT in text)
    if s.text() != text:
        raise ValueError("not a scenario written by this module")
    return s


def make(cell: dict, participant: int, explicit: bool = False) -> Scenario:
    """The scenario simulated participant `participant` sees in this cell.

    Contexts are cycled through in a random order per cell, so participants differ
    in context and names, like the pooled human data. The choice depends only on the
    cell and participant, so every reasoner sees the same scenarios, and the explicit
    version of a scenario differs from the story version only in the added paragraph.
    """
    tag = "|".join(str(cell[k]) for k in data.CELL)
    contexts = list(CONTEXTS)
    random.Random(tag).shuffle(contexts)
    rng = random.Random(f"{tag}|{participant}")
    speaker, listener = rng.sample(rng.choice(NAMES), 2)
    return Scenario(**cell, context=contexts[participant % len(contexts)], speaker=speaker, listener=listener,
                    explicit=explicit)
