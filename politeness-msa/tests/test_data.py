import numpy as np

from politeness_msa import data, stimuli


def test_sample_sizes_match_the_paper():
    yes, n = data.literal_counts()
    assert (n == 30).all() and (yes <= n).all()
    for experiment, people in (("state", 35), ("goal", 45)):
        h = data.human(experiment)
        assert h["participant"].nunique() == people
        assert (h.groupby(data.ITEM).size() == people).all()


def test_literal_meaning_is_never_zero():
    m = data.literal_meaning()
    assert ((m > 0) & (m < 1)).all()


def test_every_condition_has_a_scenario():
    for experiment in data.EXPERIMENTS:
        for cell in data.cells(experiment):
            s = stimuli.make(cell, 0)
            assert s == stimuli.make(cell, 0)  # same cell and participant, same scenario
            assert s.speaker != s.listener
            assert f"was {cell['word']}," in s.text()
            assert len(s.questions) == len(data.queries(experiment))
            assert "{" not in s.text()


def test_simulated_participants_see_different_contexts():
    cell = data.cells("state")[0]
    assert len({stimuli.make(cell, p).context for p in range(13)}) == len(stimuli.CONTEXTS)


def test_published_labels_differ_only_for_one_person():
    a, b = data.human("goal"), data.human("goal", as_published=True)
    changed = a.loc[(a["query"] != b["query"]), "participant"]
    assert set(changed) == {"22-2"}
    assert np.allclose(a["value"], b["value"])
