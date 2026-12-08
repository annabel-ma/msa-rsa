"""Check the public CSVs against the authors' raw files. Skipped without `data/private/`."""
import pytest

from politeness_msa import data


def _people(df):
    """Each person's responses as a comparable value, ignoring participant ids."""
    return sorted(
        tuple(sorted((r.word, r.goal, r.hearts, r.query, round(r.value, 6)) for r in g.itertuples()))
        for _, g in df.groupby("participant")
    )


def _raw(experiment):
    try:
        return data.human_by_context(experiment)
    except FileNotFoundError:
        pytest.skip("raw participant files not available")


@pytest.mark.parametrize("experiment", data.EXPERIMENTS)
def test_public_data_matches_raw_files(experiment):
    assert _people(data.human(experiment)) == _people(_raw(experiment))


def test_as_published_goal_data_has_one_mislabelled_person():
    raw, published = _people(_raw("goal")), _people(data.human("goal", as_published=True))
    assert sum(p not in raw for p in published) == 1
