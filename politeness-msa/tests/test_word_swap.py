from msa_core import webppl

from politeness_msa import word_swap

TABLE = 'var __literal_meaning_table = {"bad": [0.8], "good": [0.1]};'


def test_swaps_the_word_in_evidence_lines_only():
    code = "\n".join([
        TABLE,
        "var words = ['bad', 'good']",
        "// Chris said 'bad'",
        "observe(speaker(h, g), 'bad')",
        "condition(said == \"bad\")",
    ])
    new, n = word_swap.swap_word(code, "bad")
    assert n == 2
    assert new.split("\n")[:3] == code.split("\n")[:3]
    assert new.split("\n")[3:] == ["observe(speaker(h, g), 'good')", 'condition(said == "good")']


def test_falls_back_to_other_uses_when_no_evidence_line_has_the_word():
    code = "\n".join([
        "observe(speaker(h, g),",
        "        'amazing')",
        "var i = words.indexOf(words, 'amazing')",
        "var w = 'amazing'",
    ])
    new, n = word_swap.swap_word(code, "amazing")
    assert n == 2
    assert new.split("\n")[1:] == ["        'terrible')", "var i = words.indexOf(words, 'terrible')", "var w = 'amazing'"]


def test_word_absent():
    assert word_swap.swap_word("var x = flip(0.5)", "okay")[1] == 0


def test_total_variation_is_largest_over_queries():
    a = webppl.RunResult(True, [{"q1": 1, "q2": 0}, {"q1": 2, "q2": 0}], [0.5, 0.5])
    b = webppl.RunResult(True, [{"q1": 1, "q2": 0}, {"q1": 2, "q2": 0}], [0.9, 0.1])
    assert abs(word_swap.total_variation(a, b) - 0.4) < 1e-12
    assert word_swap.total_variation(a, a) == 0
