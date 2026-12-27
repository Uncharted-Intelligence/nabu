import random

import pytest

from nabu_lean.protocol import END, Suggestion, check_options, collect, prompt, prompts, sample_seeds, usable


def test_prompt_keeps_the_state_exactly():
    assert prompt("x : ℕ\n⊢ x = x\n") == "x : ℕ\n⊢ x = x:::"
    assert prompt("\ufeffa : ℕ\r\n⊢ a = a\r\n") == "a : ℕ\n⊢ a = a:::"
    assert prompt("⊢ a \n\n⊢ b") == "⊢ a \n\n⊢ b:::"
    assert prompt("x : ℕ\n| x + 0") == "x : ℕ\n| x + 0:::"


@pytest.mark.parametrize("text", ["", " \n", "⊢ P:::", "hello", "theorem x : 1 = 1 := by"])
def test_text_that_is_not_a_state_is_refused(text):
    with pytest.raises(ValueError):
        prompt(text)


def test_a_bad_state_is_named():
    with pytest.raises(ValueError, match="State 1: .*goal line"):
        prompts(["⊢ P", "hello"])
    with pytest.raises(ValueError, match="list of states"):
        prompts("⊢ P")


def test_options():
    check_options(4, 1, 0.5)
    for bad in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, -1.0), (1, 1, float("nan")), (1, 1, float("inf")), (2, 1, 0.0)):
        with pytest.raises(ValueError):
            check_options(*bad)


def test_seeds_never_change():
    seeds = sample_seeds("⊢ P:::", 8, 0)
    # Version 0.1 gives these. Changing them changes everyone's samples.
    assert seeds[:2] == [7259749893665798020, 3542715238998924754]
    assert sample_seeds("⊢ P:::", 5, 0) == seeds[:5]
    others = [sample_seeds("⊢ Q:::", 8, 0), sample_seeds("⊢ P:::", 8, 1), sample_seeds("⊢ P:::", 8, -1)]
    assert len(set(seeds).union(*others)) == 32


def test_collect_merges_equal_tactics():
    answers = [("rfl", -2.0), (None, -0.1), ("simp", -1.0), ("rfl", -1.5)]
    assert collect(answers) == [Suggestion("rfl", -1.5, 2), Suggestion("simp", -1.0, 1)]
    assert str(Suggestion("rfl", -1.0)) == "rfl"


def test_usable():
    assert usable(" exact h\n", [1, 2]) == "exact h"
    assert usable(" \n", [1]) is None
    assert usable("exact h", [1, END + random.randrange(1, 26)]) is None


def test_the_end_token_is_endoftext_and_not_the_chat_one():
    assert END == 248044  # <|endoftext|> in both models. The chat ending <|im_end|> is 248046.
    assert usable("simp", [1, 2]) == "simp"
    assert usable("simp", [1, 248046]) is None
