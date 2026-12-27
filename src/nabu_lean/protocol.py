"""The text format Nabu was trained on, and the results both engines return."""
from __future__ import annotations

import math
import random
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace

SEPARATOR = ":::"
END = 248044  # <|endoftext|>. Every special token, <|im_end|> included, has this ID or a higher one.
CONTEXT = 8192


@dataclass(frozen=True, slots=True)
class Suggestion:
    """A tactic, how likely the model finds it, and how many samples gave it."""

    tactic: str
    logprob: float  # Sum over its tokens and its ending, in nats, before temperature.
    count: int = 1

    def __str__(self) -> str:
        return self.tactic


def prompt(state: str) -> str:
    """The model input for a proof state as Lean prints it."""
    state = state.removeprefix("\ufeff").replace("\r\n", "\n").rstrip("\r\n")
    if not state.strip():
        raise ValueError("Expected Lean proof-state text, not an empty string.")
    if state.endswith(SEPARATOR):
        raise ValueError("Pass the state only. Nabu adds the separator.")
    if "⊢" not in state and not re.search(r"^\| ", state, re.MULTILINE):  # `conv` goals start with a bar.
        raise ValueError("This is not a Lean proof state: it has no goal line starting with ⊢.")
    return state + SEPARATOR


def iter_prompts(states: Iterable[str]) -> Iterator[str]:
    if isinstance(states, str):
        raise ValueError("Pass a list of states, or use suggest for one.")
    for i, state in enumerate(states):
        try:
            yield prompt(state)
        except ValueError as error:
            raise ValueError(f"State {i}: {error}") from None


def prompts(states: Iterable[str]) -> list[str]:
    return list(iter_prompts(states))


def check_options(samples: int, max_tokens: int, temperature: float) -> None:
    if samples < 1 or max_tokens < 1:
        raise ValueError("samples and max_tokens must be at least 1.")
    if not (math.isfinite(temperature) and temperature >= 0):
        raise ValueError("temperature must be 0 or a positive number.")
    if samples > 1 and temperature == 0:
        raise ValueError("Several samples need a positive temperature. Greedy decoding gives one answer.")


def sample_seeds(text: str, samples: int, seed: int) -> list[int]:
    """One seed per sample, so a sample depends only on the state, `seed` and its own number."""
    numbers = random.Random(f"{seed}:{text}")
    return [numbers.getrandbits(63) for _ in range(samples)]


def collect(answers: Iterable[tuple[str | None, float]]) -> list[Suggestion]:
    """Merge samples that gave the same tactic, in order of first appearance. None marks an unusable answer."""
    found: dict[str, Suggestion] = {}
    for tactic, logprob in answers:
        if tactic is None:
            continue
        if known := found.get(tactic):  # The same text can come from different tokens.
            found[tactic] = replace(known, logprob=max(known.logprob, logprob), count=known.count + 1)
        else:
            found[tactic] = Suggestion(tactic, logprob)
    return list(found.values())


def usable(text: str, tokens: Sequence[int]) -> str | None:
    """The tactic in a finished answer, or None if it is empty or holds a special token."""
    return None if any(token >= END for token in tokens) else text.strip() or None
