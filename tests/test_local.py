import json
import warnings
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from nabu_lean import Nabu, local  # noqa: E402
from nabu_lean.local import batches, halve  # noqa: E402
from nabu_lean.protocol import prompt, sample_seeds  # noqa: E402

from .conftest import DEVICE  # noqa: E402

STATES = ["⊢a", "⊢bcd", "abc⊢defghij", "⊢a", "kk⊢" + "lmno" * 20, "u⊢t"]


def ids(engine, state):
    return engine.tokenizer(prompt(state), add_special_tokens=False).input_ids


def generate(engine, states, samples=1, max_tokens=24, temperature=0.0, seed=0):
    return engine._generate([ids(engine, s) for s in states], [sample_seeds(s, samples, seed) for s in states],
                            max_tokens, temperature)


def rows(engine, states, **options):
    return [tokens for tokens, _ in generate(engine, states, **options)]


# Loading


def test_load_checks_and_loads_a_checkpoint(engine, tiny):
    assert engine.digest == local.verify("tiny", tiny.folder)
    assert engine.tokenizer.decode(ids(engine, "⊢ab")) == "⊢ab:::"
    kinds = {name: p.dtype for name, p in engine.model.named_parameters()}
    assert kinds["lm_head.weight"] == torch.bfloat16
    assert kinds["model.layers.0.linear_attn.conv1d.weight"] == (torch.float32 if DEVICE == "cpu" else torch.bfloat16)


def test_loading_never_fetches_code(tiny):
    from transformers import AutoModelForCausalLM
    load = AutoModelForCausalLM.from_pretrained
    with mock.patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=load) as call:
        Nabu("tiny", directory=tiny.folder, device=DEVICE)
    options = call.call_args.kwargs
    assert (options["trust_remote_code"], options["use_kernels"], options["use_safetensors"]) == (False, False, True)


def test_nothing_loads_from_a_changed_folder(tiny, tmp_path):
    for path in tiny.folder.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**config, "rms_norm_eps": 1e-5}))
    with (mock.patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
          mock.patch("transformers.AutoModelForCausalLM.from_pretrained") as model,
          pytest.raises(ValueError, match="do not match Tiny")):
        Nabu("tiny", directory=tmp_path, device=DEVICE)
    assert not tokenizer.called
    assert not model.called


def test_a_missing_package_is_found_before_the_download():
    with (mock.patch("nabu_lean.local.find_spec", side_effect=lambda name: None if name == "transformers" else name),
          mock.patch("nabu_lean.local.locate") as download, pytest.raises(ImportError, match=r"nabu-lean\[local\]")):
        Nabu("2b")
    assert not download.called


# Decoding


def test_greedy_matches_transformers(engine, tiny):
    for state in STATES:
        batch = torch.tensor([ids(engine, state)])
        expected = engine.model.generate(batch, max_new_tokens=24, do_sample=False)[0, batch.shape[1]:].tolist()
        row, = rows(engine, [state])
        assert row == expected[:len(row)]
        assert len(row) == len(expected) or ":::" in engine.tokenizer.decode(row)


def test_logprob_is_the_models_own(engine):
    """The score does not depend on temperature, and covers every token with the ending."""
    for temperature in (0.0, 1.5):
        for state in STATES[:3]:
            (tokens, logprob), = generate(engine, [state], temperature=temperature, seed=5)
            start = ids(engine, state)
            with torch.inference_mode():
                logits = engine.model(torch.tensor([start + tokens], device=DEVICE)).logits[0, len(start) - 1:-1]
            expected = logits.float().log_softmax(-1)[range(len(tokens)), tokens].sum().item()
            assert logprob == pytest.approx(expected, abs=0.15)  # BF16 rounds differently with a cache.


def test_draw_matches_multinomial():
    scores = torch.randn(6, 5000, generator=torch.Generator().manual_seed(0)) * 3
    streams = [torch.Generator().manual_seed(s) for s in range(6)]
    again = [torch.Generator().manual_seed(s) for s in range(6)]
    for _ in range(5):
        expected = [torch.multinomial(row, 1, generator=g).item()
                    for row, g in zip(scores.softmax(-1), again, strict=True)]
        assert local.draw(scores, streams).tolist() == expected


def test_samples_follow_the_model(engine):
    with torch.inference_mode():
        expected = engine.model(torch.tensor([ids(engine, "⊢bcd")], device=DEVICE)).logits[0, -1].float()
    expected = (expected / 3).softmax(-1).cpu()
    drawn = rows(engine, ["⊢bcd"], samples=4000, temperature=3, max_tokens=1)
    counts = torch.bincount(torch.tensor(drawn).flatten(), minlength=len(expected))
    assert (counts / 4000 - expected).abs().max().item() < 0.03


def test_each_row_stops_on_its_own(engine, tiny):
    endings = set()
    for row in rows(engine, STATES, samples=16, temperature=1.5, seed=1, max_tokens=60):
        text = engine.tokenizer.decode(row)
        if tiny.stop in row:
            assert row.index(tiny.stop) == len(row) - 1
            endings.add("end")
        elif ":::" in text:
            assert text.index(":::") == len(text) - 3
        else:
            assert len(row) == 60
    assert "end" in endings


def test_a_generated_separator_stops_the_row(engine, tiny):
    def favor_colon(module, inputs, logits):
        logits[..., tiny.letters.index(":")] += 4
        return logits
    hook = engine.model.lm_head.register_forward_hook(favor_colon)
    try:
        found = rows(engine, STATES, samples=8, temperature=1.0, max_tokens=60)
    finally:
        hook.remove()
    texts = [engine.tokenizer.decode(row) for row in found]
    assert sum(":::" in text for text in texts) > 10
    assert all(text.find(":::") in (-1, len(text) - 3) for text in texts)


def test_reading_an_answer(engine, tiny):
    letters = [tiny.letters.index(c) for c in "ab"]
    colon = tiny.letters.index(":")
    assert engine._read([*letters, tiny.stop]) == "ab"
    assert engine._read([*letters, colon, colon, colon]) == "ab"
    assert engine._read(letters) is None  # Cut off by the token limit.
    assert engine._read([tiny.stop]) is None


# Batching


def test_batches():
    lengths = [30, 5, 9000, 12, 5, 9000]
    groups = list(batches(lengths, samples=3, batch_size=8))
    assert [i for group in groups for i, _ in group] == [1, 4, 3, 0, 2, 5]
    assert next(batches(lengths, samples=50, batch_size=32)) == [(1, range(32))]
    for samples in (1, 3, 8, 9, 50):
        for size in (1, 8, 32):
            parts: dict[int, list[int]] = {}
            for group in batches(lengths, samples, size):
                assert sum(len(part) for _, part in group) <= size
                for i, part in group:
                    parts.setdefault(i, []).extend(part)
            assert parts == {i: list(range(samples)) for i in range(6)}
    assert list(batches([], 1, 32)) == []


def test_halve():
    assert halve([(0, range(3)), (1, range(2)), (2, range(3))]) == (
        [(0, range(3)), (1, range(1))], [(1, range(1, 2)), (2, range(3))])
    assert halve([(7, range(4, 9))]) == ([(7, range(4, 6))], [(7, range(6, 9))])


def test_a_batch_keeps_order_and_matches_single_states(engine):
    options = dict(samples=6, temperature=1.2, seed=2, max_tokens=40)
    alone = [engine.suggest(state, **options) for state in STATES]
    assert any(alone)
    for size in (1, 7, 64):
        found = engine.suggest_batch(iter(STATES), batch_size=size, **options)
        assert [[(s.tactic, s.count) for s in row] for row in found] == [
            [(s.tactic, s.count) for s in row] for row in alone]
    assert engine.suggest_batch([]) == []


def test_batch_size_bounds_the_sequences(engine):
    sizes = []
    forward = engine.model.forward

    def spy(*args, **inputs):
        sizes.append(len(inputs["input_ids"]))
        return forward(*args, **inputs)
    with mock.patch.object(engine.model, "forward", spy):
        engine.suggest("⊢bcd", samples=50, temperature=1.3, batch_size=8)
    assert max(sizes) == 8


def test_results_arrive_as_they_finish(engine):
    results = engine.stream(STATES, batch_size=1)
    first, _ = next(results)
    assert first in (0, 3)  # The shortest states run first.
    assert sorted([first, *(i for i, _ in results)]) == list(range(6))


def test_out_of_memory_splits_the_batch(engine):
    options = dict(samples=5, temperature=1.3, seed=3)
    expected = engine.suggest_batch(STATES[:4], **options)
    forward = engine.model.forward

    def small_gpu(*args, **inputs):
        if len(inputs["input_ids"]) > 6:
            raise torch.OutOfMemoryError
        return forward(*args, **inputs)
    with mock.patch.object(engine.model, "forward", small_gpu), pytest.warns(ResourceWarning, match="Out of memory"):
        found = engine.suggest_batch(STATES[:4], **options)
    assert [[s.tactic for s in row] for row in found] == [[s.tactic for s in row] for row in expected]


def test_one_sequence_that_does_not_fit_is_an_error_after_the_others(engine):
    forward = engine.model.forward

    def small_gpu(*args, **inputs):
        if inputs["input_ids"].shape[1] > 60:
            raise torch.OutOfMemoryError
        return forward(*args, **inputs)
    finished = []
    with (mock.patch.object(engine.model, "forward", small_gpu), warnings.catch_warnings(action="ignore"),
          pytest.raises(torch.OutOfMemoryError)):
        for i, _ in engine.stream(STATES):
            finished.append(i)
    assert sorted(finished) == [0, 1, 2, 3, 5]


def test_the_callers_random_state_is_untouched(engine):
    before = torch.get_rng_state()
    first = engine.suggest_batch(STATES, samples=4, temperature=1.0, seed=9)
    assert torch.equal(before, torch.get_rng_state())
    torch.rand(5)
    assert first == engine.suggest_batch(STATES, samples=4, temperature=1.0, seed=9)
    assert first != engine.suggest_batch(STATES, samples=4, temperature=1.0, seed=10)


def test_bad_requests_fail_before_anything_runs(engine):
    with mock.patch.object(engine, "_generate") as run:
        with pytest.raises(ValueError, match="batch_size"):
            engine.stream(["⊢a"], batch_size=0)
        with pytest.raises(ValueError, match=r"State 1: .*8,192"):
            engine.stream(["⊢a", "⊢" + "a" * 8000])
        assert not run.called


def test_version_0_1_interface(tiny, engine):
    import nabu
    old = nabu.Nabu("tiny", directory=tiny.folder, device=DEVICE)
    options = dict(samples=6, temperature=1.2, seed=2)
    assert old.suggest_batch(STATES, **options) == [
        [s.tactic for s in row] for row in engine.suggest_batch(STATES, **options)]
    assert old.suggest(STATES[1], **options) == old.suggest_batch(STATES, **options)[1]
