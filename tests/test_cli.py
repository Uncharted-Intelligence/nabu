import json
import sys
from unittest import mock

import pytest

from nabu_lean import Suggestion, cli


class Engine:
    def __init__(self, found=None, fail_after=None):
        self.found, self.fail_after, self.calls = found or {}, fail_after, []

    def stream(self, states, **options):
        self.calls.append((states, options))
        for n, i in enumerate(reversed(range(len(states)))):  # Out of order, as a real engine may be.
            if n == self.fail_after:
                raise RuntimeError("CUDA out of memory")
            yield i, self.found.get(i, [Suggestion("rfl", -0.5), Suggestion("simp", -1.25, 2)])


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in "abc":
        (tmp_path / f"{name}.goal").write_text(f"⊢ {name}\n", encoding="utf-8")

    def call(*args, engine=None):
        monkeypatch.setattr(sys, "argv", ["nabu-lean", *args])
        with mock.patch.object(cli, "engine", return_value=engine or Engine()) as made:
            code = 0
            try:
                cli.main()
            except SystemExit as stop:
                code = stop.code
        out, err = capsys.readouterr()
        return code, out, err, made
    return call


def test_the_three_plain_formats(run):
    assert run("a.goal", engine=Engine({0: [Suggestion("rfl", -1)]}))[:2] == (0, "rfl\n")
    assert run("a.goal", "--samples", "2", "--temperature", "1")[:2] == (0, '"rfl"\n"simp"\n')
    code, out, _, _ = run("a.goal", "b.goal")
    assert code == 0
    assert [json.loads(line) for line in out.splitlines()] == [
        {"state": "a.goal", "tactics": ["rfl", "simp"]}, {"state": "b.goal", "tactics": ["rfl", "simp"]}]


def test_json(run):
    _, out, _, _ = run("a.goal", "--json")
    assert json.loads(out) == {"state": "a.goal", "suggestions": [
        {"tactic": "rfl", "logprob": -0.5, "count": 1}, {"tactic": "simp", "logprob": -1.25, "count": 2}]}


def test_stdin(run, monkeypatch):
    engine = Engine()
    monkeypatch.setattr(sys, "stdin", mock.Mock(read=lambda: "⊢ P\n", isatty=lambda: False))
    assert run("--json", engine=engine)[0] == 0
    assert engine.calls[0][0] == ["⊢ P\n"]


def test_bad_input_never_starts_an_engine(run, tmp_path):
    (tmp_path / "bad.goal").write_text("hello")
    (tmp_path / "binary.goal").write_bytes(b"\xff\xfe\x00")
    for name in ("missing.goal", "bad.goal", "binary.goal"):
        code, out, err, made = run("a.goal", name)
        assert (code, out) == (2, "")
        assert name in err
        assert not made.called


def test_an_engine_failure_keeps_finished_results(run):
    code, out, err, _ = run("a.goal", "b.goal", "c.goal", engine=Engine(fail_after=2))
    assert code == 2
    assert [json.loads(line)["state"] for line in out.splitlines()] == ["b.goal", "c.goal"]
    assert err == "nabu-lean: error: CUDA out of memory\n"


def test_no_suggestion_is_exit_code_1(run):
    code, _, err, _ = run("a.goal", "b.goal", engine=Engine({0: []}))
    assert code == 1
    assert "No complete suggestion" in err


def test_options_reach_the_engine(run):
    engine = Engine()
    run("a.goal", "--samples", "4", "--temperature", "1.3", "--seed", "7", "--max-tokens", "9", "--batch-size", "2",
        engine=engine)
    assert engine.calls[0][1] == dict(samples=4, temperature=1.3, seed=7, max_tokens=9, batch_size=2)
    run("a.goal", "--server", "http://x", engine=engine)
    assert "batch_size" not in engine.calls[1][1]


@pytest.mark.parametrize("flag,value", [("--model", "27b"), ("--directory", "."), ("--device", "cpu")])
def test_server_cannot_silently_ignore_local_selection(run, flag, value):
    code, _, error, made = run("a.goal", "--server", "http://x", flag, value)
    assert code == 2 and "local options" in error
    made.assert_not_called()


def test_default_local_selection(run):
    code, _, _, made = run("a.goal")
    assert code == 0 and made.call_args.args[0].model == "2b"


def test_server_flag_makes_a_client(monkeypatch):
    monkeypatch.setenv("NABU_API_KEY", "secret")
    with mock.patch("nabu_lean.client.NabuClient") as client:
        cli.engine(mock.Mock(server="http://x"))
    client.assert_called_once_with("http://x", api_key="secret")


def test_ctrl_c_exits_with_130(run):
    engine = mock.Mock()
    engine.stream.side_effect = KeyboardInterrupt
    assert run("a.goal", engine=engine)[0] == 130
