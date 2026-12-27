import threading
from unittest import mock

import pytest

from nabu_lean import NabuClient, Suggestion

from .fake_vllm import END, IM_END, FakeServer, choice


@pytest.fixture(autouse=True)
def no_waiting():
    with mock.patch("nabu_lean.client.time.sleep") as sleep:
        yield sleep


def ok(body, _):
    return [choice(i, " exact h") for i in range(body["n"])]


def test_request_and_result():
    with FakeServer(ok) as server, NabuClient(server.url, api_key="k") as client:
        assert client.suggest("P : Prop\nh : P\n⊢ P", samples=3, temperature=1.3, seed=4) == [
            Suggestion("exact h", -1.5, 3)]
        assert (client.model, client.digest) == ("Nabu-2B", "abc")
        assert server.headers[0]["Authorization"] == "Bearer k"
        body, = server.requests
    assert body["prompt"] == "P : Prop\nh : P\n⊢ P:::"
    assert body["add_special_tokens"] is False
    assert (body["stop"], body["stop_token_ids"]) == ([":::"], [END])
    assert (body["top_p"], body["top_k"], body["min_p"], body["repetition_penalty"]) == (1.0, 0, 0.0, 1.0)
    assert (body["n"], body["temperature"]) == (3, 1.3)
    assert 0 <= body["seed"] < 2**62  # Room for vLLM to add the sample number.


def test_empty_model_list_closes_connection():
    with FakeServer(ok, models=()) as server, mock.patch("nabu_lean.client.httpx.Client.close") as close:
        with pytest.raises(ValueError, match="no models loaded"):
            NabuClient(server.url)
        close.assert_called_once_with()


def test_empty_tokens_are_not_a_tactic():
    assert NabuClient._read(choice(0, "", tokens=(), ending=())) == (None, 0)


def test_only_complete_tactics_count():
    answers = [choice(0, "simp", reason="length", ending=()), choice(1, "rfl", ending=(IM_END,)),
               choice(2, " "), choice(3, "exact h", ending=(25, 25)), choice(4, "ring", tokens=(1, IM_END + 5))]
    with FakeServer(lambda *_: answers) as server, NabuClient(server.url) as client:
        assert client.suggest("⊢ P") == [Suggestion("exact h", -2.0)]


def test_order_seeds_and_early_results():
    slow = threading.Event()

    def answer(body, _):
        if body["prompt"].startswith("⊢ A"):
            slow.wait(5)
        return [choice(0, body["prompt"][2])]
    with FakeServer(answer) as server, NabuClient(server.url) as client:
        results = client.stream(["⊢ A", "⊢ B"])
        assert next(results)[0] == 1
        slow.set()
        assert next(results)[0] == 0
        assert [row[0].tactic for row in client.suggest_batch(["⊢ A", "⊢ B", "⊢ A"], seed=1)] == ["A", "B", "A"]
        seeds = {body["prompt"]: body["seed"] for body in server.requests}
        assert abs(seeds["⊢ A:::"] - seeds["⊢ B:::"]) > 10**9
        assert client.suggest_batch([]) == []


@pytest.mark.parametrize("failure", [None, (503, {}), (429, {}), (500, {"error": {"message": "x"}})])
def test_a_passing_failure_is_tried_again(failure):
    with (FakeServer(lambda body, n: failure if n < 3 else ok(body, n)) as server,
          NabuClient(server.url) as client):
        assert client.suggest("⊢ P") == [Suggestion("exact h", -1.5)]
        assert len(server.requests) == 3


def test_a_lasting_failure_is_a_connection_error():
    with (FakeServer(lambda *_: (503, {})) as server, NabuClient(server.url, retries=2) as client,
          pytest.raises(ConnectionError, match="after 3 tries: 503")):
        client.suggest("⊢ P")
    with pytest.raises(ConnectionError, match="ConnectError"):
        NabuClient(server.url, retries=1)


def test_a_refused_request_is_not_repeated():
    def answer(body, n):
        return (400, {"error": {"message": "maximum context length"}}) if "B" in body["prompt"] else ok(body, n)
    with FakeServer(answer) as server, NabuClient(server.url, concurrency=1) as client:
        with pytest.raises(ValueError, match="State 1: .*maximum context length"):
            client.suggest_batch(["⊢ A", "⊢ B"])
        assert len(server.requests) == 2


def test_a_timeout_is_not_repeated():
    with mock.patch("nabu_lean.client.time.sleep"), FakeServer(
            lambda body, n: threading.Event().wait(1) or ok(body, n)) as server:
        client = NabuClient(server.url, timeout=0.2)
        with pytest.raises(TimeoutError, match="in time"):
            client.suggest("⊢ P")
        assert len(server.requests) == 1


def test_stream_reads_only_one_window_ahead():
    seen = []

    def states():
        for i in range(7):
            seen.append(i)
            yield f"⊢ {i} = {i}"

    with FakeServer(ok) as server, NabuClient(server.url, concurrency=2) as client:
        results = client.stream(states())
        assert seen == []
        first, _ = next(results)
        assert seen == [0, 1]
        assert sorted([first, *(i for i, _ in results)]) == list(range(7))


def test_stream_keeps_earlier_results_if_a_later_state_is_invalid():
    with FakeServer(ok) as server, NabuClient(server.url, concurrency=1) as client:
        results = client.stream(["⊢ P", "bad input"])
        assert next(results) == (0, [Suggestion("exact h", -1.5)])
        with pytest.raises(ValueError, match="State 1: .*goal line"):
            next(results)
        assert len(server.requests) == 1


def test_concurrency_is_bounded():
    running, most, lock = [0], [0], threading.Lock()

    def answer(body, n):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        threading.Event().wait(0.02)
        with lock:
            running[0] -= 1
        return ok(body, n)
    with FakeServer(answer) as server, NabuClient(server.url, concurrency=3) as client:
        client.suggest_batch([f"⊢ {i}" for i in range(20)])
    assert most[0] == 3


def test_wrong_model_and_bad_options():
    with FakeServer(ok) as server:
        with pytest.raises(ValueError, match="does not serve 'other'"):
            NabuClient(server.url, model="other")
        with NabuClient(server.url) as client:
            for options in ({"samples": 2}, {"max_tokens": 8192}, {"temperature": -1.0}):
                with pytest.raises(ValueError):
                    client.stream(["⊢ P"], **options)
            assert server.requests == []


def test_the_client_does_not_need_pytorch():
    import subprocess
    import sys
    code = ("import sys, nabu_lean, nabu_lean.cli, nabu_lean.serve; "
            "sys.exit(bool({'torch', 'transformers'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0




@pytest.mark.parametrize(("body", "message"), [
    ({"error": {"message": "too long"}}, "400 too long"), ({"error": "Unauthorized"}, "400 Unauthorized"),
    ([], r"400 \[\]")])
def test_the_servers_own_message_is_shown(body, message):
    with (FakeServer(lambda *_: (400, body)) as server, NabuClient(server.url) as client,
          pytest.raises(ValueError, match=message + "$")):
        client.suggest("⊢ P")
