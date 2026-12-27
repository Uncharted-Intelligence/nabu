"""Use Nabu on a vLLM server, such as one started by nabu-lean-serve."""
from __future__ import annotations

import random
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from typing import Any

import httpx

from .protocol import CONTEXT, END, SEPARATOR, Suggestion, check_options, collect, iter_prompts, sample_seeds, usable


class NabuClient:
    """A client for one server. It is safe to share between threads.

    concurrency is the most states in flight at once. The server batches them.
    A request is tried again up to `retries` times when the server is unreachable or overloaded.
    """

    def __init__(self, url: str = "http://127.0.0.1:8000", *, model: str | None = None, api_key: str | None = None,
                 concurrency: int = 64, retries: int = 4, timeout: float = 600.0) -> None:
        if concurrency < 1 or retries < 0:
            raise ValueError("concurrency must be at least 1 and retries at least 0.")
        self.concurrency, self.retries = concurrency, retries
        self._http = httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(timeout, connect=10), limits=httpx.Limits(max_connections=concurrency))
        try:
            served = [entry["id"] for entry in self._request("GET", "/v1/models")["data"]]
            if not served:
                raise ValueError(f"{url} has no models loaded.")
            self.model = model or served[0]
            if self.model not in served:
                raise ValueError(f"{url} does not serve {self.model!r}. It serves: {', '.join(served)}.")
        except Exception:
            self._http.close()
            raise
        # nabu-lean-serve also lists the digest of the files it checked.
        self.digest = next((name.removeprefix("sha256:") for name in served if name.startswith("sha256:")), None)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> NabuClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def suggest(self, state: str, *, samples: int = 1, max_tokens: int = 256, temperature: float = 0.0,
                seed: int = 0) -> list[Suggestion]:
        """Suggestions for one proof state."""
        return self.suggest_batch([state], samples=samples, max_tokens=max_tokens, temperature=temperature,
                                  seed=seed)[0]

    def suggest_batch(self, states: Iterable[str], *, samples: int = 1, max_tokens: int = 256,
                      temperature: float = 0.0, seed: int = 0) -> list[list[Suggestion]]:
        """Suggestions for each state, in order."""
        results = dict(self.stream(states, samples=samples, max_tokens=max_tokens, temperature=temperature,
                                   seed=seed))
        return [results[i] for i in range(len(results))]

    def stream(self, states: Iterable[str], *, samples: int = 1, max_tokens: int = 256, temperature: float = 0.0,
               seed: int = 0) -> Iterator[tuple[int, list[Suggestion]]]:
        """Yield (position, suggestions) for each state as soon as its samples are done."""
        check_options(samples, max_tokens, temperature)
        if max_tokens >= CONTEXT:
            raise ValueError("max_tokens leaves no room for the state in the 8,192-token context.")
        return self._run(iter_prompts(states), samples, max_tokens, temperature, seed)

    def _run(self, texts, samples, max_tokens, temperature, seed) -> Iterator[tuple[int, list[Suggestion]]]:
        pending = enumerate(texts)
        jobs = {}
        pool = ThreadPoolExecutor(self.concurrency)
        try:
            while True:
                for i, text in islice(pending, self.concurrency - len(jobs)):
                    jobs[pool.submit(self._complete, text, samples, max_tokens, temperature, seed)] = i
                if not jobs:
                    return
                done, _ = wait(jobs, return_when=FIRST_COMPLETED)
                for job in done:
                    index = jobs.pop(job)
                    try:
                        suggestions = job.result()
                    except ValueError as error:
                        raise ValueError(f"State {index}: {error}") from error
                    yield index, suggestions
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _complete(self, text: str, samples: int, max_tokens: int, temperature: float, seed: int) -> list[Suggestion]:
        answer = self._request("POST", "/v1/completions", {
            "model": self.model, "prompt": text, "add_special_tokens": False, "n": samples, "max_tokens": max_tokens,
            # vLLM gives sample k the seed plus k, so states need seeds that are far apart.
            "temperature": temperature, "seed": sample_seeds(text, 1, seed)[0] >> 1,
            # Said explicitly, because Nabu-27B's files carry chat defaults that a server may apply.
            "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
            "stop": [SEPARATOR], "stop_token_ids": [END], "logprobs": 0, "return_token_ids": True})
        return collect(map(self._read, sorted(answer["choices"], key=lambda choice: choice["index"])))

    @staticmethod
    def _read(choice: dict[str, Any]) -> tuple[str | None, float]:
        tokens = choice["token_ids"]
        logprob = sum(choice["logprobs"]["token_logprobs"])
        if not tokens or choice["finish_reason"] != "stop":  # The token limit is not a complete step.
            return None, logprob
        return usable(choice["text"], tokens[:-1] if tokens[-1] == END else tokens), logprob

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        problem = ""
        for attempt in range(self.retries + 1):
            try:
                response = self._http.request(method, path, json=body)
                if response.is_success:
                    return response.json()
                problem = f"{response.status_code} {_message(response)}"
                if response.status_code < 500 and response.status_code not in (408, 429):
                    raise ValueError(f"The server refused the request: {problem}")
            except httpx.ReadTimeout as error:  # The server is still working. Asking again would add to its load.
                raise TimeoutError(f"No answer from {self._http.base_url} in time. "
                                   "Raise timeout or lower concurrency.") from error
            except httpx.TransportError as error:
                problem = f"{type(error).__name__}: {error}"
            if attempt < self.retries:
                time.sleep(min(0.5 * 2 ** attempt, 8) * random.uniform(0.5, 1))
        raise ConnectionError(f"No answer from {self._http.base_url} after {self.retries + 1} tries: {problem}")


def _message(response: httpx.Response) -> str:
    try:
        error = response.json()["error"]
        return str(error["message"] if isinstance(error, dict) else error)
    except (ValueError, KeyError, TypeError):
        return response.text[:200]
