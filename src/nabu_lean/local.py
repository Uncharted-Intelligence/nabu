"""Run Nabu in this process with Transformers. For serving at scale, see nabu_lean.serve."""
from __future__ import annotations

import inspect
import warnings
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .checkpoints import locate, verify
from .protocol import CONTEXT, END, SEPARATOR, Suggestion, check_options, collect, prompts, sample_seeds, usable

PREFILL_TOKENS = 16384
PADDING_TOKENS = 1024

Group = list[tuple[int, range]]  # States, each with the numbers of the samples to generate for it.


def batches(lengths: Sequence[int], samples: int, batch_size: int) -> Iterator[Group]:
    """Group states of similar length, with at most batch_size sequences in a group."""
    group: Group = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        for first in range(0, samples, batch_size):
            part = range(first, min(first + batch_size, samples))
            sequences = sum(len(p) for _, p in group) + len(part)
            padding = sum(lengths[i] - lengths[j] for j, _ in group)
            if group and (sequences > batch_size or (len(group) + 1) * lengths[i] > PREFILL_TOKENS
                          or padding > PADDING_TOKENS):
                yield group
                group = []
            group.append((i, part))
    if group:
        yield group


def halve(group: Group) -> tuple[Group, Group]:
    room = sum(len(part) for _, part in group) // 2
    first: Group = []
    second: Group = []
    for i, part in group:
        if part[:room]:
            first.append((i, part[:room]))
        if part[room:]:
            second.append((i, part[room:]))
        room = max(0, room - len(part))
    return first, second


class Nabu:
    """A Nabu model loaded in this process.

    model is "2b" or "27b". directory is an already downloaded copy. device is a PyTorch
    device, by default CUDA if PyTorch can use it and the CPU otherwise.
    """

    def __init__(self, model: str = "2b", *, directory: str | Path | None = None, device: str | None = None) -> None:
        for name in ("torch", "transformers"):  # Before a download of many gigabytes.
            if find_spec(name) is None:
                raise ImportError(f"Running Nabu in this process needs {name}. Install nabu-lean[local], "
                                  "or use a server.", name=name)
        folder = Path(directory) if directory else locate(model)
        with ThreadPoolExecutor(1) as pool:
            # Hash while the libraries import. No model file is loaded before the check passes.
            digest = pool.submit(verify, model, folder)
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
            self.digest = digest.result()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        if self.tokenizer.convert_tokens_to_ids("<|endoftext|>") != END:
            raise ValueError("Unexpected tokenizer end token")
        kind = torch.device(self.device).type
        loaded: Any = AutoModelForCausalLM.from_pretrained(
            folder, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            use_kernels=False)  # Newer versions of Transformers would download and run compiled kernels from the Hub.
        self.model = loaded.to(self.device).eval()
        # Transformers 5.40 drops the older of the two names.
        self._cache = "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"
        # Asked for every token of every row, and decoding is slow.
        self._has_colon = lru_cache(maxsize=None)(lambda token: ":" in self.tokenizer.decode([token]))
        self.model.generation_config = GenerationConfig(eos_token_id=END, pad_token_id=END)
        if kind == "cpu":
            # BF16 depthwise convolution can be hundreds of times slower than float32 on CPU.
            # The layer casts its input to this weight's dtype and its output back to BF16.
            for module in self.model.modules():
                if isinstance(module, torch.nn.Conv1d):
                    module.float()

    def suggest(self, state: str, *, samples: int = 1, max_tokens: int = 256, temperature: float = 0.0,
                seed: int = 0, batch_size: int = 32) -> list[Suggestion]:
        """Suggestions for one proof state."""
        return self.suggest_batch([state], samples=samples, max_tokens=max_tokens, temperature=temperature,
                                  seed=seed, batch_size=batch_size)[0]

    def suggest_batch(self, states: Iterable[str], *, samples: int = 1, max_tokens: int = 256,
                      temperature: float = 0.0, seed: int = 0, batch_size: int = 32) -> list[list[Suggestion]]:
        """Suggestions for each state, in order."""
        results = dict(self.stream(states, samples=samples, max_tokens=max_tokens, temperature=temperature,
                                   seed=seed, batch_size=batch_size))
        return [results[i] for i in range(len(results))]

    def stream(self, states: Iterable[str], *, samples: int = 1, max_tokens: int = 256, temperature: float = 0.0,
               seed: int = 0, batch_size: int = 32) -> Iterator[tuple[int, list[Suggestion]]]:
        """Yield (position, suggestions) for each state as soon as its samples are done.

        At most batch_size sequences run at once. If CUDA runs out of memory, the batch is split and run again.
        """
        check_options(samples, max_tokens, temperature)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        texts = prompts(states)
        tokens = [self.tokenizer(text, add_special_tokens=False).input_ids for text in texts]
        for i, row in enumerate(tokens):
            if len(row) + max_tokens > CONTEXT:
                raise ValueError(f"State {i}: prompt and output budget exceed 8,192 tokens; "
                                 "refusing to truncate the goal.")
        seeds = [sample_seeds(text, samples, seed) for text in texts]
        return self._run(tokens, seeds, batches([len(row) for row in tokens], samples, batch_size),
                         max_tokens, temperature)

    def _run(self, tokens, seeds, groups, max_tokens, temperature) -> Iterator[tuple[int, list[Suggestion]]]:
        import torch

        answers: list[dict[int, tuple[str | None, float]]] = [{} for _ in tokens]
        work = deque(groups)
        while work:
            group = work.popleft()
            rows = None
            try:
                rows = self._generate([tokens[i] for i, _ in group],
                                      [seeds[i][part.start:part.stop] for i, part in group], max_tokens, temperature)
            except torch.OutOfMemoryError:
                if sum(len(part) for _, part in group) == 1:
                    raise
            if rows is None:  # Out of the except block, so that the failed batch's tensors are free.
                torch.cuda.empty_cache()
                warnings.warn("Out of memory. Running this batch again in two halves; "
                              "a smaller batch_size avoids this.", ResourceWarning, stacklevel=2)
                work.extendleft(reversed(halve(group)))
                continue
            finished = iter(rows)
            for i, part in group:
                for sample in part:
                    output, logprob = next(finished)
                    answers[i][sample] = self._read(output), logprob
                if len(answers[i]) == len(seeds[i]):
                    yield i, collect(answers[i][sample] for sample in sorted(answers[i]))

    def _read(self, tokens: list[int]) -> str | None:
        ended = END in tokens
        if ended:
            tokens = tokens[:tokens.index(END)]
        text = self.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        text, separator, _ = text.partition(SEPARATOR)
        return usable(text, tokens) if ended or separator else None  # The token limit is not a complete step.

    def _generate(self, prompts, seeds, max_tokens, temperature) -> list[tuple[list[int], float]]:
        """Tokens and their total log-probability for each prompt in order, one row for each of its seeds."""
        import torch

        width = max(map(len, prompts))
        padding = [width - len(tokens) for tokens in prompts]
        with torch.inference_mode():
            ids = torch.tensor([[END] * pad + tokens for pad, tokens in zip(padding, prompts, strict=True)],
                               device=self.device)
            mask = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding], device=self.device)
            positions = (mask.cumsum(-1) - 1).clamp(min=0)
            out = self.model(input_ids=ids, attention_mask=mask if any(padding) else None, position_ids=positions,
                             use_cache=True, logits_to_keep=1)
            cache, logits, positions = out[self._cache], out.logits[:, -1].float(), positions[:, -1:]
            copies = [n for n, group in enumerate(seeds) for _ in group]
            if len(copies) > len(prompts):
                copies = torch.tensor(copies, device=self.device)
                cache.reorder_cache(copies)
                logits, mask, positions = logits[copies], mask[copies], positions[copies]

            output: list[list[int]] = [[] for _ in range(len(copies))]
            totals = [0.0] * len(output)
            live = list(range(len(output)))  # The output row that each batch row writes to.
            done = [False] * len(output)
            streams = [torch.Generator(self.device).manual_seed(seed) for group in seeds for seed in group] \
                if temperature else []
            for step in range(max_tokens):
                chosen = draw(logits / temperature, [streams[row] for row in live]) if temperature \
                    else logits.argmax(-1)
                scores = logits.log_softmax(-1).gather(-1, chosen[:, None])[:, 0]
                # Token IDs are exact in float32, so both lists come back in one transfer.
                for row, token, score in zip(live, *torch.stack((chosen.float(), scores)).tolist(), strict=True):
                    if not done[row]:
                        output[row].append(int(token))
                        totals[row] += score
                        done[row] = token == END or self._separated(output[row])
                keep = [i for i, row in enumerate(live) if not done[row]]
                if not keep or step + 1 == max_tokens:
                    break
                if 2 * len(keep) <= len(live):
                    rows = torch.tensor(keep, device=self.device)
                    cache.reorder_cache(rows)
                    chosen, mask, positions = chosen[rows], mask[rows], positions[rows]
                    live = [live[i] for i in keep]
                mask = torch.nn.functional.pad(mask, (0, 1), value=1)
                positions = positions + 1
                out = self.model(input_ids=chosen[:, None], attention_mask=mask if any(padding) else None,
                                 position_ids=positions, use_cache=True, logits_to_keep=1, **{self._cache: cache})
                logits = out.logits[:, -1].float()
        return list(zip(output, totals, strict=True))

    def _separated(self, tokens: list[int]) -> bool:
        # Each token of a new separator holds at least one colon, so three tokens are enough.
        return self._has_colon(tokens[-1]) and SEPARATOR in self.tokenizer.decode(tokens[-3:])


def draw(scores, streams):
    """One token per row, each from its own stream. This is the rule torch.multinomial uses for one draw."""
    import torch

    probabilities = torch.softmax(scores, -1)
    noise = torch.stack([torch.empty_like(row).exponential_(generator=stream)
                         for row, stream in zip(probabilities, streams, strict=True)])
    return (probabilities / noise).argmax(-1)
