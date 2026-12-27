"""Propose the next Lean 4 tactic. This module does not execute generated code."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Hub repository, commit to download, and digest of the evaluated files.
MODELS = {
    "2b": ("uncharted-intelligence/Nabu-2B", "43407ed2383deeed30190ac2e0fe2b0c15177db8",
           "834645c47b0adf0a0c125aabc0c2a3029636e062d45c294aa24f8f7df96025c7"),
    "27b": ("uncharted-intelligence/Nabu-27B", "826c92bc40119c31a952911258ee022a69791a33",
            "2dfaff44af07dcfc3d8078064dc8ee6f31fe6ec407fc48b549c78458b9762cc1"),
}
COMMON = {"config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"}
FILES = {
    "2b": COMMON | {"model.safetensors"},
    "27b": COMMON | {"generation_config.json", "model.safetensors.index.json"}
    | {f"model-{i:05d}-of-00006.safetensors" for i in range(1, 7)},
}
END = 248044
CONTEXT = 8192
PREFILL_TOKENS = 16384
PADDING_TOKENS = 1024


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def verify(model: str, root: Path) -> str:
    extras = {p.name for p in root.iterdir() if p.name.endswith((".safetensors", ".bin", ".index.json"))
              or p.name == "adapter_config.json"} - FILES[model]
    if extras:
        raise ValueError(f"Unexpected model files: {sorted(extras)}")
    names = sorted(FILES[model])
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {root}: {missing}")
    with ThreadPoolExecutor(4) as pool:
        files = dict(zip(names, pool.map(lambda name: file_hash(root / name), names)))
    blob = json.dumps({"files": files}, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != MODELS[model][2]:
        raise ValueError(f"Files in {root} do not match Nabu-{model.upper()}. Refusing to load.")
    return digest


def locate(model: str) -> Path:
    """The pinned commit's folder in the Hub cache, downloaded if it is not complete there."""
    import httpx
    from huggingface_hub import snapshot_download

    repo, revision, _ = MODELS[model]
    options = dict(repo_id=repo, revision=revision, allow_patterns=sorted(FILES[model]))
    try:
        folder = Path(snapshot_download(local_files_only=True, **options))
        if all((folder / name).is_file() for name in FILES[model]):
            return folder
    except FileNotFoundError:
        pass
    try:
        return Path(snapshot_download(**options))
    except httpx.HTTPError as exc:
        raise ConnectionError(f"Could not download {repo}: {exc}") from exc


def prompt(state: str) -> str:
    state = state.removeprefix("\ufeff").replace("\r\n", "\n").rstrip("\r\n")
    if not state.strip():
        raise ValueError("Expected Lean proof-state text, not an empty string.")
    if state.endswith(":::"):
        raise ValueError("Pass the state only. Nabu adds the separator.")
    return state + ":::"


def completion(tokens: list[int], tokenizer) -> str | None:
    ended = END in tokens
    if ended:
        tokens = tokens[:tokens.index(END)]
    text = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    text, sep, _ = text.partition(":::")
    if not ended and not sep:
        return None  # Token limit is not a complete step.
    if any(s in text for s in tokenizer.all_special_tokens):
        return None
    return text.strip() or None


def batches(lengths: list[int], samples: int, batch_size: int):
    """Group states of similar length into lists of (state, its sample numbers), at most batch_size sequences each."""
    group: list[tuple[int, range]] = []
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


def sample_seeds(state: str, samples: int, seed: int) -> list[int]:
    """One seed per sample, so a sample depends only on the state, `seed` and its own number."""
    numbers = random.Random(f"{seed}:{state}")
    return [numbers.getrandbits(63) for _ in range(samples)]


class Nabu:
    def __init__(self, model="2b", *, directory=None, device=None):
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
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, use_safetensors=True
        ).to(self.device).eval()
        self.model.generation_config = GenerationConfig(eos_token_id=END, pad_token_id=END)
        if torch.device(self.device).type == "cpu":
            # BF16 depthwise convolution can be hundreds of times slower than float32 on CPU.
            # The layer casts its input to this weight's dtype and its output back to BF16.
            for module in self.model.modules():
                if isinstance(module, torch.nn.Conv1d):
                    module.float()

    def suggest(self, state: str, **options) -> list[str]:
        """Suggestions for one state, with the options of suggest_batch."""
        return self.suggest_batch([state], **options)[0]

    def suggest_batch(self, states: list[str], *, samples=1, max_tokens=256, temperature=0.0, seed=0,
                      batch_size=32) -> list[list[str]]:
        """Suggestions for each state, in order. At most batch_size sequences run at once."""
        if isinstance(states, str):
            raise ValueError("Pass a list of states, or use suggest for one.")
        if samples < 1 or max_tokens < 1 or batch_size < 1 or not 0 <= temperature < float("inf") or (
                temperature == 0 and samples > 1):
            raise ValueError("Use positive counts and a positive temperature for multiple samples.")
        texts = [prompt(state) for state in states]
        prompts = [self.tokenizer(text, add_special_tokens=False).input_ids for text in texts]
        for i, tokens in enumerate(prompts):
            if len(tokens) + max_tokens > CONTEXT:
                raise ValueError(f"State {i}: prompt and output budget exceed 8,192 tokens; "
                                 "refusing to truncate the goal.")
        seeds = [sample_seeds(text, samples, seed) for text in texts]
        results: list[list[str | None]] = [[] for _ in prompts]
        for group in batches([len(tokens) for tokens in prompts], samples, batch_size):
            rows = iter(self._generate([prompts[i] for i, _ in group],
                                       [seeds[i][part.start:part.stop] for i, part in group], max_tokens, temperature))
            for i, part in group:
                results[i] += [completion(next(rows), self.tokenizer) for _ in part]
        return [list(dict.fromkeys(text for text in result if text)) for result in results]

    def _generate(self, prompts, seeds, max_tokens, temperature) -> list[list[int]]:
        """Token rows for each prompt in order, one row for each of its seeds."""
        import torch

        width = max(map(len, prompts))
        padding = [width - len(tokens) for tokens in prompts]
        with torch.inference_mode():
            ids = torch.tensor([[END] * pad + tokens for pad, tokens in zip(padding, prompts)], device=self.device)
            mask = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding], device=self.device)
            positions = (mask.cumsum(-1) - 1).clamp(min=0)
            out = self.model(input_ids=ids, attention_mask=mask if any(padding) else None, position_ids=positions,
                             use_cache=True, logits_to_keep=1)
            cache, logits, positions = out.past_key_values, out.logits[:, -1], positions[:, -1:]
            copies = [n for n, group in enumerate(seeds) for _ in group]
            if len(copies) > len(prompts):
                copies = torch.tensor(copies, device=self.device)
                cache.reorder_cache(copies)
                logits, mask, positions = logits[copies], mask[copies], positions[copies]

            output: list[list[int]] = [[] for _ in range(len(copies))]
            live = list(range(len(output)))  # The output row that each batch row writes to.
            done = [False] * len(output)
            if temperature:
                streams = [torch.Generator(self.device).manual_seed(seed) for group in seeds for seed in group]
            for step in range(max_tokens):
                chosen = draw(logits.float() / temperature, [streams[row] for row in live]) if temperature \
                    else logits.float().argmax(-1)
                for row, token in zip(live, chosen.tolist()):
                    if not done[row]:
                        output[row].append(token)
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
                                 position_ids=positions, past_key_values=cache, use_cache=True, logits_to_keep=1)
                logits = out.logits[:, -1]
        return output

    def _separated(self, tokens: list[int]) -> bool:
        # Each token of a new separator holds at least one colon, so three tokens are enough.
        return ":" in self.tokenizer.decode(tokens[-1:]) and ":::" in self.tokenizer.decode(tokens[-3:])


def draw(scores, streams):
    """One token per row, each from its own stream. This is the rule torch.multinomial uses for one draw."""
    import torch

    probabilities = torch.softmax(scores, -1)
    noise = torch.stack([torch.empty_like(row).exponential_(generator=stream)
                         for row, stream in zip(probabilities, streams)])
    return (probabilities / noise).argmax(-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", nargs="*", type=Path, help="UTF-8 goal files, or omit to read one goal from stdin")
    p.add_argument("--model", choices=MODELS, default="2b")
    p.add_argument("--directory", type=Path, help="Load an already downloaded copy of the selected model")
    p.add_argument("--device", help="PyTorch device (default: CUDA if available, CPU otherwise)")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32, help="Largest number of sequences to generate at once")
    args = p.parse_args()
    try:
        states = [path.read_text(encoding="utf-8") for path in args.state] or [sys.stdin.read()]
        for state in states:
            prompt(state)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    try:
        engine = Nabu(args.model, directory=args.directory, device=args.device)
        results = engine.suggest_batch(states, samples=args.samples, temperature=args.temperature,
                                       seed=args.seed, max_tokens=args.max_tokens, batch_size=args.batch_size)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if len(states) > 1:
        for path, tactics in zip(args.state, results):
            print(json.dumps({"state": str(path), "tactics": tactics}, ensure_ascii=False))
    else:
        for tactic in results[0]:
            print(tactic if args.samples == 1 else json.dumps(tactic, ensure_ascii=False))
    if not all(results):
        p.exit(1, "No complete suggestion. Try sampling or a larger output budget.\n")


if __name__ == "__main__":
    main()
