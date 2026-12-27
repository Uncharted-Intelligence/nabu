# Nabu

Nabu suggests the next Lean 4 tactic from a goal and its hypotheses.
Uncharted Intelligence releases two sizes: [Nabu-2B](https://huggingface.co/uncharted-intelligence/Nabu-2B)
and [Nabu-27B](https://huggingface.co/uncharted-intelligence/Nabu-27B).

See the [research report](https://www.unchartedintelligence.ai/blog/nabu) for training and evaluation. This repository contains the inference client and server, not the full benchmark search harness.

For example, given this proof state:

```text
P Q : Prop
hp : P
hq : Q
⊢ P ∧ Q
```

Nabu-2B returned:

```lean
apply And.intro <;>
  assumption
```

Lean 4.24 checked the result with no axioms. See [the full theorem](examples/Trace.lean).
This is one example, not a benchmark. Treat every new suggestion as untrusted until checked.

| Model | Base | Weights | How to select |
|---|---|---:|---|
| [Nabu-2B](https://huggingface.co/uncharted-intelligence/Nabu-2B) | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 4.8 GB | `--model 2b` |
| [Nabu-27B](https://huggingface.co/uncharted-intelligence/Nabu-27B) | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 54 GB | `--model 27b` |

## Install

There are two ways to run Nabu. Both return the same kind of suggestions, with scores.

| | For | Needs |
|---|---|---|
| **On a server**, with vLLM | proof search, many goals, several users | Linux with an NVIDIA GPU |
| **In your process**, with Transformers | trying it out, small jobs, laptops | CUDA, Apple Silicon or a CPU |

With Python 3.11+ and [uv](https://docs.astral.sh/uv/), from a clone of this repository:

```sh
git clone https://github.com/Uncharted-Intelligence/nabu.git
cd nabu
uv run --locked nabu-lean --model 2b examples/conjunction.goal
```

To use it in your own project, add the package with the part you need. vLLM and the
in-process engine need different versions of PyTorch, so give each its own environment:

```sh
uv add "nabu-lean[local] @ git+https://github.com/Uncharted-Intelligence/nabu"   # run in your process
uv add "nabu-lean[serve] @ git+https://github.com/Uncharted-Intelligence/nabu"   # run a server
uv add "nabu-lean @ git+https://github.com/Uncharted-Intelligence/nabu"          # only call a server
```

The first run downloads the selected model at a fixed Hub commit. Later runs use the
cached copy and work offline. Every load, on both paths, checks the weights, tokenizer
and configuration against digests in [the code](src/nabu_lean/checkpoints.py), and stops if they differ.

## On a server

On the GPU machine:

```sh
UV_PROJECT_ENVIRONMENT=.venv-server uv run --locked --no-default-groups --extra serve nabu-lean-serve --model 27b
```

It listens on `127.0.0.1:8000`. Keep this endpoint private. To enable authentication,
set `VLLM_API_KEY` on the server and `NABU_API_KEY` in the CLI client's environment.
Use a secure tunnel or TLS for traffic between hosts.

Any other option goes to `vllm serve`, such as `--port` or `--tensor-parallel-size`.
The defaults use BF16, an 8,192-token context, at most 256 sequences and a 0.9 GPU memory
utilization target. Nabu-27B reuses shared prefixes in 16-token units. Nabu-2B skips the
lookup, which was slower on the tested workloads. The server returns the checked model name and
file digest in `/v1/models`. The client can request a named model with `NabuClient(url, model="Nabu-27B")`.

From Python, on any machine that can reach it:

```python
from nabu_lean import NabuClient

goals = ["P : Prop\nh : P\n⊢ P", "n : ℕ\n⊢ n + 0 = n"]
with NabuClient("http://127.0.0.1:8000") as nabu:  # api_key="..." if the server has one
    for suggestions in nabu.suggest_batch(goals, samples=8, temperature=1.3, seed=42):
        for s in suggestions:
            print(s.logprob, s.count, s.tactic)
```

or from the command line:

```sh
UV_PROJECT_ENVIRONMENT=.venv-client uv run --locked --no-default-groups nabu-lean --server http://127.0.0.1:8000 examples/conjunction.goal
```

The client sends up to `concurrency` states at once (default 64), and tries again when the
server is briefly unreachable or overloaded. It is safe to share between threads.
For large workloads, pass an iterator of states to `client.stream`. It reads only one window
of states ahead and yields each result with its original input index.

## In your process

```python
from nabu_lean import Nabu

nabu = Nabu("2b")
for s in nabu.suggest("P : Prop\nh : P\n⊢ P", samples=4, temperature=1.3, seed=42):
    print(s.logprob, s.count, s.tactic)
```

`Nabu` has the same methods as `NabuClient`. It uses CUDA when available and the CPU
otherwise. For Apple Silicon, pass `device="mps"`, or `--device mps` on the command line.
It loads the whole model in BF16 on one device, so start with the 2B on a laptop.
Loading takes seconds: keep the object and reuse it.

`batch_size` (default 32) is the most sequences that run at once, even when you ask for
more samples of one state. If CUDA runs out of memory, the batch is split and run again.

## Results

Each `Suggestion` has:

- `tactic`: the text. `str(suggestion)` is the same.
- `logprob`: the model's total log-probability for that text and its ending, before
  temperature. Higher is likelier. A best-first search can add these up along a proof.
- `count`: how many of the samples gave this text.

Suggestions come in the order they were first sampled. Unfinished and empty ones are left
out, so the list can be shorter than `samples`, or empty. For results as they arrive,
use `stream`, which yields `(position, suggestions)` for each state.

On the command line, one goal prints plain text, and several goals or samples print JSON.
`--json` always prints one JSON object per goal, with the scores. The exit code is 1 if a goal
has no suggestion and 2 for an error.

### Seeds

Each sample has a random stream keyed by the seed, the state and its sample number.
For reproducible comparisons, keep the software, device and batch fixed.
BF16 rounding can still change a token when two are nearly tied, so another batch, device or
library version can change some results. The two paths use different random streams.
The local lock now uses Transformers 5.27.1. The version 0.1 and 0.2 clients use the same
weights, but a given seed can produce different tactics after the library upgrade.

## Use your own goal

Copy the goal from the Lean infoview, including the local hypotheses and
the turnstile, into a UTF-8 file. Send just the proof state. Leave out the
theorem declaration, the `by` and any instructions. For multiple goals,
join the goal texts in order with one newline. The command also accepts stdin.

To inspect the two examples and their axiom dependencies, use Lean through
[elan](https://github.com/leanprover/elan):

```sh
lean +leanprover/lean4:v4.24.0 examples/Trace.lean
```

Nabu suggests a step, not a full proof. For automated proof
search, use a sandboxed verifier to apply each proposed tactic to its parent
state. Expand the successful branches and independently replay the finished
proof against the original statement. [Leaner](https://github.com/Uncharted-Intelligence/leaner/tree/73098b0e1685e8f178775e0c2ae681f750b53b05/python#searching-one-tactic-at-a-time)
has a Python client for proof search on supported versions of Lean. It is optional
and uses a newer toolchain than the small example above.

## Safety

Lean tactics can execute code. Review suggestions before using them. Run
automated checks without network access or credentials, with limited resources.
Do not accept a tactic solely because the goal disappeared. Exclude placeholders
and unsafe shortcuts, and check the final proof's axioms against your policy.

## Exact format

You need this only to call the models without this package.

These are text-only completion models. Do not apply a chat template.
Append three colons directly to the state and tokenize the whole
string once with `add_special_tokens=False`. The target is one Lean tactic
or a tactic block followed by `<|endoftext|>` (248044). Stop there or at a generated `:::`.
The chat tokenizer's `<|im_end|>` is not the training delimiter: drop outputs that contain it.
The state and continuation together can have up to 8,192 tokens.

Set the sampling options yourself: temperature, top-p 1 and no top-k limit.
Nabu-27B's `generation_config.json` still has the chat defaults of its base model, which many
tools apply silently. With vLLM, `--generation-config vllm` turns them off.

## Development

```sh
uv run --locked --group dev pytest
uv run --locked --group dev ruff check .
uv run --locked --group dev pyright
```

The tests download nothing. They run the real decoding loop on a tiny random model,
compare it with Transformers, and run the client against a stand-in server.
[bench.py](bench.py) times either path. [CHANGELOG.md](CHANGELOG.md) lists what changed.

## License

Copyright 2026 Uncharted Intelligence. Licensed under the [Apache License 2.0](LICENSE).
