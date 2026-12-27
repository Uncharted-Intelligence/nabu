# Nabu

Nabu suggests the next Lean 4 tactic from a goal and its hypotheses.
Uncharted Intelligence releases two sizes: [Nabu-2B](https://huggingface.co/uncharted-intelligence/Nabu-2B)
and [Nabu-27B](https://huggingface.co/uncharted-intelligence/Nabu-27B).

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

| Model | Base | How to select |
|---|---|---|
| [Nabu-2B](https://huggingface.co/uncharted-intelligence/Nabu-2B) | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | `--model 2b` |
| [Nabu-27B](https://huggingface.co/uncharted-intelligence/Nabu-27B) | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `--model 27b` |

## Get a suggestion

With Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/Uncharted-Intelligence/nabu.git
cd nabu
uv run --locked nabu.py --model 2b examples/conjunction.goal
```

The first call downloads the selected checkpoint. Later calls use the cached
copy and do not contact the Hub, so they also work offline. Every load verifies
the model files, including the tokenizer and configuration. If that check
fails, delete the copy it names and download it again. To reuse a local
copy, pass `--directory /path/to/the/model` as well as the matching
`--model`. For Apple Silicon, pass `--device mps`. Otherwise the example
uses CUDA when available and CPU when it isn't. The example loads the whole
model in BF16 on one device. The 27B weights alone occupy about 54 GB, before
runtime memory. Start with the 2B on a laptop.

To sample several possible tactics for the same state:

```sh
uv run nabu.py --model 2b --samples 4 --temperature 1.3 --seed 42 examples/identity.goal
```

A single suggestion is plain text. Multiple suggestions are JSON strings,
one per line, so multiline tactics stay intact. Duplicate, unfinished and
empty continuations are dropped. The command exits nonzero if none remain.

## Many goals at once

Loading takes seconds, so load the model once and reuse it. From the command
line, pass several files:

```sh
uv run nabu.py --model 2b examples/conjunction.goal examples/identity.goal
```

This prints one JSON object per goal, with its file name and its suggestions.
The command exits nonzero if any goal has none. From Python, `suggest_batch`
takes a list of states and returns one list of suggestions per state, in order:

```python
from nabu import Nabu

model = Nabu("2b")
goals = ["P : Prop\nh : P\n⊢ P", "n : ℕ\n⊢ n + 0 = n"]
for tactics in model.suggest_batch(goals, samples=8, temperature=1.3, seed=42):
    print(tactics)
```

States of similar length run together, and each sequence stops on its own.
`batch_size` (default 32) is the most sequences that run at once, even when you
ask for more samples of one state. Lower it if memory runs out.

Each sample has a random stream keyed by the seed, the state and its sample
number. BF16 rounding can still change the chosen token when scores are close.
In one check, changing the batch changed 5 of 64 greedy suggestions in BF16
and none of 40 in float32. Results can also differ between devices.

## Use your own goal

Copy the goal from the Lean infoview, including the local hypotheses and
the turnstile, into a UTF-8 file. Send just the proof state. Leave out the
theorem declaration, the `by` and any instructions. For multiple goals,
join the goal texts in order with one newline. The CLI also accepts stdin.

To inspect the two examples and their axiom dependencies, use Lean through
[elan](https://github.com/leanprover/elan):

```sh
lean +leanprover/lean4:v4.24.0 examples/Trace.lean
```

### From Python

```python
from nabu import Nabu

model = Nabu("2b")
for tactic in model.suggest("P : Prop\nh : P\n⊢ P", samples=4, temperature=1.3, seed=42):
    print(tactic)
```

The minimal example suggests a step, not a full proof. For automated proof
search, use a sandboxed verifier to apply each proposed tactic to its parent
state. Expand the successful branches and independently replay the finished
proof against the original statement. [Leaner](https://github.com/Uncharted-Intelligence/leaner/tree/73098b0e1685e8f178775e0c2ae681f750b53b05/python#searching-one-tactic-at-a-time)
has a Python client for proof search on supported versions of Lean. It is optional
and uses a newer toolchain than the small example above.

## Exact format

These are text-only completion models. Do not apply a chat template.
`nabu.py` appends three colons directly to the state and tokenizes the whole
string once with `add_special_tokens=False`. The target is one Lean tactic
or a tactic block followed by `<|endoftext|>` (248044). The chat tokenizer's
`<|im_end|>` is not the training delimiter. The example allows up to 8,192
tokens for the state and continuation together, with 256 new tokens by default.
Greedy decoding is the default here. Sampling sets unrestricted top-k and top-p 1.

Downloads use a fixed Hub commit, and the weights and preprocessing files are
also pinned by their content. See [the integrity check](nabu.py#L39).
No training data or optimizer state is required. The educational examples
do not replicate a multi-seed best-first search.

## Safety

Lean tactics can execute code. Review suggestions before using them. Run
automated checks without network access or credentials, with limited resources.
Do not accept a tactic solely because the goal disappeared. Exclude placeholders
and unsafe shortcuts, and check the final proof's axioms against your policy.

## Speed

Nabu-2B on an Apple M5 Max with `--device mps`, PyTorch 2.16.0 and Transformers
5.15.1. The workload is the 16 goals in [bench.py](bench.py), greedy, with at
most 64 new tokens per goal. All three paths returned the same 16 suggestions.

| Path | Seconds | Tokens per second |
|---|---:|---:|
| Plain Transformers `generate`, one goal at a time | 10.7 | 16 |
| `suggest`, one goal at a time | 2.9 | 59 |
| `suggest_batch` | 0.83 | 205 |

To measure your own machine:

```sh
uv run bench.py --model 2b --device mps
```

On an Apple CPU, one kind of BF16 convolution is very slow in PyTorch. `Nabu`
runs only that operation in float32. Two short goals then took 1.3 seconds
instead of 38, with the same suggestions. Batching helps much less on a CPU.

We have not timed CUDA or run Nabu-27B with this code yet.

## Tests

```sh
uv run python -m unittest -v test_nabu
```

These tests require no model download. They run the real decoding loop on a
tiny random model and compare it with Transformers.

## License

Copyright 2026 Uncharted Intelligence. Licensed under the [Apache License 2.0](LICENSE).
