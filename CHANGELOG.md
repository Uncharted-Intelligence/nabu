# Changelog

## 0.2.0

The code is now a Python package, `nabu-lean`, imported as `nabu_lean`.

### Added

- `nabu-lean-serve` checks a model and serves it with vLLM. `NabuClient` and `nabu-lean --server` use that server.
- Every suggestion has a log-probability, and a count of how many samples gave it.
- `stream` returns each state's suggestions as soon as they are ready. The HTTP client bounds queued work by concurrency.
- `nabu-lean --json` prints one format for any number of goals and samples.
- `nabu-lean` reports a missing PyTorch before it downloads a model, not after.
- If CUDA runs out of memory, the batch is split and run again instead of losing every result.
- Tests against real files and a stand-in server, type checks, and CI on Linux, macOS and Windows.

### Changed

- The local lock now uses Transformers 5.27.1. Outputs can differ from version 0.1 even with the same seed.
- `suggest` and `suggest_batch` in `nabu_lean` return `Suggestion` objects. `str(suggestion)` is the tactic.
- Text without a goal line (`⊢ …` or `| …`) is refused, and errors name the state they are about.
- The command prints each goal as soon as it and the goals before it are done, and keeps finished goals if a later one fails.

### Unchanged

- `from nabu import Nabu` and `uv run nabu.py …` still work from a clone, and return plain strings as in 0.1.
- The models, their pinned revisions and the digests checked before loading.

## 0.1.0

First public version.
