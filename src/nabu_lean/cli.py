"""Suggest the next Lean 4 tactic for one or more proof states."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import __version__
from .checkpoints import CHECKPOINTS
from .protocol import Suggestion, prompt


def engine(args: argparse.Namespace) -> Any:
    if args.server:
        from .client import NabuClient
        return NabuClient(args.server, api_key=os.environ.get("NABU_API_KEY"))
    from .local import Nabu
    return Nabu(args.model, directory=args.directory, device=args.device)


def in_order(results: Iterator[tuple[int, list[Suggestion]]]) -> Iterator[tuple[int, list[Suggestion]]]:
    """Results in input order, as early as possible. If the engine fails, first give the ones it finished."""
    waiting: dict[int, list[Suggestion]] = {}
    following = 0
    try:
        for i, suggestions in results:
            waiting[i] = suggestions
            while following in waiting:
                yield following, waiting.pop(following)
                following += 1
    except Exception:
        yield from sorted(waiting.items())
        raise


def main() -> None:
    p = argparse.ArgumentParser(prog="nabu-lean", description=__doc__)
    p.add_argument("state", nargs="*", type=Path, help="UTF-8 goal files, or omit to read one goal from stdin")
    p.add_argument("--server", metavar="URL", help="Use a server started by nabu-lean-serve. "
                                                   "NABU_API_KEY is sent if it is set")
    p.add_argument("--model", choices=CHECKPOINTS, help="Model to load locally (default: 2b)")
    p.add_argument("--directory", type=Path, help="Load an already downloaded copy of the selected model")
    p.add_argument("--device", help="PyTorch device (default: CUDA if available, CPU otherwise)")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32, help="Largest number of sequences to generate at once here")
    p.add_argument("--json", action="store_true", help="Print one JSON object per goal, with log-probabilities")
    p.add_argument("--version", action="version", version=f"nabu-lean {__version__}")
    args = p.parse_args()
    if args.server and any((args.model, args.directory, args.device)):
        p.error("--model, --directory and --device are local options. Select the model on the server.")
    if not args.server and args.model is None:
        args.model = "2b"
    if not args.state and sys.stdin.isatty():
        print("Type or paste one goal, then press Ctrl-D.", file=sys.stderr)
    states = []
    for path in args.state or [None]:
        try:
            states.append(path.read_text(encoding="utf-8") if path else sys.stdin.read())
            prompt(states[-1])
        except (OSError, ValueError) as error:
            p.error(f"{path or 'stdin'}: {error}")
    if isinstance(sys.stdout, io.TextIOWrapper):  # Lean text does not fit the default Windows encodings.
        sys.stdout.reconfigure(encoding="utf-8")
    options: dict[str, Any] = dict(
        samples=args.samples, temperature=args.temperature, seed=args.seed, max_tokens=args.max_tokens)
    if not args.server:
        options["batch_size"] = args.batch_size
    empty = False
    try:
        for i, suggestions in in_order(engine(args).stream(states, **options)):
            empty |= not suggestions
            show(str(args.state[i]) if args.state else None, suggestions, args, len(states))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        p.exit(2, f"nabu-lean: error: {error}\n")
    except KeyboardInterrupt:
        p.exit(130)
    if empty:
        p.exit(1, "No complete suggestion. Try sampling or a larger output budget.\n")


def show(name: str | None, suggestions: list[Suggestion], args: argparse.Namespace, states: int) -> None:
    if args.json:
        rows = [{"tactic": s.tactic, "logprob": round(s.logprob, 4), "count": s.count} for s in suggestions]
        print(json.dumps({"state": name, "suggestions": rows}, ensure_ascii=False), flush=True)
    elif states > 1:
        tactics = [s.tactic for s in suggestions]
        print(json.dumps({"state": name, "tactics": tactics}, ensure_ascii=False), flush=True)
    else:
        for suggestion in suggestions:
            print(suggestion if args.samples == 1 else json.dumps(suggestion.tactic, ensure_ascii=False))


if __name__ == "__main__":
    main()
