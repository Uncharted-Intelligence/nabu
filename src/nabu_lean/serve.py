"""Check a Nabu checkpoint, then serve it with vLLM."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from .checkpoints import CHECKPOINTS, locate, verify
from .protocol import CONTEXT


def command(vllm: str, model: str, folder: Path, digest: str, extra: list[str]) -> list[str]:
    # States in a search share prefixes. Finding them pays off for the large model only: on an H200 it made
    # Nabu-27B 13-49% faster and Nabu-2B 11-40% slower. By default vLLM matches only whole blocks,
    # which for these models are longer than most states.
    caching = ["--enable-prefix-caching", "--prefix-match-unit", "16"] if model == "27b" \
        else ["--no-enable-prefix-caching"]
    return [vllm, "serve", str(folder), "--served-model-name", CHECKPOINTS[model].name, f"sha256:{digest}",
            "--host", "127.0.0.1", "--max-model-len", str(CONTEXT), "--dtype", "bfloat16",
            "--generation-config", "vllm",  # Not the chat defaults in Nabu-27B's generation_config.json.
            # vLLM can claim all GPU memory for its cache. A burst of requests then crashes it while sampling.
            "--gpu-memory-utilization", "0.9", "--max-num-seqs", "256", *caching, *extra]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                epilog="Any other option goes to `vllm serve`, for example --port 8001. "
                                       "To require a key, set VLLM_API_KEY.")
    p.add_argument("--model", choices=CHECKPOINTS, default="2b")
    p.add_argument("--directory", type=Path, help="Serve an already downloaded copy of the selected model")
    args, extra = p.parse_known_args()
    vllm = shutil.which("vllm", path=os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]))
    if not vllm:
        p.exit(2, "nabu-lean-serve: error: vLLM is not installed here. Install nabu-lean[serve] on Linux.\n")
    try:
        folder = args.directory or locate(args.model)
        digest = verify(args.model, folder)
    except (OSError, ValueError) as error:
        p.exit(2, f"nabu-lean-serve: error: {error}\n")
    run = command(vllm, args.model, folder, digest, extra)
    # Not the command itself: it can hold an API key.
    print(f"Checked {CHECKPOINTS[args.model].name}, sha256:{digest}. Starting vLLM.", file=sys.stderr, flush=True)
    os.execv(vllm, run)


if __name__ == "__main__":
    main()
