"""Time Nabu on 16 small goals, in this process or on a server."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

from nabu_lean import Nabu, NabuClient, __version__
from nabu_lean.checkpoints import CHECKPOINTS
from nabu_lean.protocol import END, prompt

GOALS = [
    "P Q : Prop\nhp : P\nhq : Q\n⊢ P ∧ Q",
    "P : Prop\nh : P\n⊢ P",
    "a b : ℕ\nh : a = b\n⊢ b = a",
    "x : ℝ\nh : 0 < x\n⊢ 0 < x ^ 2",
    "n : ℕ\n⊢ n + 0 = n",
    "a b c : ℕ\nh₁ : a ≤ b\nh₂ : b ≤ c\n⊢ a ≤ c",
    "p q : Prop\nh : p ∨ q\n⊢ q ∨ p",
    "x y : ℝ\nh₀ : x + y = 7\nh₁ : x - y = 1\n⊢ x = 4",
    "s : Finset ℕ\nn : ℕ\nh : n ∈ s\n⊢ s.Nonempty",
    "f : ℕ → ℕ\nhf : ∀ n, f (n + 1) = f n + 2\nh0 : f 0 = 1\n⊢ f 3 = 7",
    "α : Type u_1\ns t : Set α\nh : s ⊆ t\nx : α\nhx : x ∈ s\n⊢ x ∈ t",
    "a b : ℤ\nh : a ∣ b\n⊢ a ∣ b * b",
    "x y z : ℝ\nhx : 0 ≤ x\nhy : 0 ≤ y\nhz : 0 ≤ z\n⊢ 0 ≤ x * y + y * z + z * x",
    "n : ℕ\nh : 0 < n\n⊢ ∃ m, n = m + 1",
    "p q r : Prop\nhpq : p → q\nhqr : q → r\n⊢ p → r",
    "x : ℝ\nh₀ : 3 * x + 2 = 11\n" + "".join(f"h{i} : 0 ≤ x + {i}\n" for i in range(10, 50)) + "⊢ x = 3",
]


def plain_generate(engine: Nabu, state: str, max_tokens: int, **_) -> None:
    """The direct Transformers call, greedy."""
    import torch

    batch = engine.tokenizer(prompt(state), return_tensors="pt", add_special_tokens=False,
                             return_token_type_ids=False).to(engine.device)
    with torch.inference_mode():
        engine.model.generate(**batch, max_new_tokens=max_tokens, do_sample=False, eos_token_id=END,
                              pad_token_id=END, stop_strings=[":::"], tokenizer=engine.tokenizer)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", metavar="URL", help="Time a server started by nabu-lean-serve")
    p.add_argument("--model", choices=CHECKPOINTS, help="Local model or the expected server model")
    p.add_argument("--directory")
    p.add_argument("--device")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--copies", type=int, default=1, help="Send every goal this many times, each made different")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    # A new hypothesis name makes a new state, which has its own random stream.
    goals = [f"copy{n} : ℕ\n{goal}" if n else goal for n in range(args.copies) for goal in GOALS]
    options = dict(samples=args.samples, temperature=args.temperature, max_tokens=args.max_tokens)
    start = time.perf_counter()
    if args.server:
        expected = CHECKPOINTS[args.model].name if args.model else None
        engine = NabuClient(args.server, model=expected, api_key=os.environ.get("NABU_API_KEY"))
        modes = {"suggest_batch": lambda: engine.suggest_batch(goals, **options)}
        about = {"server": args.server, "model": engine.model}
    else:
        args.model = args.model or "2b"
        engine = Nabu(args.model, directory=args.directory, device=args.device)
        modes = {"suggest_batch": lambda: engine.suggest_batch(goals, batch_size=args.batch_size, **options)}
        if args.copies == 1:
            modes["suggest, one state at a time"] = lambda: [engine.suggest(goal, **options) for goal in goals]
        if args.copies == 1 and not args.temperature:
            modes["plain generate, one state at a time"] = lambda: [
                plain_generate(engine, goal, **options) for goal in goals]
        import torch
        import transformers
        about = {"model": args.model, "device": engine.device, "torch": torch.__version__,
                 "transformers": transformers.__version__, "batch_size": args.batch_size}
    print(json.dumps({**about, "nabu_lean": __version__, "digest": engine.digest, "machine": platform.platform(),
                      "states": len(goals), **options, "start_seconds": round(time.perf_counter() - start, 1)}))
    for name, run in modes.items():
        run()  # Warm up kernels and caches.
        seconds = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            run()
            seconds.append(time.perf_counter() - start)
        middle = statistics.median(seconds)
        print(json.dumps({"mode": name, "seconds": round(middle, 3), "range": [round(min(seconds), 3),
                          round(max(seconds), 3)], "states_per_second": round(len(goals) / middle, 1),
                          "samples_per_second": round(len(goals) * args.samples / middle, 1)}))
    if not args.server and engine.device.startswith("cuda"):
        print(json.dumps({"cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}))


if __name__ == "__main__":
    main()
