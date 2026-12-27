"""Time Nabu against plain Transformers generate, one state at a time, on the same goals."""
import argparse
import json
import platform
import resource
import statistics
import sys
import time

from nabu import END, MODELS, Nabu, completion, prompt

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


def plain_generate(engine, state, samples, temperature, max_tokens):
    """The direct Transformers call from the model card."""
    import torch

    batch = engine.tokenizer(prompt(state), return_tensors="pt", add_special_tokens=False,
                             return_token_type_ids=False).to(engine.device)
    sampling = dict(do_sample=True, temperature=temperature, top_k=0, top_p=1.0) if temperature else {"do_sample": False}
    with torch.inference_mode():
        out = engine.model.generate(**batch, max_new_tokens=max_tokens, num_return_sequences=samples,
                                    stop_strings=[":::"], tokenizer=engine.tokenizer, **sampling)
    rows = [row[:row.index(END) + 1] if END in row else row for row in out[:, batch.input_ids.shape[1]:].tolist()]
    texts = (completion(row, engine.tokenizer) for row in rows)
    return list(dict.fromkeys(t for t in texts if t)), sum(map(len, rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="2b")
    p.add_argument("--directory")
    p.add_argument("--device")
    p.add_argument("--goals", type=int, default=len(GOALS))
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--skip-reference", action="store_true", help="Do not time plain generate")
    args = p.parse_args()

    start = time.perf_counter()
    engine = Nabu(args.model, directory=args.directory, device=args.device)
    load = time.perf_counter() - start
    import torch
    import transformers

    goals = GOALS[:args.goals]
    options = dict(samples=args.samples, temperature=args.temperature, max_tokens=args.max_tokens)
    produced = 0
    generate = engine._generate

    def counted(*inputs):
        nonlocal produced
        rows = generate(*inputs)
        produced += sum(map(len, rows))
        return rows

    def reference():
        nonlocal produced
        results = []
        for goal in goals:
            texts, tokens = plain_generate(engine, goal, **options)
            results.append(texts)
            produced += tokens
        return results

    engine._generate = counted
    modes = {
        "plain generate, one state at a time": reference,
        "suggest, one state at a time": lambda: [engine.suggest(goal, **options) for goal in goals],
        "suggest_batch": lambda: engine.suggest_batch(goals, batch_size=args.batch_size, **options),
    }
    if args.skip_reference:
        del modes["plain generate, one state at a time"]
    print(json.dumps({"model": args.model, "digest": engine.digest, "device": str(engine.device),
                      "machine": platform.platform(), "torch": torch.__version__,
                      "transformers": transformers.__version__, "goals": len(goals), **options,
                      "load_seconds": round(load, 2)}))
    outputs = {}
    for name, run in modes.items():
        run()  # Warm up kernels and caches.
        seconds = []
        for _ in range(args.repeats):
            produced = 0
            start = time.perf_counter()
            outputs[name] = run()
            seconds.append(time.perf_counter() - start)
        median = statistics.median(seconds)
        print(json.dumps({"mode": name, "seconds": round(median, 3), "range": [round(min(seconds), 3), round(max(seconds), 3)],
                          "output_tokens": produced, "tokens_per_second": round(produced / median, 1)}))
    first, *others = outputs.values()
    unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss is in bytes on macOS and KiB on Linux.
    memory = {"peak_process_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9, 2)}
    if engine.device == "mps":
        memory["mps_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    elif torch.device(engine.device).type == "cuda":
        memory["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated(engine.device) / 1e9, 2)
    if not args.temperature:
        memory["same_greedy_output"] = all(other == first for other in others)
    print(json.dumps(memory))


if __name__ == "__main__":
    main()
