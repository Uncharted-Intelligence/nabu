import importlib.util
import io
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import nabu
from nabu import END, FILES, batches, completion, locate, prompt, sample_seeds, verify

LIBRARIES = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "huggingface_hub"))


class Tokenizer:
    all_special_tokens = ["<|im_end|>"]

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


class Tests(unittest.TestCase):
    def test_exact_interface(self):
        self.assertEqual(prompt("P : Prop\nh : P\n⊢ P\n"), "P : Prop\nh : P\n⊢ P:::")
        self.assertEqual(prompt("⊢ P\n⊢ Q"), "⊢ P\n⊢ Q:::")
        self.assertEqual(prompt("\ufeffh : P\r\n⊢ P\r\n"), "h : P\n⊢ P:::")
        for bad in ("", "\n", "⊢ P:::"):
            with self.assertRaises(ValueError):
                prompt(bad)

    def test_terminators_and_truncation(self):
        def decode(text, stop=True):
            return completion(list(map(ord, text)) + ([END] * 2 if stop else []), Tokenizer())
        self.assertEqual(decode("exact h"), "exact h")
        self.assertEqual(decode("constructor:::extra", stop=False), "constructor")
        self.assertIsNone(decode("apply", stop=False))
        self.assertIsNone(decode("exact h<|im_end|>"))
        self.assertIsNone(decode(""))

    def test_incomplete_or_wrong_weights(self):
        for model in ("2b", "27b"):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                with self.assertRaises(FileNotFoundError):
                    verify(model, root)
                for name in FILES[model]:
                    (root / name).touch()
                with self.assertRaisesRegex(ValueError, "do not match"):
                    verify(model, root)
                (root / "stray.safetensors").touch()
                with self.assertRaisesRegex(ValueError, "Unexpected model files"):
                    verify(model, root)

    def test_any_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in FILES["2b"]:
                (root / name).write_text(name)
            hashes = {name: nabu.file_hash(root / name) for name in FILES["2b"]}
            blob = nabu.json.dumps({"files": hashes}, sort_keys=True, separators=(",", ":")).encode()
            digest = nabu.hashlib.sha256(blob).hexdigest()
            with mock.patch.dict(nabu.MODELS, {"2b": ("repo", "commit", digest)}):
                self.assertEqual(verify("2b", root), digest)
                for name in FILES["2b"]:
                    (root / name).write_text("changed")
                    with self.assertRaisesRegex(ValueError, "do not match"):
                        verify("2b", root)
                    (root / name).write_text(name)

    def test_batches(self):
        lengths = [900, 5, 7, 6, 8000, 5]
        for samples, size in ((1, 3), (4, 8), (3, 8), (64, 32), (70, 32), (5, 1)):
            groups = list(batches(lengths, samples, size))
            work = [(i, k) for group in groups for i, part in group for k in part]
            self.assertEqual(sorted(work), [(i, k) for i in range(6) for k in range(samples)])
            self.assertEqual([k for i, k in work if i == 0], list(range(samples)))  # Samples stay in order.
            self.assertTrue(all(sum(len(part) for _, part in group) <= size for group in groups))
        self.assertEqual(list(batches(lengths, 1, 3))[-1], [(4, range(1))])  # A long state does not pad short ones.
        self.assertEqual(list(batches([], samples=1, batch_size=32)), [])

    def test_sample_seeds(self):
        seeds = sample_seeds("⊢ P:::", 8, 0)
        self.assertEqual(sample_seeds("⊢ P:::", 5, 0), seeds[:5])  # More samples extend the same list.
        others = [sample_seeds("⊢ Q:::", 8, 0), sample_seeds("⊢ P:::", 8, 1), sample_seeds("⊢ P:::", 8, -1)]
        self.assertEqual(len(set(seeds).union(*others)), 32)


class CommandLine(unittest.TestCase):
    def run_main(self, results, *arguments, stdin="⊢ P"):
        """Run the command with a fake engine. Return the exit code, stdout and the engine's options."""
        engine = mock.Mock()
        engine.suggest_batch.side_effect = results if isinstance(results, Exception) else [results]
        out, code = io.StringIO(), 0
        with mock.patch("nabu.Nabu", return_value=engine), mock.patch("sys.argv", ["nabu", *arguments]), \
                mock.patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(io.StringIO()):
            try:
                nabu.main()
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), engine.suggest_batch

    def test_one_goal(self):
        code, out, call = self.run_main([["constructor\n· simp"]])
        self.assertEqual((code, out), (0, "constructor\n· simp\n"))
        self.assertEqual(call.call_args.args, (["⊢ P"],))
        code, out, _ = self.run_main([["a\nb", "c"]], "--samples", "4", "--temperature", "1")
        self.assertEqual((code, out), (0, '"a\\nb"\n"c"\n'))
        self.assertEqual(self.run_main([[]])[:2], (1, ""))

    def test_many_goals(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [str(Path(d, name)) for name in ("a.goal", "b.goal")]
            for path in paths:
                Path(path).write_text("⊢ " + path, encoding="utf-8")
            code, out, _ = self.run_main([["simp"], []], *paths)
        self.assertEqual(code, 1)  # One goal has no suggestion. The other is still printed.
        self.assertEqual([nabu.json.loads(line) for line in out.splitlines()],
                         [{"state": paths[0], "tactics": ["simp"]}, {"state": paths[1], "tactics": []}])

    def test_bad_input_never_loads_the_model(self):
        for arguments, stdin in (([], ""), ([], "⊢ P:::"), (["missing.goal"], "")):
            code, _, call = self.run_main([[]], *arguments, stdin=stdin)
            self.assertEqual(code, 2)
            call.assert_not_called()
        for error in (FileNotFoundError("no model files"), PermissionError("no access"), ValueError("too long")):
            self.assertEqual(self.run_main(error)[0], 2)


@unittest.skipUnless(LIBRARIES, "needs the installed package")
class Locate(unittest.TestCase):
    def test_cache_before_network(self):
        with tempfile.TemporaryDirectory() as d:
            def download(repo_id, revision, allow_patterns, local_files_only=False):
                self.assertEqual((repo_id, revision), nabu.MODELS["2b"][:2])
                self.assertEqual(set(allow_patterns), FILES["2b"])
                self.assertIs(threading.current_thread(), threading.main_thread())  # Ctrl-C stops a download.
                calls.append("cache" if local_files_only else "network")
                if local_files_only and not cached:
                    raise FileNotFoundError
                return d
            with mock.patch("huggingface_hub.snapshot_download", download):
                calls, cached = [], False
                self.assertEqual(locate("2b"), Path(d))
                self.assertEqual(calls, ["cache", "network"])
                calls, cached = [], True  # The cached folder has no files yet.
                locate("2b")
                self.assertEqual(calls, ["cache", "network"])
                for name in FILES["2b"]:
                    Path(d, name).touch()
                calls = []
                locate("2b")
                self.assertEqual(calls, ["cache"])

    def test_no_network(self):
        import httpx
        errors = [FileNotFoundError(), httpx.ConnectError("refused")]
        with mock.patch("huggingface_hub.snapshot_download", side_effect=errors), \
                self.assertRaisesRegex(ConnectionError, "Could not download .*Nabu-2B: refused"):
            locate("2b")

    def test_nothing_loads_from_a_bad_folder(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("huggingface_hub.snapshot_download", side_effect=AssertionError), \
                mock.patch("transformers.AutoTokenizer.from_pretrained", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                nabu.Nabu("2b", directory=d)
            for name in FILES["2b"]:
                Path(d, name).touch()
            with self.assertRaisesRegex(ValueError, "do not match"):
                nabu.Nabu("2b", directory=d)


@unittest.skipUnless(LIBRARIES, "needs the installed package")
class Generation(unittest.TestCase):
    """The real decoding loop on a tiny random model with a 24-letter vocabulary."""
    LETTERS = "abcdefghijklmnopqrstu⊢:"
    STOP = len(LETTERS)

    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        class Letters:
            all_special_tokens = ["<end>"]

            def __call__(self, text, add_special_tokens):
                return mock.Mock(input_ids=[cls.LETTERS.index(c) for c in text])

            def decode(self, tokens, **kwargs):
                return "".join(cls.LETTERS[t] if t < cls.STOP else "<end>" for t in tokens)

        with torch.random.fork_rng():
            torch.manual_seed(3)
            config = Qwen3_5TextConfig(
                vocab_size=cls.STOP + 1, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                num_attention_heads=2, num_key_value_heads=1, head_dim=32, linear_num_key_heads=2,
                linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                layer_types=["linear_attention"] * 3 + ["full_attention"], pad_token_id=None, eos_token_id=cls.STOP,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1],
                                 "partial_rotary_factor": 0.25})
            cls.engine = nabu.Nabu.__new__(nabu.Nabu)
            cls.engine.model = Qwen3_5ForCausalLM(config).eval()
            with torch.no_grad():
                cls.engine.model.lm_head.weight.mul_(4)
        cls.engine.device, cls.engine.tokenizer = "cpu", Letters()

    def setUp(self):
        patch = mock.patch("nabu.END", self.STOP)
        patch.start()
        self.addCleanup(patch.stop)

    STATES = ["⊢a", "⊢bcd", "abc⊢defghij", "⊢a", "kk⊢" + "lmno" * 20, "u⊢t"]

    def rows(self, states, samples=1, max_tokens=24, temperature=0, seed=0):
        prompts = [self.engine.tokenizer(prompt(s), add_special_tokens=False).input_ids for s in states]
        return self.engine._generate(prompts, [sample_seeds(s, samples, seed) for s in states], max_tokens, temperature)

    def test_greedy_matches_transformers(self):
        import torch
        for state in self.STATES:
            ids = torch.tensor([self.engine.tokenizer(prompt(state), add_special_tokens=False).input_ids])
            expected = self.engine.model.generate(ids, max_new_tokens=24, do_sample=False, eos_token_id=self.STOP,
                                                  pad_token_id=self.STOP)[0, ids.shape[1]:].tolist()
            row, = self.rows([state])
            self.assertEqual(row, expected[:len(row)])
            self.assertTrue(len(row) == len(expected) or ":::" in self.engine.tokenizer.decode(row))

    def test_draw_matches_multinomial(self):
        import torch
        scores = torch.randn(6, 5000, generator=torch.Generator().manual_seed(0)) * 3
        streams = [torch.Generator().manual_seed(s) for s in range(6)]
        again = [torch.Generator().manual_seed(s) for s in range(6)]
        for _ in range(5):
            expected = [torch.multinomial(row, 1, generator=g).item() for row, g in zip(scores.softmax(-1), again)]
            self.assertEqual(nabu.draw(scores, streams).tolist(), expected)

    def test_samples_follow_the_model(self):
        import torch
        ids = torch.tensor([self.engine.tokenizer(prompt("⊢bcd"), add_special_tokens=False).input_ids])
        with torch.inference_mode():
            expected = (self.engine.model(ids).logits[0, -1].float() / 3).softmax(-1)
        rows = self.rows(["⊢bcd"], samples=4000, temperature=3, max_tokens=1)
        counts = torch.bincount(torch.tensor(rows).flatten(), minlength=len(expected))
        self.assertLess((counts / 4000 - expected).abs().max().item(), 0.03)

    def test_padded_batch_matches_single_states(self):
        for options in ({}, {"samples": 5, "temperature": 1.3, "seed": 4}):
            alone = [row for state in self.STATES for row in self.rows([state], **options)]
            self.assertEqual(self.rows(self.STATES, **options), alone)

    def test_each_row_stops_on_its_own(self):
        rows = self.rows(self.STATES, samples=16, temperature=1.5, seed=1, max_tokens=60)
        endings = set()
        for row in rows:
            text = self.engine.tokenizer.decode(row)
            if self.STOP in row:
                self.assertEqual(row.index(self.STOP), len(row) - 1)
                endings.add("end")
            elif ":::" in text:
                self.assertEqual(text.index(":::"), len(text) - 3)
                endings.add("separator")
            else:
                self.assertEqual(len(row), 60)
        self.assertIn("end", endings)

    def test_generated_separator_stops_the_row(self):
        def favor_colon(module, inputs, logits):
            logits[..., self.LETTERS.index(":")] += 4
            return logits
        hook = self.engine.model.lm_head.register_forward_hook(favor_colon)
        self.addCleanup(hook.remove)
        rows = self.rows(self.STATES, samples=8, temperature=1.0, seed=1, max_tokens=60)
        texts = [self.engine.tokenizer.decode(row) for row in rows]
        self.assertGreater(sum(":::" in text for text in texts), 10)
        for text in texts:
            self.assertIn(text.find(":::"), (-1, len(text) - 3))

    def test_separator_stops_only_when_generated(self):
        colon, a = self.LETTERS.index(":"), self.LETTERS.index("a")
        self.assertTrue(self.engine._separated([a, colon, colon, colon]))
        self.assertFalse(self.engine._separated([colon, colon]))
        self.assertFalse(self.engine._separated([colon, colon, colon, a]))

    def test_caller_random_state_is_untouched(self):
        import torch
        before = torch.get_rng_state()
        first = self.engine.suggest_batch(self.STATES, samples=4, temperature=1.0, seed=9)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.rand(5)
        self.assertEqual(first, self.engine.suggest_batch(self.STATES, samples=4, temperature=1.0, seed=9))
        self.assertNotEqual(first, self.engine.suggest_batch(self.STATES, samples=4, temperature=1.0, seed=10))

    def test_batch_keeps_order_and_matches_suggest(self):
        options = dict(samples=6, temperature=1.2, seed=2, max_tokens=40)
        alone = [self.engine.suggest(state, **options) for state in self.STATES]
        self.assertTrue(any(alone))
        for size in (1, 7, 64):
            self.assertEqual(self.engine.suggest_batch(self.STATES, batch_size=size, **options), alone)
        self.assertEqual(self.engine.suggest_batch([]), [])
        self.assertEqual(self.engine.suggest_batch((state for state in self.STATES), **options), alone)

    def test_batch_size_bounds_many_samples(self):
        sizes = []
        forward = self.engine.model.forward

        def spy(*args, **inputs):
            sizes.append(len(inputs["input_ids"]))
            return forward(*args, **inputs)
        options = dict(samples=50, temperature=1.3, seed=3)
        expected = self.engine.suggest("⊢bcd", batch_size=50, **options)
        with mock.patch.object(self.engine.model, "forward", spy):
            self.assertEqual(self.engine.suggest("⊢bcd", batch_size=8, **options), expected)
        self.assertEqual(max(sizes), 8)

    def test_bad_requests(self):
        for options in ({"samples": 0}, {"max_tokens": 0}, {"temperature": -1}, {"temperature": float("nan")},
                        {"samples": 2}, {"batch_size": 0}):
            with self.assertRaises(ValueError):
                self.engine.suggest_batch(["⊢a"], **options)
        with self.assertRaisesRegex(ValueError, "list of states"):
            self.engine.suggest_batch("⊢a")
        with self.assertRaisesRegex(ValueError, "State 1: .*8,192"):
            self.engine.suggest_batch(["⊢a", "⊢" + "a" * 8000])


if __name__ == "__main__":
    unittest.main()
