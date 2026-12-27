import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from nabu_lean import checkpoints
from nabu_lean.checkpoints import Checkpoint, file_hash

LETTERS = "abcdefghijklmnopqrstu⊢:"
STOP = len(LETTERS)

DEVICE = os.environ.get("NABU_TEST_DEVICE", "cpu")


def digest(folder, names):
    files = {name: file_hash(folder / name) for name in names}
    return hashlib.sha256(json.dumps({"files": files}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture(scope="session")
def tiny_folder(tmp_path_factory):
    """A real checkpoint on disk: a small random model with Nabu's architecture and a 24-letter vocabulary."""
    torch = pytest.importorskip("torch")  # If PyTorch is here, everything else has to be.
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    folder = tmp_path_factory.mktemp("tiny")
    with torch.random.fork_rng():
        torch.manual_seed(3)
        model = transformers.Qwen3_5ForCausalLM(transformers.Qwen3_5TextConfig(
            vocab_size=STOP + 1, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
            num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16, layer_types=["linear_attention"] * 3 + ["full_attention"],
            pad_token_id=None, eos_token_id=STOP, tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1],
                             "partial_rotary_factor": 0.25}))
        with torch.no_grad():
            model.lm_head.weight.mul_(4)
    model.to(torch.bfloat16).save_pretrained(folder)
    letters = Tokenizer(models.WordLevel({c: i for i, c in enumerate(LETTERS)}, unk_token=None))
    letters.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    letters.decoder = decoders.Fuse()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=letters, eos_token="<|endoftext|>").save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def tiny(tiny_folder):
    """Put the tiny checkpoint among the released ones, with its own end token."""
    names = frozenset({"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"})
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(checkpoints.CHECKPOINTS, "tiny",
                      Checkpoint("Tiny", "nobody/tiny", "0" * 40, digest(tiny_folder, names), names))
        patch.setattr("nabu_lean.protocol.END", STOP)
        patch.setattr("nabu_lean.local.END", STOP)
        yield SimpleNamespace(folder=tiny_folder, letters=LETTERS, stop=STOP)


@pytest.fixture(scope="session")
def engine(tiny):
    from nabu_lean import Nabu
    return Nabu("tiny", directory=tiny.folder, device=DEVICE)
