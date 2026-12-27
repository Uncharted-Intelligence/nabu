import threading
from unittest import mock

import httpx
import pytest

from nabu_lean import checkpoints
from nabu_lean.checkpoints import CHECKPOINTS, Checkpoint, checkpoint, locate, verify

from .conftest import digest


@pytest.fixture
def small(tmp_path, monkeypatch):
    names = frozenset({"config.json", "model.safetensors"})
    for name in names:
        (tmp_path / name).write_text(name)
    monkeypatch.setitem(CHECKPOINTS, "small", Checkpoint("Small", "x/small", "0" * 40, digest(tmp_path, names), names))
    return tmp_path


def test_exact_files_pass(small):
    (small / "README.md").write_text("Documentation is not part of the model.")
    assert verify("small", small) == CHECKPOINTS["small"].digest


@pytest.mark.parametrize("name", ["config.json", "model.safetensors"])
def test_a_changed_file_is_refused(small, name):
    (small / name).write_text("changed")
    with pytest.raises(ValueError, match="do not match Small"):
        verify("small", small)


@pytest.mark.parametrize("name", ["adapter_config.json", "pytorch_model.bin", "other.safetensors", "x.index.json"])
def test_an_extra_model_file_is_refused(small, name):
    (small / name).write_text("")
    with pytest.raises(ValueError, match="is not .*Unexpected files"):
        verify("small", small)


def test_missing_files_are_named(small):
    (small / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"config\.json"):
        verify("small", small)


def test_unknown_model():
    with pytest.raises(ValueError, match=r"Unknown model '7b'\. Choose one of: 2b, 27b"):
        checkpoint("7b")


def test_the_cache_is_used_before_the_network(tmp_path):
    calls = []

    def download(repo, *, revision, allow_patterns, local_files_only=False):
        calls.append(local_files_only)
        assert (repo, revision) == (CHECKPOINTS["2b"].repo, CHECKPOINTS["2b"].revision)
        assert set(allow_patterns) == CHECKPOINTS["2b"].files
        assert threading.current_thread() is threading.main_thread()  # So that Ctrl-C stops a download.
        if local_files_only and not tmp_path.joinpath("config.json").exists():
            raise FileNotFoundError
        for name in allow_patterns:
            tmp_path.joinpath(name).touch()
        return str(tmp_path)

    with mock.patch("huggingface_hub.snapshot_download", download):
        assert locate("2b") == tmp_path
        assert calls == [True, False]
        assert locate("2b") == tmp_path
        assert calls == [True, False, True]


def test_no_network_is_a_clear_error():
    with (mock.patch("huggingface_hub.snapshot_download", side_effect=[FileNotFoundError, httpx.ConnectError("down")]),
          pytest.raises(ConnectionError, match="Could not download uncharted-intelligence/Nabu-2B: down")):
        locate("2b")


def test_released_identities():
    assert {name: (c.revision[:8], c.digest[:8], len(c.files)) for name, c in checkpoints.CHECKPOINTS.items()
            if name in ("2b", "27b")} == {"2b": ("43407ed2", "834645c4", 6), "27b": ("826c92bc", "2dfaff44", 13)}
