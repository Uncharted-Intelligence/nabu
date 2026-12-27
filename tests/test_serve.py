import sys
from pathlib import Path
from unittest import mock

import pytest

from nabu_lean import serve


def test_command():
    folder = Path("/m")
    run = serve.command("/bin/vllm", "27b", folder, "abc", ["--port", "9"])
    assert run[:6] == ["/bin/vllm", "serve", str(folder), "--served-model-name", "Nabu-27B", "sha256:abc"]
    assert run[run.index("--generation-config") + 1] == "vllm"
    assert run[run.index("--host") + 1] == "127.0.0.1"
    # Without these two, 256 states at once crashed the server on an H200.
    assert float(run[run.index("--gpu-memory-utilization") + 1]) <= 0.9
    assert int(run[run.index("--max-num-seqs") + 1]) <= 256
    assert run[-2:] == ["--port", "9"]  # Last, so that they win over ours.


def main(*args, **patches):
    patches = {"locate": mock.Mock(return_value=Path("/m")), "verify": mock.Mock(return_value="abc"), **patches}
    with (mock.patch.object(sys, "argv", ["nabu-lean-serve", *args]), mock.patch.multiple(serve, **patches),
          mock.patch("shutil.which", return_value="/bin/vllm"), mock.patch("os.execv") as run):
        serve.main()
    return run


def test_unknown_options_go_to_vllm():
    (program, run), _ = main("--model", "27b", "--port", "8001", "--max-num-seqs", "256").call_args
    assert program == "/bin/vllm"
    assert run[-4:] == ["--port", "8001", "--max-num-seqs", "256"]


def test_nothing_is_served_if_the_check_fails(capsys):
    with pytest.raises(SystemExit) as stop:
        main(verify=mock.Mock(side_effect=ValueError("do not match")))
    assert stop.value.code == 2
    assert "do not match" in capsys.readouterr().err


def test_vllm_is_missing(capsys):
    with mock.patch.object(sys, "argv", ["x"]), mock.patch("shutil.which", return_value=None), \
            pytest.raises(SystemExit):
        serve.main()
    assert "nabu-lean[serve]" in capsys.readouterr().err


@pytest.mark.parametrize("key", [("--api-key", "s3cret"), ("--api-key=s3cret",)])
def test_an_api_key_is_passed_on_but_never_printed(key, capsys):
    (_, run), _ = main("--model", "2b", *key).call_args
    assert run[-len(key):] == list(key)
    out, err = capsys.readouterr()
    assert "s3cret" not in out + err
    assert "Checked Nabu-2B, sha256:abc" in err


def test_prefix_caching_is_on_only_where_it_was_faster():
    small, large = (serve.command("vllm", model, Path("/m"), "abc", []) for model in ("2b", "27b"))
    assert "--no-enable-prefix-caching" in small
    assert "--enable-prefix-caching" in large
    assert large[large.index("--prefix-match-unit") + 1] == "16"
