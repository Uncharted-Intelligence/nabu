"""The released model files: where they are, and proof that they are the evaluated ones."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

COMMON = frozenset({"config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"})


@dataclass(frozen=True, slots=True)
class Checkpoint:
    name: str
    repo: str
    revision: str
    digest: str  # Of the evaluated files, documentation excluded.
    files: frozenset[str]


CHECKPOINTS = {
    "2b": Checkpoint(
        "Nabu-2B", "uncharted-intelligence/Nabu-2B", "43407ed2383deeed30190ac2e0fe2b0c15177db8",
        "834645c47b0adf0a0c125aabc0c2a3029636e062d45c294aa24f8f7df96025c7",
        COMMON | {"model.safetensors"}),
    "27b": Checkpoint(
        "Nabu-27B", "uncharted-intelligence/Nabu-27B", "826c92bc40119c31a952911258ee022a69791a33",
        "2dfaff44af07dcfc3d8078064dc8ee6f31fe6ec407fc48b549c78458b9762cc1",
        COMMON | {"generation_config.json", "model.safetensors.index.json"}
        | {f"model-{i:05d}-of-00006.safetensors" for i in range(1, 7)}),
}


def checkpoint(model: str) -> Checkpoint:
    if model not in CHECKPOINTS:
        raise ValueError(f"Unknown model {model!r}. Choose one of: {', '.join(CHECKPOINTS)}.")
    return CHECKPOINTS[model]


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()


def verify(model: str, folder: str | Path) -> str:
    """Check that a folder holds exactly the evaluated model files, and return their digest."""
    expected, folder = checkpoint(model), Path(folder)
    extras = {path.name for path in folder.iterdir()
              if path.name.endswith((".safetensors", ".bin", ".index.json")) or path.name == "adapter_config.json"}
    if extras := extras - expected.files:
        raise ValueError(f"{folder} is not {expected.name}. Unexpected files: {sorted(extras)}")
    names = sorted(expected.files)
    if missing := [name for name in names if not (folder / name).is_file()]:
        raise FileNotFoundError(f"{folder} is not {expected.name}. Missing files: {missing}")
    with ThreadPoolExecutor(4) as pool:
        files = dict(zip(names, pool.map(lambda name: file_hash(folder / name), names), strict=True))
    blob = json.dumps({"files": files}, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != expected.digest:
        raise ValueError(f"Files in {folder} do not match {expected.name}. Refusing to load.")
    return digest


def locate(model: str) -> Path:
    """The pinned commit's folder in the Hub cache, downloaded if it is not complete there."""
    import httpx
    from huggingface_hub import snapshot_download

    wanted = checkpoint(model)
    patterns = sorted(wanted.files)
    try:
        folder = Path(snapshot_download(wanted.repo, revision=wanted.revision, allow_patterns=patterns,
                                        local_files_only=True))
        if all((folder / name).is_file() for name in wanted.files):
            return folder
    except FileNotFoundError:
        pass
    try:
        return Path(snapshot_download(wanted.repo, revision=wanted.revision, allow_patterns=patterns))
    except httpx.HTTPError as error:
        raise ConnectionError(f"Could not download {wanted.repo}: {error}") from error
