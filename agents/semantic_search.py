"""Compare a question with legal passages by meaning, using a small local model.

The model (all-MiniLM-L6-v2) turns a text into 384 numbers, a vector. Texts with similar
meaning get vectors that point the same way, so "tell the client" can match "disclose to the
customer". It runs on the CPU, without API calls. A similar meaning does not establish that a
rule applies to a case.

It is optional. To set it up once per computer (a 24 MB download from Hugging Face):

    uv sync --extra semantic
    uv run --extra semantic python -m agents.semantic_search

Then set REGULATION_SEARCH=hybrid in .env. The files go to agents/models/, which is not in git.
Only the command above uses the network; a search never does.

The command also saves the vector of every passage. A passage that is not in that file, because
a legal source changed, is computed when it is needed: the search is slower, never wrong.
"""

import hashlib
import io
import os
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "all-MiniLM-L6-v2"
VECTORS_FILE = "passages.npz"  # Next to the model.
VECTOR_SIZE = 384
MAX_TOKENS = 256  # The length the model was made for; it ignores the rest of a longer text.

# Each file comes from one fixed version and must have this SHA-256. Another model would give
# vectors that cannot be compared with the saved ones, and results nobody has measured.
REPOSITORY = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve"
MODEL_FILES = {
    "model_quantized.onnx": (
        f"{REPOSITORY}/da5f6eac91a9596269707e15ec694e50e25a0d14/onnx/model_quantized.onnx",
        "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    ),
    "tokenizer.json": (
        f"{REPOSITORY}/08a308f628bc9d6774b7922f319eb1b65afa1a82/tokenizer.json",
        "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    ),
}


class SemanticSearchUnavailable(RuntimeError):
    """The model cannot run here. The caller falls back to keyword search and says so."""


def _checked_bytes(name: str) -> bytes:
    path = MODEL_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"{name} is not installed; run python -m agents.semantic_search")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != MODEL_FILES[name][1]:
        raise ValueError(f"{name} is damaged; run python -m agents.semantic_search")
    return content


@lru_cache(maxsize=1)
def _model() -> tuple[Any, Any]:
    """Load the tokenizer and the model once per process. A failure is not remembered."""
    # Optional packages, so they are imported only when the model is wanted.
    import onnxruntime  # type: ignore[import-untyped]
    from tokenizers import Tokenizer, Truncation

    tokenizer = Tokenizer.from_str(_checked_bytes("tokenizer.json").decode("utf-8"))
    tokenizer.padding = None
    tokenizer.truncation = Truncation(max_length=MAX_TOKENS)

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1  # Texts are short; one thread keeps results repeatable.
    session = onnxruntime.InferenceSession(
        _checked_bytes("model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer.compile(), session  # Both can be shared between browser tabs.


def _embed(text: str) -> np.ndarray:
    """Return the text's vector, scaled to length 1.

    One text at a time on purpose: this compressed model gives slightly different numbers
    when texts of different lengths share a batch.
    """
    tokenizer, session = _model()
    ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
    output = session.run(
        None,
        {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "token_type_ids": np.zeros_like(ids),
        },
    )[0]
    vector = output[0].mean(axis=0)  # One vector per token; their average stands for the text.
    return np.asarray(vector / np.linalg.norm(vector))


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _model_id() -> str:
    """Saved vectors belong to these model files and this text length."""
    return " ".join([*(sha256 for _, sha256 in MODEL_FILES.values()), str(MAX_TOKENS)])


@lru_cache(maxsize=1)
def _vectors() -> dict[bytes, np.ndarray]:
    """Known passage vectors by text hash. Starts from the saved file and grows when needed."""
    try:
        with np.load(MODEL_DIR / VECTORS_FILE, allow_pickle=False) as saved:
            model_id = str(saved["model_id"])
            digests, vectors = saved["digests"], saved["vectors"]
    except Exception:  # noqa: BLE001 - numpy raises many kinds for a damaged file. Compute the vectors again.
        return {}
    if (
        model_id != _model_id()
        or digests.shape != (len(vectors), 32)
        or vectors.shape != (len(digests), VECTOR_SIZE)
        or not np.isfinite(vectors).all()
    ):
        return {}
    return {digest.tobytes(): vector for digest, vector in zip(digests, vectors, strict=True)}


def similarities(query: str, passages: Sequence[str]) -> list[float]:
    """Cosine similarity of each passage with the query, from -1 to 1 (same meaning)."""
    if not passages:
        return []
    try:
        query_vector = _embed(query)
        known = _vectors()
        rows = []
        for passage in passages:
            digest = _digest(passage)
            if digest not in known:
                known[digest] = _embed(passage)
            rows.append(known[digest])
        scores = np.stack(rows) @ query_vector
    except Exception as error:  # Whatever stops the model, keyword search still works.
        raise SemanticSearchUnavailable(str(error) or type(error).__name__) from error
    # Rounded so that the last decimals, which differ between processors, do not decide a tie.
    return [round(float(score), 4) for score in scores]


def _replace(path: Path, content: bytes) -> None:
    """Write the whole file or nothing: an interrupted run must not leave half a file."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_model(files: Mapping[str, tuple[str, str]] = MODEL_FILES) -> list[str]:
    """Fetch the model files that are missing or damaged. Returns the names of those fetched."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name, (url, sha256) in files.items():
        path = MODEL_DIR / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            continue
        with urlopen(Request(url, headers={"User-Agent": "clear-aml"}), timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != sha256:
            raise ValueError(f"{url} is not the expected file (its SHA-256 differs). Not saved.")
        _replace(path, content)
        fetched.append(name)
    return fetched


def save_vectors() -> int:
    """Compute and save the vector of every passage the retriever can search."""
    from agents.regulation_retriever import searchable_texts  # It imports this module.

    texts = {_digest(text): text for text in searchable_texts()}
    digests = sorted(texts)
    file = io.BytesIO()
    np.savez_compressed(
        file,
        model_id=np.array(_model_id()),
        digests=np.frombuffer(b"".join(digests), dtype=np.uint8).reshape(-1, 32),
        vectors=np.stack([_embed(texts[digest]) for digest in digests]),
    )
    _replace(MODEL_DIR / VECTORS_FILE, file.getvalue())
    _vectors.cache_clear()
    return len(digests)


def main() -> None:
    try:
        import onnxruntime  # noqa: F401 - checked before the download, not after it
        import tokenizers  # noqa: F401

        fetched = download_model()
        _model.cache_clear()
        count = save_vectors()
    except ImportError as error:
        raise SystemExit(f"{error}. Install the packages first: uv sync --extra semantic") from error
    except (OSError, ValueError) as error:
        raise SystemExit(f"Semantic search is not set up: {error}") from error
    print(f"Downloaded: {', '.join(fetched) or 'nothing, the model is already here'}.")
    print(f"Saved {count} passage vectors in {MODEL_DIR}.")
    print("Set REGULATION_SEARCH=hybrid in .env to use them.")


if __name__ == "__main__":
    main()
