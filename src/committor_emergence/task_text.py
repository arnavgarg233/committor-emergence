"""Byte-document dataset and deterministic document-order sampler."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from .paths import repository_root

CORPUS_ENVIRONMENT_VARIABLE = "COMMITTOR_LM_CORPUS"
DOCUMENT_DELIMITER = b"\n\n<<<DOC>>>\n\n"


def corpus_path() -> Path:
    """Resolve the byte corpus from the documented variable or the repository data root."""
    override = os.environ.get(CORPUS_ENVIRONMENT_VARIABLE)
    if override:
        return Path(override)
    return repository_root() / "data" / "tiny_shakespeare.txt"


def _token_dtype_bound(dtype) -> int:
    if dtype == torch.uint8:
        return 256
    if dtype == torch.uint16:
        return 65536
    raise ValueError(f"unsupported token dtype {dtype!r}; use uint8 or uint16")


def _validate_token_separator(separator, dtype):
    bound = _token_dtype_bound(dtype)
    if not 0 <= separator < bound:
        raise ValueError(f"separator must be in [0, {bound}) for {dtype!r}, got {separator}")


@dataclass(frozen=True)
class DocumentStore:
    """Per-document byte arrays plus flat storage and document offsets."""

    documents: tuple
    offsets: torch.Tensor
    flat: torch.Tensor
    separator: int

    @classmethod
    def from_documents(cls, documents, separator: int = 0, *, dtype=torch.uint8):
        """Build a store from per-document byte strings or token tensors."""
        _validate_token_separator(separator, dtype)
        byte_docs = []
        for document in documents:
            if torch.is_tensor(document):
                tensor = document.detach().to(dtype=dtype, device="cpu")
                tensor = tensor.flatten().clone()
            else:
                tensor = torch.tensor(list(bytes(document)), dtype=dtype)
            if tensor.numel() == 0:
                raise ValueError("documents must not be empty")
            byte_docs.append(tensor)
        if not byte_docs:
            raise ValueError("DocumentStore requires at least one document")

        pieces = []
        offsets = []
        cursor = 0
        sep = torch.tensor([separator], dtype=dtype)
        for document in byte_docs:
            start = cursor
            pieces.append(document)
            cursor += document.numel()
            offsets.append((start, cursor))
            pieces.append(sep)
            cursor += 1
        return cls(
            tuple(byte_docs), torch.tensor(offsets, dtype=torch.long), torch.cat(pieces), separator
        )

    @classmethod
    def from_flat(cls, flat, offsets, separator: int = 0, *, dtype=None):
        """Construct document views from a flat token cache and offsets."""
        source = torch.as_tensor(flat, device="cpu").flatten()
        if dtype is None:
            dtype = torch.uint16 if source.dtype == torch.uint16 else torch.uint8
        _validate_token_separator(separator, dtype)
        flat = source.to(dtype)
        offsets = torch.as_tensor(offsets, dtype=torch.long, device="cpu").clone()
        if offsets.ndim != 2 or offsets.shape[1:] != (2,):
            raise ValueError("document offsets must have shape (N, 2)")
        if offsets.shape[0] == 0:
            raise ValueError("DocumentStore requires at least one document")
        starts, ends = offsets[:, 0], offsets[:, 1]
        valid = (
            torch.all(starts >= 0)
            and torch.all(ends > starts)
            and torch.all(ends <= flat.numel())
            and torch.all(starts[1:] >= ends[:-1])
        )
        if not bool(valid):
            raise ValueError("document offsets are invalid or overlapping")
        documents = tuple(flat[int(start) : int(end)] for start, end in offsets.tolist())
        return cls(documents, offsets, flat, separator)

    def __len__(self):
        return len(self.documents)

    @property
    def document_tokens(self):
        return sum(document.numel() for document in self.documents)

    def limited(self, unique_tokens: int):
        if unique_tokens <= 0:
            raise ValueError("unique_tokens must be positive")
        remaining = unique_tokens
        documents = []
        offsets = []
        for index, document in enumerate(self.documents):
            if remaining <= 0:
                break
            take = min(remaining, document.numel())
            documents.append(document[:take])
            start = int(self.offsets[index, 0])
            offsets.append((start, start + take))
            remaining -= take
        return DocumentStore(
            tuple(documents), torch.tensor(offsets, dtype=torch.long), self.flat, self.separator
        )

    def fixed_contexts(self, ctx: int, max_contexts: int = 16):
        """Fixed non-overlapping contexts in document order."""
        if ctx <= 0:
            raise ValueError("ctx must be positive")
        blocks = []
        sep = torch.tensor([self.separator], dtype=self.flat.dtype)
        for document in self.documents:
            stream = torch.cat((document, sep))
            for start in range(0, stream.numel() - ctx, ctx):
                blocks.append(stream[start : start + ctx + 1])
                if len(blocks) == max_contexts:
                    break
            if len(blocks) == max_contexts:
                break
        if not blocks:
            raise ValueError(f"held-out documents need at least {ctx + 1} bytes")
        sequences = torch.stack(blocks).long()
        return sequences[:, :-1], sequences[:, 1:]


@dataclass(frozen=True)
class TextDataset:
    train: DocumentStore
    heldout: DocumentStore
    heldout_x: torch.Tensor
    heldout_y: torch.Tensor


def _read_documents(path=None):
    path = Path(path) if path is not None else corpus_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"LM byte corpus not found: {path}; it is not redistributed in this "
            f"code-only tree, so set {CORPUS_ENVIRONMENT_VARIABLE} to a local copy"
        )
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    documents = [part.strip() + b"\n" for part in raw.split(DOCUMENT_DELIMITER) if part.strip()]
    if len(documents) < 4:
        raise ValueError("the byte corpus must contain at least four documents")
    return documents


@lru_cache(maxsize=1)
def _load_document_cache(path):
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"LM corpus cache not found: {path}")
    required = {
        "format_version",
        "separator",
        "train_tokens",
        "train_offsets",
        "heldout_tokens",
        "heldout_offsets",
    }
    with np.load(path, allow_pickle=False) as cache:
        missing = required.difference(cache.files)
        if missing:
            raise ValueError(f"LM corpus cache is missing keys: {sorted(missing)}")
        version = int(cache["format_version"])
        if version not in (1, 2):
            raise ValueError(f"unsupported LM corpus cache version {version}")
        separator = int(cache["separator"])
        dtype = torch.uint8 if version == 1 else torch.uint16
        train = DocumentStore.from_flat(
            cache["train_tokens"], cache["train_offsets"], separator, dtype=dtype
        )
        heldout = DocumentStore.from_flat(
            cache["heldout_tokens"], cache["heldout_offsets"], separator, dtype=dtype
        )
    return train, heldout


def build_text_dataset(cfg) -> TextDataset:
    if cfg.task != "lm":
        raise ValueError("build_text_dataset requires task='lm'")
    is_byte = getattr(cfg, "vocab_kind", "byte") == "byte"
    if cfg.corpus_path:
        full_train, heldout = _load_document_cache(cfg.corpus_path)
        train = full_train.limited(cfg.unique_tokens)
        if train.document_tokens < cfg.unique_tokens:
            raise ValueError(
                f"corpus has {train.document_tokens:,} train bytes, fewer "
                f"than unique_tokens={cfg.unique_tokens:,}"
            )
    else:
        if not is_byte:
            raise ValueError(
                "token/BPE vocab requires cfg.corpus_path to a uint16 token "
                "store; the default byte corpus is byte-only"
            )
        documents = _read_documents()
        heldout_count = max(2, len(documents) // 5)
        train_docs = documents[:-heldout_count]
        heldout_docs = documents[-heldout_count:]
        train = DocumentStore.from_documents(train_docs, separator=0).limited(cfg.unique_tokens)
        heldout = DocumentStore.from_documents(heldout_docs, separator=0)
    heldout_x, heldout_y = heldout.fixed_contexts(cfg.ctx)
    return TextDataset(train, heldout, heldout_x, heldout_y)


class DocumentOrderSampler:
    """Stateful shuffled-document byte stream; the LM's only noise channel."""

    def __init__(self, n: int, batch_size: int, seed: int):
        if n <= 0 or batch_size <= 0:
            raise ValueError("n and batch_size must be positive")
        self.n = n
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(seed)
        self._perm = None
        self._doc_pos = 0
        self._byte_pos = 0

    def _ensure_document(self):
        if self._perm is None or self._doc_pos >= self.n:
            self._perm = torch.randperm(self.n, generator=self.gen)
            self._doc_pos = 0
            self._byte_pos = 0

    def _next_tokens(self, store: DocumentStore, count: int):
        if len(store) != self.n:
            raise ValueError(f"sampler n={self.n} does not match store size {len(store)}")
        output = torch.empty(count, dtype=torch.long)
        written = 0
        while written < count:
            self._ensure_document()
            document = store.documents[int(self._perm[self._doc_pos])]
            available = document.numel() - self._byte_pos
            if available:
                take = min(available, count - written)
                output[written : written + take] = document[
                    self._byte_pos : self._byte_pos + take
                ].long()
                written += take
                self._byte_pos += take
                continue

            output[written] = store.separator
            written += 1
            self._doc_pos += 1
            self._byte_pos = 0
        return output

    def next_batch(self, store: DocumentStore, ctx: int, device=None):
        if ctx <= 0:
            raise ValueError("ctx must be positive")
        sequences = self._next_tokens(store, self.batch_size * (ctx + 1)).view(
            self.batch_size, ctx + 1
        )
        x, y = sequences[:, :-1], sequences[:, 1:]
        if device is not None:
            x, y = x.to(device), y.to(device)
        return x, y

    def get_state(self):
        return {
            "gen": self.gen.get_state().clone(),
            "perm": None if self._perm is None else self._perm.clone(),
            "doc_pos": self._doc_pos,
            "byte_pos": self._byte_pos,
        }

    def set_state(self, state):
        self.gen.set_state(state["gen"].cpu())
        self._perm = None if state["perm"] is None else state["perm"].cpu().clone()
        self._doc_pos = int(state["doc_pos"])
        self._byte_pos = int(state["byte_pos"])

    def reseed(self, seed: int):
        """Discard the in-progress order and start the declared branch RNG."""
        self.gen = torch.Generator().manual_seed(seed)
        self._perm = None
        self._doc_pos = 0
        self._byte_pos = 0
