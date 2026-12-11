"""Pure-numpy 1:N speaker gallery decoupled from inference."""
from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, overload

import numpy as np

from .model import AudioInput, SpeakerVerificationModel


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector must not be empty")
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Cannot normalize zero or non-finite embedding vector")
    return (arr / norm).astype(np.float32, copy=False)


def _is_single_audio(audios: Any) -> bool:
    return isinstance(audios, (str, Path, bytes, bytearray, memoryview, np.ndarray))


def _looks_like_embedding(item: Any, sample_rate: int | None) -> bool:
    return (
        sample_rate is None
        and isinstance(item, np.ndarray)
        and item.ndim == 1
        and item.dtype in (np.float32, np.float64)
        and item.size <= 1024
    )


@dataclass
class SpeakerEntry:
    speaker_id: str
    embedding: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "embedding": self.embedding.tolist(),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class IdentifyCandidate:
    speaker_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IdentifyResult(Sequence[IdentifyCandidate]):
    matched: bool
    speaker_id: str | None
    score: float
    threshold: float
    candidates: list[IdentifyCandidate]

    @overload
    def __getitem__(self, index: int) -> IdentifyCandidate: ...

    @overload
    def __getitem__(self, index: slice) -> list[IdentifyCandidate]: ...

    def __getitem__(self, index: int | slice) -> IdentifyCandidate | list[IdentifyCandidate]:
        return self.candidates[index]

    def __len__(self) -> int:
        return len(self.candidates)

    def __iter__(self) -> Iterator[IdentifyCandidate]:
        return iter(self.candidates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "speaker_id": self.speaker_id,
            "score": self.score,
            "threshold": self.threshold,
            "candidates": [c.to_dict() for c in self.candidates],
        }


class SpeakerGallery:
    """In-memory and JSON-serializable 1:N speaker gallery using pure NumPy."""

    def __init__(
        self,
        model: SpeakerVerificationModel | None = None,
        *,
        threshold: float = 0.33,
    ) -> None:
        self._model = model
        self._threshold = float(threshold)
        self._entries: dict[str, SpeakerEntry] = {}

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def speakers(self) -> list[str]:
        return list(self._entries.keys())

    def _resolve_model(self, model: SpeakerVerificationModel | None) -> SpeakerVerificationModel:
        effective = model if model is not None else self._model
        if effective is None:
            raise RuntimeError(
                "A SpeakerVerificationModel is required to enroll or identify raw audio"
            )
        return effective

    def _expected_dim(self, *, exclude_name: str | None = None) -> int | None:
        for sid, entry in self._entries.items():
            if exclude_name is not None and sid == exclude_name:
                continue
            return int(entry.embedding.shape[0])
        return None

    def enroll(
        self,
        name: str,
        audio_or_embedding: AudioInput | Sequence[AudioInput],
        *,
        model: SpeakerVerificationModel | None = None,
        sample_rate: int | None = None,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = True,
    ) -> np.ndarray:
        if _looks_like_embedding(audio_or_embedding, sample_rate):
            return self.enroll_embedding(
                name,
                audio_or_embedding,  # type: ignore[arg-type]
                metadata=metadata,
                overwrite=overwrite,
            )

        items: Sequence[AudioInput] = (
            [audio_or_embedding]  # type: ignore[list-item]
            if _is_single_audio(audio_or_embedding)
            else list(audio_or_embedding)  # type: ignore[arg-type]
        )
        if not items:
            raise ValueError("audio_or_embedding must contain at least one item")

        embs: list[np.ndarray] = []
        for item in items:
            if _looks_like_embedding(item, sample_rate):
                embs.append(_l2_normalize(item))  # type: ignore[arg-type]
            else:
                mdl = self._resolve_model(model)
                embs.append(mdl.embed(item, sample_rate=sample_rate, normalize=True))
        dims = {int(e.shape[0]) for e in embs}
        if len(dims) != 1:
            raise ValueError(f"Inconsistent embedding dimensions in enroll batch: {sorted(dims)}")
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        return self.enroll_embedding(
            name,
            mean_emb,
            metadata=metadata,
            overwrite=overwrite,
        )

    def enroll_embedding(
        self,
        name: str,
        embedding: np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = True,
    ) -> np.ndarray:
        if not name or not isinstance(name, str):
            raise ValueError("name must be a non-empty string")
        if not overwrite and name in self._entries:
            raise ValueError(f"Speaker '{name}' already exists")
        unit = _l2_normalize(embedding)
        expected_dim = self._expected_dim(exclude_name=name if overwrite else None)
        if expected_dim is not None and int(unit.shape[0]) != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {expected_dim}, got {unit.shape[0]}"
            )
        self._entries[name] = SpeakerEntry(
            speaker_id=name,
            embedding=unit,
            metadata=dict(metadata) if metadata else {},
        )
        return unit.copy()

    def identify(
        self,
        audio_or_embedding: AudioInput,
        *,
        model: SpeakerVerificationModel | None = None,
        sample_rate: int | None = None,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> IdentifyResult:
        if _looks_like_embedding(audio_or_embedding, sample_rate):
            return self.identify_embedding(
                audio_or_embedding,  # type: ignore[arg-type]
                top_k=top_k,
                threshold=threshold,
            )
        mdl = self._resolve_model(model)
        emb = mdl.embed(audio_or_embedding, sample_rate=sample_rate, normalize=True)
        return self.identify_embedding(emb, top_k=top_k, threshold=threshold)

    def identify_embedding(
        self,
        embedding: np.ndarray,
        *,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> IdentifyResult:
        th = float(threshold) if threshold is not None else self._threshold
        if not self._entries:
            return IdentifyResult(
                matched=False,
                speaker_id=None,
                score=0.0,
                threshold=th,
                candidates=[],
            )
        query = _l2_normalize(embedding)
        expected_dim = self._expected_dim()
        if expected_dim is not None and int(query.shape[0]) != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {expected_dim}, got {query.shape[0]}"
            )
        ids = list(self._entries.keys())
        mat = np.stack([self._entries[k].embedding for k in ids], axis=0)
        scores = mat @ query
        order = np.argsort(-scores)
        k = max(1, min(int(top_k), len(ids)))
        candidates = [
            IdentifyCandidate(
                speaker_id=ids[idx],
                score=float(scores[idx]),
                metadata=dict(self._entries[ids[idx]].metadata),
            )
            for idx in order[:k]
        ]
        best = candidates[0]
        matched = best.score >= th
        return IdentifyResult(
            matched=matched,
            speaker_id=best.speaker_id if matched else None,
            score=best.score,
            threshold=th,
            candidates=candidates,
        )

    def remove(self, name: str) -> bool:
        return self._entries.pop(name, None) is not None

    def get(self, name: str) -> SpeakerEntry | None:
        entry = self._entries.get(name)
        if entry is None:
            return None
        return SpeakerEntry(
            speaker_id=entry.speaker_id,
            embedding=entry.embedding.copy(),
            metadata=dict(entry.metadata),
        )

    def list_speakers(self) -> list[str]:
        return list(self._entries.keys())

    def clear(self) -> None:
        self._entries.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "threshold": self._threshold,
            "speakers": [entry.to_dict() for entry in self._entries.values()],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        model: SpeakerVerificationModel | None = None,
    ) -> SpeakerGallery:
        if not isinstance(data, dict):
            raise ValueError("Gallery data must be a JSON object")
        threshold = float(data.get("threshold", 0.33))
        speakers = data.get("speakers", [])
        if not isinstance(speakers, list):
            raise ValueError("Gallery 'speakers' field must be a list")
        gallery = cls(model=model, threshold=threshold)
        for item in speakers:
            if not isinstance(item, dict):
                raise ValueError("Each speaker entry must be a JSON object")
            sid = str(item["speaker_id"])
            emb = np.asarray(item["embedding"], dtype=np.float32)
            meta = item.get("metadata") or {}
            if not isinstance(meta, dict):
                raise ValueError("Speaker 'metadata' field must be a JSON object")
            gallery.enroll_embedding(sid, emb, metadata=meta, overwrite=True)
        return gallery

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        model: SpeakerVerificationModel | None = None,
    ) -> SpeakerGallery:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, model=model)
