"""Stateless CAM++ speaker verification model bound to libcampplus_sv.so."""
from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from pandora_runtime import Runtime

from ._native import (
    CAMPPLUS_SV_ABI_VERSION,
    CAMPPLUS_SV_ERROR_ARGUMENT,
    CAMPPLUS_SV_ERROR_STATE,
    CAMPPLUS_SV_OK,
    CampplusSVConfig,
    CampplusSVInfo,
    CampplusSVVerifyResult,
    load_native_library,
)

AudioInput: TypeAlias = str | Path | bytes | bytearray | memoryview | np.ndarray


class CampplusSVError(RuntimeError):
    """Error raised when the speaker verification SDK rejects an input or fails."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ModelInfo:
    embedding_dim: int
    sample_rate: int
    default_threshold: float
    min_duration_sec: float
    model_name: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationResult:
    score: float
    is_same: bool
    threshold: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool):
        raise CampplusSVError(
            CAMPPLUS_SV_ERROR_ARGUMENT,
            f"{name} must be a finite float, got bool",
        )
    try:
        val = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CampplusSVError(
            CAMPPLUS_SV_ERROR_ARGUMENT,
            f"{name} must be a finite float, got {value!r}",
        ) from exc
    if not math.isfinite(val):
        raise CampplusSVError(
            CAMPPLUS_SV_ERROR_ARGUMENT,
            f"{name} must be finite, got {val}",
        )
    return val


def _prepare_pcm(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio)
    if arr.ndim not in (1, 2):
        raise CampplusSVError(
            CAMPPLUS_SV_ERROR_ARGUMENT,
            f"PCM array must be 1-D or 2-D, got shape {arr.shape}",
        )
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise CampplusSVError(
            CAMPPLUS_SV_ERROR_ARGUMENT,
            f"Unsupported PCM dtype: {arr.dtype}",
        )

    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        arr = arr.astype(np.float32) / 2147483648.0
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            arr = arr.mean(axis=1)
        else:
            arr = arr.mean(axis=0)

    return np.ascontiguousarray(arr, dtype=np.float32)


class SpeakerVerificationModel:
    """Stateless CAM++ speaker verification model backed by libcampplus_sv.so."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        runtime: Runtime | None = None,
        threshold: float | None = None,
        min_duration_sec: float | None = None,
    ) -> None:
        if runtime is not None and not isinstance(runtime, Runtime):
            raise TypeError("runtime must be a Runtime instance or None")

        th_val = 0.0
        if threshold is not None:
            th_val = _validate_finite_float("threshold", threshold)
            if not (0.0 < th_val <= 1.0):
                raise CampplusSVError(
                    CAMPPLUS_SV_ERROR_ARGUMENT,
                    f"threshold must be in (0.0, 1.0], got {th_val}",
                )

        min_dur_val = 0.0
        if min_duration_sec is not None:
            min_dur_val = _validate_finite_float("min_duration_sec", min_duration_sec)
            if min_dur_val <= 0.0:
                raise CampplusSVError(
                    CAMPPLUS_SV_ERROR_ARGUMENT,
                    f"min_duration_sec must be > 0.0, got {min_dur_val}",
                )

        self._lib = load_native_library()
        self._handle = ctypes.c_void_p(0)
        self._runtime = runtime

        cfg = CampplusSVConfig()
        cfg.struct_size = ctypes.sizeof(CampplusSVConfig)
        cfg.abi_version = CAMPPLUS_SV_ABI_VERSION
        cfg.model_dir = str(Path(model_dir)).encode("utf-8")
        cfg.default_threshold = th_val
        cfg.min_duration_sec = min_dur_val

        if runtime is not None:
            with runtime.borrow_handle() as rt_handle:
                cfg.runtime = rt_handle
                rc = self._lib.campplus_sv_create(ctypes.byref(cfg), ctypes.byref(self._handle))
        else:
            cfg.runtime = None
            rc = self._lib.campplus_sv_create(ctypes.byref(cfg), ctypes.byref(self._handle))
        self._check(rc)

        raw_info = CampplusSVInfo()
        raw_info.struct_size = ctypes.sizeof(CampplusSVInfo)
        self._check(self._lib.campplus_sv_get_info(self._handle, ctypes.byref(raw_info)))
        self._info = ModelInfo(
            embedding_dim=int(raw_info.embedding_dim),
            sample_rate=int(raw_info.sample_rate),
            default_threshold=float(raw_info.default_threshold),
            min_duration_sec=float(raw_info.min_duration_sec),
            model_name=raw_info.model_name.decode("utf-8", errors="replace"),
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        runtime: Runtime | None = None,
        threshold: float | None = None,
        min_duration_sec: float | None = None,
    ) -> SpeakerVerificationModel:
        """Load a speaker verification model directory."""
        return cls(
            model_dir,
            runtime=runtime,
            threshold=threshold,
            min_duration_sec=min_duration_sec,
        )

    def _check(self, rc: int) -> None:
        if rc != CAMPPLUS_SV_OK:
            raw = self._lib.campplus_sv_last_error()
            msg = raw.decode("utf-8", errors="replace") if raw else f"error code {rc}"
            raise CampplusSVError(rc, msg)

    def _ensure_open(self) -> None:
        if not self._handle or not self._handle.value:
            raise CampplusSVError(CAMPPLUS_SV_ERROR_STATE, "SpeakerVerificationModel is already closed")

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.campplus_sv_destroy(ctypes.byref(self._handle))
            self._handle = ctypes.c_void_p(0)
        self._runtime = None

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def __enter__(self) -> SpeakerVerificationModel:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def info(self) -> ModelInfo:
        return self._info

    def embed(
        self,
        audio: AudioInput,
        *,
        sample_rate: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        self._ensure_open()
        dim = self._info.embedding_dim
        out = np.empty(dim, dtype=np.float32)
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        norm_flag = 1 if normalize else 0

        if isinstance(audio, (str, Path)):
            rc = self._lib.campplus_sv_embed_file(
                self._handle,
                str(audio).encode("utf-8"),
                norm_flag,
                out_ptr,
                dim,
            )
            self._check(rc)
            return out

        if isinstance(audio, (bytes, bytearray, memoryview)):
            buf = bytes(audio)
            rc = self._lib.campplus_sv_embed_bytes(
                self._handle,
                ctypes.c_char_p(buf),
                len(buf),
                norm_flag,
                out_ptr,
                dim,
            )
            self._check(rc)
            return out

        if isinstance(audio, np.ndarray):
            if sample_rate is None:
                raise CampplusSVError(
                    CAMPPLUS_SV_ERROR_ARGUMENT,
                    "sample_rate is required when passing a PCM numpy.ndarray",
                )
            pcm = _prepare_pcm(audio)
            rc = self._lib.campplus_sv_embed_pcm(
                self._handle,
                pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pcm.size,
                int(sample_rate),
                norm_flag,
                out_ptr,
                dim,
            )
            self._check(rc)
            return out

        raise CampplusSVError(
            CAMPPLUS_SV_ERROR_ARGUMENT,
            f"Unsupported audio input type: {type(audio).__name__}",
        )

    def embed_batch(
        self,
        audios: Sequence[AudioInput],
        *,
        sample_rate: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        self._ensure_open()
        if len(audios) == 0:
            raise CampplusSVError(CAMPPLUS_SV_ERROR_ARGUMENT, "audios must not be empty")
        rows = [self.embed(a, sample_rate=sample_rate, normalize=normalize) for a in audios]
        return np.stack(rows, axis=0)

    def verify(
        self,
        audio_a: AudioInput,
        audio_b: AudioInput,
        *,
        threshold: float | None = None,
        sample_rate: int | None = None,
    ) -> VerificationResult:
        self._ensure_open()
        if threshold is not None:
            th = _validate_finite_float("threshold", threshold)
            if not (-1.0 <= th <= 1.0):
                raise CampplusSVError(
                    CAMPPLUS_SV_ERROR_ARGUMENT,
                    f"threshold must be in [-1.0, 1.0], got {th}",
                )
        else:
            th = self._info.default_threshold

        if isinstance(audio_a, (str, Path)) and isinstance(audio_b, (str, Path)):
            res = CampplusSVVerifyResult()
            c_th = max(0.0, th)
            rc = self._lib.campplus_sv_verify_file(
                self._handle,
                str(audio_a).encode("utf-8"),
                str(audio_b).encode("utf-8"),
                c_th,
                ctypes.byref(res),
            )
            self._check(rc)
            score = float(res.score)
            return VerificationResult(
                score=score,
                is_same=score >= th,
                threshold=th,
            )

        emb_a = self.embed(audio_a, sample_rate=sample_rate, normalize=True)
        emb_b = self.embed(audio_b, sample_rate=sample_rate, normalize=True)
        score = self.similarity(emb_a, emb_b)
        return VerificationResult(score=score, is_same=score >= th, threshold=th)

    @staticmethod
    def similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        a = np.asarray(emb_a, dtype=np.float64).reshape(-1)
        b = np.asarray(emb_b, dtype=np.float64).reshape(-1)
        if a.shape != b.shape or a.size == 0:
            raise ValueError(f"Incompatible embedding shapes: {a.shape} vs {b.shape}")
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / denom)
