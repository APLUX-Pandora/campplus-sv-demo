"""Low-level ctypes bindings for libcampplus_sv.so."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pandora_runtime

CAMPPLUS_SV_ABI_VERSION = 1

CAMPPLUS_SV_OK = 0
CAMPPLUS_SV_ERROR_ARGUMENT = -1
CAMPPLUS_SV_ERROR_IO = -2
CAMPPLUS_SV_ERROR_BACKEND = -3
CAMPPLUS_SV_ERROR_STATE = -4
CAMPPLUS_SV_ERROR_INTERNAL = -5
CAMPPLUS_SV_ERROR_UNSUPPORTED = -6


class CampplusSVConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("model_dir", ctypes.c_char_p),
        ("runtime", ctypes.c_void_p),
        ("default_threshold", ctypes.c_float),
        ("min_duration_sec", ctypes.c_float),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class CampplusSVInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("embedding_dim", ctypes.c_uint32),
        ("sample_rate", ctypes.c_uint32),
        ("default_threshold", ctypes.c_float),
        ("min_duration_sec", ctypes.c_float),
        ("model_name", ctypes.c_char * 64),
    ]


class CampplusSVVerifyResult(ctypes.Structure):
    _fields_ = [
        ("score", ctypes.c_float),
        ("threshold", ctypes.c_float),
        ("is_same", ctypes.c_int32),
    ]


_CACHED_LIB: ctypes.CDLL | None = None
_RUNTIME_LIB_HANDLE: ctypes.CDLL | None = None


def _ensure_pandora_runtime_loaded() -> None:
    global _RUNTIME_LIB_HANDLE
    if _RUNTIME_LIB_HANDLE is not None:
        return
    rt_so = Path(pandora_runtime.__file__).resolve().parent / "libpandora_runtime.so.5"
    if rt_so.is_file():
        _RUNTIME_LIB_HANDLE = ctypes.CDLL(str(rt_so), mode=ctypes.RTLD_GLOBAL)


def _candidate_lib_paths() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("CAMPPLUS_SV_LIB")
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "_libs" / "libcampplus_sv.so",
        here.parent / "lib" / "libcampplus_sv.so",
    ])
    return candidates


def load_native_library() -> ctypes.CDLL:
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB

    _ensure_pandora_runtime_loaded()

    chosen: str | None = None
    for p in _candidate_lib_paths():
        if p.is_file():
            chosen = str(p)
            break
    if chosen is None:
        chosen = "libcampplus_sv.so"

    lib = ctypes.CDLL(chosen)

    lib.campplus_sv_version.argtypes = []
    lib.campplus_sv_version.restype = ctypes.c_char_p

    lib.campplus_sv_last_error.argtypes = []
    lib.campplus_sv_last_error.restype = ctypes.c_char_p

    lib.campplus_sv_create.argtypes = [
        ctypes.POINTER(CampplusSVConfig),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.campplus_sv_create.restype = ctypes.c_int

    lib.campplus_sv_destroy.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.campplus_sv_destroy.restype = ctypes.c_int

    lib.campplus_sv_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CampplusSVInfo),
    ]
    lib.campplus_sv_get_info.restype = ctypes.c_int

    lib.campplus_sv_embed_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.campplus_sv_embed_file.restype = ctypes.c_int

    lib.campplus_sv_embed_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.campplus_sv_embed_bytes.restype = ctypes.c_int

    lib.campplus_sv_embed_pcm.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.campplus_sv_embed_pcm.restype = ctypes.c_int

    lib.campplus_sv_verify_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.POINTER(CampplusSVVerifyResult),
    ]
    lib.campplus_sv_verify_file.restype = ctypes.c_int

    lib.campplus_sv_verify_pcm.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.POINTER(CampplusSVVerifyResult),
    ]
    lib.campplus_sv_verify_pcm.restype = ctypes.c_int

    lib.campplus_sv_cosine_similarity.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.campplus_sv_cosine_similarity.restype = ctypes.c_int

    _CACHED_LIB = lib
    return lib
