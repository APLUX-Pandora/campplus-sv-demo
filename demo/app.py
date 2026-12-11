"""FastAPI backend for the CAM++ Speaker Verification 2-tab Web Demo."""
from __future__ import annotations

import io
import json
import os
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pandora_campplus_sv import (
    CampplusSVError,
    SpeakerGallery,
    SpeakerVerificationModel,
)

DEMO_DIR = Path(__file__).resolve().parent
STATIC_DIR = DEMO_DIR / "static"
ROOT_DIR = DEMO_DIR.parent

MODEL_DIR = Path(os.environ.get("CAMPPLUS_MODEL_DIR", str(ROOT_DIR / "models")))
ASSETS_DIR = Path(os.environ.get("CAMPPLUS_ASSETS_DIR", str(ROOT_DIR / "examples" / "assets")))

BUILTIN_SAMPLES = [
    {"id": "speaker1_a_cn_16k.wav", "label": "Speaker 1 — Clip A (ZH)", "speaker": "Speaker 1", "role": "preset"},
    {"id": "speaker1_b_cn_16k.wav", "label": "Speaker 1 — Clip B (ZH · Same-speaker test)", "speaker": "Speaker 1", "role": "test_same"},
    {"id": "speaker2_a_cn_16k.wav", "label": "Speaker 2 — Clip A (ZH)", "speaker": "Speaker 2", "role": "preset"},
    {"id": "speaker3_a_en_16k.wav", "label": "Speaker 3 — Clip A (EN)", "speaker": "Speaker 3", "role": "preset"},
    {"id": "speaker4_a_en_16k.wav", "label": "Speaker 4 — Clip A (EN)", "speaker": "Speaker 4", "role": "preset"},
    {"id": "speaker5_a_en_16k.wav", "label": "Speaker 5 — Clip A (EN)", "speaker": "Speaker 5", "role": "preset"},
    {"id": "speaker6_unregistered_en_16k.wav", "label": "Unregistered Speaker (EN · Out-of-gallery test)", "speaker": "Unregistered", "role": "test_unknown"},
]

_model: SpeakerVerificationModel | None = None
_gallery: SpeakerGallery | None = None
_gallery_lock = threading.Lock()


def _wav_duration_s(data: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return wf.getnframes() / float(rate)
    except (wave.Error, EOFError, OSError):
        return None
    return None


def _sample_path(sample_id: str) -> Path:
    allowed = {item["id"] for item in BUILTIN_SAMPLES}
    if sample_id not in allowed:
        raise HTTPException(status_code=400, detail=f"Unknown built-in sample: {sample_id}")
    path = ASSETS_DIR / sample_id
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample asset not found: {sample_id}")
    return path


def _require_model() -> SpeakerVerificationModel:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not initialized")
    return _model


def _require_gallery() -> SpeakerGallery:
    if _gallery is None:
        raise HTTPException(status_code=503, detail="Gallery is not initialized")
    return _gallery


def _seed_default_gallery(model: SpeakerVerificationModel, gallery: SpeakerGallery) -> None:
    defaults = [
        ("Speaker 1", "speaker1_a_cn_16k.wav", {"source": "built-in", "lang": "zh"}),
        ("Speaker 2", "speaker2_a_cn_16k.wav", {"source": "built-in", "lang": "zh"}),
        ("Speaker 3", "speaker3_a_en_16k.wav", {"source": "built-in", "lang": "en"}),
        ("Speaker 4", "speaker4_a_en_16k.wav", {"source": "built-in", "lang": "en"}),
        ("Speaker 5", "speaker5_a_en_16k.wav", {"source": "built-in", "lang": "en"}),
    ]
    for name, fname, meta in defaults:
        p = ASSETS_DIR / fname
        if p.is_file():
            gallery.enroll(name, p, metadata=meta)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model, _gallery
    _model = SpeakerVerificationModel.from_pretrained(MODEL_DIR)
    _gallery = SpeakerGallery(_model, threshold=_model.info.default_threshold)
    _seed_default_gallery(_model, _gallery)
    try:
        yield
    finally:
        if _model is not None:
            _model.close()
            _model = None
        _gallery = None


app = FastAPI(title="CAM++ Speaker Verification Demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    model = _require_model()
    available = [item for item in BUILTIN_SAMPLES if (ASSETS_DIR / item["id"]).is_file()]
    return {
        "status": "ok",
        "model": model.info.to_dict(),
        "samples": available,
    }


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str) -> FileResponse:
    return FileResponse(_sample_path(sample_id), media_type="audio/wav")


async def _read_input(file: UploadFile | None, sample_id: str | None) -> tuple[bytes, str]:
    if file is not None:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
        return data, file.filename or "upload.wav"
    if sample_id:
        p = _sample_path(sample_id)
        return p.read_bytes(), sample_id
    raise HTTPException(status_code=400, detail="Either an audio file or sample_id is required")


@app.post("/api/verify")
async def api_verify(
    audio_a: Annotated[UploadFile | None, File()] = None,
    audio_b: Annotated[UploadFile | None, File()] = None,
    sample_a: Annotated[str | None, Form()] = None,
    sample_b: Annotated[str | None, Form()] = None,
    threshold: Annotated[float | None, Form()] = None,
) -> dict[str, Any]:
    model = _require_model()
    data_a, label_a = await _read_input(audio_a, sample_a)
    data_b, label_b = await _read_input(audio_b, sample_b)

    t0 = time.perf_counter()
    try:
        result = model.verify(data_a, data_b, threshold=threshold)
    except CampplusSVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    dur_a = _wav_duration_s(data_a)
    dur_b = _wav_duration_s(data_b)
    total_dur = (dur_a or 0.0) + (dur_b or 0.0)
    rtf = (elapsed_ms / 1000.0 / total_dur) if total_dur > 0 else None

    return {
        "score": result.score,
        "is_same": result.is_same,
        "threshold": result.threshold,
        "label_a": label_a,
        "label_b": label_b,
        "elapsed_ms": round(elapsed_ms, 2),
        "audio_duration_s": round(total_dur, 2) if total_dur > 0 else None,
        "rtf": round(rtf, 5) if rtf is not None else None,
    }


@app.get("/api/gallery")
def api_gallery_list() -> dict[str, Any]:
    gallery = _require_gallery()
    with _gallery_lock:
        speakers = [
            {
                "speaker_id": entry.speaker_id,
                "metadata": entry.metadata,
            }
            for sid in gallery.speakers
            if (entry := gallery.get(sid)) is not None
        ]
        threshold = gallery.threshold
    return {"speakers": speakers, "threshold": threshold}


@app.post("/api/gallery/enroll")
async def api_gallery_enroll(
    name: Annotated[str | None, Form()] = None,
    speaker_id: Annotated[str | None, Form()] = None,
    files: Annotated[list[UploadFile] | None, File()] = None,
    sample_ids: Annotated[list[str] | None, Form()] = None,
) -> dict[str, Any]:
    clean_name = (name or speaker_id or "").strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Speaker name must not be empty")
    gallery = _require_gallery()

    inputs: list[bytes] = []
    for f in files or []:
        data = await f.read()
        if data:
            inputs.append(data)
    for sid in sample_ids or []:
        if sid:
            inputs.append(_sample_path(sid).read_bytes())

    if not inputs:
        raise HTTPException(status_code=400, detail="Provide at least one audio file or sample")

    t0 = time.perf_counter()
    try:
        with _gallery_lock:
            gallery.enroll(clean_name, inputs, metadata={"clips": len(inputs)})
    except (CampplusSVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"speaker_id": clean_name, "clips": len(inputs), "elapsed_ms": round(elapsed_ms, 2)}


@app.delete("/api/gallery/{speaker_id}")
def api_gallery_remove(speaker_id: str) -> dict[str, Any]:
    gallery = _require_gallery()
    with _gallery_lock:
        removed = gallery.remove(speaker_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Speaker '{speaker_id}' not found")
    return {"removed": speaker_id}


@app.get("/api/gallery/export")
def api_gallery_export() -> JSONResponse:
    gallery = _require_gallery()
    with _gallery_lock:
        payload = gallery.to_dict()
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": 'attachment; filename="speaker_gallery.json"'},
    )


@app.post("/api/gallery/import")
async def api_gallery_import(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    model = _require_model()
    raw = await file.read()
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError("root must be a JSON object")
        loaded = SpeakerGallery.from_dict(data, model=model)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid gallery JSON: {exc}") from exc

    global _gallery
    with _gallery_lock:
        _gallery = loaded
        speakers = list(_gallery.speakers)
    return {"imported": len(speakers), "speakers": speakers}


@app.post("/api/gallery/identify")
async def api_gallery_identify(
    audio: Annotated[UploadFile | None, File()] = None,
    sample_id: Annotated[str | None, Form()] = None,
    top_k: Annotated[int, Form()] = 5,
    threshold: Annotated[float | None, Form()] = None,
) -> dict[str, Any]:
    gallery = _require_gallery()
    data, label = await _read_input(audio, sample_id)

    t0 = time.perf_counter()
    try:
        with _gallery_lock:
            res = gallery.identify(data, top_k=top_k, threshold=threshold)
    except CampplusSVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    dur = _wav_duration_s(data)
    rtf = (elapsed_ms / 1000.0 / dur) if dur and dur > 0 else None

    return {
        "matched": res.matched,
        "speaker_id": res.speaker_id,
        "label": res.speaker_id if res.matched else "Unknown",
        "score": res.score,
        "threshold": res.threshold,
        "candidates": [c.to_dict() for c in res.candidates],
        "query": label,
        "elapsed_ms": round(elapsed_ms, 2),
        "rtf": round(rtf, 5) if rtf is not None else None,
    }
