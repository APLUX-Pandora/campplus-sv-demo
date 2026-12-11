#!/usr/bin/env python3
"""Single, batch, and in-memory NumPy PCM speaker embedding extraction."""
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
from pandora_campplus_sv import SpeakerVerificationModel

DEMO_ROOT = Path(__file__).resolve().parents[2]


def read_wav_int16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if wf.getnchannels() > 1:
            pcm = pcm.reshape(-1, wf.getnchannels())
        return pcm, sr


def main() -> None:
    parser = argparse.ArgumentParser(description="Speaker embedding extraction example")
    parser.add_argument("--model-dir", default=str(DEMO_ROOT / "models"))
    parser.add_argument("--assets-dir", default=str(DEMO_ROOT / "examples/assets"))
    args = parser.parse_args()

    assets = Path(args.assets_dir)
    files = [
        assets / "speaker1_a_cn_16k.wav",
        assets / "speaker1_b_cn_16k.wav",
        assets / "speaker2_a_cn_16k.wav",
        assets / "speaker3_a_en_16k.wav",
        assets / "speaker4_a_en_16k.wav",
        assets / "speaker5_a_en_16k.wav",
    ]

    pcm_i16, sr = read_wav_int16(files[0])
    pcm_f32 = pcm_i16.astype(np.float32) / 32768.0
    if pcm_f32.ndim == 2:
        pcm_f32 = pcm_f32.mean(axis=1)
    # Upsample 16 kHz -> 48 kHz to demonstrate automatic SDK resampling
    x_old = np.linspace(0.0, 1.0, pcm_f32.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, pcm_f32.size * 3, endpoint=False)
    pcm_48k = np.interp(x_new, x_old, pcm_f32).astype(np.float32)

    with SpeakerVerificationModel.from_pretrained(args.model_dir) as model:
        single = model.embed(files[0])
        print(f"Single embedding: shape={single.shape}, dtype={single.dtype}, norm={np.linalg.norm(single):.4f}")

        embs = model.embed_batch(files)
        print(f"Batch embeddings: shape={embs.shape}, dtype={embs.dtype}")
        print(f"Same speaker cosine (spk1_a vs spk1_b): {model.similarity(embs[0], embs[1]):.4f}")
        print(f"Diff speaker cosine (spk1_a vs spk3_a): {model.similarity(embs[0], embs[3]):.4f}")

        emb_i16 = model.embed(pcm_i16, sample_rate=sr)
        emb_48k = model.embed(pcm_48k, sample_rate=sr * 3)
        print(f"File vs int16 PCM cosine:  {model.similarity(single, emb_i16):.6f}")
        print(f"File vs 48kHz PCM cosine:  {model.similarity(single, emb_48k):.6f}")


if __name__ == "__main__":
    main()
