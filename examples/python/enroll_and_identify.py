#!/usr/bin/env python3
"""1:N speaker enrollment, JSON persistence, and identification."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from pandora_campplus_sv import SpeakerGallery, SpeakerVerificationModel

DEMO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="1:N speaker gallery example")
    parser.add_argument("--model-dir", default=str(DEMO_ROOT / "models"))
    parser.add_argument("--assets-dir", default=str(DEMO_ROOT / "examples/assets"))
    parser.add_argument("--threshold", type=float, default=0.33)
    args = parser.parse_args()

    assets = Path(args.assets_dir)
    presets = [
        ("Speaker 1", assets / "speaker1_a_cn_16k.wav", {"lang": "zh"}),
        ("Speaker 2", assets / "speaker2_a_cn_16k.wav", {"lang": "zh"}),
        ("Speaker 3", assets / "speaker3_a_en_16k.wav", {"lang": "en"}),
        ("Speaker 4", assets / "speaker4_a_en_16k.wav", {"lang": "en"}),
        ("Speaker 5", assets / "speaker5_a_en_16k.wav", {"lang": "en"}),
    ]
    same_query = assets / "speaker1_b_cn_16k.wav"
    unknown_query = assets / "speaker6_unregistered_en_16k.wav"

    with SpeakerVerificationModel.from_pretrained(args.model_dir) as model:
        gallery = SpeakerGallery(model, threshold=args.threshold)
        for name, clip, meta in presets:
            gallery.enroll(name, clip, metadata=meta)
        print(f"Enrolled speakers ({len(gallery.speakers)}): {gallery.speakers}")

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gallery.json"
            gallery.save(db_path)
            reloaded = SpeakerGallery.load(db_path, model=model)

        res_known = reloaded.identify(same_query, top_k=3)
        print(
            f"In-gallery query:  matched={res_known.matched} | "
            f"speaker_id={res_known.speaker_id} | score={res_known.score:.4f}"
        )
        for cand in res_known.candidates:
            print(f"  candidate {cand.speaker_id}: {cand.score:.4f}")

        res_unknown = reloaded.identify(unknown_query, top_k=3)
        label = res_unknown.speaker_id if res_unknown.matched else "Unknown"
        print(
            f"Out-of-gallery query: matched={res_unknown.matched} | "
            f"label={label} | best_score={res_unknown.score:.4f}"
        )


if __name__ == "__main__":
    main()
