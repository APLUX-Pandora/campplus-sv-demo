#!/usr/bin/env python3
"""1:1 speaker verification using SpeakerVerificationModel."""
from __future__ import annotations

import argparse
from pathlib import Path

from pandora_campplus_sv import SpeakerVerificationModel

DEMO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="1:1 speaker verification example")
    parser.add_argument("--model-dir", default=str(DEMO_ROOT / "models"))
    parser.add_argument("--audio-a", default=str(DEMO_ROOT / "examples/assets/speaker1_a_cn_16k.wav"))
    parser.add_argument("--audio-b", default=str(DEMO_ROOT / "examples/assets/speaker1_b_cn_16k.wav"))
    parser.add_argument("--audio-c", default=str(DEMO_ROOT / "examples/assets/speaker2_a_cn_16k.wav"))
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    with SpeakerVerificationModel.from_pretrained(args.model_dir) as model:
        same = model.verify(args.audio_a, args.audio_b, threshold=args.threshold)
        diff = model.verify(args.audio_a, args.audio_c, threshold=args.threshold)
        print(f"Same speaker: score={same.score:.4f} threshold={same.threshold:.2f} is_same={same.is_same}")
        print(f"Diff speaker: score={diff.score:.4f} threshold={diff.threshold:.2f} is_same={diff.is_same}")


if __name__ == "__main__":
    main()
