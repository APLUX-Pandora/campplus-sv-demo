# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/verify_pair.py](python/verify_pair.py) | 1:1 speaker verification on same-speaker and different-speaker clips |
| [python/enroll_and_identify.py](python/enroll_and_identify.py) | 1:N 5-speaker enrollment, JSON persistence, in-gallery match, and `Unknown` rejection |
| [python/extract_embedding.py](python/extract_embedding.py) | Single, `embed_batch`, and in-memory NumPy PCM (`int16` / 48 kHz `float32`) embedding extraction |
| [c/verify_pair.c](c/verify_pair.c) | C99 1:1 speaker verification using `campplus_sv.h` |

Sample audio clips for five preset speakers plus same-speaker and out-of-gallery test clips are in `examples/assets/` (see [ATTRIBUTION.md](assets/ATTRIBUTION.md)).

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

Note: CAM++ runs on CPU via ONNX Runtime and does not use the NPU.

## Python examples

### verify_pair.py

Verify a same-speaker pair and a different-speaker pair.

```bash
python examples/python/verify_pair.py
```

Output:

```text
Same speaker: score=0.6668 threshold=0.33 is_same=True
Diff speaker: score=0.0670 threshold=0.33 is_same=False
```

### enroll_and_identify.py

Enroll five speakers into `SpeakerGallery`, save and reload from JSON, identify an in-gallery clip, and reject an out-of-gallery clip as `Unknown`.

```bash
python examples/python/enroll_and_identify.py
```

Output:

```text
Enrolled speakers (5): ['Speaker 1', 'Speaker 2', 'Speaker 3', 'Speaker 4', 'Speaker 5']
In-gallery query:  matched=True | speaker_id=Speaker 1 | score=0.6668
  candidate Speaker 1: 0.6668
  candidate Speaker 3: 0.1007
  candidate Speaker 2: 0.0569
Out-of-gallery query: matched=False | label=Unknown | best_score=0.0994
```

### extract_embedding.py

Extract a single 192-D embedding, run `embed_batch` across multiple clips, and pass in-memory `int16` and 48 kHz `float32` NumPy PCM arrays directly to `embed()`.

```bash
python examples/python/extract_embedding.py
```

Output:

```text
Single embedding: shape=(192,), dtype=float32, norm=1.0000
Batch embeddings: shape=(6, 192), dtype=float32
Same speaker cosine (spk1_a vs spk1_b): 0.6668
Diff speaker cosine (spk1_a vs spk3_a): 0.1285
File vs int16 PCM cosine:  1.000000
File vs 48kHz PCM cosine:  0.998614
```

## C example

### verify_pair.c

Verify two audio files directly through the C ABI.

Build against the headers and prebuilt library in `sdk/`:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -Wall -Wextra -Werror -I sdk/include examples/c/verify_pair.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lcampplus_sv -Wl,-rpath,'$ORIGIN/../../sdk/lib' -o examples/c/verify_pair
examples/c/verify_pair models examples/assets/speaker1_a_cn_16k.wav examples/assets/speaker1_b_cn_16k.wav
```

Output:

```text
score=0.6668 threshold=0.33 is_same=1
```

See [C ABI](../docs/C_ABI.md) for ownership and error handling.
