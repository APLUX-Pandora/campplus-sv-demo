# Python API

`pandora_campplus_sv` · Loads the AIDEM-packaged CAM++ speaker verification model and extracts 192-dimensional speaker embeddings for 1:1 verification and 1:N identification.

## Quick start

```python
from pandora_campplus_sv import SpeakerVerificationModel

with SpeakerVerificationModel.from_pretrained("models") as model:
    result = model.verify(
        "examples/assets/speaker1_a_cn_16k.wav",
        "examples/assets/speaker1_b_cn_16k.wav",
    )
    print(f"{result.score:.4f}", result.is_same, result.threshold)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `SpeakerVerificationModel.from_pretrained` | `(model_dir, *, runtime=None, threshold=None, min_duration_sec=None)` | `SpeakerVerificationModel` | Load a model folder |
| `SpeakerVerificationModel.embed` | `(audio, *, sample_rate=None, normalize=True)` | `np.ndarray` | Extract a 1-D `float32` speaker embedding (`shape=(192,)`) |
| `SpeakerVerificationModel.embed_batch` | `(audios, *, sample_rate=None, normalize=True)` | `np.ndarray` | Extract a 2-D `float32` embedding matrix (`shape=(N, 192)`) |
| `SpeakerVerificationModel.verify` | `(audio_a, audio_b, *, threshold=None, sample_rate=None)` | `VerificationResult` | Compute 1:1 cosine similarity and same-speaker decision |
| `SpeakerVerificationModel.similarity` | `(emb_a, emb_b)` | `float` | Compute cosine similarity between two embeddings |
| `SpeakerVerificationModel.info` | property | `ModelInfo` | Read model metadata (`embedding_dim`, `sample_rate`, defaults) |
| `SpeakerVerificationModel.close` | `()` | `None` | Release the model; safe to call twice |
| `SpeakerGallery` | `(model=None, *, threshold=0.33)` | `SpeakerGallery` | Pure-NumPy 1:N speaker gallery |
| `SpeakerGallery.enroll` | `(name, audio_or_embedding, *, model=None, sample_rate=None, metadata=None, overwrite=True)` | `np.ndarray` | Enroll one or more clips or an embedding for a speaker |
| `SpeakerGallery.identify` | `(audio_or_embedding, *, model=None, sample_rate=None, top_k=5, threshold=None)` | `IdentifyResult` | Match an audio clip or embedding against the gallery |
| `SpeakerGallery.remove` | `(name)` | `bool` | Remove a speaker by name |
| `SpeakerGallery.clear` | `()` | `None` | Remove all enrolled speakers |
| `SpeakerGallery.speakers` | property | `list[str]` | List enrolled speaker names |
| `SpeakerGallery.save` | `(path)` | `None` | Persist gallery to JSON |
| `SpeakerGallery.load` | `(path, *, model=None)` | `SpeakerGallery` | Load gallery from JSON |

## Parameters

### `SpeakerVerificationModel.from_pretrained`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `model_dir` | `str \| Path` | required | directory path | Folder containing `models.json` and the target `.aidem` model |
| `runtime` | `Runtime \| None` | `None` | `Runtime` | Optional hardware settings; `None` applies the default Runtime |
| `threshold` | `float \| None` | `0.33` | `(0.0, 1.0]` | Override default verification decision threshold |
| `min_duration_sec` | `float \| None` | `0.3` | `> 0` seconds | Minimum accepted audio duration; no upper duration limit |

### `SpeakerVerificationModel.embed`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio` | `str \| Path \| bytes \| np.ndarray` | required | WAV/FLAC/MP3 or PCM | Audio file path, encoded bytes, or 1-D/2-D PCM array (`float32`/`int16`/`int32`) |
| `sample_rate` | `int \| None` | `None` | `8000..192000` Hz | Required when `audio` is a `numpy.ndarray`; ignored for files/bytes |
| `normalize` | `bool` | `True` | `True \| False` | L2-normalize the output embedding to unit length |

### `SpeakerVerificationModel.verify`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio_a` | `AudioInput` | required | — | First audio input |
| `audio_b` | `AudioInput` | required | — | Second audio input |
| `threshold` | `float \| None` | `0.33` | `[-1.0, 1.0]` | Cosine similarity threshold for `is_same` |
| `sample_rate` | `int \| None` | `None` | `8000..192000` Hz | Sample rate when passing PCM `numpy.ndarray` inputs |

## Results and cleanup

### `VerificationResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `score` | `float` | Cosine similarity in `[-1.0, 1.0]` |
| `is_same` | `bool` | `True` when `score >= threshold` |
| `threshold` | `float` | Threshold used for the decision |

### `IdentifyResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `matched` | `bool` | `True` when the top candidate score is `>= threshold` |
| `speaker_id` | `str \| None` | Matched speaker name, or `None` when below threshold (`Unknown`) |
| `score` | `float` | Top candidate cosine similarity |
| `threshold` | `float` | Decision threshold |
| `candidates` | `list[IdentifyCandidate]` | Top-K candidates sorted by descending score (also accessible via `result[i]`, `len(result)`, and iteration) |

### Errors

| Exception | When |
| --- | --- |
| `CampplusSVError` | Missing or corrupt model/audio file, audio shorter than `min_duration_sec`, missing `sample_rate` for PCM, empty batch, unsupported `device_id`, AIDEM decryption failure, or calling a closed model |
| `TypeError` | Passing an object that is not a `Runtime` to `runtime=` |
| `ValueError` | Invalid gallery speaker name, empty enrollment list, or zero-norm embedding |

### Lifecycle

Use `with SpeakerVerificationModel.from_pretrained("models") as model:` or call `model.close()` when finished. `close()` is idempotent; calling `embed()`, `embed_batch()`, or `verify()` after `close()` raises `CampplusSVError`. Returned NumPy arrays are newly allocated and remain valid after subsequent calls or `close()`.

## Advanced

For CPU affinity and performance mode tuning, see [Runtime](RUNTIME_API.md). For 1:N speaker galleries, PCM resampling, and latency benchmarks, see the [examples](../examples/README.md).
