# C ABI

`sdk/include/campplus_sv.h` · `sdk/lib/libcampplus_sv.so` · Stateless CAM++ speaker verification and 192-dimensional embedding extraction on CPU via ONNX Runtime.

## Build and link

From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lcampplus_sv -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

Note: This CPU-only Demo bundles `libonnxruntime.so.1.23.2` in `sdk/lib/` rather than a QNN backend.

## Lifecycle

```text
[pandora_runtime_create_v6] -> campplus_sv_create -> campplus_sv_get_info / embed_* / verify_* -> campplus_sv_destroy -> [pandora_runtime_destroy]
```

If `cfg.runtime` is `NULL`, `campplus_sv_create` creates and owns a default `pandora_runtime_t` and releases it on `campplus_sv_destroy`. If `campplus_sv_create` fails, `*out_model` remains `NULL` and no cleanup is required. `campplus_sv_destroy` sets `*model = NULL` and is safe to call twice.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `campplus_sv_version` | Return SDK version string (`"1.0.0"`) | `const char *` |
| `campplus_sv_last_error` | Return thread-local error message from the last failed call | `const char *` |
| `campplus_sv_create` | Load model directory and create a model handle | `CAMPPLUS_SV_OK` or error code |
| `campplus_sv_destroy` | Destroy model handle and set `*model = NULL` | `CAMPPLUS_SV_OK` |
| `campplus_sv_get_info` | Query embedding dimension, sample rate, and default thresholds | `CAMPPLUS_SV_OK` or error code |
| `campplus_sv_embed_file` | Decode WAV/FLAC/MP3 file and extract embedding | `CAMPPLUS_SV_OK` or error code |
| `campplus_sv_embed_bytes` | Decode encoded audio bytes and extract embedding | `CAMPPLUS_SV_OK` or error code |
| `campplus_sv_embed_pcm` | Resample (if needed) float32 PCM and extract embedding | `CAMPPLUS_SV_OK` or error code |
| `campplus_sv_verify_file` | Compute 1:1 verification score between two audio files | `CAMPPLUS_SV_OK` or error code |
| `campplus_sv_verify_pcm` | Compute 1:1 verification score between two float32 PCM buffers | `CAMPPLUS_SV_OK` or error code |
| `campplus_sv_cosine_similarity` | Compute cosine similarity between two equal-length float arrays | `CAMPPLUS_SV_OK` or error code |

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `CAMPPLUS_SV_OK` (`0`) | Success | Continue |
| `CAMPPLUS_SV_ERROR_ARGUMENT` (`-1`) | Null pointer, invalid struct size/ABI, buffer too small, audio shorter than `min_duration_sec`, or invalid sample rate | Fix inputs and retry |
| `CAMPPLUS_SV_ERROR_IO` (`-2`) | Missing model/audio file, manifest/size mismatch, or audio decode failure | Verify model download and audio file |
| `CAMPPLUS_SV_ERROR_BACKEND` (`-3`) | AIDEM decryption failure, LMS authorization failure, or ONNX Runtime error | Check `sudo lms check` and inspect `campplus_sv_last_error()` |
| `CAMPPLUS_SV_ERROR_STATE` (`-4`) | Null or closed handle | Recreate model or runtime handle |
| `CAMPPLUS_SV_ERROR_INTERNAL` (`-5`) | Unexpected internal error | Inspect `campplus_sv_last_error()` |
| `CAMPPLUS_SV_ERROR_UNSUPPORTED` (`-6`) | Valid runtime option unsupported by this SDK (e.g. `device_id != 0`) | Use a supported runtime option |

## Threads and ownership

All `campplus_sv_embed_*`, `campplus_sv_verify_*`, and `campplus_sv_get_info` calls are stateless and safe to call concurrently on the same `campplus_sv_model_t *` handle from multiple threads. Output buffers (`out_emb`, `out_info`, `out_result`, `out_score`) are caller-owned. `campplus_sv_last_error()` returns a thread-local string valid until the next SDK call on the same thread. Call `campplus_sv_destroy` only after all in-flight calls on that handle have finished.

## Example

A complete program is in [examples/c/verify_pair.c](../examples/c/verify_pair.c).
