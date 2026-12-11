# CAMPPlus-SV-ZH-EN-16K SDK

Loads the AIDEM-packaged CAM++ speaker verification model on CPU and outputs 192-dimensional L2-normalized speaker embeddings, 1:1 verification scores, and 1:N speaker gallery matches.

## What's included

| Path | Content |
| --- | --- |
| `pandora_campplus_sv/` | Python package (`from pandora_campplus_sv import SpeakerVerificationModel`) |
| `include/` | C header |
| `lib/` | Prebuilt native library with its QNN runtime |
| `SHA256SUMS` | Checksums of the shipped files |

Note: This CPU-only Demo bundles ONNX Runtime (`libonnxruntime.so.1.23.2`) in `lib/` alongside `libcampplus_sv.so`.

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

```python
from pandora_campplus_sv import SpeakerVerificationModel

with SpeakerVerificationModel.from_pretrained("models") as model:
    result = model.verify(
        "examples/assets/speaker1_a_cn_16k.wav",
        "examples/assets/speaker1_b_cn_16k.wav",
    )
    print(f"{result.score:.4f}", result.is_same, result.threshold)
```

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
