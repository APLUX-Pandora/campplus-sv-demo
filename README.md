# CAMPPlus-SV-ZH-EN-16K

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/CAMPPlus-SV-ZH-EN-16K"><img src="https://img.shields.io/badge/Hugging%20Face-CAMPPLUS--SV--ZH--EN--16K-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: CAMPPlus-SV-ZH-EN-16K"></a>
  <a href="https://github.com/APLUX-Pandora/campplus-sv-demo"><img src="https://img.shields.io/badge/GitHub-CAMPPLUS--SV--ZH--EN--16K-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: CAMPPlus-SV-ZH-EN-16K"></a>
</p>

On-device Chinese and English speaker verification and 192-dimensional speaker embedding extraction running on CPU via ONNX Runtime.

Based on [CAMPPlus-SV-ZH-EN-16K](https://modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced).

**Demo recording**

https://github.com/user-attachments/assets/766cbea5-bdf0-44f2-af73-94f68d3c7447

On-device walkthrough on QCS8550 (22 seconds). Previews two speech clips and runs 1:1 speaker verification, then previews the first and last speakers in the 1:N gallery and runs speaker identification.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/campplus-sv-demo.git
cd campplus-sv-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its QNN runtime libraries; no separate QNN installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

Note: This Demo runs CAM++ on CPU via its bundled ONNX Runtime library; no separate ONNX Runtime installation is required.

Install the system packages the Demo needs:

```bash
sudo apt install python3-venv
```

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

Download the shared files and one device target. The commands below use QCS8550; for another device, use the folder in the [targets table](docs/MODEL_SETUP.md#targets).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/CAMPPlus-SV-ZH-EN-16K --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/CAMPPlus-SV-ZH-EN-16K --local-dir models --include "targets/all_ort123/*"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh --port 7860
```

Open `http://<device-ip>:7860/` to compare two voice clips in 1:1 Verify or manage a 5-speaker 1:N Gallery. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root:

```python
from pandora_campplus_sv import SpeakerVerificationModel

with SpeakerVerificationModel.from_pretrained("models") as model:
    result = model.verify(
        "examples/assets/speaker1_a_cn_16k.wav",
        "examples/assets/speaker1_b_cn_16k.wav",
    )
    print(f"{result.score:.4f}", result.is_same, result.threshold)
```

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime](sdk/RUNTIME_API.md): CPU affinity and performance mode settings for advanced use
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python and C examples
- [Web Demo](demo/README.md): interactive 2-tab web interface (1:1 Verify and 1:N Gallery)

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
