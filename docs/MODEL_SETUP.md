# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its QNN runtime libraries. Do not install QNN separately or set QNN paths.
- CAM++ runs on CPU via the bundled ONNX Runtime library (`libonnxruntime.so.1.23.2`); no separate ONNX Runtime installation is required.

## Targets

Pick the folder for your device's SoC:

| SoC | Target folder |
| --- | --- |
| QCS8550 | `all_ort123` |
| QCS9075 | `all_ort123` |
| QCS8625 | `all_ort123` |
| QCS8275 | `all_ort123` |

## Download

From the Demo root, in the activated environment, download the shared resources once and then one target:

```bash
hf download APLUX-Pandora/CAMPPlus-SV-ZH-EN-16K --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/CAMPPlus-SV-ZH-EN-16K --local-dir models --include "targets/<target-folder>/*"
```

Run `hf auth login` first if the repository is private. Keep one target per model folder: to switch devices, move the old `targets/` folder out or download into a new folder.

## Folder layout

After the download, `models/` looks like this:

```text
models/
├── config.json
├── models.json
├── NOTICE
├── SHA256SUMS
├── LICENSES/
└── targets/
    └── all_ort123/
        └── campplus_sv.bin.aidem
```

The SDK reads `models.json`, checks that the shared resources and one complete target are present, and reports what is missing. `hf download` verifies each large file's checksum.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `Required model file is missing` | Re-run both `hf download` commands into the same `models/` directory. |
| `AIDEM decryption failed` or LMS authorization error | Run `sudo lms check` and verify it returns `true`. |
| `Audio too short` | Provide at least 0.3 seconds of audio (configurable via `min_duration_sec`). |
| Port already in use when starting Web Demo | Pass `--port <port>` to `bash demo/run.sh`. |
