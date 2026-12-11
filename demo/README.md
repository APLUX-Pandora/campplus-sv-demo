# Web Demo

Interactive offline web application for CAM++ speaker verification with two views:

1. **1:1 Verify** — compare two audio clips (upload or built-in sample) with quick same/different speaker presets and a live threshold slider.
2. **1:N Gallery** — comes pre-enrolled with five built-in speakers; enroll additional speakers, export/import the gallery JSON, and identify query clips (or report `Unknown` below threshold).

## Start

From the Demo root in the activated environment:

```bash
bash demo/run.sh --port 7860
```

Options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--host` | `0.0.0.0` | Listen address |
| `--port` | `7860` | HTTP port |
| `--model-dir` | `models` | Model folder containing `models.json` |

Open `http://<device-ip>:7860/` in a browser. Stop the server with `Ctrl+C`.
