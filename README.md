# GING Live STT Arena (`stt-bench`)

Real-time multi-model Speech-to-Text (STT) comparison and benchmarking web app built at **GING Voice Lab (Universidad Politécnica de Madrid)**.

**Live demo:** <https://servicios-ging.dit.upm.es/verba/stt-bench/>

## Overview

`stt-bench` races **14 local STT models** side-by-side from live microphone speech or uploaded audio clips, streaming results over Server-Sent Events (SSE) as each model finishes.

### Key Features

- **Isolated per-model OS worker processes (`worker.py`)**: Every model runs in its own spawned process with strict thread caps (`OMP`/`MKL`/`OPENBLAS`/`ORT` = 4 threads) and NUMA-local core affinity so fast models never suffer from OpenMP contention, Python GIL blocking, or slow-model queue starvation.
- **Two benchmark modes**:
  - **Live Stream**: Vocalis-inspired adaptive VAD segments natural speech into sentences and streams mid-sentence interim previews (`/api/transcribe-live`) plus finalized SSE races (`/api/transcribe-stream`).
  - **Single-Clip Race**: Record or upload WAV/WebM/MP3/M4A/OGG audio and re-run across model presets.
- **Accuracy & safety diagnostics**: Optional ground-truth reference input (plus curated ES/EN test prompts) computes live **WER**, **CER**, aligned word diffs, English-drift alerts, and critical negation mismatch warnings.
- **Calibrated noise stress-testing**: Injects pink noise at `+15 dB`, `+10 dB`, `+5 dB`, or `0 dB` SNR on the fly.
- **Session leaderboard & JSON export**: Tracks average latency, Real-Time Factor (RTF), fastest wins, WER, and negation alerts across turns.

## Models Included (14 Local Workers)

| Model ID | Model | Runtime | Hardware | Params |
|---|---|---|---|---|
| `parakeet-tdt-0.6b-v3` | NVIDIA Parakeet-TDT-0.6B-v3 | `onnx-asr` (INT8 ONNX) | CPU · 4t | 600M |
| `parakeet-tdt-0.6b-v3-sherpa` | Parakeet-TDT-0.6B-v3 | `sherpa-onnx` (INT8) | CPU · 4t | 600M |
| `canary-180m-flash-sherpa` | NeMo Canary-180M-Flash (EN/ES/DE/FR) | `sherpa-onnx` (INT8) | CPU · 4t | 180M |
| `fastconformer-es-1424-sherpa` | NeMo FastConformer-TDT ES 1424 | `sherpa-onnx` (INT8) | CPU · 4t | 115M |
| `nemotron-3.5-0.6b-560ms` | Nemotron-3.5-ASR streaming 0.6B (560ms) | `sherpa-onnx` (streaming INT8) | CPU · 4t | 600M |
| `moonshine-base-es-sherpa` | Moonshine Base ES v2 | `sherpa-onnx` (quantized ORT) | CPU · 4t | ~61M |
| `kroko-zipformer-es-sherpa` | Kroko Zipformer ES streaming | `sherpa-onnx` (streaming) | CPU · 4t | ~65M |
| `vosk-small-es` | Vosk Small Spanish (0.42) | `vosk` (Kaldi CPU) | CPU · 4t | ~39M |
| `moonshine-streaming` | Moonshine ES/EN (small-streaming) | `moonshine-voice` (ONNX) | CPU · 4t | ~62M |
| `whisper-large-v3-gpu` | Whisper Large-v3 (FP16, beam 5) | `faster-whisper` (CUDA) | GPU | 1.55B |
| `whisper-turbo-cpu` | Whisper Large-v3-Turbo | `faster-whisper` (INT8) | CPU · 4t | 809M |
| `whisper-small-cpu` | Whisper Small | `faster-whisper` (INT8) | CPU · 4t | 244M |
| `whisper-base-cpu` | Whisper Base | `faster-whisper` (INT8) | CPU · 4t | 74M |
| `whisper-tiny-cpu` | Whisper Tiny | `faster-whisper` (INT8) | CPU · 4t | 39M |

## Project Structure

```text
stt-bench/
├── server.py          # FastAPI server, orchestrator, SSE endpoints, WER/CER & noise injection
├── worker.py          # Isolated single-model OS worker process
├── static/
│   ├── index.html     # Web UI
│   ├── app.js         # Adaptive VAD, MediaRecorder, SSE client, diff & leaderboard UI
│   └── styles.css     # Stylesheet
└── requirements.txt   # Python dependencies
```

## Running Locally

### Prerequisites

- Python 3.10+
- `ffmpeg` on `PATH` (for decoding WebM/Opus/MP3/M4A/OGG audio)
- Pre-downloaded `sherpa-onnx` and `vosk` model directories in `STT_MODELS_DIR` (Whisper, `onnx-asr`, and `moonshine-voice` models auto-download on first start)

### Install & Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn server:app --host 127.0.0.1 --port 8107
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `STT_CPU_THREADS` | `4` | Per-worker CPU thread limit (`OMP`/`MKL`/`OPENBLAS`/`ORT`) |
| `STT_MODELS_DIR` | `/root/.openclaw/cache/stt-models` | Directory containing local `sherpa-onnx` and `vosk` model folders |
| `HF_HOME` | `/root/.openclaw/cache/huggingface` | Hugging Face cache directory |
| `XDG_CACHE_HOME` | `/root/.openclaw/cache` | Cache directory for `onnx-asr` / `moonshine-voice` |

## API Endpoints

- `GET /` — Web interface
- `GET /api/health` — Server and worker readiness status
- `GET /api/models` — Model catalog, specs, and load times
- `GET /api/prompts` — Curated ES/EN test prompts
- `POST /api/transcribe-stream` — Parallel multi-model transcription streamed as SSE (`start`, `model_done`, `complete`)
- `POST /api/transcribe-live` — Non-blocking mid-sentence interim previews on idle fast models (`interim`, `complete`)
