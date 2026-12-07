#!/usr/bin/env python3
"""
GING Live STT Arena — Isolated-Process Multi-Model Speech-to-Text Server

Architecture:
- Each local STT model runs in its OWN spawned OS process (worker.py) with strict
  4-thread caps (OMP/MKL/OPENBLAS/ORT=4) and its own dedicated request queue.
- Zero cross-model OpenMP/ONNX thread thrashing, zero Python GIL contention, and
  zero queue starvation: fast models (GPU Turbo ~120ms, Parakeet ~370ms, Moonshine ~420ms)
  finish at full unthrottled speed even when all 7 local models run simultaneously.
- Supports both finalized parallel SSE races (/api/transcribe-stream) and non-blocking
  Vocalis-style mid-sentence interim previews (/api/transcribe-live).
"""
from __future__ import annotations

import os

# Keep the web server process itself lean
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("XDG_CACHE_HOME", "/root/.openclaw/cache")
os.environ.setdefault("HF_HOME", "/root/.openclaw/cache/huggingface")

import asyncio
import atexit
import base64
import concurrent.futures
import io
import json
import math
import multiprocessing as mp
import pathlib
import re
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from worker import worker_main

APP_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
ENV_SHARED = pathlib.Path("/tf/samerv/server-migration-kit/.env.shared")
CPU_THREADS = int(os.environ.get("STT_CPU_THREADS", "4"))

CRITICAL_NEGATIONS_ES = {
    "no", "nunca", "jamás", "jamas", "tampoco", "ni", "nada", "nadie", "sin",
}
CRITICAL_NEGATIONS_EN = {
    "no", "not", "never", "neither", "nor", "nothing", "nobody", "without",
    "don't", "dont", "can't", "cant", "won't", "wont", "didn't", "didnt",
    "doesn't", "doesnt", "isn't", "isnt", "aren't", "arent",
}

YOUTUBE_OUTRO_HALLUCINATIONS = (
    "subtitulos realizados",
    "subtítulos realizados",
    "subtitulos por",
    "subtítulos por",
    "subtitulado por",
    "amara.org",
    "amara org",
    "suscribete al canal",
    "suscríbete al canal",
    "like y suscribete",
    "like y suscríbete",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe to my channel",
    "subtitles by",
)


def load_shared_env() -> Dict[str, str]:
    env: Dict[str, str] = {}
    if ENV_SHARED.exists():
        for line in ENV_SHARED.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


SHARED_ENV = load_shared_env()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or SHARED_ENV.get("GROQ_API_KEY", "")


# ---------------------------------------------------------------------------
# Curated Test Prompts (Vocalis AAC + Tricky Real-World Speech)
# ---------------------------------------------------------------------------
CURATED_PROMPTS = [
    {
        "id": "es-care-negation",
        "lang": "es",
        "tag": "ES · Negation Trap",
        "text": "No quiero agua fría, tampoco tengo hambre ahora mismo, pero sí necesito mis gafas.",
        "note": "Tests critical Spanish negations (no / tampoco).",
    },
    {
        "id": "es-meds-numbers",
        "lang": "es",
        "tag": "ES · Numbers & Meds",
        "text": "La doctora Martínez dijo que tomara dos pastillas a las ocho y media antes de cenar.",
        "note": "Proper name, quantities, and clock time.",
    },
    {
        "id": "es-polite-thanks",
        "lang": "es",
        "tag": "ES · Polite Thanks",
        "text": "Hola doctora, gracias por escucharme hoy, me duele bastante la cabeza desde ayer.",
        "note": "Contains 'gracias por escucharme' — verifies no false-positive filter wipe.",
    },
    {
        "id": "es-castilian-theta",
        "lang": "es",
        "tag": "ES · Castilian /θ/",
        "text": "Escucha, en Zaragoza hace muchísimo cierzo hoy, coge la cazadora azul y los zapatos.",
        "note": "Heavy Peninsular /θ/ consonants.",
    },
    {
        "id": "es-loanwords",
        "lang": "es",
        "tag": "ES · Drift Trap",
        "text": "Cuando tuve ataques de pánico, tenía amigos que estaban a solamente un mensaje o llamada de distancia.",
        "note": "Expressive Spanish that previously triggered Spanglish drift in unconstrained models.",
    },
    {
        "id": "en-aac-negation",
        "lang": "en",
        "tag": "EN · Negation",
        "text": "I don't want coffee right now, I never drink caffeine after three thirty in the afternoon.",
        "note": "Tests contractions and negations in English.",
    },
    {
        "id": "en-technical",
        "lang": "en",
        "tag": "EN · Multi-Model",
        "text": "We are benchmarking Parakeet, Moonshine, and Whisper Turbo side by side on a four-thread tablet budget.",
        "note": "Proper names and technical vocabulary.",
    },
]


# ---------------------------------------------------------------------------
# Text Normalization, Alignment Diff, WER/CER & Hallucination Guard
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[¿¡.,;:!?\"'«»()\[\]{}—–\-…/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_hallucination(text: str, no_speech_prob: Optional[float], audio_rms: float) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    norm = normalize_text(t)
    if not norm:
        return ""
    if any(sub in norm for sub in YOUTUBE_OUTRO_HALLUCINATIONS):
        return ""
    # Suppress phantom "Gracias" / "Thank you" ONLY when acoustics clearly show silence
    silence_confirmed = (audio_rms < 0.004) or (no_speech_prob is not None and no_speech_prob > 0.55)
    if silence_confirmed and norm in {
        "gracias", "muchas gracias", "gracias por ver", "thank you", "thanks", "you", "bye",
    }:
        return ""
    words = norm.split()
    if len(words) >= 6 and len(set(words)) == 1:
        return ""
    return t


def levenshtein_align(ref_tokens: List[str], hyp_tokens: List[str]) -> Dict[str, Any]:
    n, m = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bp[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        bp[0][j] = 3

    for i in range(1, n + 1):
        ri = ref_tokens[i - 1]
        for j in range(1, m + 1):
            hj = hyp_tokens[j - 1]
            if ri == hj:
                dp[i][j] = dp[i - 1][j - 1]
                bp[i][j] = 0
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                bp[i][j] = 1 if best == sub else (2 if best == dele else 3)

    ops = []
    i, j = n, m
    subs = dels = inss = 0
    while i > 0 or j > 0:
        move = bp[i][j]
        if i > 0 and j > 0 and move in (0, 1):
            if move == 0:
                ops.append({"op": "eq", "ref": ref_tokens[i - 1], "hyp": hyp_tokens[j - 1]})
            else:
                subs += 1
                ops.append({"op": "sub", "ref": ref_tokens[i - 1], "hyp": hyp_tokens[j - 1]})
            i -= 1
            j -= 1
        elif i > 0 and move == 2:
            dels += 1
            ops.append({"op": "del", "ref": ref_tokens[i - 1], "hyp": ""})
            i -= 1
        else:
            inss += 1
            ops.append({"op": "ins", "ref": "", "hyp": hyp_tokens[j - 1]})
            j -= 1
    ops.reverse()
    edits = subs + dels + inss
    wer_pct = round((edits / max(n, 1)) * 100.0, 1) if n > 0 else None
    return {
        "ops": ops,
        "wer_pct": wer_pct,
        "subs": subs,
        "dels": dels,
        "ins": inss,
        "ref_words": n,
    }


def compute_cer_pct(ref_norm: str, hyp_norm: str) -> Optional[float]:
    if not ref_norm:
        return None
    r = list(ref_norm)
    h = list(hyp_norm)
    n, m = len(r), len(h)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ri = r[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == h[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return round((prev[m] / max(n, 1)) * 100.0, 1)


def check_negation_issues(ref: str, hyp: str, language: str) -> List[str]:
    if not ref.strip():
        return []
    r_toks = normalize_text(ref).split()
    h_toks = normalize_text(hyp).split()
    negs = CRITICAL_NEGATIONS_EN if language == "en" else CRITICAL_NEGATIONS_ES
    issues = []
    for neg in sorted(negs):
        rc = r_toks.count(neg)
        hc = h_toks.count(neg)
        if rc != hc:
            issues.append(f"'{neg}' ({rc}→{hc})")
    return issues


def evaluate_transcript(ref: str, hyp: str, language: str) -> Optional[Dict[str, Any]]:
    ref_norm = normalize_text(ref)
    if not ref_norm:
        return None
    hyp_norm = normalize_text(hyp)
    aligned = levenshtein_align(ref_norm.split(), hyp_norm.split() if hyp_norm else [])
    cer_pct = compute_cer_pct(ref_norm, hyp_norm)
    neg_issues = check_negation_issues(ref, hyp, language)
    return {
        "wer_pct": aligned["wer_pct"],
        "cer_pct": cer_pct,
        "subs": aligned["subs"],
        "dels": aligned["dels"],
        "ins": aligned["ins"],
        "ops": aligned["ops"],
        "negation_issues": neg_issues,
    }


# ---------------------------------------------------------------------------
# Audio Decoding & Calibrated Noise Injection
# ---------------------------------------------------------------------------
def decode_audio_to_16k_mono(audio_bytes: bytes, filename: str = "audio.webm") -> np.ndarray:
    """Decode WAV/WebM/OGG/MP3/M4A to clean anti-aliased 16 kHz mono float32 ndarray."""
    # Fast path for native WAV files
    if audio_bytes[:4] == b"RIFF":
        try:
            arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr == 16000:
                return np.ascontiguousarray(arr, dtype=np.float32)
            from scipy.signal import resample_poly
            g = math.gcd(16000, sr)
            resampled = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
            return np.ascontiguousarray(resampled, dtype=np.float32)
        except Exception:
            pass

    # High-quality ffmpeg decode + anti-aliased resampling (handles WebM/Opus, MP4, OGG, MP3, M4A)
    suffix = pathlib.Path(filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", tmp.name,
                "-ac", "1", "-ar", "16000",
                "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
            timeout=20,
        )
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="ignore")[:300]
            raise ValueError(f"Audio decode failed: {err}")
        return np.ascontiguousarray(np.frombuffer(proc.stdout, dtype=np.float32).copy(), dtype=np.float32)


def inject_pink_noise(audio: np.ndarray, snr_db: float) -> np.ndarray:
    if audio.size == 0:
        return audio
    rng = np.random.default_rng(42)
    white = rng.standard_normal(audio.size).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / 16000.0)
    freqs[0] = 1.0
    pink = np.fft.irfft(spec / np.sqrt(freqs), n=audio.size).astype(np.float32)

    frame_len = 320
    n_frames = max(1, audio.size // frame_len)
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    top_k = max(1, int(n_frames * 0.4))
    speech_rms = float(np.sqrt(np.mean(np.sort(frame_rms)[-top_k:] ** 2)))
    if speech_rms < 1e-5:
        speech_rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-6

    pink_rms = float(np.sqrt(np.mean(pink ** 2))) + 1e-8
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    mixed = audio + pink * (target_noise_rms / pink_rms)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return np.ascontiguousarray(mixed, dtype=np.float32)


def encode_wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Model Specifications
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    id: str
    name: str
    short_name: str
    group: str  # "tablet_cpu" | "server_gpu" | "cloud"
    runtime: str
    hardware: str
    params: str
    disk_mb: float
    license: str
    baseline_wer_es: Optional[float]
    baseline_noisy_wer_es: Optional[float]
    baseline_ms: Optional[float]
    default_enabled: bool
    supports_interim: bool
    languages: List[str]
    notes: str
    status: str = "loading"
    load_s: Optional[float] = None
    error: Optional[str] = None


MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        id="parakeet-tdt-0.6b-v3",
        name="NVIDIA Parakeet-TDT-0.6B-v3 (INT8 ONNX)",
        short_name="Parakeet-TDT 0.6B (ONNX)",
        group="tablet_cpu",
        runtime="onnx-asr (INT8 ONNX)",
        hardware="CPU · 4t",
        params="600M",
        disk_mb=640,
        license="CC-BY-4.0",
        baseline_wer_es=4.17,
        baseline_noisy_wer_es=7.27,
        baseline_ms=370,
        default_enabled=True,
        supports_interim=True,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="NVIDIA Parakeet-TDT-0.6B-v3 via onnx-asr (INT8 ONNX), 25 EU languages.",
    ),
    ModelSpec(
        id="parakeet-tdt-0.6b-v3-sherpa",
        name="Parakeet-TDT-0.6B-v3 (sherpa-onnx INT8)",
        short_name="Parakeet-TDT 0.6B (sherpa)",
        group="tablet_cpu",
        runtime="sherpa-onnx (INT8)",
        hardware="CPU · 4t",
        params="600M",
        disk_mb=641,
        license="CC-BY-4.0",
        baseline_wer_es=4.2,
        baseline_noisy_wer_es=None,
        baseline_ms=480,
        default_enabled=True,
        supports_interim=True,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="Parakeet-TDT-0.6B-v3 exported for sherpa-onnx (INT8), 25 EU languages.",
    ),
    ModelSpec(
        id="canary-180m-flash-sherpa",
        name="NeMo Canary-180M-Flash (sherpa-onnx INT8)",
        short_name="Canary-180M-Flash (sherpa)",
        group="tablet_cpu",
        runtime="sherpa-onnx (INT8)",
        hardware="CPU · 4t",
        params="180M",
        disk_mb=198,
        license="CC-BY-4.0",
        baseline_wer_es=None,
        baseline_noisy_wer_es=None,
        baseline_ms=750,
        default_enabled=True,
        supports_interim=True,
        languages=["auto", "es", "en", "de", "fr"],
        notes="NVIDIA NeMo Canary-180M-Flash (EN/ES/DE/FR) via sherpa-onnx INT8.",
    ),
    ModelSpec(
        id="whisper-turbo-cpu",
        name="Whisper Large-v3-Turbo (INT8)",
        short_name="Whisper Large-v3-Turbo",
        group="tablet_cpu",
        runtime="faster-whisper (INT8)",
        hardware="CPU · 4t",
        params="809M",
        disk_mb=810,
        license="MIT",
        baseline_wer_es=2.88,
        baseline_noisy_wer_es=4.55,
        baseline_ms=8050,
        default_enabled=True,
        supports_interim=False,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="Whisper Large-v3-Turbo INT8 on 4-thread CPU — strong accuracy, slower than RT.",
    ),
    ModelSpec(
        id="fastconformer-es-1424-sherpa",
        name="NeMo FastConformer-TDT ES 1424 (sherpa-onnx INT8)",
        short_name="FastConformer ES 1424",
        group="tablet_cpu",
        runtime="sherpa-onnx (INT8)",
        hardware="CPU · 4t",
        params="115M",
        disk_mb=131,
        license="CC-BY-4.0",
        baseline_wer_es=None,
        baseline_noisy_wer_es=None,
        baseline_ms=230,
        default_enabled=True,
        supports_interim=True,
        languages=["es"],
        notes="Spanish-dedicated NVIDIA NeMo FastConformer Transducer ES 1424 (sherpa-onnx INT8).",
    ),
    ModelSpec(
        id="nemotron-3.5-0.6b-560ms",
        name="Nemotron-3.5-ASR streaming 0.6B 560ms (sherpa-onnx INT8)",
        short_name="Nemotron-3.5 0.6B 560ms",
        group="tablet_cpu",
        runtime="sherpa-onnx (streaming INT8)",
        hardware="CPU · 4t",
        params="600M",
        disk_mb=653,
        license="NVIDIA Open Model",
        baseline_wer_es=None,
        baseline_noisy_wer_es=None,
        baseline_ms=1650,
        default_enabled=True,
        supports_interim=False,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="NVIDIA Nemotron-3.5-ASR streaming 0.6B (560ms chunk) via sherpa-onnx INT8.",
    ),
    ModelSpec(
        id="moonshine-base-es-sherpa",
        name="Moonshine base ES (sherpa-onnx quantized)",
        short_name="Moonshine Base ES (sherpa)",
        group="tablet_cpu",
        runtime="sherpa-onnx (Moonshine v2)",
        hardware="CPU · 4t",
        params="~61M",
        disk_mb=63,
        license="Moonshine Community",
        baseline_wer_es=None,
        baseline_noisy_wer_es=None,
        baseline_ms=2200,
        default_enabled=True,
        supports_interim=False,
        languages=["es"],
        notes="Spanish-dedicated Moonshine Base v2 quantized ORT via sherpa-onnx.",
    ),
    ModelSpec(
        id="whisper-large-v3-gpu",
        name="Whisper Large-v3 (GPU FP16, beam 5)",
        short_name="Whisper Large-v3 (GPU b5)",
        group="server_gpu",
        runtime="faster-whisper (FP16 · beam 5)",
        hardware="RTX A6000",
        params="1.55B",
        disk_mb=3090,
        license="MIT",
        baseline_wer_es=2.5,
        baseline_noisy_wer_es=None,
        baseline_ms=420,
        default_enabled=True,
        supports_interim=True,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="Full Whisper Large-v3 on RTX A6000 (FP16, beam size 5) — server GPU accuracy ceiling.",
    ),
    ModelSpec(
        id="kroko-zipformer-es-sherpa",
        name="Kroko Zipformer ES streaming (sherpa-onnx)",
        short_name="Kroko Zipformer ES",
        group="tablet_cpu",
        runtime="sherpa-onnx (streaming)",
        hardware="CPU · 4t",
        params="~65M",
        disk_mb=149,
        license="Kroko-ASR",
        baseline_wer_es=None,
        baseline_noisy_wer_es=None,
        baseline_ms=340,
        default_enabled=True,
        supports_interim=True,
        languages=["es"],
        notes="Streaming Spanish Zipformer transducer from Banafo/Kroko-ASR via sherpa-onnx.",
    ),
    ModelSpec(
        id="whisper-small-cpu",
        name="Whisper Small (INT8)",
        short_name="Whisper Small (INT8)",
        group="tablet_cpu",
        runtime="faster-whisper (INT8)",
        hardware="CPU · 4t",
        params="244M",
        disk_mb=244,
        license="MIT",
        baseline_wer_es=8.01,
        baseline_noisy_wer_es=16.36,
        baseline_ms=2020,
        default_enabled=True,
        supports_interim=False,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="Mid-size Whisper Small INT8 on 4-thread CPU.",
    ),
    ModelSpec(
        id="vosk-small-es",
        name="Vosk Small Spanish (0.42)",
        short_name="Vosk Small ES (0.42)",
        group="tablet_cpu",
        runtime="vosk (Kaldi CPU)",
        hardware="CPU · 4t",
        params="~39M",
        disk_mb=58,
        license="Apache-2.0",
        baseline_wer_es=None,
        baseline_noisy_wer_es=None,
        baseline_ms=520,
        default_enabled=True,
        supports_interim=True,
        languages=["es"],
        notes="Ultra-lightweight Kaldi-based Spanish model (vosk-model-small-es-0.42, Apache 2.0).",
    ),
    ModelSpec(
        id="moonshine-streaming",
        name="Moonshine ES (small-streaming)",
        short_name="Moonshine ES (streaming)",
        group="tablet_cpu",
        runtime="moonshine-voice (ONNX)",
        hardware="CPU · 4t",
        params="~62M",
        disk_mb=116,
        license="Moonshine Community",
        baseline_wer_es=8.97,
        baseline_noisy_wer_es=14.55,
        baseline_ms=420,
        default_enabled=True,
        supports_interim=True,
        languages=["auto", "es", "en"],
        notes="Moonshine small-streaming-es via moonshine-voice ONNX (auto-routes EN when English selected).",
    ),
    ModelSpec(
        id="whisper-base-cpu",
        name="Whisper Base (INT8)",
        short_name="Whisper Base (INT8)",
        group="tablet_cpu",
        runtime="faster-whisper (INT8)",
        hardware="CPU · 4t",
        params="74M",
        disk_mb=74,
        license="MIT",
        baseline_wer_es=17.95,
        baseline_noisy_wer_es=35.45,
        baseline_ms=670,
        default_enabled=True,
        supports_interim=True,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="Compact 74M Whisper Base INT8 on 4-thread CPU.",
    ),
    ModelSpec(
        id="whisper-tiny-cpu",
        name="Whisper Tiny (INT8)",
        short_name="Whisper Tiny (INT8)",
        group="tablet_cpu",
        runtime="faster-whisper (INT8)",
        hardware="CPU · 4t",
        params="39M",
        disk_mb=39,
        license="MIT",
        baseline_wer_es=30.77,
        baseline_noisy_wer_es=51.82,
        baseline_ms=400,
        default_enabled=True,
        supports_interim=True,
        languages=["auto", "es", "en", "fr", "de", "it", "pt"],
        notes="Fastest Whisper baseline (39 MB INT8) — shows speed vs accuracy trade-off.",
    ),
]

SPEC_BY_ID: Dict[str, ModelSpec] = {s.id: s for s in MODEL_SPECS}
LOCAL_MODEL_IDS = [s.id for s in MODEL_SPECS if s.group != "cloud"]
LANG_HINT_MODELS = {"moonshine-streaming", "canary-180m-flash-sherpa"}
GPU_REF_MODEL_ID = "whisper-large-v3-gpu"


# ---------------------------------------------------------------------------
# Dedicated Isolated-Process Worker Handle
# ---------------------------------------------------------------------------
class IsolatedWorkerHandle:
    """Manages one spawned OS worker process + its own private single-thread queue."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.proc: Optional[mp.Process] = None
        self.conn = None
        self.lock = threading.Lock()
        self.pending_count = 0
        self.pending_lock = threading.Lock()
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"q-{model_id[:10]}"
        )

    def start(self, ctx) -> None:
        spec = SPEC_BY_ID[self.model_id]
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        proc = ctx.Process(target=worker_main, args=(self.model_id, child_conn), daemon=True)
        proc.start()
        child_conn.close()
        self.proc = proc
        self.conn = parent_conn

        # Wait for ready signal from child process
        try:
            if parent_conn.poll(180):
                msg = parent_conn.recv()
                if msg.get("event") == "ready":
                    spec.load_s = msg.get("load_s")
                    spec.status = "ready"
                    spec.error = None
                    print(
                        f"[STT-WORKER READY] {self.model_id:24s} pid={proc.pid} load={spec.load_s:.2f}s",
                        flush=True,
                    )
                else:
                    spec.status = "error"
                    spec.error = msg.get("error", "Worker init failed")
                    print(f"[STT-WORKER ERROR] {self.model_id:24s} {spec.error}", flush=True)
            else:
                spec.status = "error"
                spec.error = "Worker warmup timed out"
        except Exception as exc:
            spec.status = "error"
            spec.error = str(exc)

    def is_busy(self) -> bool:
        with self.pending_lock:
            return self.pending_count > 0 or self.lock.locked()

    def queued_depth(self) -> int:
        with self.pending_lock:
            return self.pending_count

    def call_sync(self, payload: Dict[str, Any], nonblocking: bool = False) -> Optional[Dict[str, Any]]:
        if self.conn is None or self.proc is None or not self.proc.is_alive():
            return {"ok": False, "error": "Worker process is not running"}

        if nonblocking:
            acquired = self.lock.acquire(blocking=False)
            if not acquired:
                return None
        else:
            with self.pending_lock:
                self.pending_count += 1
            self.lock.acquire()
            with self.pending_lock:
                self.pending_count = max(0, self.pending_count - 1)

        try:
            req_id = uuid.uuid4().hex[:8]
            payload["req_id"] = req_id
            self.conn.send(payload)
            if not self.conn.poll(90):
                return {"ok": False, "error": "Inference timeout (>90s)"}
            return self.conn.recv()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self.lock.release()

    def shutdown(self) -> None:
        try:
            if self.conn is not None:
                self.conn.send({"cmd": "shutdown"})
                self.conn.close()
        except Exception:
            pass
        try:
            if self.proc is not None and self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=2)
        except Exception:
            pass


class ArenaOrchestrator:
    def __init__(self) -> None:
        self.workers: Dict[str, IsolatedWorkerHandle] = {
            mid: IsolatedWorkerHandle(mid) for mid in LOCAL_MODEL_IDS
        }
        self.cloud_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="cloud")
        self.startup_done = False

    def start_all_workers(self) -> None:
        ctx = mp.get_context("spawn")
        # Launch isolated OS processes in bounded concurrency so 14 models warm up cleanly
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as init_pool:
            futs = [init_pool.submit(w.start, ctx) for w in self.workers.values()]
            for f in futs:
                f.result()
        self.startup_done = True
        print("[STT-ARENA] All isolated worker processes ready.", flush=True)

    def shutdown_all(self) -> None:
        for w in self.workers.values():
            w.shutdown()

    def detect_language_fast(self, audio: np.ndarray) -> Optional[str]:
        """~35ms GPU language detection so Canary / Moonshine pick language accurately in Auto mode."""
        gpu_w = self.workers.get(GPU_REF_MODEL_ID)
        if gpu_w and SPEC_BY_ID[GPU_REF_MODEL_ID].status == "ready" and not gpu_w.is_busy():
            res = gpu_w.call_sync({"cmd": "detect_lang", "audio": audio}, nonblocking=True)
            if res and res.get("ok") and res.get("language"):
                return str(res["language"])
        return None

    def infer_model(
        self,
        model_id: str,
        audio: np.ndarray,
        duration_s: float,
        audio_rms: float,
        language: str,
        resolved_language: Optional[str],
        vad_filter: bool,
        reference: str,
        interim: bool = False,
        wav_bytes: Optional[bytes] = None,
    ) -> Optional[Dict[str, Any]]:
        spec = SPEC_BY_ID.get(model_id)
        if not spec:
            return {"model_id": model_id, "error": "Unknown model"}
        if spec.status != "ready":
            return {
                "model_id": model_id,
                "name": spec.name,
                "short_name": spec.short_name,
                "group": spec.group,
                "error": spec.error or f"Model status is '{spec.status}'",
            }

        if model_id == "groq-whisper-turbo":
            if interim:
                return None
            t0 = time.perf_counter()
            try:
                text, det_lang = self._infer_groq(wav_bytes or encode_wav_bytes(audio), language)
                lat_s = time.perf_counter() - t0
                raw = {
                    "ok": True,
                    "text": text,
                    "latency_ms": round(lat_s * 1000.0, 1),
                    "rtf": round(lat_s / max(duration_s, 0.1), 4),
                    "speed_x": round(max(duration_s, 0.1) / max(lat_s, 0.001), 1),
                    "detected_lang": det_lang,
                }
            except Exception as exc:
                raw = {"ok": False, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        else:
            worker = self.workers[model_id]
            raw = worker.call_sync(
                {
                    "cmd": "transcribe",
                    "audio": audio,
                    "duration_s": duration_s,
                    "language": language,
                    "resolved_language": resolved_language or language,
                    "vad_filter": vad_filter,
                    "interim": interim,
                },
                nonblocking=interim,
            )
            if raw is None:
                # Worker is busy during an interim preview -> skip gracefully!
                return None

        if not raw.get("ok"):
            return {
                "model_id": model_id,
                "name": spec.name,
                "short_name": spec.short_name,
                "group": spec.group,
                "text": "",
                "latency_ms": raw.get("latency_ms", 0.0),
                "rtf": None,
                "speed_x": None,
                "error": raw.get("error", "Unknown inference error"),
                "warnings": [],
                "evaluation": None,
            }

        text = clean_hallucination(raw.get("text", ""), raw.get("no_speech_prob"), audio_rms)
        eff_lang = resolved_language or (language if language != "auto" else "es")
        evaluation = evaluate_transcript(reference, text, eff_lang) if (reference.strip() and not interim) else None

        warnings: List[str] = []
        if not interim and eff_lang == "es" and text:
            en_markers = {"the", "and", "with", "this", "that", "have", "you", "when", "they", "from", "would"}
            toks = set(normalize_text(text).split())
            hits = toks.intersection(en_markers)
            if len(hits) >= 2:
                warnings.append(f"Possible English drift ({', '.join(sorted(hits)[:4])})")
        if evaluation and evaluation.get("negation_issues"):
            warnings.append("Negation mismatch: " + ", ".join(evaluation["negation_issues"]))

        return {
            "model_id": model_id,
            "name": spec.name,
            "short_name": spec.short_name,
            "group": spec.group,
            "text": text,
            "latency_ms": raw["latency_ms"],
            "rtf": raw["rtf"],
            "speed_x": raw["speed_x"],
            "detected_lang": raw.get("detected_lang"),
            "extra_note": raw.get("extra_note"),
            "warnings": warnings,
            "evaluation": evaluation,
            "interim": interim,
            "queued_remaining": self.workers[model_id].queued_depth() if model_id in self.workers else 0,
            "error": None,
        }

    def _infer_groq(self, wav_bytes: bytes, language: str):
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY missing")
        data = {
            "model": "whisper-large-v3-turbo",
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if language and language != "auto":
            data["language"] = language
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                data=data,
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            )
            resp.raise_for_status()
            j = resp.json()
            return (j.get("text") or "").strip(), j.get("language") or language


arena = ArenaOrchestrator()
atexit.register(arena.shutdown_all)


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(title="GING Live STT Arena", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _startup() -> None:
    threading.Thread(target=arena.start_all_workers, daemon=True).start()


@app.on_event("shutdown")
async def _shutdown() -> None:
    arena.shutdown_all()


def serialize_spec(s: ModelSpec) -> Dict[str, Any]:
    return {
        "id": s.id,
        "name": s.name,
        "short_name": s.short_name,
        "group": s.group,
        "runtime": s.runtime,
        "hardware": s.hardware,
        "params": s.params,
        "disk_mb": s.disk_mb,
        "license": s.license,
        "baseline_wer_es": s.baseline_wer_es,
        "baseline_noisy_wer_es": s.baseline_noisy_wer_es,
        "baseline_ms": s.baseline_ms,
        "default_enabled": s.default_enabled,
        "supports_interim": s.supports_interim,
        "languages": s.languages,
        "notes": s.notes,
        "status": s.status,
        "load_s": s.load_s,
        "error": s.error,
    }


@app.get("/api/health")
def api_health():
    ready = [s.id for s in MODEL_SPECS if s.status == "ready"]
    loading = [s.id for s in MODEL_SPECS if s.status == "loading"]
    return {
        "status": "ok",
        "version": "2.1.0",
        "isolated_workers": True,
        "startup_done": arena.startup_done,
        "ready_count": len(ready),
        "loading_count": len(loading),
        "ready": ready,
        "loading": loading,
        "cpu_threads_per_model": CPU_THREADS,
    }


@app.get("/api/models")
def api_models():
    return {
        "models": [serialize_spec(s) for s in MODEL_SPECS],
        "startup_done": arena.startup_done,
        "cpu_threads_per_model": CPU_THREADS,
    }


@app.get("/api/prompts")
def api_prompts():
    return {"prompts": CURATED_PROMPTS}


@app.post("/api/transcribe-stream")
async def api_transcribe_stream(
    audio: UploadFile = File(...),
    models: str = Form(""),
    language: str = Form("auto"),
    reference: str = Form(""),
    noise_snr: str = Form("clean"),
    vad_filter: str = Form("true"),
):
    raw_bytes = await audio.read()
    if not raw_bytes or len(raw_bytes) < 100:
        raise HTTPException(status_code=400, detail="Empty or too-short audio payload")

    requested = [m.strip() for m in models.split(",") if m.strip()] if models else [
        s.id for s in MODEL_SPECS if s.default_enabled
    ]
    selected = [m for m in requested if m in SPEC_BY_ID]
    if not selected:
        raise HTTPException(status_code=400, detail="No valid models selected")

    t_decode0 = time.perf_counter()
    try:
        audio_np = decode_audio_to_16k_mono(raw_bytes, audio.filename or "mic.webm")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}")
    decode_ms = round((time.perf_counter() - t_decode0) * 1000.0, 1)

    if audio_np.size < 1600:
        raise HTTPException(status_code=400, detail="Audio clip shorter than 0.1s")

    duration_s = round(float(audio_np.size) / 16000.0, 3)
    rms = float(np.sqrt(np.mean(audio_np ** 2)))
    peak = float(np.max(np.abs(audio_np)))
    dbfs = round(20.0 * math.log10(max(rms, 1e-7)), 1)

    noisy_preview_b64: Optional[str] = None
    if noise_snr and noise_snr.lower() != "clean":
        try:
            audio_np = inject_pink_noise(audio_np, float(noise_snr))
            noisy_preview_b64 = base64.b64encode(encode_wav_bytes(audio_np)).decode("ascii")
        except ValueError:
            pass

    use_vad = vad_filter.lower() in ("true", "1", "yes", "on")
    wav_for_cloud = encode_wav_bytes(audio_np) if "groq-whisper-turbo" in selected else None

    async def event_stream():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        start_payload = {
            "models": selected,
            "duration_s": duration_s,
            "decode_ms": decode_ms,
            "rms": round(rms, 5),
            "peak": round(peak, 4),
            "dbfs": dbfs,
            "noise_snr": noise_snr,
            "language": language,
            "vad_filter": use_vad,
            "noisy_audio_b64": noisy_preview_b64,
        }
        yield f"event: start\ndata: {json.dumps(start_payload, ensure_ascii=False)}\n\n"

        t_race0 = time.perf_counter()
        # In Auto mode, don't block fast models waiting for language detection!
        # Only language-hinted models (Canary, Moonshine) wait briefly for GPU language detection.
        lang_event = threading.Event()
        shared_lang: Dict[str, Optional[str]] = {"lang": None if language == "auto" else language}
        needs_lang_hint = any(m in LANG_HINT_MODELS for m in selected)
        if language != "auto":
            lang_event.set()
        elif GPU_REF_MODEL_ID not in selected and needs_lang_hint:
            def _bg_detect():
                shared_lang["lang"] = arena.detect_language_fast(audio_np) or "es"
                lang_event.set()
            arena.cloud_executor.submit(_bg_detect)

        def _dispatch(mid: str):
            resolved = shared_lang["lang"]
            if mid in LANG_HINT_MODELS and language == "auto":
                lang_event.wait(timeout=0.9)
                resolved = shared_lang["lang"] or "es"

            res = arena.infer_model(
                model_id=mid,
                audio=audio_np,
                duration_s=duration_s,
                audio_rms=rms,
                language=language,
                resolved_language=resolved,
                vad_filter=use_vad,
                reference=reference,
                interim=False,
                wav_bytes=wav_for_cloud,
            )
            if mid == GPU_REF_MODEL_ID and language == "auto" and not lang_event.is_set():
                det = (res or {}).get("detected_lang") or ""
                code = det.split(" ")[0].strip().lower() if det else ""
                shared_lang["lang"] = code or "es"
                lang_event.set()

            if res is not None:
                res["wall_ms"] = round((time.perf_counter() - t_race0) * 1000.0, 1)
                loop.call_soon_threadsafe(q.put_nowait, res)

        # Submit each model to ITS OWN dedicated single-model executor -> zero cross-model blocking!
        for mid in selected:
            if mid in arena.workers:
                arena.workers[mid].executor.submit(_dispatch, mid)
            else:
                arena.cloud_executor.submit(_dispatch, mid)

        completed = 0
        rank = 0
        total = len(selected)
        while completed < total:
            res = await q.get()
            completed += 1
            if not res.get("error"):
                rank += 1
                res["rank"] = rank
            else:
                res["rank"] = None
            yield f"event: model_done\ndata: {json.dumps(res, ensure_ascii=False)}\n\n"

        done_payload = {
            "total_models": total,
            "wall_total_ms": round((time.perf_counter() - t_race0) * 1000.0, 1),
        }
        yield f"event: complete\ndata: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/transcribe-live")
async def api_transcribe_live(
    audio: UploadFile = File(...),
    models: str = Form(""),
    language: str = Form("auto"),
    vad_filter: str = Form("true"),
):
    """
    Non-blocking mid-sentence interim preview endpoint (Vocalis-style live captions).
    Only runs on fast/idle models so slow models NEVER build up an interim backlog.
    """
    raw_bytes = await audio.read()
    if not raw_bytes or len(raw_bytes) < 200:
        return JSONResponse({"results": {}})

    requested = [m.strip() for m in models.split(",") if m.strip()] if models else []
    selected = [
        m for m in requested
        if m in SPEC_BY_ID and SPEC_BY_ID[m].supports_interim and m in arena.workers
    ]
    if not selected:
        return JSONResponse({"results": {}})

    try:
        audio_np = decode_audio_to_16k_mono(raw_bytes, audio.filename or "interim.webm")
    except Exception:
        return JSONResponse({"results": {}})

    if audio_np.size < 3200:
        return JSONResponse({"results": {}})

    duration_s = round(float(audio_np.size) / 16000.0, 3)
    rms = float(np.sqrt(np.mean(audio_np ** 2)))
    if rms < 0.003:
        return JSONResponse({"results": {}})

    use_vad = vad_filter.lower() in ("true", "1", "yes", "on")

    async def event_stream():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        # Only submit to currently idle workers so interim previews never pile up
        idle_models = [mid for mid in selected if not arena.workers[mid].is_busy()]
        if not idle_models:
            yield f"event: complete\ndata: {json.dumps({'count': 0})}\n\n"
            return

        lang_event = threading.Event()
        shared_lang: Dict[str, Optional[str]] = {"lang": None if language == "auto" else language}
        needs_lang_hint = any(m in LANG_HINT_MODELS for m in idle_models)
        if language != "auto":
            lang_event.set()
        elif GPU_REF_MODEL_ID not in idle_models and needs_lang_hint:
            def _bg_detect():
                shared_lang["lang"] = arena.detect_language_fast(audio_np) or "es"
                lang_event.set()
            arena.cloud_executor.submit(_bg_detect)

        def _dispatch(mid: str):
            resolved = shared_lang["lang"]
            if mid in LANG_HINT_MODELS and language == "auto":
                lang_event.wait(timeout=0.45)
                resolved = shared_lang["lang"] or "es"

            res = arena.infer_model(
                model_id=mid,
                audio=audio_np,
                duration_s=duration_s,
                audio_rms=rms,
                language=language,
                resolved_language=resolved,
                vad_filter=use_vad,
                reference="",
                interim=True,
            )
            if mid == GPU_REF_MODEL_ID and language == "auto" and not lang_event.is_set():
                det = (res or {}).get("detected_lang") or ""
                code = det.split(" ")[0].strip().lower() if det else ""
                shared_lang["lang"] = code or "es"
                lang_event.set()

            loop.call_soon_threadsafe(q.put_nowait, res)

        for mid in idle_models:
            arena.workers[mid].executor.submit(_dispatch, mid)

        done_cnt = 0
        for _ in range(len(idle_models)):
            res = await q.get()
            if res is not None and not res.get("error"):
                done_cnt += 1
                yield f"event: interim\ndata: {json.dumps(res, ensure_ascii=False)}\n\n"

        yield f"event: complete\ndata: {json.dumps({'count': done_cnt})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")
