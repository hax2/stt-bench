#!/usr/bin/env python3
"""
Isolated single-model STT worker process.
Each model runs in its OWN OS process (spawned via multiprocessing) so:
  - OpenMP / ONNX Runtime / CTranslate2 / sherpa-onnx / Vosk get a dedicated thread pool
    per model with ZERO cross-model thread-pool contention or Python GIL collisions.
  - Slow CPU models can NEVER starve or slow down fast models (GPU / Parakeet / FastConformer / Kroko).
"""
from __future__ import annotations

import json
import os
import pathlib
import time
import traceback
from typing import Any, Dict, Optional

# Enforce strict per-process thread caps BEFORE importing numpy / ORT / torch / ctranslate2
CPU_THREADS = int(os.environ.get("STT_CPU_THREADS", "4"))
os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(CPU_THREADS)
os.environ["ORT_NUM_THREADS"] = str(CPU_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(CPU_THREADS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("XDG_CACHE_HOME", "/root/.openclaw/cache")
os.environ.setdefault("HF_HOME", "/root/.openclaw/cache/huggingface")

import numpy as np

STT_MODELS_DIR = pathlib.Path(
    os.environ.get("STT_MODELS_DIR", "/root/.openclaw/cache/stt-models")
)

# Pin each CPU worker to 4 logical cores strictly within a single NUMA node
# (24 physical cores / 48 threads across 2 NUMA nodes: node0=0-11,24-35; node1=12-23,36-47)
# to eliminate cross-NUMA cache thrashing when racing all 14 models in parallel.
CORE_AFFINITY = {
    "parakeet-tdt-0.6b-v3":          {0, 1, 2, 3},
    "parakeet-tdt-0.6b-v3-sherpa":   {4, 5, 6, 7},
    "canary-180m-flash-sherpa":      {8, 9, 10, 11},
    "fastconformer-es-1424-sherpa":  {12, 13, 14, 15},
    "nemotron-3.5-0.6b-560ms":       {16, 17, 18, 19},
    "moonshine-base-es-sherpa":      {20, 21, 22, 23},
    "kroko-zipformer-es-sherpa":     {24, 25, 26, 27},
    "vosk-small-es":                 {28, 29, 30, 31},
    "moonshine-streaming":           {32, 33, 34, 35},
    "whisper-turbo-cpu":             {36, 37, 38, 39},
    "whisper-small-cpu":             {40, 41, 42, 43},
    "whisper-base-cpu":              {44, 45, 46, 47},
    "whisper-tiny-cpu":              {28, 29, 30, 31},
    "whisper-large-v3-gpu":          {0, 1, 24, 25},
}

CANARY_SUPPORTED_LANGS = {"en", "es", "de", "fr"}


def _apply_affinity(model_id: str) -> None:
    cores = CORE_AFFINITY.get(model_id)
    if cores and hasattr(os, "sched_setaffinity"):
        try:
            avail = os.sched_getaffinity(0)
            target = cores.intersection(avail)
            if target:
                os.sched_setaffinity(0, target)
        except Exception:
            pass


def _sherpa_offline_decode(rec: Any, audio: np.ndarray, options: Optional[Dict[str, str]] = None) -> str:
    stream = rec.create_stream()
    if options:
        for k, v in options.items():
            stream.set_option(k, v)
    stream.accept_waveform(16000, audio)
    rec.decode_stream(stream)
    return str(stream.result.text).strip()


def _sherpa_online_decode(rec: Any, audio: np.ndarray, options: Optional[Dict[str, str]] = None) -> str:
    stream = rec.create_stream()
    if options:
        for k, v in options.items():
            stream.set_option(k, v)
    stream.accept_waveform(16000, audio)
    # 0.6s silence tail ensures streaming chunks flush final words cleanly
    stream.accept_waveform(16000, np.zeros(int(16000 * 0.6), dtype=np.float32))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    res = rec.get_result(stream)
    if not isinstance(res, str):
        res = getattr(res, "text", str(res))
    return str(res).strip()


def _load_model(model_id: str) -> Any:
    silence = np.zeros(16000, dtype=np.float32)

    if model_id == "parakeet-tdt-0.6b-v3":
        import onnx_asr
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = CPU_THREADS
        opts.inter_op_num_threads = 1
        model = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v3",
            quantization="int8",
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        model.recognize(silence, sample_rate=16000)
        return model

    if model_id == "parakeet-tdt-0.6b-v3-sherpa":
        import sherpa_onnx
        d = STT_MODELS_DIR / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=CPU_THREADS,
            model_type="nemo_transducer",
        )
        _sherpa_offline_decode(rec, silence)
        return rec

    if model_id == "canary-180m-flash-sherpa":
        import sherpa_onnx
        d = STT_MODELS_DIR / "sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8"
        rec = sherpa_onnx.OfflineRecognizer.from_nemo_canary(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            src_lang="es",
            tgt_lang="es",
            num_threads=CPU_THREADS,
        )
        _sherpa_offline_decode(rec, silence, {"src_lang": "es", "tgt_lang": "es"})
        return rec

    if model_id == "fastconformer-es-1424-sherpa":
        import sherpa_onnx
        d = STT_MODELS_DIR / "sherpa-onnx-nemo-fast-conformer-transducer-es-1424-int8"
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=CPU_THREADS,
            model_type="nemo_transducer",
        )
        _sherpa_offline_decode(rec, silence)
        return rec

    if model_id == "nemotron-3.5-0.6b-560ms":
        import sherpa_onnx
        d = STT_MODELS_DIR / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=CPU_THREADS,
            model_type="nemo_transducer",
        )
        _sherpa_online_decode(rec, silence, {"language": "es"})
        return rec

    if model_id == "moonshine-base-es-sherpa":
        import sherpa_onnx
        d = STT_MODELS_DIR / "sherpa-onnx-moonshine-base-es-quantized-2026-02-27"
        rec = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=str(d / "encoder_model.ort"),
            decoder=str(d / "decoder_model_merged.ort"),
            tokens=str(d / "tokens.txt"),
            num_threads=CPU_THREADS,
        )
        _sherpa_offline_decode(rec, silence)
        return rec

    if model_id == "kroko-zipformer-es-sherpa":
        import sherpa_onnx
        d = STT_MODELS_DIR / "sherpa-onnx-streaming-zipformer-es-kroko-2025-08-06"
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(d / "encoder.onnx"),
            decoder=str(d / "decoder.onnx"),
            joiner=str(d / "joiner.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=CPU_THREADS,
        )
        _sherpa_online_decode(rec, silence)
        return rec

    if model_id == "vosk-small-es":
        import vosk
        vosk.SetLogLevel(-1)
        d = STT_MODELS_DIR / "vosk-model-small-es-0.42"
        model = vosk.Model(str(d))
        rec = vosk.KaldiRecognizer(model, 16000)
        rec.AcceptWaveform(np.zeros(16000, dtype=np.int16).tobytes())
        rec.FinalResult()
        return model

    if model_id == "moonshine-streaming":
        import moonshine_voice
        from moonshine_voice.transcriber import Transcriber
        bundle = {}
        for lang in ("es", "en"):
            mpath, march = moonshine_voice.get_model_for_language(lang)
            tr = Transcriber(model_path=mpath, model_arch=march)
            tr.transcribe_without_streaming([0.0] * 16000, 16000)
            bundle[lang] = {
                "transcriber": tr,
                "arch": moonshine_voice.model_arch_to_string(march),
            }
        return bundle

    from faster_whisper import WhisperModel
    repo_map = {
        "whisper-large-v3-gpu": ("Systran/faster-whisper-large-v3", "cuda", "float16"),
        "whisper-turbo-cpu":    ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "cpu", "int8"),
        "whisper-small-cpu":    ("Systran/faster-whisper-small", "cpu", "int8"),
        "whisper-base-cpu":     ("Systran/faster-whisper-base", "cpu", "int8"),
        "whisper-tiny-cpu":     ("Systran/faster-whisper-tiny", "cpu", "int8"),
    }
    if model_id not in repo_map:
        raise ValueError(f"Unknown local model_id: {model_id}")
    repo_id, device, compute_type = repo_map[model_id]
    kwargs: Dict[str, Any] = {"device": device, "compute_type": compute_type}
    if device == "cpu":
        kwargs["cpu_threads"] = CPU_THREADS
        kwargs["num_workers"] = 1
    model = WhisperModel(repo_id, **kwargs)
    # Warmup both decoder and Silero VAD with short silence
    segs, _ = model.transcribe(
        silence,
        language="es",
        beam_size=1,
        vad_filter=True,
        without_timestamps=True,
    )
    list(segs)
    return model


def _run_inference(model_id: str, obj: Any, req: Dict[str, Any]) -> Dict[str, Any]:
    cmd = req.get("cmd", "transcribe")
    audio: np.ndarray = req["audio"]

    # Ultra-fast language detection on GPU (~25-45ms) for auto-routing Canary / Moonshine
    if cmd == "detect_lang":
        t0 = time.perf_counter()
        try:
            lang, prob, _ = obj.detect_language(audio)
            return {
                "ok": True,
                "language": lang,
                "probability": round(float(prob), 3),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except Exception as exc:
            return {"ok": False, "language": "es", "error": str(exc)}

    language: str = req.get("language", "auto")
    vad_filter: bool = bool(req.get("vad_filter", True))
    is_interim: bool = bool(req.get("interim", False))
    duration_s: float = float(req.get("duration_s", max(len(audio) / 16000.0, 0.1)))

    t0 = time.perf_counter()
    detected_lang: Optional[str] = None
    extra_note: Optional[str] = None
    avg_no_speech: Optional[float] = None
    avg_logprob: Optional[float] = None

    if model_id == "parakeet-tdt-0.6b-v3":
        text = str(obj.recognize(audio, sample_rate=16000)).strip()
        detected_lang = "auto (25 EU)"

    elif model_id == "parakeet-tdt-0.6b-v3-sherpa":
        text = _sherpa_offline_decode(obj, audio)
        detected_lang = "auto (25 EU)"

    elif model_id == "canary-180m-flash-sherpa":
        resolved_lang = str(req.get("resolved_language") or language or "es").lower()
        c_lang = resolved_lang if resolved_lang in CANARY_SUPPORTED_LANGS else "es"
        if resolved_lang not in CANARY_SUPPORTED_LANGS and resolved_lang not in ("auto", ""):
            extra_note = f"Canary supports EN/ES/DE/FR; ran '{c_lang}'."
        text = _sherpa_offline_decode(obj, audio, {"src_lang": c_lang, "tgt_lang": c_lang})
        detected_lang = f"{c_lang} (Canary)"

    elif model_id == "fastconformer-es-1424-sherpa":
        text = _sherpa_offline_decode(obj, audio)
        detected_lang = "es (ES-only)"
        if language not in ("auto", "es", "", None):
            extra_note = "Spanish-only model; transcribed as ES."

    elif model_id == "nemotron-3.5-0.6b-560ms":
        n_lang = "auto" if (not language or language == "auto") else language
        text = _sherpa_online_decode(obj, audio, {"language": n_lang})
        detected_lang = "auto (multi)" if n_lang == "auto" else n_lang

    elif model_id == "moonshine-base-es-sherpa":
        text = _sherpa_offline_decode(obj, audio)
        detected_lang = "es (ES-only)"
        if language not in ("auto", "es", "", None):
            extra_note = "Spanish-only model; transcribed as ES."

    elif model_id == "kroko-zipformer-es-sherpa":
        text = _sherpa_online_decode(obj, audio)
        detected_lang = "es (ES-only)"
        if language not in ("auto", "es", "", None):
            extra_note = "Spanish-only model; transcribed as ES."

    elif model_id == "vosk-small-es":
        import vosk
        vrec = vosk.KaldiRecognizer(obj, 16000)
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        vrec.AcceptWaveform(pcm16)
        res = json.loads(vrec.FinalResult())
        text = str(res.get("text", "")).strip()
        detected_lang = "es (ES-only)"
        if language not in ("auto", "es", "", None):
            extra_note = "Spanish-only model; transcribed as ES."

    elif model_id == "moonshine-streaming":
        resolved_lang = req.get("resolved_language") or language
        m_lang = "en" if str(resolved_lang).lower().startswith("en") else "es"
        if resolved_lang not in ("es", "en", "auto", None, ""):
            extra_note = f"Moonshine local supports ES/EN; ran '{m_lang}'."
        entry = obj[m_lang]
        res = entry["transcriber"].transcribe_without_streaming(audio.tolist(), 16000)
        text = " ".join(line.text.strip() for line in res.lines).strip()
        detected_lang = f"{m_lang} ({entry['arch']})"

    else:
        fw_lang = None if (not language or language == "auto") else language
        if model_id == "whisper-large-v3-gpu":
            beam = 1 if is_interim else 5
        else:
            beam = 1
        vad_params = {"min_silence_duration_ms": 380, "threshold": 0.42, "speech_pad_ms": 220}
        segs_iter, info = obj.transcribe(
            audio,
            language=fw_lang,
            beam_size=beam,
            vad_filter=vad_filter,
            vad_parameters=vad_params if vad_filter else None,
            condition_on_previous_text=False,
            without_timestamps=True,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        segs = list(segs_iter)
        text = " ".join(s.text.strip() for s in segs).strip()
        if segs:
            avg_no_speech = round(sum(float(getattr(s, "no_speech_prob", 0.0)) for s in segs) / len(segs), 3)
            avg_logprob = round(sum(float(getattr(s, "avg_logprob", 0.0)) for s in segs) / len(segs), 3)
        if info and getattr(info, "language", None):
            prob = getattr(info, "language_probability", 0.0) or 0.0
            detected_lang = f"{info.language} ({int(prob * 100)}%)"

    latency_s = time.perf_counter() - t0
    return {
        "ok": True,
        "text": text,
        "latency_ms": round(latency_s * 1000.0, 1),
        "rtf": round(latency_s / max(duration_s, 0.1), 4),
        "speed_x": round(max(duration_s, 0.1) / max(latency_s, 0.001), 1),
        "detected_lang": detected_lang,
        "extra_note": extra_note,
        "no_speech_prob": avg_no_speech,
        "avg_logprob": avg_logprob,
    }


def worker_main(model_id: str, conn) -> None:
    """Persistent worker loop executed in its own spawned OS process."""
    _apply_affinity(model_id)
    t0 = time.perf_counter()
    try:
        obj = _load_model(model_id)
        load_s = round(time.perf_counter() - t0, 2)
        conn.send({"event": "ready", "model_id": model_id, "load_s": load_s})
    except Exception as exc:
        conn.send({
            "event": "init_error",
            "model_id": model_id,
            "error": str(exc),
            "trace": traceback.format_exc(),
        })
        return

    while True:
        try:
            req = conn.recv()
        except EOFError:
            break
        if req is None or req.get("cmd") == "shutdown":
            break
        req_id = req.get("req_id")
        try:
            res = _run_inference(model_id, obj, req)
            res["req_id"] = req_id
            conn.send(res)
        except Exception as exc:
            conn.send({
                "req_id": req_id,
                "ok": False,
                "error": str(exc),
                "text": "",
                "latency_ms": 0.0,
            })
