/* GING Live STT Comparison — Vocalis-Inspired Real-Time Multi-Model Client */
(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // Constants & Adaptive VAD (ported directly from Vocalis AAC)
  // -------------------------------------------------------------------------
  const WAVE_WEIGHTS = [0.52, 0.85, 1.0, 0.76, 0.58];
  const NEGATIONS_ES = new Set(["no", "nunca", "jamás", "jamas", "tampoco", "ni", "nada", "nadie", "sin"]);
  const NEGATIONS_EN = new Set([
    "no", "not", "never", "neither", "nor", "nothing", "nobody", "without",
    "don't", "dont", "can't", "cant", "won't", "wont", "didn't", "didnt",
    "doesn't", "doesnt", "isn't", "isnt", "aren't", "arent",
  ]);

  function createAdaptiveVad({ baseVoiceLevel = 9, baseQuietLevel = 5, windowSize = 180 } = {}) {
    const history = [];
    let calibratedFloor = 0;
    return {
      update(level, isActive = false) {
        const lv = Math.max(0, Math.min(100, Number(level) || 0));
        history.push(lv);
        if (history.length > windowSize) history.shift();

        if (history.length >= 8) {
          const sorted = [...history].sort((a, b) => a - b);
          const p20 = sorted[Math.floor(sorted.length * 0.20)];
          const p85 = sorted[Math.floor(sorted.length * 0.85)];
          const spread = p85 - p20;
          if (history.length <= 24 && !isActive && sorted[0] > baseQuietLevel && spread <= 10) {
            calibratedFloor = Math.min(36, p20);
          } else if (p20 <= calibratedFloor) {
            calibratedFloor = calibratedFloor * 0.80 + p20 * 0.20;
          } else {
            const rate = isActive ? 0.02 : 0.08;
            calibratedFloor = Math.min(36, calibratedFloor * (1 - rate) + p20 * rate);
          }
        }
        const voiceThreshold = Math.min(48, Math.max(baseVoiceLevel, Math.round(calibratedFloor * 1.55 + 7)));
        const quietThreshold = Math.min(voiceThreshold - 3, Math.max(baseQuietLevel, Math.round(calibratedFloor * 1.20 + 3)));
        return {
          noiseFloor: calibratedFloor,
          voiceThreshold,
          quietThreshold,
          isVoice: lv >= voiceThreshold,
          isQuiet: lv <= quietThreshold,
        };
      },
    };
  }

  // -------------------------------------------------------------------------
  // Application State
  // -------------------------------------------------------------------------
  const state = {
    mode: "live", // "live" | "race"
    liveView: "panels", // "panels" | "turns"
    language: "auto",
    models: [],
    selectedIds: new Set(),
    prompts: [],
    activePromptId: null,

    // Audio / MediaRecorder session
    isListening: false,
    isSpeechDetected: false,
    audioLevel: 0,
    voiceThreshold: 9,
    capture: null, // active capture context
    recStartMs: 0,
    lastBlob: null,
    lastBlobUrl: null,
    lastFilename: "mic.webm",
    noisyBlobUrl: null,

    // Live interim captions per model: { [model_id]: { text, wordsCount, updatedAt } }
    interimByModel: {},

    // All spoken turns in chronological order (shared by Live Panels, Synced Turns, Race & Leaderboard)
    turns: [],
    turnCounter: 0,
    raceTurn: null, // current turn in Single-Clip Race mode

    // Animation loop
    rafTimers: null,
  };

  // -------------------------------------------------------------------------
  // DOM Refs
  // -------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const elStatusPill = $("server-status-pill");
  const elStatusText = $("server-status-text");
  const elControlsCard = $("drop-zone");
  const elMicBtn = $("mic-btn");
  const elMicBtnIcon = $("mic-btn-icon");
  const elMicBtnLabel = $("mic-btn-label");
  const elMasterWave = $("master-wave");
  const elMicStatusText = $("mic-status-text");
  const elMicTimer = $("mic-timer");
  const elLevelFill = $("level-fill");
  const elLevelThresh = $("level-thresh");
  const elVadDebug = $("vad-debug");
  const elLangMore = $("lang-more");
  const elModeLive = $("mode-live-btn");
  const elModeRace = $("mode-race-btn");
  const elNoiseSelect = $("noise-select");
  const elVadFilterToggle = $("vad-filter-toggle");
  const elInterimToggle = $("interim-toggle");
  const elInterimOptWrap = $("interim-opt-wrap");
  const elAutoStopToggle = $("autostop-toggle");
  const elAutoStopOptWrap = $("autostop-opt-wrap");
  const elAudioUpload = $("audio-upload");
  const elRerunBtn = $("rerun-btn");
  const elClearAllBtn = $("clear-all-btn");
  const elRefDetails = $("ref-details");
  const elRefActiveBadge = $("ref-active-indicator");
  const elPromptPills = $("prompt-pills");
  const elRefInput = $("ref-input");
  const elRefClearBtn = $("ref-clear-btn");
  const elClipBar = $("clip-bar");
  const elClipAudio = $("clip-audio");
  const elClipStats = $("clip-stats");
  const elNoisyWrap = $("noisy-audio-wrap");
  const elNoisyAudio = $("noisy-audio");
  const elModelPills = $("model-pills");
  const elActiveCount = $("active-count");
  const elWorkspaceHeading = $("workspace-heading");
  const elWorkspaceSummary = $("workspace-summary");
  const elLiveViewSwitcher = $("live-view-switcher");
  const elViewPanelsBtn = $("view-panels-btn");
  const elViewTurnsBtn = $("view-turns-btn");
  const elExpandWrap = $("expand-wrap");
  const elExpandToggle = $("expand-panels-toggle");
  const elDiffWrap = $("diff-wrap");
  const elShowDiffToggle = $("show-diff-toggle");
  const elSortSelect = $("sort-select");
  const elPanelsGrid = $("panels-grid");
  const elSyncedTurnsView = $("synced-turns-view");
  const elLeaderboardSection = $("leaderboard-section");
  const elLeaderboardBody = $("leaderboard-body");
  const elExportJsonBtn = $("export-json-btn");

  // -------------------------------------------------------------------------
  // Text Normalization, WER / CER & Word-Level Diff
  // -------------------------------------------------------------------------
  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function normalizeText(text) {
    return (text || "")
      .toLowerCase()
      .trim()
      .replace(/[¿¡.,;:!?"'«»()\[\]{}—–\-…/]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function levenshteinAlign(refTokens, hypTokens) {
    const n = refTokens.length;
    const m = hypTokens.length;
    const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
    const bp = Array.from({ length: n + 1 }, () => new Uint8Array(m + 1));
    for (let i = 1; i <= n; i++) { dp[i][0] = i; bp[i][0] = 2; }
    for (let j = 1; j <= m; j++) { dp[0][j] = j; bp[0][j] = 3; }

    for (let i = 1; i <= n; i++) {
      const ri = refTokens[i - 1];
      for (let j = 1; j <= m; j++) {
        const hj = hypTokens[j - 1];
        if (ri === hj) {
          dp[i][j] = dp[i - 1][j - 1];
          bp[i][j] = 0;
        } else {
          const sub = dp[i - 1][j - 1] + 1;
          const del = dp[i - 1][j] + 1;
          const ins = dp[i][j - 1] + 1;
          const best = Math.min(sub, del, ins);
          dp[i][j] = best;
          bp[i][j] = best === sub ? 1 : best === del ? 2 : 3;
        }
      }
    }
    const ops = [];
    let i = n, j = m, subs = 0, dels = 0, ins = 0;
    while (i > 0 || j > 0) {
      const mv = bp[i][j];
      if (i > 0 && j > 0 && (mv === 0 || mv === 1)) {
        if (mv === 0) ops.push({ op: "eq", ref: refTokens[i - 1], hyp: hypTokens[j - 1] });
        else { subs++; ops.push({ op: "sub", ref: refTokens[i - 1], hyp: hypTokens[j - 1] }); }
        i--; j--;
      } else if (i > 0 && mv === 2) {
        dels++; ops.push({ op: "del", ref: refTokens[i - 1], hyp: "" }); i--;
      } else {
        ins++; ops.push({ op: "ins", ref: "", hyp: hypTokens[j - 1] }); j--;
      }
    }
    ops.reverse();
    const werPct = n > 0 ? Math.round(((subs + dels + ins) / n) * 1000) / 10 : null;
    return { ops, wer_pct: werPct, subs, dels, ins };
  }

  function computeCerPct(refNorm, hypNorm) {
    if (!refNorm) return null;
    const r = Array.from(refNorm);
    const h = Array.from(hypNorm);
    const n = r.length, m = h.length;
    let prev = Int32Array.from({ length: m + 1 }, (_, k) => k);
    for (let i = 1; i <= n; i++) {
      const curr = new Int32Array(m + 1);
      curr[0] = i;
      const ri = r[i - 1];
      for (let j = 1; j <= m; j++) {
        const cost = ri === h[j - 1] ? 0 : 1;
        curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
      }
      prev = curr;
    }
    return Math.round((prev[m] / Math.max(n, 1)) * 1000) / 10;
  }

  function evaluateClient(ref, hyp, lang) {
    const refNorm = normalizeText(ref);
    if (!refNorm) return null;
    const hypNorm = normalizeText(hyp);
    const refToks = refNorm.split(" ");
    const hypToks = hypNorm ? hypNorm.split(" ") : [];
    const aligned = levenshteinAlign(refToks, hypToks);
    const cerPct = computeCerPct(refNorm, hypNorm);
    const negSet = lang === "en" ? NEGATIONS_EN : NEGATIONS_ES;
    const negIssues = [];
    for (const neg of negSet) {
      const rc = refToks.filter((t) => t === neg).length;
      const hc = hypToks.filter((t) => t === neg).length;
      if (rc !== hc) negIssues.push(`'${neg}' (${rc}→${hc})`);
    }
    return {
      wer_pct: aligned.wer_pct,
      cer_pct: cerPct,
      subs: aligned.subs,
      dels: aligned.dels,
      ins: aligned.ins,
      ops: aligned.ops,
      negation_issues: negIssues,
    };
  }

  function renderDiffHtml(ops) {
    return ops
      .map((item) => {
        if (item.op === "eq") return `<span class="tok-eq">${escapeHtml(item.hyp)}</span>`;
        if (item.op === "sub") {
          return `<span class="tok-sub" title="Expected: ${escapeHtml(item.ref)}"><span class="exp">${escapeHtml(item.ref)}</span>${escapeHtml(item.hyp)}</span>`;
        }
        if (item.op === "del") return `<span class="tok-del" title="Missed word">${escapeHtml(item.ref)}</span>`;
        return `<span class="tok-ins" title="Extra word">${escapeHtml(item.hyp)}</span>`;
      })
      .join(" ");
  }

  function renderSettlingWords(text) {
    const words = String(text || "").trim().split(/\s+/).filter(Boolean);
    if (!words.length) return "";
    const stepMs = Math.min(34, Math.max(12, Math.floor(320 / words.length)));
    return words
      .map((w, idx) => {
        const d = Math.min(360, idx * stepMs);
        return `${idx > 0 ? " " : ""}<span class="aac-word is-settling" style="--word-delay:${d}ms">${escapeHtml(w)}</span>`;
      })
      .join("");
  }

  function renderWaveBarsHtml({ active = false, pulse = false, level = 0 } = {}) {
    const norm = Math.max(0, Math.min(100, Number(level) || 0)) / 100;
    const cls = `aac-voice-wave${active ? " is-active" : ""}${pulse ? " is-pulsing" : ""}`;
    const bars = WAVE_WEIGHTS.map((w) => {
      const style = active ? ` style="height:${Math.round(24 + Math.min(76, norm * w * 115))}%"` : "";
      return `<span class="aac-voice-wave-bar"${style}></span>`;
    }).join("");
    return `<span class="${cls}" aria-hidden="true">${bars}</span>`;
  }

  function latTagClass(rtf) {
    if (rtf == null) return "";
    if (rtf <= 0.20) return "fast";
    if (rtf <= 0.85) return "";
    if (rtf <= 1.05) return "slow";
    return "slower";
  }

  function werChipClass(wer) {
    if (wer <= 5) return "good";
    if (wer <= 15) return "mid";
    return "bad";
  }

  // -------------------------------------------------------------------------
  // SSE Streaming Helper
  // -------------------------------------------------------------------------
  async function postSSE(url, formData, handlers, signal) {
    const resp = await fetch(url, { method: "POST", body: formData, signal });
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const j = await resp.json();
        if (j.detail) msg = j.detail;
      } catch {}
      throw new Error(msg);
    }
    const contentType = resp.headers.get("content-type") || "";
    if (!contentType.includes("text/event-stream")) return;

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        let ev = "message";
        const dataLines = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) ev = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (dataLines.length > 0) {
          try {
            const parsed = JSON.parse(dataLines.join("\n"));
            if (handlers[ev]) handlers[ev](parsed);
          } catch (e) {
            console.error("SSE parse error", e);
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Audio Capture (Vocalis Off-Main-Thread MediaRecorder + Adaptive VAD)
  // -------------------------------------------------------------------------
  function pickMimeType() {
    const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
    return candidates.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
  }

  function extForMime(mime) {
    if (!mime) return "webm";
    if (mime.includes("mp4")) return "m4a";
    if (mime.includes("ogg")) return "ogg";
    return "webm";
  }

  async function startListening() {
    if (state.isListening) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert("Microphone access requires HTTPS or localhost.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      try { await audioCtx.resume(); } catch {}

      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 512;
      source.connect(analyser);

      const mimeType = pickMimeType();
      const vadTracker = createAdaptiveVad();
      const samples = new Uint8Array(analyser.fftSize);

      const cap = {
        closed: false,
        stream,
        audioCtx,
        analyser,
        mimeType,
        recorder: null,
        segment: null,
        active: false,
        voiceStart: 0,
        activeStart: 0,
        lastVoice: 0,
        started: performance.now(),
        meterRaf: null,
      };
      state.capture = cap;
      state.isListening = true;
      state.isSpeechDetected = false;
      state.recStartMs = performance.now();

      const MIN_VOICE_MS = 180;
      const PAUSE_TRIGGER_MS = 920;
      const SOFT_LIMIT_MS = 10500;
      const HARD_LIMIT_MS = 16000;
      const IDLE_RESET_MS = 5500;

      const startSegment = () => {
        if (cap.closed) return;
        const seg = {
          chunks: [],
          voice: Boolean(cap.active),
          reason: "pause",
          lastInterimAt: 0,
          interimInFlight: false,
          interimCtrl: null,
        };
        const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
        cap.recorder = recorder;
        cap.segment = seg;
        cap.started = performance.now();
        if (cap.active) cap.activeStart = cap.started;

        recorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) seg.chunks.push(ev.data);
        };

        recorder.onstop = () => {
          seg.interimCtrl?.abort();
          if (seg.chunks.length === 0) return;
          const shouldSend = state.mode === "race"
            ? seg.reason !== "cancel"
            : seg.voice && seg.reason !== "idle" && seg.reason !== "cancel";
          if (!shouldSend) return;

          const blob = new Blob(seg.chunks, { type: recorder.mimeType || mimeType || "audio/webm" });
          if (blob.size < 900) return;
          const fname = `turn_${Date.now()}.${extForMime(blob.type)}`;
          setLastClip(blob, fname);
          dispatchFinalTurn(blob, fname);
        };

        recorder.start(150);
      };

      const rotateSegment = (reason) => {
        const prevRec = cap.recorder;
        const prevSeg = cap.segment;
        if (!prevRec || prevRec.state !== "recording") return;
        if (prevSeg) {
          prevSeg.reason = reason;
          prevSeg.interimCtrl?.abort();
          if (reason === "idle") prevSeg.voice = false;
        }
        // Start next segment BEFORE stopping previous one -> zero dropped words!
        if (!cap.closed && state.mode === "live") startSegment();
        prevRec.stop();
      };

      startSegment();

      const meterLoop = () => {
        if (cap.closed) return;
        analyser.getByteTimeDomainData(samples);
        let sumSq = 0;
        for (let i = 0; i < samples.length; i++) {
          const v = (samples[i] - 128) / 128;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / samples.length);
        const level = Math.min(100, Math.round(rms * 360));
        const vad = vadTracker.update(level, cap.active || Boolean(cap.voiceStart));
        const now = performance.now();

        state.audioLevel = level;
        state.voiceThreshold = vad.voiceThreshold;
        updateMeterUi(level, vad);

        // Update elapsed timer in Race mode
        if (state.mode === "race") {
          const elSec = (now - state.recStartMs) / 1000;
          const mm = String(Math.floor(elSec / 60)).padStart(2, "0");
          const ss = (elSec % 60).toFixed(1).padStart(4, "0");
          elMicTimer.textContent = `${mm}:${ss}`;
        }

        // VAD Logic
        if (vad.isVoice) {
          if (!cap.voiceStart) cap.voiceStart = now;
          cap.lastVoice = now;
          if (now - cap.voiceStart >= MIN_VOICE_MS) {
            if (cap.segment) cap.segment.voice = true;
            if (!cap.active) {
              cap.active = true;
              cap.activeStart = cap.voiceStart || now;
              state.isSpeechDetected = true;
              updateMicBarText();
              updateAllLiveCaptions();
            }
          }
        } else {
          if (!cap.active && (vad.isQuiet || now - cap.lastVoice > 120)) {
            cap.voiceStart = 0;
          }
          const silenceDur = now - cap.lastVoice;
          const activeDur = cap.active ? now - (cap.activeStart || cap.started) : 0;

          if (state.mode === "live") {
            const hitPause = silenceDur >= PAUSE_TRIGGER_MS;
            const hitSoftBreath = activeDur >= SOFT_LIMIT_MS && silenceDur >= 240;
            if (cap.active && (hitPause || hitSoftBreath)) {
              cap.active = false;
              cap.activeStart = 0;
              cap.voiceStart = 0;
              state.isSpeechDetected = false;
              state.interimByModel = {};
              updateMicBarText();
              rotateSegment(hitPause ? "pause" : "soft_limit");
              updateAllLiveCaptions();
            } else if (!cap.active && now - cap.started >= IDLE_RESET_MS) {
              // Flush silent buffer periodically so recordings stay short and snappy
              rotateSegment("idle");
            }
          } else if (state.mode === "race" && elAutoStopToggle.checked) {
            if (cap.active && silenceDur >= 1100 && activeDur >= 450) {
              stopListening(true);
              return;
            }
          }
        }

        // Hard limit in Live Stream mode (continuous non-stop monologue > 16s)
        if (state.mode === "live" && cap.active && now - (cap.activeStart || cap.started) >= HARD_LIMIT_MS) {
          cap.activeStart = now;
          state.interimByModel = {};
          rotateSegment("hard_limit");
          updateAllLiveCaptions();
        }

        // Vocalis-style mid-sentence interim previews (~every 750ms while actively speaking)
        if (state.mode === "live" && cap.active && elInterimToggle.checked) {
          const seg = cap.segment;
          const activeDur = now - (cap.activeStart || cap.started);
          if (
            seg &&
            !seg.interimInFlight &&
            activeDur >= 650 &&
            now - seg.lastInterimAt >= 750 &&
            seg.chunks.length >= 3
          ) {
            const snap = new Blob(seg.chunks, { type: cap.recorder?.mimeType || mimeType || "audio/webm" });
            if (snap.size >= 1100) {
              seg.lastInterimAt = now;
              seg.interimInFlight = true;
              const ctrl = new AbortController();
              seg.interimCtrl = ctrl;
              dispatchInterimSnapshot(snap, ctrl.signal).finally(() => {
                seg.interimInFlight = false;
              });
            }
          }
        }

        cap.meterRaf = requestAnimationFrame(meterLoop);
      };

      cap.meterRaf = requestAnimationFrame(meterLoop);
      updateControlsUi();
      updateAllLiveCaptions();
    } catch (err) {
      alert(`Could not access microphone: ${err.message || err}`);
    }
  }

  function stopListening(sendCurrent = true) {
    const cap = state.capture;
    if (!cap) return;
    cap.closed = true;
    state.capture = null;
    state.isListening = false;
    state.isSpeechDetected = false;
    state.audioLevel = 0;
    state.interimByModel = {};

    if (cap.meterRaf) cancelAnimationFrame(cap.meterRaf);
    if (cap.segment) {
      cap.segment.interimCtrl?.abort();
      if (!sendCurrent) cap.segment.reason = "cancel";
      else if (state.mode === "race") cap.segment.reason = "manual_stop";
    }
    try {
      if (cap.recorder && cap.recorder.state === "recording") cap.recorder.stop();
    } catch {}
    try { cap.stream.getTracks().forEach((t) => t.stop()); } catch {}
    try { cap.audioCtx.close(); } catch {}

    elLevelFill.style.width = "0%";
    elLevelFill.classList.remove("voice");
    elVadDebug.textContent = "Adaptive VAD";
    updateControlsUi();
    updateAllLiveCaptions();
  }

  function updateMeterUi(level, vad) {
    elLevelFill.style.width = `${Math.min(100, level)}%`;
    elLevelFill.classList.toggle("voice", vad.isVoice);
    elLevelThresh.style.left = `${Math.min(95, vad.voiceThreshold)}%`;
    elVadDebug.textContent = `lvl ${level} · thr ${vad.voiceThreshold}${vad.isVoice ? " · VOICE" : ""}`;

    // Animate top voice wave bars
    const bars = elMasterWave.querySelectorAll(".aac-voice-wave-bar");
    elMasterWave.classList.toggle("is-active", vad.isVoice);
    const norm = Math.max(0, Math.min(100, level)) / 100;
    bars.forEach((b, idx) => {
      b.style.height = vad.isVoice
        ? `${Math.round(24 + Math.min(76, norm * WAVE_WEIGHTS[idx] * 115))}%`
        : "26%";
    });
  }

  function updateMicBarText() {
    if (!state.isListening) {
      elMicStatusText.textContent = state.mode === "live"
        ? "Ready — click Start Listening or press Space"
        : "Ready — click Record Phrase or press Space";
      return;
    }
    if (state.mode === "live") {
      elMicStatusText.textContent = state.isSpeechDetected
        ? "Capturing voice… (streaming live)"
        : "Listening — speak naturally, pause to settle each sentence";
    } else {
      elMicStatusText.textContent = state.isSpeechDetected
        ? "Recording voice… click Stop or press Space to race"
        : "Recording… speak your test sentence";
    }
  }

  function updateControlsUi() {
    elControlsCard.classList.toggle("is-listening", state.isListening);
    elMicBtn.setAttribute("aria-pressed", String(state.isListening));
    elMicBtn.classList.remove("active", "recording-race");

    if (state.isListening) {
      if (state.mode === "live") {
        elMicBtn.classList.add("active");
        elMicBtnLabel.textContent = "Pause Listening";
        elMicBtnIcon.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="2" y1="2" x2="22" y2="22"/><path d="M18.89 13.23A7.12 7.12 0 0 0 19 12v-2"/><path d="M5 10v2a7 7 0 0 0 12 5"/><path d="M15 9.34V5a3 3 0 0 0-5.68-1.33"/><path d="M9 9v3a3 3 0 0 0 5.12 2.12"/><line x1="12" y1="19" x2="12" y2="22"/></svg>`;
        elMicTimer.classList.add("hidden");
      } else {
        elMicBtn.classList.add("recording-race");
        elMicBtnLabel.textContent = "Stop & Race";
        elMicBtnIcon.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2.5"/></svg>`;
        elMicTimer.classList.remove("hidden");
      }
    } else {
      elMicBtnLabel.textContent = state.mode === "live" ? "Start Listening" : "Record Phrase";
      elMicBtnIcon.innerHTML = `<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/></svg>`;
      elMicTimer.classList.add("hidden");
    }
    updateMicBarText();
  }

  function setLastClip(blob, filename) {
    if (state.lastBlobUrl) URL.revokeObjectURL(state.lastBlobUrl);
    state.lastBlob = blob;
    state.lastFilename = filename || "mic.webm";
    state.lastBlobUrl = URL.createObjectURL(blob);
    elClipAudio.src = state.lastBlobUrl;
    elClipBar.classList.remove("hidden");
    elRerunBtn.disabled = false;
    elNoisyWrap.classList.add("hidden");
  }

  // -------------------------------------------------------------------------
  // Interim Snapshot Streaming (Vocalis Live Captions)
  // -------------------------------------------------------------------------
  async function dispatchInterimSnapshot(blob, signal) {
    const selected = getSelectedModelIds();
    if (!selected.length) return;

    const fd = new FormData();
    fd.append("audio", blob, `interim.${extForMime(blob.type)}`);
    fd.append("models", selected.join(","));
    fd.append("language", state.language);
    fd.append("vad_filter", elVadFilterToggle.checked ? "true" : "false");

    try {
      await postSSE("./api/transcribe-live", fd, {
        interim: (res) => {
          if (!state.isListening || !state.isSpeechDetected) return;
          const clean = (res.text || "").trim();
          if (!clean) return;
          const prev = state.interimByModel[res.model_id];
          const prevWords = prev ? prev.text.split(/\s+/).length : 0;
          state.interimByModel[res.model_id] = {
            text: clean,
            prevWords,
            latency_ms: res.latency_ms,
          };
          updatePanelLiveCaption(res.model_id);
        },
      }, signal);
    } catch {
      // Aborted when turn finalized -> normal
    }
  }

  // -------------------------------------------------------------------------
  // Finalized Utterance Dispatch (Live Stream & Single-Clip Race)
  // -------------------------------------------------------------------------
  async function dispatchFinalTurn(blob, filename) {
    const selected = getSelectedModelIds();
    if (!selected.length) return;

    state.turnCounter += 1;
    const turnNo = state.turnCounter;
    const reference = elRefInput.value.trim();
    const noiseSnr = elNoiseSelect.value;
    const vadFilter = elVadFilterToggle.checked;
    const blobUrl = URL.createObjectURL(blob);

    const turn = {
      turnNo,
      timeStr: new Date().toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      filename,
      blob,
      blobUrl,
      duration_s: null,
      dbfs: null,
      language: state.language,
      noise_snr: noiseSnr,
      vad_filter: vadFilter,
      reference,
      selected: selected.slice(),
      running: new Set(selected),
      results: {},
      startMs: performance.now(),
      wall_total_ms: null,
      finished: false,
    };

    state.turns.push(turn);
    if (state.turns.length > 50) {
      const removed = state.turns.shift();
      if (removed && removed.blobUrl) URL.revokeObjectURL(removed.blobUrl);
    }
    state.raceTurn = turn;

    if (state.mode === "live") {
      elWorkspaceSummary.textContent = `${state.turns.length} ${state.turns.length === 1 ? "sentence" : "sentences"} · transcribing #${turnNo} in parallel…`;
      renderWorkspace();
    } else {
      elWorkspaceSummary.textContent = `Racing ${selected.length} models in parallel…`;
      renderWorkspace();
    }
    startLiveTimersLoop();

    const fd = new FormData();
    fd.append("audio", blob, filename || "mic.webm");
    fd.append("models", selected.join(","));
    fd.append("language", state.language);
    fd.append("reference", reference);
    fd.append("noise_snr", noiseSnr);
    fd.append("vad_filter", vadFilter ? "true" : "false");

    try {
      await postSSE("./api/transcribe-stream", fd, {
        start: (meta) => {
          turn.duration_s = meta.duration_s;
          turn.dbfs = meta.dbfs;
          elClipStats.textContent = `Turn #${turnNo} · ${meta.duration_s.toFixed(2)}s · ${meta.dbfs} dBFS · decode ${meta.decode_ms}ms`;
          if (meta.noisy_audio_b64) {
            if (state.noisyBlobUrl) URL.revokeObjectURL(state.noisyBlobUrl);
            const bin = atob(meta.noisy_audio_b64);
            const arr = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
            state.noisyBlobUrl = URL.createObjectURL(new Blob([arr], { type: "audio/wav" }));
            elNoisyAudio.src = state.noisyBlobUrl;
            elNoisyWrap.classList.remove("hidden");
          } else {
            elNoisyWrap.classList.add("hidden");
          }
        },
        model_done: (res) => {
          turn.running.delete(res.model_id);
          res.settledNow = true;
          turn.results[res.model_id] = res;
          // Clear interim for this model once finalized
          delete state.interimByModel[res.model_id];

          if (state.mode === "live" && state.liveView === "panels") {
            updateSingleLivePanel(res.model_id);
          } else {
            renderWorkspace();
          }
          renderLeaderboard();
          // Clear settledNow flag after animation so future re-renders don't re-animate
          setTimeout(() => { res.settledNow = false; }, 500);
        },
        complete: (done) => {
          turn.finished = true;
          turn.running.clear();
          turn.wall_total_ms = done.wall_total_ms;
          const fastest = Object.values(turn.results)
            .filter((r) => !r.error && r.text)
            .sort((a, b) => a.latency_ms - b.latency_ms)[0];
          const fastNote = fastest ? `Fastest: ${fastest.short_name} (${Math.round(fastest.latency_ms)} ms · ${fastest.rtf}× RT)` : "Complete";
          elWorkspaceSummary.textContent = state.mode === "live"
            ? `${state.turns.length} ${state.turns.length === 1 ? "sentence" : "sentences"} · Last: ${fastNote}`
            : `${fastNote} · Wall ${Math.round(done.wall_total_ms)} ms`;
          renderWorkspace();
          renderLeaderboard();
        },
      });
    } catch (err) {
      turn.running.clear();
      turn.finished = true;
      elWorkspaceSummary.textContent = `Error: ${err.message}`;
      renderWorkspace();
    }
  }

  // -------------------------------------------------------------------------
  // Live Stopwatch Loop (Race mode & Pending turn indicators)
  // -------------------------------------------------------------------------
  function startLiveTimersLoop() {
    if (state.rafTimers) cancelAnimationFrame(state.rafTimers);
    const tick = () => {
      let any = false;
      const now = performance.now();

      if (state.mode === "race" && state.raceTurn && state.raceTurn.running.size > 0) {
        any = true;
        const elMs = now - state.raceTurn.startMs;
        for (const mid of state.raceTurn.running) {
          const tEl = document.querySelector(`[data-race-timer="${mid}"]`);
          if (tEl) tEl.textContent = `${Math.round(elMs)} ms…`;
          const bEl = document.querySelector(`[data-race-bar="${mid}"]`);
          if (bEl) {
            const durMs = (state.raceTurn.duration_s || 3.0) * 1000;
            bEl.style.width = `${Math.min(100, (elMs / (durMs * 1.5)) * 100).toFixed(1)}%`;
          }
        }
      } else if (state.mode === "live") {
        for (const t of state.turns) {
          if (t.running.size > 0) {
            any = true;
            const elMs = Math.round(now - t.startMs);
            for (const mid of t.running) {
              const pEl = document.querySelector(`[data-pending-timer="${mid}-${t.turnNo}"]`);
              if (pEl) pEl.textContent = `Confirming… ${elMs} ms`;
            }
          }
        }
      }

      if (any) state.rafTimers = requestAnimationFrame(tick);
      else state.rafTimers = null;
    };
    state.rafTimers = requestAnimationFrame(tick);
  }

  // -------------------------------------------------------------------------
  // Model Selection & Sorting Helpers
  // -------------------------------------------------------------------------
  function getSelectedModelIds() {
    return state.models.filter((m) => state.selectedIds.has(m.id)).map((m) => m.id);
  }

  function getOrderedSpecs() {
    const specs = state.models.filter((m) => state.selectedIds.has(m.id));
    const sortMode = elSortSelect.value;
    if (sortMode === "default") return specs;

    const avgStat = (mid) => {
      let latSum = 0, latCnt = 0, werSum = 0, werCnt = 0;
      const sourceTurns = state.mode === "race" && state.raceTurn ? [state.raceTurn] : state.turns;
      for (const t of sourceTurns) {
        const r = t.results[mid];
        if (r && !r.error) {
          latSum += r.latency_ms;
          latCnt++;
          if (r.evaluation && r.evaluation.wer_pct != null) {
            werSum += r.evaluation.wer_pct;
            werCnt++;
          }
        }
      }
      return {
        avgLat: latCnt ? latSum / latCnt : 1e9,
        avgWer: werCnt ? werSum / werCnt : 1e9,
      };
    };

    return specs.slice().sort((a, b) => {
      const sa = avgStat(a.id);
      const sb = avgStat(b.id);
      if (sortMode === "accuracy" && sa.avgWer !== sb.avgWer) return sa.avgWer - sb.avgWer;
      return sa.avgLat - sb.avgLat;
    });
  }

  // -------------------------------------------------------------------------
  // Rendering: Model Pills & Prompts
  // -------------------------------------------------------------------------
  function renderModelPills() {
    elModelPills.innerHTML = "";
    for (const m of state.models) {
      const selected = state.selectedIds.has(m.id);
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = `model-pill ${selected ? "selected" : ""} ${
        m.group === "server_gpu" ? "group-gpu" : m.group === "cloud" ? "group-cloud" : ""
      }`;
      pill.title = `${m.name} (${m.runtime} · ${m.hardware})\n${m.notes}`;
      const dotCls = m.status === "ready" ? "ready" : m.status === "error" ? "error" : "";
      const meta = m.group === "server_gpu" ? "GPU" : m.group === "cloud" ? "Cloud" : `${m.disk_mb} MB`;
      pill.innerHTML = `
        <span class="m-dot ${dotCls}"></span>
        <span>${escapeHtml(m.short_name)}</span>
        <span class="m-meta">${escapeHtml(meta)}</span>
      `;
      pill.addEventListener("click", () => {
        if (state.selectedIds.has(m.id)) {
          if (state.selectedIds.size > 1) state.selectedIds.delete(m.id);
        } else {
          state.selectedIds.add(m.id);
        }
        renderModelPills();
        renderWorkspace();
      });
      elModelPills.appendChild(pill);
    }
    elActiveCount.textContent = `${state.selectedIds.size} active`;
  }

  function renderPrompts() {
    elPromptPills.innerHTML = "";
    for (const p of state.prompts) {
      if (state.language !== "auto" && state.language !== p.lang && (state.language === "es" || state.language === "en")) {
        continue;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `prompt-pill ${state.activePromptId === p.id ? "active" : ""}`;
      btn.textContent = p.tag;
      btn.title = `${p.text}\n(${p.note})`;
      btn.addEventListener("click", () => {
        if (state.activePromptId === p.id) {
          state.activePromptId = null;
          elRefInput.value = "";
        } else {
          state.activePromptId = p.id;
          elRefInput.value = p.text;
        }
        renderPrompts();
        onGlobalReferenceChanged();
      });
      elPromptPills.appendChild(btn);
    }
  }

  function onGlobalReferenceChanged() {
    const ref = elRefInput.value.trim();
    elRefActiveBadge.classList.toggle("hidden", !ref);
    if (state.raceTurn) {
      applyReferenceToTurn(state.raceTurn, ref);
      renderWorkspace();
      renderLeaderboard();
    }
  }

  function applyReferenceToTurn(turn, ref) {
    turn.reference = ref;
    const effLang = turn.language === "en" ? "en" : "es";
    for (const res of Object.values(turn.results)) {
      if (!res.error) {
        res.evaluation = ref ? evaluateClient(ref, res.text, effLang) : null;
        res.warnings = (res.warnings || []).filter((w) => !w.startsWith("Negation mismatch"));
        if (res.evaluation && res.evaluation.negation_issues.length > 0) {
          res.warnings.push("Negation mismatch: " + res.evaluation.negation_issues.join(", "));
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Rendering: Vocalis Live Transcription Panels (Incremental, Auto-Scrolling)
  // -------------------------------------------------------------------------
  function buildLiveCaptionInnerHtml(mid) {
    const interim = state.interimByModel[mid];
    const pendingTurns = state.turns.filter((t) => t.running.has(mid));

    if (interim && interim.text) {
      const words = interim.text.split(/\s+/).filter(Boolean);
      const htmlWords = words.map((w, idx) => {
        const isFresh = idx >= Math.max(0, words.length - 2);
        return `${idx > 0 ? " " : ""}<span class="aac-stream-word${isFresh ? " is-fresh" : ""}">${escapeHtml(w)}</span>`;
      }).join("");
      return `
        <div class="aac-live-stream-box">
          <p class="aac-live-stream">${htmlWords}<span class="aac-stream-caret" aria-hidden="true"></span></p>
        </div>
      `;
    }

    if (state.isListening && state.isSpeechDetected) {
      const spec = state.models.find((m) => m.id === mid);
      const label = spec && spec.supports_interim ? "Capturing voice…" : "Capturing (will transcribe on pause)…";
      return `
        <div class="aac-live-capturing">
          ${renderWaveBarsHtml({ active: true, level: state.audioLevel })}
          <span class="aac-word-ghost-track">
            <span class="aac-word-ghost w-short"></span>
            <span class="aac-word-ghost w-med"></span>
            <span class="aac-word-ghost w-long"></span>
          </span>
          <span>${escapeHtml(label)}</span>
        </div>
      `;
    }

    if (pendingTurns.length > 0) {
      const latest = pendingTurns[pendingTurns.length - 1];
      const qNote = pendingTurns.length > 1 ? ` (${pendingTurns.length} queued)` : "";
      return `
        <div class="aac-live-capturing">
          ${renderWaveBarsHtml({ pulse: true })}
          <span class="aac-word-ghost-track">
            <span class="aac-word-ghost w-short"></span>
            <span class="aac-word-ghost w-med"></span>
          </span>
          <span data-pending-timer="${mid}-${latest.turnNo}">Confirming…${qNote}</span>
        </div>
      `;
    }

    return "";
  }

  function updatePanelLiveCaption(mid) {
    if (state.mode !== "live" || state.liveView !== "panels") return;
    const card = elPanelsGrid.querySelector(`[data-panel-id="${mid}"]`);
    if (!card) return;
    const slot = card.querySelector("[data-live-slot]");
    if (!slot) return;
    slot.innerHTML = buildLiveCaptionInnerHtml(mid);
    const isLive = Boolean(state.interimByModel[mid] || (state.isListening && state.isSpeechDetected));
    card.classList.toggle("is-streaming-live", isLive);

    const vp = card.querySelector(".aac-transcript-viewport");
    if (vp) {
      const nearBottom = vp.scrollHeight - vp.scrollTop - vp.clientHeight < 64;
      if (nearBottom) vp.scrollTop = vp.scrollHeight;
    }
  }

  function updateAllLiveCaptions() {
    if (state.mode !== "live" || state.liveView !== "panels") return;
    for (const mid of getSelectedModelIds()) updatePanelLiveCaption(mid);
  }

  function renderLivePanelInner(spec) {
    const mid = spec.id;
    const hwCls = spec.group === "server_gpu" ? "gpu" : spec.group === "cloud" ? "cloud" : "";
    const modelTurns = state.turns.filter((t) => t.selected.includes(mid));
    const doneTurns = modelTurns.filter((t) => t.results[mid] && !t.results[mid].error);
    const pendingTurns = modelTurns.filter((t) => t.running.has(mid));
    const isStreaming = Boolean(state.interimByModel[mid] || (state.isListening && state.isSpeechDetected));

    // Header right status pill (Vocalis style)
    let statusBadgeHtml = `<span class="aac-transcript-label">Ready</span>`;
    if (isStreaming) {
      statusBadgeHtml = `<span class="aac-transcript-label is-live">${renderWaveBarsHtml({ active: true, level: state.audioLevel })}<span>Live</span></span>`;
    } else if (pendingTurns.length > 0) {
      statusBadgeHtml = `<span class="aac-transcript-label is-live">${renderWaveBarsHtml({ pulse: true })}<span>Confirming…</span></span>`;
    } else if (doneTurns.length > 0) {
      const avgMs = Math.round(doneTurns.reduce((s, t) => s + t.results[mid].latency_ms, 0) / doneTurns.length);
      const avgRtf = (doneTurns.reduce((s, t) => s + (t.results[mid].rtf || 0), 0) / doneTurns.length).toFixed(2);
      const fastCls = Number(avgRtf) <= 0.20 ? " is-fast" : "";
      statusBadgeHtml = `<span class="aac-transcript-label is-done${fastCls}">${avgMs} ms · ${avgRtf}× RT</span>`;
    }

    const queueBadgeHtml = pendingTurns.length > 1
      ? `<span class="queue-pill">${pendingTurns.length} queued</span>`
      : "";

    // Chronological sentence rows (clean top -> bottom!)
    let bodyHtml = "";
    if (modelTurns.length === 0) {
      bodyHtml = `<div class="aac-empty-state">${state.isListening ? "Listening for speech…" : "Click Start Listening and speak one or more sentences…"}</div>`;
    } else {
      const items = modelTurns
        .map((t) => {
          const res = t.results[mid];
          const num = String(t.turnNo).padStart(2, "0");
          if (!res) {
            return `<li class="sentence-item"><span class="sentence-idx">${num}</span><span class="sentence-body is-pending" data-pending-timer="${mid}-${t.turnNo}">Transcribing…</span></li>`;
          }
          if (res.error) {
            return `<li class="sentence-item"><span class="sentence-idx">${num}</span><span class="sentence-body" style="color:var(--danger)">${escapeHtml(res.error)}</span></li>`;
          }
          if (!res.text) {
            return `<li class="sentence-item"><span class="sentence-idx">${num}</span><span class="sentence-body is-pending">(silence)</span></li>`;
          }
          const txtHtml = res.settledNow ? renderSettlingWords(res.text) : escapeHtml(res.text);
          const lCls = latTagClass(res.rtf);
          const rankIcon = res.rank === 1 ? " 🥇" : "";
          const warnTxt = res.warnings && res.warnings.length ? `<span class="lat-tag slower" title="${escapeHtml(res.warnings.join('; '))}">⚠</span>` : "";
          return `
            <li class="sentence-item">
              <span class="sentence-idx">${num}</span>
              <span class="sentence-body">
                ${txtHtml}
                <span class="sentence-meta-inline">
                  <span class="lat-tag ${lCls}" title="RTF ${res.rtf}×">${Math.round(res.latency_ms)}ms${rankIcon}</span>
                  ${warnTxt}
                </span>
              </span>
            </li>
          `;
        })
        .join("");
      bodyHtml = `<ol class="sentence-list">${items}</ol>`;
    }

    const liveSlotHtml = buildLiveCaptionInnerHtml(mid);

    return `
      <div class="aac-hearing-header">
        <div class="aac-hearing-title-wrap">
          <h3 class="aac-hearing-title" title="${escapeHtml(spec.name)} (${escapeHtml(spec.runtime)})">${escapeHtml(spec.short_name)}</h3>
          <span class="hw-pill ${hwCls}">${escapeHtml(spec.hardware)}</span>
          ${queueBadgeHtml}
        </div>
        ${statusBadgeHtml}
      </div>
      <div class="aac-transcript-viewport">
        ${bodyHtml}
        <div data-live-slot>${liveSlotHtml}</div>
      </div>
    `;
  }

  function updateSingleLivePanel(mid) {
    const spec = state.models.find((m) => m.id === mid);
    const card = elPanelsGrid.querySelector(`[data-panel-id="${mid}"]`);
    if (!spec || !card) {
      renderWorkspace();
      return;
    }
    const prevVp = card.querySelector(".aac-transcript-viewport");
    const wasNearBottom = !prevVp || (prevVp.scrollHeight - prevVp.scrollTop - prevVp.clientHeight < 64);
    const prevTop = prevVp ? prevVp.scrollTop : 0;

    card.innerHTML = renderLivePanelInner(spec);
    const isStreaming = Boolean(state.interimByModel[mid] || (state.isListening && state.isSpeechDetected));
    card.classList.toggle("is-streaming-live", isStreaming);

    const nextVp = card.querySelector(".aac-transcript-viewport");
    if (nextVp) {
      nextVp.scrollTop = wasNearBottom ? nextVp.scrollHeight : prevTop;
    }
  }

  // -------------------------------------------------------------------------
  // Rendering: Synced Sentence-by-Sentence Matrix (for multi-sentence scaling)
  // -------------------------------------------------------------------------
  function renderSyncedTurnsView() {
    const orderedSpecs = getOrderedSpecs();
    if (state.turns.length === 0) {
      elSyncedTurnsView.innerHTML = `
        <div class="synced-empty">
          Speak multiple sentences in <strong>Live Stream</strong> mode and each sentence will appear here as a clean synchronized comparison block across all active models.
        </div>
      `;
      return;
    }

    elSyncedTurnsView.innerHTML = "";
    // Newest turn at top OR chronological? Chronological with newest visible feels natural for reading a conversation,
    // let's render newest first in Synced Turns so you immediately see the latest sentence without scrolling!
    const reversedTurns = [...state.turns].reverse();
    for (const turn of reversedTurns) {
      const block = document.createElement("article");
      block.className = "turn-block";

      const noiseLabel = turn.noise_snr === "clean" ? "Clean" : `+${turn.noise_snr} dB`;
      const durLabel = turn.duration_s ? `${turn.duration_s.toFixed(2)}s` : "…";

      const head = document.createElement("div");
      head.className = "turn-block-head";
      head.innerHTML = `
        <div class="turn-block-meta">
          <span class="turn-num-badge">Sentence #${turn.turnNo}</span>
          <span class="mono muted">${turn.timeStr} · ${durLabel} · ${turn.language.toUpperCase()} · ${noiseLabel}</span>
          <audio controls preload="metadata" src="${turn.blobUrl}"></audio>
        </div>
        <input
          type="text"
          class="turn-ref-input"
          placeholder="Optional reference for Sentence #${turn.turnNo} (scores WER & diffs)…"
          value="${escapeHtml(turn.reference || "")}"
        />
      `;

      const refInput = head.querySelector(".turn-ref-input");
      refInput.addEventListener("input", () => {
        applyReferenceToTurn(turn, refInput.value.trim());
        renderTurnRows(rowsEl, turn, orderedSpecs);
        renderLeaderboard();
      });

      const rowsEl = document.createElement("div");
      rowsEl.className = "turn-rows";
      renderTurnRows(rowsEl, turn, orderedSpecs);

      block.appendChild(head);
      block.appendChild(rowsEl);
      elSyncedTurnsView.appendChild(block);
    }
  }

  function renderTurnRows(container, turn, orderedSpecs) {
    container.innerHTML = "";
    for (const spec of orderedSpecs) {
      if (!turn.selected.includes(spec.id)) continue;
      const res = turn.results[spec.id];
      const row = document.createElement("div");
      row.className = "turn-model-row";

      const hwCls = spec.group === "server_gpu" ? "gpu" : spec.group === "cloud" ? "cloud" : "";
      let textHtml = `<span class="muted" style="font-style:italic" data-pending-timer="${spec.id}-${turn.turnNo}">Transcribing…</span>`;
      let metricsHtml = "";

      if (res && res.error) {
        textHtml = `<span style="color:var(--danger)">${escapeHtml(res.error)}</span>`;
      } else if (res) {
        if (!res.text) {
          textHtml = `<span class="muted" style="font-style:italic">(silence)</span>`;
        } else if (res.evaluation && res.evaluation.ops) {
          textHtml = renderDiffHtml(res.evaluation.ops);
        } else {
          textHtml = escapeHtml(res.text);
        }
        const lCls = latTagClass(res.rtf);
        const rankIcon = res.rank === 1 ? "🥇 " : "";
        metricsHtml += `<span class="lat-tag ${lCls}">${rankIcon}${Math.round(res.latency_ms)} ms · ${res.rtf.toFixed(2)}×</span>`;
        if (res.evaluation && res.evaluation.wer_pct != null) {
          metricsHtml += `<span class="metric-chip ${werChipClass(res.evaluation.wer_pct)}">WER ${res.evaluation.wer_pct}%</span>`;
        }
        if (res.warnings && res.warnings.length) {
          metricsHtml += `<span class="metric-chip bad" title="${escapeHtml(res.warnings.join('; '))}">⚠ Alert</span>`;
        }
        if (res.text) {
          metricsHtml += `<button type="button" class="use-ref-btn" data-set-turn-ref="${spec.id}">Set Ref</button>`;
        }
      }

      row.innerHTML = `
        <div class="turn-model-name">
          <span>${escapeHtml(spec.short_name)}</span>
          <span class="hw-pill ${hwCls}">${escapeHtml(spec.hardware)}</span>
        </div>
        <div class="turn-model-text">${textHtml}</div>
        <div class="turn-model-metrics">${metricsHtml}</div>
      `;

      const setBtn = row.querySelector("[data-set-turn-ref]");
      if (setBtn) {
        setBtn.addEventListener("click", () => {
          applyReferenceToTurn(turn, res.text);
          const input = container.parentElement.querySelector(".turn-ref-input");
          if (input) input.value = res.text;
          renderTurnRows(container, turn, orderedSpecs);
          renderLeaderboard();
        });
      }
      container.appendChild(row);
    }
  }

  // -------------------------------------------------------------------------
  // Rendering: Single-Clip Race Mode Cards
  // -------------------------------------------------------------------------
  function renderRaceCards() {
    const orderedSpecs = getOrderedSpecs();
    const turn = state.raceTurn;
    const showDiff = elShowDiffToggle.checked;

    elPanelsGrid.innerHTML = "";
    for (const spec of orderedSpecs) {
      const mid = spec.id;
      const isRunning = turn && turn.running.has(mid);
      const res = turn ? turn.results[mid] : null;
      const hwCls = spec.group === "server_gpu" ? "gpu" : spec.group === "cloud" ? "cloud" : "";

      const card = document.createElement("article");
      card.className = "aac-hearing";
      if (isRunning) card.classList.add("is-streaming-live");
      if (res && res.rank === 1) card.classList.add("is-fastest");
      if (res && res.error) card.classList.add("has-error");

      let statusHtml = `<span class="aac-transcript-label">Ready</span>`;
      let barPct = 0;
      let barCls = "medium";

      if (isRunning) {
        statusHtml = `<span class="aac-transcript-label is-live">${renderWaveBarsHtml({ pulse: true })}<span data-race-timer="${mid}">${Math.round(performance.now() - turn.startMs)} ms…</span></span>`;
        barPct = 10;
      } else if (res && res.error) {
        statusHtml = `<span class="aac-transcript-label" style="color:var(--danger)">Error</span>`;
      } else if (res) {
        const medal = res.rank === 1 ? "🥇 " : res.rank === 2 ? "🥈 " : res.rank === 3 ? "🥉 " : "";
        const fastCls = res.rtf <= 0.20 ? " is-fast" : "";
        statusHtml = `<span class="aac-transcript-label is-done${fastCls}">${medal}${Math.round(res.latency_ms)} ms · ${res.rtf.toFixed(2)}× RT</span>`;
        barPct = Math.min(100, Math.max(4, (res.rtf / 1.5) * 100));
        barCls = res.rtf <= 0.20 ? "fast" : res.rtf <= 0.65 ? "medium" : res.rtf <= 1.0 ? "slow" : "slower-than-rt";
      }

      let bodyHtml = `<div class="aac-empty-state">Click <strong>Record Phrase</strong> (or press Space) to race all models…</div>`;
      if (isRunning) {
        bodyHtml = `
          <div class="aac-live-capturing">
            ${renderWaveBarsHtml({ pulse: true })}
            <span class="aac-word-ghost-track">
              <span class="aac-word-ghost w-short"></span>
              <span class="aac-word-ghost w-med"></span>
              <span class="aac-word-ghost w-long"></span>
            </span>
            <span>Transcribing in isolated worker…</span>
          </div>
        `;
      } else if (res && res.error) {
        bodyHtml = `<div style="color:var(--danger);font-size:13.5px">${escapeHtml(res.error)}</div>`;
      } else if (res) {
        if (!res.text) {
          bodyHtml = `<div class="aac-empty-state">(silence / filtered)</div>`;
        } else if (showDiff && res.evaluation && res.evaluation.ops) {
          bodyHtml = `<p class="sentence-body" style="margin:0">${renderDiffHtml(res.evaluation.ops)}</p>`;
        } else {
          bodyHtml = `<p class="sentence-body" style="margin:0">${res.settledNow ? renderSettlingWords(res.text) : escapeHtml(res.text)}</p>`;
        }
      }

      const warnHtml = res && res.warnings && res.warnings.length
        ? `<div class="warn-inline">⚠ ${escapeHtml(res.warnings.join(" · "))}</div>`
        : "";

      const chips = [];
      if (res && res.evaluation && res.evaluation.wer_pct != null) {
        chips.push(`<span class="metric-chip ${werChipClass(res.evaluation.wer_pct)}">WER ${res.evaluation.wer_pct}%</span>`);
        chips.push(`<span class="metric-chip">CER ${res.evaluation.cer_pct}%</span>`);
      }
      if (res && res.detected_lang) {
        chips.push(`<span class="metric-chip">${escapeHtml(res.detected_lang)}</span>`);
      }
      chips.push(`<span class="metric-chip">${spec.disk_mb ? spec.disk_mb + " MB" : "Cloud"}</span>`);

      const useRefHtml = res && !res.error && res.text
        ? `<button type="button" class="use-ref-btn" data-use-ref="${mid}">Use as Reference</button>`
        : "";

      card.innerHTML = `
        <div class="aac-hearing-header">
          <div class="aac-hearing-title-wrap">
            <h3 class="aac-hearing-title" title="${escapeHtml(spec.name)} (${escapeHtml(spec.runtime)})">${escapeHtml(spec.short_name)}</h3>
            <span class="hw-pill ${hwCls}">${escapeHtml(spec.hardware)}</span>
          </div>
          ${statusHtml}
        </div>
        <div class="race-bar-wrap" title="Speed relative to real-time (marker = 1.0× RT)">
          <div class="race-bar-fill ${barCls}" data-race-bar="${mid}" style="width:${barPct.toFixed(1)}%"></div>
          <div class="race-bar-rt-marker"></div>
        </div>
        <div style="min-height:66px;padding:4px 0">${bodyHtml}</div>
        ${warnHtml}
        <div class="aac-hearing-foot">
          <div class="metrics-row">${chips.join("")}</div>
          ${useRefHtml}
        </div>
      `;

      const refBtn = card.querySelector("[data-use-ref]");
      if (refBtn) {
        refBtn.addEventListener("click", () => {
          state.activePromptId = null;
          elRefInput.value = res.text;
          elRefDetails.open = true;
          renderPrompts();
          onGlobalReferenceChanged();
        });
      }
      elPanelsGrid.appendChild(card);
    }
  }

  // -------------------------------------------------------------------------
  // Main Workspace & Leaderboard Renderers
  // -------------------------------------------------------------------------
  function renderWorkspace() {
    const isLive = state.mode === "live";
    const showSynced = isLive && state.liveView === "turns";

    elPanelsGrid.classList.toggle("hidden", showSynced);
    elSyncedTurnsView.classList.toggle("hidden", !showSynced);
    elPanelsGrid.classList.toggle("expanded", elExpandToggle.checked);

    if (showSynced) {
      renderSyncedTurnsView();
      return;
    }

    if (!isLive) {
      renderRaceCards();
      return;
    }

    // Live Panels View — preserve scroll positions cleanly
    const orderedSpecs = getOrderedSpecs();
    const scrollMap = {};
    elPanelsGrid.querySelectorAll("[data-panel-id]").forEach((el) => {
      const vp = el.querySelector(".aac-transcript-viewport");
      if (vp) {
        scrollMap[el.getAttribute("data-panel-id")] = {
          top: vp.scrollTop,
          nearBottom: vp.scrollHeight - vp.scrollTop - vp.clientHeight < 64,
        };
      }
    });

    elPanelsGrid.innerHTML = "";
    for (const spec of orderedSpecs) {
      const card = document.createElement("article");
      card.className = "aac-hearing";
      card.setAttribute("data-panel-id", spec.id);
      const isStreaming = Boolean(state.interimByModel[spec.id] || (state.isListening && state.isSpeechDetected));
      if (isStreaming) card.classList.add("is-streaming-live");
      card.innerHTML = renderLivePanelInner(spec);
      elPanelsGrid.appendChild(card);

      const vp = card.querySelector(".aac-transcript-viewport");
      const prev = scrollMap[spec.id];
      if (vp) {
        vp.scrollTop = (!prev || prev.nearBottom) ? vp.scrollHeight : prev.top;
      }
    }
  }

  function renderLeaderboard() {
    if (state.turns.length === 0) {
      elLeaderboardSection.classList.add("hidden");
      return;
    }
    elLeaderboardSection.classList.remove("hidden");

    const agg = {};
    for (const m of state.models) {
      agg[m.id] = { spec: m, runs: 0, latSum: 0, rtfSum: 0, wins: 0, werRuns: 0, werSum: 0, negErrs: 0 };
    }
    for (const t of state.turns) {
      for (const [mid, r] of Object.entries(t.results)) {
        if (!agg[mid] || r.error) continue;
        const a = agg[mid];
        a.runs += 1;
        a.latSum += r.latency_ms;
        a.rtfSum += r.rtf || 0;
        if (r.rank === 1) a.wins += 1;
        if (r.evaluation && r.evaluation.wer_pct != null) {
          a.werRuns += 1;
          a.werSum += r.evaluation.wer_pct;
          if (r.evaluation.negation_issues && r.evaluation.negation_issues.length) a.negErrs += 1;
        }
      }
    }

    const rows = Object.values(agg)
      .filter((a) => a.runs > 0)
      .sort((a, b) => (a.latSum / a.runs) - (b.latSum / b.runs));

    elLeaderboardBody.innerHTML = rows
      .map((a) => {
        const avgLat = Math.round(a.latSum / a.runs);
        const avgRtf = (a.rtfSum / a.runs).toFixed(3);
        const avgWer = a.werRuns > 0 ? `<span class="metric-chip ${werChipClass(a.werSum / a.werRuns)}">${(a.werSum / a.werRuns).toFixed(1)}%</span>` : `<span class="muted">—</span>`;
        return `
          <tr>
            <td><strong>${escapeHtml(a.spec.short_name)}</strong></td>
            <td><span class="hw-pill">${escapeHtml(a.spec.hardware)}</span></td>
            <td class="mono">${a.runs}</td>
            <td class="mono"><strong>${avgLat} ms</strong></td>
            <td class="mono">${avgRtf}×</td>
            <td class="mono">${a.wins > 0 ? `🥇 ${a.wins}` : "0"}</td>
            <td>${avgWer}</td>
            <td class="mono">${a.negErrs > 0 ? `<span style="color:var(--danger);font-weight:700">⚠ ${a.negErrs}</span>` : "0"}</td>
          </tr>
        `;
      })
      .join("");
  }

  // -------------------------------------------------------------------------
  // Mode, Language & Preset Controls
  // -------------------------------------------------------------------------
  function setMode(mode) {
    if (state.isListening) stopListening(false);
    state.mode = mode;
    const isLive = mode === "live";
    elModeLive.classList.toggle("active", isLive);
    elModeRace.classList.toggle("active", !isLive);
    elModeLive.setAttribute("aria-selected", String(isLive));
    elModeRace.setAttribute("aria-selected", String(!isLive));

    elInterimOptWrap.classList.toggle("hidden", !isLive);
    elAutoStopOptWrap.classList.toggle("hidden", isLive);
    elLiveViewSwitcher.classList.toggle("hidden", !isLive);
    elExpandWrap.classList.toggle("hidden", !isLive || state.liveView !== "panels");
    elDiffWrap.classList.toggle("hidden", isLive);
    if (!isLive) elRefDetails.open = true;

    elWorkspaceHeading.textContent = isLive ? "Live Transcriptions" : "Single-Clip Model Race";
    updateControlsUi();
    renderWorkspace();
  }

  function setLanguage(lang) {
    state.language = lang;
    document.querySelectorAll(".lang-group .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-lang") === lang);
    });
    const isMore = !["auto", "es", "en"].includes(lang);
    elLangMore.classList.toggle("active", isMore);
    if (!isMore) elLangMore.value = "";
    renderPrompts();
  }

  function applyPreset(preset) {
    state.selectedIds.clear();
    const FAST_IDS = new Set([
      "parakeet-tdt-0.6b-v3",
      "parakeet-tdt-0.6b-v3-sherpa",
      "canary-180m-flash-sherpa",
      "fastconformer-es-1424-sherpa",
      "whisper-large-v3-gpu",
      "kroko-zipformer-es-sherpa",
      "vosk-small-es",
      "moonshine-streaming",
      "whisper-base-cpu",
      "whisper-tiny-cpu",
    ]);
    const SHERPA_IDS = new Set([
      "parakeet-tdt-0.6b-v3-sherpa",
      "canary-180m-flash-sherpa",
      "fastconformer-es-1424-sherpa",
      "nemotron-3.5-0.6b-560ms",
      "moonshine-base-es-sherpa",
      "kroko-zipformer-es-sherpa",
    ]);
    const TOP5_IDS = new Set([
      "parakeet-tdt-0.6b-v3",
      "parakeet-tdt-0.6b-v3-sherpa",
      "canary-180m-flash-sherpa",
      "fastconformer-es-1424-sherpa",
      "whisper-large-v3-gpu",
    ]);
    const WHISPER_IDS = new Set([
      "whisper-large-v3-gpu",
      "whisper-turbo-cpu",
      "whisper-small-cpu",
      "whisper-base-cpu",
      "whisper-tiny-cpu",
    ]);
    for (const m of state.models) {
      if (preset === "fast" && FAST_IDS.has(m.id)) {
        state.selectedIds.add(m.id);
      } else if (preset === "sherpa" && SHERPA_IDS.has(m.id)) {
        state.selectedIds.add(m.id);
      } else if (preset === "cpu" && m.group === "tablet_cpu") {
        state.selectedIds.add(m.id);
      } else if (preset === "top5" && TOP5_IDS.has(m.id)) {
        state.selectedIds.add(m.id);
      } else if (preset === "whisper" && WHISPER_IDS.has(m.id)) {
        state.selectedIds.add(m.id);
      } else if (preset === "all" && m.status !== "error") {
        state.selectedIds.add(m.id);
      }
    }
    renderModelPills();
    renderWorkspace();
  }

  // -------------------------------------------------------------------------
  // Server Health & Model Init Polling
  // -------------------------------------------------------------------------
  async function loadServerState() {
    try {
      const [mResp, pResp] = await Promise.all([fetch("./api/models"), fetch("./api/prompts")]);
      const mData = await mResp.json();
      const pData = await pResp.json();

      const firstLoad = state.models.length === 0;
      state.models = mData.models || [];
      if (firstLoad) {
        for (const m of state.models) {
          if (m.default_enabled) state.selectedIds.add(m.id);
        }
        state.prompts = pData.prompts || [];
        renderPrompts();
      }

      const readyCount = state.models.filter((m) => m.status === "ready").length;
      const loadingCount = state.models.filter((m) => m.status === "loading").length;
      const localTotal = state.models.filter((m) => m.group !== "cloud").length;
      const localReady = state.models.filter((m) => m.group !== "cloud" && m.status === "ready").length;

      if (loadingCount > 0) {
        elStatusPill.className = "status-pill loading";
        elStatusText.textContent = `Warming up isolated workers (${localReady}/${localTotal})…`;
        setTimeout(loadServerState, 1200);
      } else {
        elStatusPill.className = "status-pill ready";
        elStatusText.textContent = `${readyCount} models ready (isolated workers)`;
      }

      renderModelPills();
      renderWorkspace();
    } catch {
      elStatusPill.className = "status-pill error";
      elStatusText.textContent = "Server unreachable";
      setTimeout(loadServerState, 2500);
    }
  }

  // -------------------------------------------------------------------------
  // Event Listeners
  // -------------------------------------------------------------------------
  elMicBtn.addEventListener("click", () => {
    if (state.isListening) stopListening(true);
    else startListening();
  });

  elModeLive.addEventListener("click", () => setMode("live"));
  elModeRace.addEventListener("click", () => setMode("race"));

  elViewPanelsBtn.addEventListener("click", () => {
    state.liveView = "panels";
    elViewPanelsBtn.classList.add("active");
    elViewTurnsBtn.classList.remove("active");
    elExpandWrap.classList.remove("hidden");
    renderWorkspace();
  });

  elViewTurnsBtn.addEventListener("click", () => {
    state.liveView = "turns";
    elViewTurnsBtn.classList.add("active");
    elViewPanelsBtn.classList.remove("active");
    elExpandWrap.classList.add("hidden");
    renderWorkspace();
  });

  document.querySelectorAll(".lang-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setLanguage(btn.getAttribute("data-lang")));
  });

  elLangMore.addEventListener("change", () => {
    if (elLangMore.value) setLanguage(elLangMore.value);
  });

  elExpandToggle.addEventListener("change", renderWorkspace);
  elShowDiffToggle.addEventListener("change", renderWorkspace);
  elSortSelect.addEventListener("change", renderWorkspace);

  elRefInput.addEventListener("input", () => {
    state.activePromptId = null;
    renderPrompts();
    onGlobalReferenceChanged();
  });

  elRefClearBtn.addEventListener("click", () => {
    state.activePromptId = null;
    elRefInput.value = "";
    renderPrompts();
    onGlobalReferenceChanged();
  });

  elRerunBtn.addEventListener("click", () => {
    if (state.lastBlob) dispatchFinalTurn(state.lastBlob, state.lastFilename);
  });

  elClearAllBtn.addEventListener("click", () => {
    for (const t of state.turns) {
      if (t.blobUrl) URL.revokeObjectURL(t.blobUrl);
    }
    state.turns = [];
    state.turnCounter = 0;
    state.raceTurn = null;
    state.interimByModel = {};
    elWorkspaceSummary.textContent = state.mode === "live"
      ? "Speak naturally — each pause settles a new sentence across all models"
      : "Record a phrase to race all models in parallel";
    renderWorkspace();
    renderLeaderboard();
  });

  elAudioUpload.addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    setLastClip(file, file.name);
    dispatchFinalTurn(file, file.name);
    elAudioUpload.value = "";
  });

  // Drag & drop audio
  ["dragenter", "dragover"].forEach((evt) => {
    elControlsCard.addEventListener(evt, (e) => {
      e.preventDefault();
      elControlsCard.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    elControlsCard.addEventListener(evt, (e) => {
      e.preventDefault();
      elControlsCard.classList.remove("drag-over");
    });
  });
  elControlsCard.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!file) return;
    setLastClip(file, file.name);
    dispatchFinalTurn(file, file.name);
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.getAttribute("data-preset")));
  });

  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space") return;
    const tag = (document.activeElement && document.activeElement.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || tag === "button") return;
    e.preventDefault();
    if (state.isListening) stopListening(true);
    else startListening();
  });

  elExportJsonBtn.addEventListener("click", () => {
    const clean = state.turns.map((t) => ({
      turnNo: t.turnNo,
      timeStr: t.timeStr,
      duration_s: t.duration_s,
      language: t.language,
      noise_snr: t.noise_snr,
      vad_filter: t.vad_filter,
      reference: t.reference,
      wall_total_ms: t.wall_total_ms,
      results: t.results,
    }));
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `ging_stt_comparison_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // Init
  setMode("live");
  setLanguage("auto");
  loadServerState();
})();
