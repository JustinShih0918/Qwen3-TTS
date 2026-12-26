/* Qwen3-TTS Accelerated Live GPU Inference & Persona Voice Chat Web UI */
(() => {
  "use strict";

  // Exposed hook for headless-browser screen/audio recording pipelines (Section 5 of video pipeline)
  window.__DEMO_AUDIO_LOG__ = [];

  const state = {
    info: null,
    selectedMode: "fast_w8_all",
    selectedPersonaId: null,
    chatHistory: [], // [{role, content, personaId, wavUrl, metrics}]
    running: false,
    activeRequestId: null,
    abortCtrl: null,
    history: [],
    waveformSamples: new Float32Array(0),
    chunkMpfHistory: [],
    currentWavUrl: null,
    timerHandle: null,
    runStartPerf: 0,
  };

  // =========================================================================
  // Web Audio API Gapless PCM16 Stream Player (with packet timing log)
  // =========================================================================
  class PCMStreamPlayer {
    constructor(sampleRate = 24000) {
      this.sampleRate = sampleRate;
      this.ctx = null;
      this.nextTime = 0;
      this.sources = [];
    }

    ensureContext() {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      if (!this.ctx) {
        this.ctx = new AC({ sampleRate: this.sampleRate });
      }
      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    reset(sampleRate = 24000) {
      this.stop();
      this.sampleRate = sampleRate;
      const ctx = this.ensureContext();
      if (ctx) {
        this.nextTime = ctx.currentTime + 0.015;
      }
    }

    enqueueFloat32(float32) {
      if (!float32 || float32.length === 0) return 0;
      const ctx = this.ensureContext();
      if (!ctx) return performance.now();
      const buf = ctx.createBuffer(1, float32.length, this.sampleRate);
      buf.copyToChannel(float32, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      const now = ctx.currentTime;
      const startAt = Math.max(now + 0.006, this.nextTime);
      src.start(startAt);
      this.nextTime = startAt + buf.duration;
      this.sources.push(src);
      src.onended = () => {
        const idx = this.sources.indexOf(src);
        if (idx >= 0) this.sources.splice(idx, 1);
      };
      return performance.now() + (startAt - now) * 1000.0;
    }

    stop() {
      for (const s of this.sources) {
        try { s.stop(); } catch (_) {}
      }
      this.sources = [];
      if (this.ctx) {
        this.nextTime = this.ctx.currentTime;
      }
    }
  }

  const streamPlayer = new PCMStreamPlayer(24000);

  // =========================================================================
  // Audio Helpers (Base64 Int16 LE -> Float32 + WAV Builder)
  // =========================================================================
  function b64ToInt16(b64) {
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    return new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(len / 2));
  }

  function int16ToFloat32(i16) {
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;
    return f32;
  }

  function concatInt16(chunks) {
    let total = 0;
    for (const c of chunks) total += c.length;
    const out = new Int16Array(total);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    return out;
  }

  function buildWavBlob(int16Samples, sampleRate = 24000) {
    const numBytes = int16Samples.length * 2;
    const buffer = new ArrayBuffer(44 + numBytes);
    const view = new DataView(buffer);
    const writeStr = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + numBytes, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, numBytes, true);
    new Uint8Array(buffer, 44).set(new Uint8Array(int16Samples.buffer, int16Samples.byteOffset, numBytes));
    return new Blob([buffer], { type: "audio/wav" });
  }

  // =========================================================================
  // Canvas Visualizers
  // =========================================================================
  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }

  function drawWaveform(samples, accentColor = "grad") {
    const canvas = document.getElementById("waveformCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    if (!samples || samples.length === 0) return;

    const bars = Math.max(40, Math.floor(w / 3));
    const step = Math.max(1, Math.floor(samples.length / bars));
    const barW = w / bars;

    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, "#22d3ee");
    grad.addColorStop(1, "#10b981");
    ctx.fillStyle = accentColor === "grad" ? grad : accentColor;

    for (let i = 0; i < bars; i++) {
      const start = i * step;
      if (start >= samples.length) break;
      let peak = 0;
      const end = Math.min(samples.length, start + step);
      for (let j = start; j < end; j += Math.max(1, Math.floor(step / 16))) {
        const a = Math.abs(samples[j]);
        if (a > peak) peak = a;
      }
      const barH = Math.max(2, peak * (h * 0.86));
      ctx.fillRect(i * barW, (h - barH) / 2, Math.max(1.5, barW - 1.2), barH);
    }
  }

  function drawSparkline(values) {
    const canvas = document.getElementById("sparklineCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 38, padR = 12, padT = 12, padB = 18;
    const pw = Math.max(1, w - padL - padR);
    const ph = Math.max(1, h - padT - padB);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 2; i++) {
      const y = padT + (ph * i) / 2;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
    }

    if (!values || values.length === 0) return;

    const maxV = Math.max(...values, 8) * 1.15;
    ctx.fillStyle = "#667591";
    ctx.font = "10px 'IBM Plex Mono', monospace";
    ctx.fillText(`${maxV.toFixed(0)}ms`, 4, padT + 4);
    ctx.fillText("0", 4, padT + ph + 3);

    ctx.beginPath();
    values.forEach((v, idx) => {
      const x = padL + (values.length === 1 ? pw / 2 : (idx / (values.length - 1)) * pw);
      const y = padT + ph - (v / maxV) * ph;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#10b981";
    values.forEach((v, idx) => {
      const x = padL + (values.length === 1 ? pw / 2 : (idx / (values.length - 1)) * pw);
      const y = padT + ph - (v / maxV) * ph;
      ctx.beginPath();
      ctx.arc(x, y, 2.8, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // =========================================================================
  // SSE Stream Reader
  // =========================================================================
  async function consumeSSEStream(payload, handlers, abortSignal) {
    const resp = await fetch("/api/synthesize/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: abortSignal,
    });
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const j = await resp.json();
        if (j.detail) msg = j.detail;
      } catch (_) {}
      throw new Error(msg);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        if (!frame.trim() || frame.startsWith(":")) continue;
        let eventName = "message";
        const dataLines = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (dataLines.length === 0) continue;
        let parsed;
        try {
          parsed = JSON.parse(dataLines.join("\n"));
        } catch (_) {
          continue;
        }
        if (handlers[eventName]) handlers[eventName](parsed);
      }
    }
  }

  // =========================================================================
  // Helpers & Lookups
  // =========================================================================
  function getModeObj(id) {
    return (state.info?.modes || []).find((m) => m.id === id);
  }

  function getPersonaObj(id) {
    return (state.info?.voices || []).find((v) => v.id === id);
  }

  function modeLabel(m) {
    if (!m) return "";
    return window.currentLang === "zh" ? m.label_zh : m.label_en;
  }

  function modeDesc(m) {
    if (!m) return "";
    return window.currentLang === "zh" ? m.desc_zh : m.desc_en;
  }

  function personaName(p) {
    if (!p) return "";
    return window.currentLang === "zh" ? p.name_zh : p.name_en;
  }

  function personaRole(p) {
    if (!p) return "";
    return window.currentLang === "zh" ? p.role_zh : p.role_en;
  }

  function showError(msg) {
    const el = document.getElementById("errorBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = `✕ ${msg}`;
    el.classList.remove("hidden");
  }

  function setStatus(key, variant = "") {
    for (const [pillId, dotId, txtId] of [
      ["streamPill", "streamDot", "streamStatusText"],
      ["chatStatusPill", "chatStatusDot", "chatStatusText"],
    ]) {
      const pill = document.getElementById(pillId);
      const dot = document.getElementById(dotId);
      const txt = document.getElementById(txtId);
      if (!pill || !dot || !txt) continue;
      pill.className = "stream-pill" + (variant ? ` ${variant}` : "");
      txt.textContent = window.t(key);
      if (variant === "live") {
        dot.style.background = "var(--cyan)";
        dot.style.boxShadow = "0 0 8px var(--cyan)";
      } else if (variant === "done") {
        dot.style.background = "var(--emerald)";
        dot.style.boxShadow = "0 0 8px var(--emerald)";
      } else if (variant === "error") {
        dot.style.background = "var(--rose)";
        dot.style.boxShadow = "0 0 8px var(--rose)";
      } else {
        dot.style.background = "var(--text-dim)";
        dot.style.boxShadow = "none";
      }
    }
  }

  // =========================================================================
  // Rendering
  // =========================================================================
  function renderHeader() {
    const info = state.info;
    if (!info) return;
    const badge = document.getElementById("backendBadge");
    const hwName = document.getElementById("hwName");
    const dot = document.getElementById("gpuDot");
    const mockBanner = document.getElementById("mockBanner");

    badge.textContent = info.backend.toUpperCase();
    badge.className = `backend-badge ${info.backend}`;
    const modelTag = info.model_type === "base" ? `${info.model_size || "base"} Base` : info.model_type;
    hwName.textContent = info.mock
      ? `${info.device_name} · ${modelTag}`
      : `${info.device_name} · ${info.vram_gb} GiB · ${modelTag}`;
    dot.className = "status-dot" + (state.running ? " busy" : info.mock ? " mock" : "");
    mockBanner.classList.toggle("hidden", !info.mock);
  }

  function renderPersonas() {
    const list = document.getElementById("personaList");
    list.innerHTML = "";
    const voices = state.info?.voices || [];
    const isBase = Boolean(state.info?.supports_voice_clone && !state.info?.mock);

    if (!state.selectedPersonaId && voices.length > 0) {
      const firstReady = voices.find((v) => v.has_ref_audio) || voices[0];
      state.selectedPersonaId = firstReady.id;
    }

    voices.forEach((v) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "persona-card" + (v.id === state.selectedPersonaId ? " selected" : "");
      let statusBadge;
      if (v.prompt_cached) {
        statusBadge = `<span class="badge badge-warm">${window.t("voiceCached")}</span>`;
      } else if (v.has_ref_audio) {
        statusBadge = `<span class="badge badge-fast">${window.t("voiceReady")}</span>`;
      } else if (isBase) {
        statusBadge = `<span class="badge badge-baseline">${window.t("voiceMissing")}</span>`;
      } else {
        statusBadge = `<span class="badge badge-cold">${window.t("voiceFallback")}</span>`;
      }
      btn.innerHTML = `
        <div class="persona-avatar">${v.avatar || "🎙️"}</div>
        <div class="persona-info">
          <div class="persona-name">${personaName(v)}</div>
          <div class="persona-role">${personaRole(v)}</div>
        </div>
        ${statusBadge}
      `;
      btn.addEventListener("click", () => {
        state.selectedPersonaId = v.id;
        renderPersonas();
        renderPersonaQuickPrompts();
        syncSpeakerSelect();
      });
      list.appendChild(btn);
    });

    const cur = getPersonaObj(state.selectedPersonaId);
    document.getElementById("activePersonaBadge").textContent = cur
      ? `${cur.avatar || "🎙️"} ${personaName(cur)}`
      : "—";

    renderPersonaQuickPrompts();
    renderUploadTargetOptions();
    syncSpeakerSelect();
  }

  function renderPersonaQuickPrompts() {
    const row = document.getElementById("personaQuickRow");
    row.innerHTML = "";
    const p = getPersonaObj(state.selectedPersonaId);
    if (!p || !p.sample_qa || p.sample_qa.length === 0) return;

    p.sample_qa.forEach((qa) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      const label = window.currentLang === "zh" ? (qa.q_zh || qa.q_en) : (qa.q_en || qa.q_zh);
      btn.textContent = label;
      btn.addEventListener("click", () => {
        const modeSel = document.getElementById("chatModeSelect");
        // Quick Q&A buttons work seamlessly in scripted mode (or LLM if user selected LLM)
        if (modeSel.value === "direct") {
          document.getElementById("chatInput").value = qa.a;
        } else {
          document.getElementById("chatInput").value = label;
        }
        if (!state.running) sendPersonaMessage();
      });
      row.appendChild(btn);
    });
  }

  function syncSpeakerSelect() {
    const sel = document.getElementById("speakerSelect");
    if (!sel || !state.info) return;
    const isBase = Boolean(state.info.supports_voice_clone);
    const prev = sel.value;
    sel.innerHTML = "";
    if (isBase && (state.info.voices || []).length > 0) {
      state.info.voices.forEach((v) => {
        const tag = v.has_ref_audio ? "✓" : (state.info.mock ? "•" : "⚠");
        sel.add(new Option(`${v.avatar || "🎙️"} ${personaName(v)} (${tag})`, `voice:${v.id}`));
      });
      if (state.selectedPersonaId) {
        sel.value = `voice:${state.selectedPersonaId}`;
      }
    } else {
      (state.info.speakers || []).forEach((s) => sel.add(new Option(s, s)));
      if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
    }
    syncRacePromptPreview();
  }

  function renderPresets() {
    const row = document.getElementById("presetRow");
    row.innerHTML = "";
    (state.info?.presets || []).forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = window.currentLang === "zh" ? p.tag_zh : p.tag_en;
      btn.addEventListener("click", () => {
        document.getElementById("textInput").value = p.text;
        updateCharCount();
        const langSel = document.getElementById("languageSelect");
        if ([...langSel.options].some((o) => o.value === p.language)) langSel.value = p.language;
        if (!state.info?.supports_voice_clone) {
          const spkSel = document.getElementById("speakerSelect");
          if ([...spkSel.options].some((o) => o.value === p.speaker)) spkSel.value = p.speaker;
        }
      });
      row.appendChild(btn);
    });
  }

  function renderModes() {
    const list = document.getElementById("modeList");
    list.innerHTML = "";
    const modes = state.info?.modes || [];

    modes.forEach((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `mode-card cat-${m.category}` +
        (m.id === state.selectedMode ? " selected" : "") +
        (!m.available ? " disabled" : "");
      btn.disabled = !m.available;

      const catKey = m.category === "baseline" ? "catBaseline" : m.category === "quant" ? "catQuant" : "catFast";
      const warmBadge = !m.available
        ? `<span class="badge badge-off">${window.t("unavailableTag")}</span>`
        : m.warmed_up
          ? `<span class="badge badge-warm">${window.t("warmedTag")}</span>`
          : `<span class="badge badge-cold">${window.t("coldTag")}</span>`;

      btn.innerHTML = `
        <div class="mode-card-top">
          <span class="mode-name">${modeLabel(m)}</span>
          <div class="mode-badges">
            <span class="badge badge-${m.category}">${window.t(catKey)}</span>
            ${warmBadge}
          </div>
        </div>
        <div class="mode-desc">${m.available ? modeDesc(m) : (m.reason || modeDesc(m))}</div>
      `;
      btn.addEventListener("click", () => {
        if (!m.available) return;
        state.selectedMode = m.id;
        renderModes();
        syncStreamToggleState();
      });
      list.appendChild(btn);
    });

    const avail = modes.filter((m) => m.available);

    // Persona tab mode selector
    const pSel = document.getElementById("personaModeSelect");
    pSel.innerHTML = "";
    avail.forEach((m) => pSel.add(new Option(modeLabel(m), m.id)));
    if (avail.some((m) => m.id === state.selectedMode)) pSel.value = state.selectedMode;

    // Race A/B dropdowns
    const selA = document.getElementById("raceModeA");
    const selB = document.getElementById("raceModeB");
    const prevA = selA.value;
    const prevB = selB.value;
    selA.innerHTML = "";
    selB.innerHTML = "";
    avail.forEach((m) => {
      selA.add(new Option(modeLabel(m), m.id));
      selB.add(new Option(modeLabel(m), m.id));
    });
    selA.value = prevA && avail.some((m) => m.id === prevA) ? prevA : (avail[0]?.id || "");
    const bestFast =
      avail.find((m) => m.id === "fast_w8_all") ||
      avail.find((m) => m.id === "fast_q8") ||
      avail.find((m) => m.id === "fast") ||
      avail[avail.length - 1];
    selB.value = prevB && avail.some((m) => m.id === prevB) ? prevB : (bestFast?.id || "");
    syncStreamToggleState();
  }

  function syncStreamToggleState() {
    const m = getModeObj(state.selectedMode);
    const toggle = document.getElementById("streamToggle");
    const hint = document.getElementById("streamHint");
    if (m && !m.supports_streaming) {
      toggle.disabled = true;
      hint.classList.remove("hidden");
    } else {
      toggle.disabled = false;
      hint.classList.add("hidden");
    }
  }

  function updateCharCount() {
    const text = document.getElementById("textInput").value.trim();
    document.getElementById("charCount").textContent = window.t("charCount", { n: text.length });
    syncRacePromptPreview();
  }

  function syncRacePromptPreview() {
    const textEl = document.getElementById("racePromptText");
    const metaEl = document.getElementById("racePromptMeta");
    if (!textEl || !metaEl) return;
    const text = document.getElementById("textInput").value.trim();
    const spkSel = document.getElementById("speakerSelect");
    const voiceLabel = spkSel?.selectedOptions?.[0]?.textContent || "—";
    const lang = document.getElementById("languageSelect").value;
    const seed = document.getElementById("seedInput").value.trim() || "random";
    textEl.textContent = text || "—";
    metaEl.textContent = `${voiceLabel} · ${lang} · seed=${seed}`;
  }

  function updateTelemetryUI(d) {
    // Telemetry Tab KPIs
    if (d.ttfa_ms != null) {
      document.getElementById("kpiTtfa").textContent = `${d.ttfa_ms.toFixed(1)} ms`;
      document.getElementById("hudTtfa").textContent = `${d.ttfa_ms.toFixed(0)} ms`;
    }
    if (d.ms_per_frame != null) {
      document.getElementById("kpiMpf").textContent = `${d.ms_per_frame.toFixed(2)} ms`;
      document.getElementById("hudMpf").textContent = `${d.ms_per_frame.toFixed(2)} ms`;
    }
    if (d.frames_per_sec != null) {
      document.getElementById("kpiFps").textContent = `${d.frames_per_sec.toFixed(1)} frames/s`;
      document.getElementById("hudFps").textContent = `${d.frames_per_sec.toFixed(1)} frames/s`;
    }
    if (d.rtf != null) {
      const rtx = d.realtime_x ?? (d.rtf > 0 ? 1.0 / d.rtf : 0);
      const rtfEl = document.getElementById("kpiRtf");
      rtfEl.textContent = `${rtx.toFixed(1)}×`;
      rtfEl.className = "kpi-value " + (d.rtf < 0.2 ? "accent-emerald" : d.rtf < 0.5 ? "accent-cyan" : "accent-amber");
      document.getElementById("kpiRealtime").textContent = `RTF ${d.rtf.toFixed(4)}`;

      document.getElementById("hudRealtime").textContent = `${rtx.toFixed(1)}×`;
      document.getElementById("hudRtf").textContent = `RTF ${d.rtf.toFixed(4)}`;
    }

    const audioSec = d.audio_sec != null ? d.audio_sec : (d.audio_ms_total != null ? d.audio_ms_total / 1000.0 : null);
    const frames = d.frames ?? d.frames_total;
    if (audioSec != null) {
      document.getElementById("kpiAudio").textContent = `${audioSec.toFixed(2)} s`;
      document.getElementById("hudAudio").textContent = `${audioSec.toFixed(2)} s`;
    }
    if (frames != null) {
      const vram = d.peak_mem_gib != null ? ` · ${d.peak_mem_gib} ${window.t("vramUnit")}` : "";
      document.getElementById("kpiVram").textContent = `${frames} frames${vram}`;
      document.getElementById("hudFrames").textContent = `${frames} frames${vram}`;
    }

    const pre = d.prefill_ms ?? 0;
    const talk = d.talker_ms ?? d.talker_ms_total ?? 0;
    const dec = d.decode_ms ?? d.decode_ms_total ?? 0;
    const sum = Math.max(0.001, pre + talk + dec);
    document.getElementById("segPrefill").style.width = `${(pre / sum) * 100}%`;
    document.getElementById("segTalker").style.width = `${(talk / sum) * 100}%`;
    document.getElementById("segDecode").style.width = `${(dec / sum) * 100}%`;
    document.getElementById("lblPrefill").textContent = `${pre.toFixed(1)} ms`;
    document.getElementById("lblTalker").textContent = `${talk.toFixed(1)} ms`;
    document.getElementById("lblDecode").textContent = `${dec.toFixed(1)} ms`;
    document.getElementById("breakdownTotal").textContent = `Total ${(d.total_ms ?? d.elapsed_ms ?? sum).toFixed(1)} ms`;
  }

  function resetTelemetryUI() {
    for (const id of ["kpiTtfa", "kpiMpf", "kpiRtf", "kpiAudio", "hudTtfa", "hudRealtime", "hudMpf", "hudAudio"]) {
      const el = document.getElementById(id);
      if (el) el.textContent = "—";
    }
    document.getElementById("hudRtf").textContent = "RTF —";
    document.getElementById("hudFps").textContent = "— frames/s";
    document.getElementById("hudFrames").textContent = "0 frames";
    const fc = Number(document.getElementById("firstChunkInput").value) || 1;
    const cf = Number(document.getElementById("chunkFramesInput").value) || 4;
    document.getElementById("hudPacketInfo").textContent = `1st=${fc}f (${fc * 80}ms) · next=${cf}f`;

    document.getElementById("kpiFps").textContent = window.t("kpiSpeedSub");
    document.getElementById("kpiRtf").className = "kpi-value";
    document.getElementById("kpiRealtime").textContent = window.t("kpiRtfSub");
    document.getElementById("kpiVram").textContent = window.t("kpiOutputSub");
    document.getElementById("segPrefill").style.width = "0%";
    document.getElementById("segTalker").style.width = "0%";
    document.getElementById("segDecode").style.width = "0%";
    document.getElementById("lblPrefill").textContent = "—";
    document.getElementById("lblTalker").textContent = "—";
    document.getElementById("lblDecode").textContent = "—";
    document.getElementById("breakdownTotal").textContent = "—";
    document.getElementById("chunkCounter").textContent = "0 chunks";
    document.getElementById("coldBanner").classList.add("hidden");
    state.waveformSamples = new Float32Array(0);
    state.chunkMpfHistory = [];
    drawWaveform(null);
    drawSparkline([]);
  }

  function renderChatFeed() {
    const feed = document.getElementById("chatFeed");
    if (state.chatHistory.length === 0) {
      feed.innerHTML = `<div class="empty-state">${window.t("chatEmpty")}</div>`;
      return;
    }
    feed.innerHTML = "";
    state.chatHistory.forEach((msg) => {
      const wrap = document.createElement("div");
      wrap.className = `chat-msg ${msg.role}`;
      const p = msg.personaId ? getPersonaObj(msg.personaId) : null;
      const meta = document.createElement("div");
      meta.className = "chat-meta";
      if (msg.role === "assistant" && p) {
        meta.innerHTML = `<strong>${p.avatar || "🎙️"} ${personaName(p)}</strong>`;
        if (msg.metrics) {
          const m = msg.metrics;
          meta.innerHTML += `<span class="mono">TTFA ${m.ttfa_ms.toFixed(0)} ms · ${m.realtime_x.toFixed(1)}× RT · ${m.ms_per_frame.toFixed(2)} ms/f</span>`;
        }
      } else {
        meta.textContent = "You";
      }

      const bubble = document.createElement("div");
      bubble.className = "chat-bubble";
      bubble.textContent = msg.content;
      wrap.appendChild(meta);
      wrap.appendChild(bubble);

      if (msg.wavUrl) {
        const row = document.createElement("div");
        row.style.cssText = "display:flex;align-items:center;gap:6px;margin-top:2px;";
        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.className = "btn btn-sm";
        playBtn.textContent = `▶ ${window.t("playBtn")}`;
        playBtn.addEventListener("click", () => {
          streamPlayer.stop();
          const audio = document.getElementById("audioPlayer");
          audio.src = msg.wavUrl;
          audio.play().catch(() => {});
        });
        const dl = document.createElement("a");
        dl.className = "btn btn-sm";
        dl.href = msg.wavUrl;
        dl.download = `qwen3_${msg.personaId || "voice"}.wav`;
        dl.style.textDecoration = "none";
        dl.textContent = "⬇ WAV";
        row.appendChild(playBtn);
        row.appendChild(dl);
        wrap.appendChild(row);
      }

      feed.appendChild(wrap);
    });
    feed.scrollTop = feed.scrollHeight;
  }

  function renderHistory() {
    const tbody = document.getElementById("historyBody");
    if (state.history.length === 0) {
      tbody.innerHTML = `<tr><td colspan="9" class="empty-state">${window.t("historyEmpty")}</td></tr>`;
      return;
    }
    tbody.innerHTML = "";
    state.history.forEach((item, idx) => {
      const m = getModeObj(item.mode);
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${state.history.length - idx}</td>
        <td><span class="badge badge-${m?.category || "fast"}">${modeLabel(m) || item.mode}</span></td>
        <td>${item.voiceLabel || item.speaker}</td>
        <td class="mono">${item.frames} (${item.audio_sec.toFixed(2)}s)</td>
        <td class="mono">${item.ttfa_ms.toFixed(1)} ms</td>
        <td class="mono"><strong>${item.ms_per_frame.toFixed(2)} ms</strong></td>
        <td class="mono">${item.rtf.toFixed(4)}</td>
        <td class="mono">${item.realtime_x.toFixed(1)}×</td>
        <td>
          <button class="btn btn-sm" data-play-idx="${idx}" type="button">▶ ${window.t("playBtn")}</button>
          <a class="btn btn-sm" href="${item.wavUrl}" download="qwen3_${item.mode}_${idx + 1}.wav" style="text-decoration:none;">⬇ WAV</a>
        </td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll("[data-play-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const it = state.history[Number(btn.dataset.playIdx)];
        if (!it) return;
        streamPlayer.stop();
        const audio = document.getElementById("audioPlayer");
        audio.src = it.wavUrl;
        audio.play().catch(() => {});
      });
    });
  }

  function setRunning(flag) {
    state.running = flag;
    document.getElementById("synthBtn").disabled = flag;
    document.getElementById("stopBtn").disabled = !flag;
    document.getElementById("warmupBtn").disabled = flag;
    document.getElementById("personaWarmupBtn").disabled = flag;
    document.getElementById("chatSendBtn").disabled = flag;
    document.getElementById("chatStopBtn").disabled = !flag;
    document.getElementById("raceStartBtn").disabled = flag;
    document.getElementById("raceStopBtn").disabled = !flag;
    renderHeader();

    if (flag) {
      state.runStartPerf = performance.now();
      clearInterval(state.timerHandle);
      state.timerHandle = setInterval(() => {
        const dt = performance.now() - state.runStartPerf;
        document.getElementById("liveTimer").textContent = `${dt.toFixed(0)} ms`;
      }, 40);
    } else {
      clearInterval(state.timerHandle);
    }
  }

  function buildRequestPayload(modeId, overrides = {}) {
    const m = getModeObj(modeId);
    const wantStream =
      overrides.stream !== undefined ? overrides.stream : document.getElementById("streamToggle").checked;
    const seedVal = document.getElementById("seedInput").value.trim();

    let speaker = document.getElementById("speakerSelect").value || "Vivian";
    let voiceId = overrides.voice_id !== undefined ? overrides.voice_id : null;
    if (!voiceId && speaker.startsWith("voice:")) {
      voiceId = speaker.slice(6);
      const p = getPersonaObj(voiceId);
      speaker = p?.fallback_speaker || "Ryan";
    }

    return {
      text: (overrides.text ?? document.getElementById("textInput").value).trim(),
      speaker,
      voice_id: voiceId,
      language: overrides.language ?? document.getElementById("languageSelect").value,
      instruct: document.getElementById("instructInput").value.trim(),
      mode: modeId,
      stream: Boolean(wantStream && m?.supports_streaming),
      first_chunk: Number(document.getElementById("firstChunkInput").value) || 1,
      chunk_frames: Number(document.getElementById("chunkFramesInput").value) || 4,
      seed: seedVal === "" ? null : Number(seedVal),
      temperature: Number(document.getElementById("tempInput").value) || 0.9,
      top_k: Number(document.getElementById("topKInput").value) || 50,
      top_p: 1.0,
      repetition_penalty: 1.05,
      max_new_tokens: Number(document.getElementById("maxTokensInput").value) || 512,
      greedy: document.getElementById("greedyToggle").checked,
    };
  }

  // =========================================================================
  // Core Streaming Synthesis Runner (used by both Persona Studio & Telemetry Tab)
  // =========================================================================
  async function executeStreamingSynthesis(payload, voiceDisplayLabel, onDoneExtra = null) {
    resetTelemetryUI();
    streamPlayer.reset(state.info?.sample_rate || 24000);
    const audioEl = document.getElementById("audioPlayer");
    audioEl.pause();

    setRunning(true);
    setStatus("statusPrefill", "live");
    state.abortCtrl = new AbortController();

    const pcmChunks = [];
    const floatParts = [];
    let sampleRate = state.info?.sample_rate || 24000;
    let doneData = null;

    try {
      await consumeSSEStream(
        payload,
        {
          start(d) {
            state.activeRequestId = d.request_id;
            sampleRate = d.sample_rate || 24000;
            streamPlayer.reset(sampleRate);
            if (d.was_cold) {
              document.getElementById("coldBanner").classList.remove("hidden");
            }
            setStatus(d.stream ? "statusStreaming" : "statusGenerating", "live");
          },
          progress(d) {
            setStatus(d.stage === "decoding" ? "statusDecoding" : "statusGenerating", "live");
            document.getElementById("liveTimer").textContent = `${d.elapsed_ms.toFixed(0)} ms`;
          },
          chunk(d) {
            if (d.pcm16_b64) {
              const i16 = b64ToInt16(d.pcm16_b64);
              const f32 = int16ToFloat32(i16);
              pcmChunks.push(i16);
              floatParts.push(f32);
              const playedAtMs = streamPlayer.enqueueFloat32(f32);

              // Log packet for headless-browser screen/audio recorder
              window.__DEMO_AUDIO_LOG__.push({
                requestId: state.activeRequestId,
                mode: payload.mode,
                voiceId: payload.voice_id,
                seq: d.seq,
                wallTimeMs: performance.now(),
                playedAtMs,
                sampleRate,
                numSamples: d.num_samples,
                framesInChunk: d.frames_in_chunk,
                ttfaMs: d.ttfa_ms,
                msPerFrame: d.ms_per_frame,
                rtf: d.rtf,
                pcm16_b64: d.pcm16_b64,
              });

              let totalLen = 0;
              for (const p of floatParts) totalLen += p.length;
              const merged = new Float32Array(totalLen);
              let off = 0;
              for (const p of floatParts) { merged.set(p, off); off += p.length; }
              state.waveformSamples = merged;
              drawWaveform(merged, "grad");
            }
            state.chunkMpfHistory.push(d.ms_per_frame);
            document.getElementById("chunkCounter").textContent = `${state.chunkMpfHistory.length} chunks`;
            drawSparkline(state.chunkMpfHistory);
            updateTelemetryUI(d);
            document.getElementById("liveTimer").textContent = `${d.elapsed_ms.toFixed(1)} ms`;
          },
          done(d) {
            doneData = d;
            updateTelemetryUI(d);
            document.getElementById("liveTimer").textContent = `${d.total_ms.toFixed(1)} ms`;
            setStatus(d.cancelled ? "statusCancelled" : "statusDone", d.cancelled ? "" : "done");
            const m = getModeObj(d.mode);
            if (m) m.warmed_up = true;
            renderModes();
          },
          error(d) {
            showError(d.message || "Unknown server error");
            setStatus("statusError", "error");
          },
        },
        state.abortCtrl.signal
      );

      let wavUrl = null;
      if (pcmChunks.length > 0) {
        const wavBlob = buildWavBlob(concatInt16(pcmChunks), sampleRate);
        wavUrl = URL.createObjectURL(wavBlob);
        state.currentWavUrl = wavUrl;
        audioEl.src = wavUrl;

        const dlBtn = document.getElementById("downloadBtn");
        dlBtn.href = wavUrl;
        dlBtn.download = `qwen3_tts_${payload.mode}_${Date.now()}.wav`;
        dlBtn.style.pointerEvents = "auto";
        dlBtn.style.opacity = "1";

        if (doneData && !doneData.cancelled) {
          state.history.unshift({
            ...doneData,
            speaker: payload.speaker,
            voiceLabel: voiceDisplayLabel,
            wavUrl,
          });
          if (state.history.length > 20) state.history.pop();
          renderHistory();
        }
      }

      if (onDoneExtra) onDoneExtra(doneData, wavUrl);
    } catch (err) {
      if (err.name === "AbortError") {
        setStatus("statusCancelled", "");
      } else {
        showError(err.message);
        setStatus("statusError", "error");
      }
    } finally {
      state.activeRequestId = null;
      state.abortCtrl = null;
      setRunning(false);
    }
  }

  // =========================================================================
  // Tab 1: Persona Chat / Direct Say
  // =========================================================================
  async function sendPersonaMessage() {
    showError(null);
    const input = document.getElementById("chatInput");
    const msg = input.value.trim();
    if (!msg) {
      showError(window.t("errEmptyText"));
      return;
    }
    const persona = getPersonaObj(state.selectedPersonaId);
    if (!persona) return;

    const chatMode = document.getElementById("chatModeSelect").value;
    input.value = "";

    if (chatMode !== "direct") {
      state.chatHistory.push({ role: "user", content: msg });
      renderChatFeed();
    }

    let replyText = msg;
    let replyLang = persona.default_language || "Auto";

    if (chatMode !== "direct") {
      setRunning(true);
      setStatus("statusGenerating", "live");
      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            persona_id: persona.id,
            message: msg,
            history: state.chatHistory.map((h) => ({ role: h.role, content: h.content })),
            chat_mode: chatMode,
            llm_base_url: document.getElementById("llmBaseUrl").value.trim() || null,
            llm_api_key: document.getElementById("llmApiKey").value.trim() || null,
            llm_model: document.getElementById("llmModel").value.trim() || null,
          }),
        });
        if (!resp.ok) {
          const j = await resp.json().catch(() => ({}));
          throw new Error(j.detail || `Chat HTTP ${resp.status}`);
        }
        const data = await resp.json();
        replyText = data.reply_text;
        replyLang = data.language || replyLang;
      } catch (err) {
        showError(err.message);
        setStatus("statusError", "error");
        setRunning(false);
        return;
      }
    }

    const assistantEntry = {
      role: "assistant",
      content: replyText,
      personaId: persona.id,
      wavUrl: null,
      metrics: null,
    };
    state.chatHistory.push(assistantEntry);
    renderChatFeed();

    // Also sync the line into Telemetry / A/B Race input so user can race the exact same line!
    document.getElementById("textInput").value = replyText;
    updateCharCount();

    const payload = buildRequestPayload(state.selectedMode, {
      text: replyText,
      voice_id: persona.id,
      language: replyLang,
    });

    await executeStreamingSynthesis(payload, `${persona.avatar || "🎙️"} ${personaName(persona)}`, (doneData, wavUrl) => {
      assistantEntry.metrics = doneData;
      assistantEntry.wavUrl = wavUrl;
      renderChatFeed();
    });
  }

  // =========================================================================
  // Tab 2: Single Live Synthesize Action
  // =========================================================================
  async function runSingleSynthesize() {
    showError(null);
    const text = document.getElementById("textInput").value.trim();
    if (!text) {
      showError(window.t("errEmptyText"));
      return;
    }
    const payload = buildRequestPayload(state.selectedMode);
    const spkSel = document.getElementById("speakerSelect");
    const voiceLabel = spkSel?.selectedOptions?.[0]?.textContent || payload.speaker;
    await executeStreamingSynthesis(payload, voiceLabel);
  }

  async function stopActiveRun() {
    streamPlayer.stop();
    if (state.activeRequestId) {
      fetch("/api/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: state.activeRequestId }),
      }).catch(() => {});
    }
    if (state.abortCtrl) {
      state.abortCtrl.abort();
    }
  }

  async function runWarmup() {
    showError(null);
    const btns = [document.getElementById("warmupBtn"), document.getElementById("personaWarmupBtn")];
    btns.forEach((b) => { if (b) b.textContent = window.t("warmingUp"); });
    setRunning(true);
    try {
      const resp = await fetch("/api/warmup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: state.selectedMode }),
      });
      if (!resp.ok) {
        const j = await resp.json().catch(() => ({}));
        throw new Error(j.detail || `HTTP ${resp.status}`);
      }
      const m = getModeObj(state.selectedMode);
      if (m) m.warmed_up = true;
      renderModes();
    } catch (err) {
      showError(err.message);
    } finally {
      btns.forEach((b) => { if (b) b.textContent = window.t("warmupBtn"); });
      setRunning(false);
    }
  }

  // =========================================================================
  // Voice Upload Modal
  // =========================================================================
  function renderUploadTargetOptions() {
    const sel = document.getElementById("uploadTargetSelect");
    if (!sel) return;
    sel.innerHTML = "";
    sel.add(new Option(window.t("uploadNewOpt"), ""));
    (state.info?.voices || []).forEach((v) => {
      sel.add(new Option(`${v.avatar || "🎙️"} ${personaName(v)} (${v.id})`, v.id));
    });
    if (state.selectedPersonaId) sel.value = state.selectedPersonaId;
  }

  function openUploadModal() {
    renderUploadTargetOptions();
    const sel = document.getElementById("uploadTargetSelect");
    const p = getPersonaObj(sel.value);
    document.getElementById("uploadNameInput").value = p ? p.name_en : "";
    document.getElementById("uploadRefTextInput").value = p ? (p.ref_text || "") : "";
    document.getElementById("uploadFileInput").value = "";
    document.getElementById("uploadModal").classList.remove("hidden");
  }

  function closeUploadModal() {
    document.getElementById("uploadModal").classList.add("hidden");
  }

  async function submitVoiceUpload() {
    showError(null);
    const fileInput = document.getElementById("uploadFileInput");
    const file = fileInput.files?.[0];
    if (!file) {
      showError(window.t("errNoFile"));
      return;
    }

    const submitBtn = document.getElementById("submitUploadBtn");
    submitBtn.disabled = true;
    try {
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Failed to read audio file."));
        reader.readAsDataURL(file);
      });

      const targetId = document.getElementById("uploadTargetSelect").value || null;
      const nameVal = document.getElementById("uploadNameInput").value.trim() || null;
      const refText = document.getElementById("uploadRefTextInput").value.trim();
      const defLang = document.getElementById("uploadLangSelect").value || "Auto";

      const resp = await fetch("/api/voices/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          persona_id: targetId,
          name: nameVal,
          filename: file.name,
          audio_b64: String(dataUrl),
          ref_text: refText,
          default_language: defLang,
          x_vector_only: !refText,
        }),
      });
      if (!resp.ok) {
        const j = await resp.json().catch(() => ({}));
        throw new Error(j.detail || `Upload HTTP ${resp.status}`);
      }
      const res = await resp.json();
      state.info.voices = res.voices;
      state.selectedPersonaId = res.voice.id;
      renderPersonas();
      closeUploadModal();
    } catch (err) {
      showError(err.message);
    } finally {
      submitBtn.disabled = false;
    }
  }

  // =========================================================================
  // Tab 3: Live A/B Race
  // =========================================================================
  function renderRaceMetrics(containerId, d) {
    const el = document.getElementById(containerId);
    if (!d) {
      el.innerHTML = "";
      return;
    }
    el.innerHTML = `
      <div class="race-metric-item"><div class="k">ms / frame</div><div class="v">${d.ms_per_frame.toFixed(2)} ms</div></div>
      <div class="race-metric-item"><div class="k">TTFA</div><div class="v">${d.ttfa_ms.toFixed(1)} ms</div></div>
      <div class="race-metric-item"><div class="k">RTF</div><div class="v">${d.rtf.toFixed(4)} (${d.realtime_x.toFixed(1)}×)</div></div>
      <div class="race-metric-item"><div class="k">Total</div><div class="v">${d.total_ms.toFixed(1)} ms</div></div>
      <div class="race-metric-item"><div class="k">Talker + CP</div><div class="v">${d.talker_ms.toFixed(1)} ms</div></div>
      <div class="race-metric-item"><div class="k">Code2Wav</div><div class="v">${d.decode_ms.toFixed(1)} ms</div></div>
    `;
  }

  async function runSingleForRace(modeId, stateBadgeId, metricsId, audioId) {
    const payload = buildRequestPayload(modeId);
    const badge = document.getElementById(stateBadgeId);
    badge.textContent = window.t("statusGenerating");
    const pcmChunks = [];
    let sampleRate = state.info?.sample_rate || 24000;
    let doneData = null;

    await consumeSSEStream(
      payload,
      {
        start(d) {
          state.activeRequestId = d.request_id;
          sampleRate = d.sample_rate || 24000;
        },
        chunk(d) {
          if (d.pcm16_b64) pcmChunks.push(b64ToInt16(d.pcm16_b64));
          badge.textContent = `${d.frames_total}f · ${d.ms_per_frame.toFixed(1)}ms/f`;
        },
        done(d) {
          doneData = d;
          badge.textContent = `${d.total_ms.toFixed(0)} ms`;
          renderRaceMetrics(metricsId, d);
          const m = getModeObj(d.mode);
          if (m) m.warmed_up = true;
        },
        error(d) {
          throw new Error(d.message || "Race error");
        },
      },
      state.abortCtrl.signal
    );

    if (pcmChunks.length > 0) {
      const wavBlob = buildWavBlob(concatInt16(pcmChunks), sampleRate);
      const url = URL.createObjectURL(wavBlob);
      document.getElementById(audioId).src = url;
      if (doneData && !doneData.cancelled) {
        const spkSel = document.getElementById("speakerSelect");
        const voiceLabel = spkSel?.selectedOptions?.[0]?.textContent || payload.speaker;
        state.history.unshift({ ...doneData, speaker: payload.speaker, voiceLabel, wavUrl: url });
        if (state.history.length > 20) state.history.pop();
        renderHistory();
      }
    }
    return doneData;
  }

  async function runABRace() {
    showError(null);
    const text = document.getElementById("textInput").value.trim();
    if (!text) {
      showError(window.t("errEmptyText"));
      return;
    }
    const modeA = document.getElementById("raceModeA").value;
    const modeB = document.getElementById("raceModeB").value;
    if (modeA === modeB) {
      showError(window.t("errSameMode"));
      return;
    }

    document.getElementById("raceTitleA").textContent = modeLabel(getModeObj(modeA));
    document.getElementById("raceTitleB").textContent = modeLabel(getModeObj(modeB));
    document.getElementById("raceBanner").classList.add("hidden");
    document.getElementById("raceColA").classList.remove("winner");
    document.getElementById("raceColB").classList.remove("winner");
    renderRaceMetrics("raceMetricsA", null);
    renderRaceMetrics("raceMetricsB", null);

    setRunning(true);
    state.abortCtrl = new AbortController();
    const statusLine = document.getElementById("raceStatusLine");

    try {
      statusLine.textContent = window.t("raceRunningA");
      const resA = await runSingleForRace(modeA, "raceStateA", "raceMetricsA", "raceAudioA");
      if (!resA || resA.cancelled) return;

      statusLine.textContent = window.t("raceRunningB");
      const resB = await runSingleForRace(modeB, "raceStateB", "raceMetricsB", "raceAudioB");
      if (!resB || resB.cancelled) return;

      const totalSpeedup = resA.total_ms / Math.max(resB.total_ms, 0.1);
      const frameSpeedup = resA.ms_per_frame / Math.max(resB.ms_per_frame, 0.01);
      const ttfaPct = ((resB.ttfa_ms - resA.ttfa_ms) / Math.max(resA.ttfa_ms, 0.1)) * 100;

      document.getElementById("raceSpeedup").textContent = `${totalSpeedup.toFixed(2)}×`;
      document.getElementById("raceFrameSpeedup").textContent = `${frameSpeedup.toFixed(2)}×`;
      document.getElementById("raceTtfaDelta").textContent = `${ttfaPct >= 0 ? "+" : ""}${ttfaPct.toFixed(1)}%`;
      document.getElementById("raceBanner").classList.remove("hidden");

      if (resB.total_ms < resA.total_ms) document.getElementById("raceColB").classList.add("winner");
      else document.getElementById("raceColA").classList.add("winner");

      statusLine.textContent = "";
      renderModes();
    } catch (err) {
      if (err.name !== "AbortError") showError(err.message);
      statusLine.textContent = "";
    } finally {
      state.activeRequestId = null;
      state.abortCtrl = null;
      setRunning(false);
    }
  }

  // =========================================================================
  // Initialization
  // =========================================================================
  async function init() {
    window.applyI18n();

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("hidden", p.id !== `panel-${target}`);
        });
      });
    });

    document.getElementById("langToggle").addEventListener("click", () => {
      window.currentLang = window.currentLang === "zh" ? "en" : "zh";
      localStorage.setItem("qwen_tts_demo_lang", window.currentLang);
      window.applyI18n();
      renderPersonas();
      renderPresets();
      renderModes();
      renderChatFeed();
      renderHistory();
      updateCharCount();
    });

    document.getElementById("personaModeSelect").addEventListener("change", (e) => {
      state.selectedMode = e.target.value;
      renderModes();
    });
    document.getElementById("chatModeSelect").addEventListener("change", (e) => {
      document.getElementById("llmConfigDrawer").classList.toggle("hidden", e.target.value !== "llm");
    });
    document.getElementById("chatSendBtn").addEventListener("click", sendPersonaMessage);
    document.getElementById("chatStopBtn").addEventListener("click", stopActiveRun);
    document.getElementById("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !state.running) {
        e.preventDefault();
        sendPersonaMessage();
      }
    });
    document.getElementById("clearChatBtn").addEventListener("click", () => {
      state.chatHistory = [];
      renderChatFeed();
    });

    document.getElementById("openUploadBtn").addEventListener("click", openUploadModal);
    document.getElementById("closeUploadBtn").addEventListener("click", closeUploadModal);
    document.getElementById("cancelUploadBtn").addEventListener("click", closeUploadModal);
    document.getElementById("submitUploadBtn").addEventListener("click", submitVoiceUpload);
    document.getElementById("uploadTargetSelect").addEventListener("change", (e) => {
      const p = getPersonaObj(e.target.value);
      document.getElementById("uploadNameInput").value = p ? p.name_en : "";
      document.getElementById("uploadRefTextInput").value = p ? (p.ref_text || "") : "";
    });

    document.getElementById("textInput").addEventListener("input", updateCharCount);
    document.getElementById("speakerSelect").addEventListener("change", syncRacePromptPreview);
    document.getElementById("seedInput").addEventListener("input", syncRacePromptPreview);
    document.getElementById("textInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !state.running) {
        e.preventDefault();
        runSingleSynthesize();
      }
    });
    document.getElementById("synthBtn").addEventListener("click", runSingleSynthesize);
    document.getElementById("stopBtn").addEventListener("click", stopActiveRun);
    document.getElementById("warmupBtn").addEventListener("click", runWarmup);
    document.getElementById("personaWarmupBtn").addEventListener("click", runWarmup);
    document.getElementById("raceStartBtn").addEventListener("click", runABRace);
    document.getElementById("raceStopBtn").addEventListener("click", stopActiveRun);
    document.getElementById("clearHistoryBtn").addEventListener("click", () => {
      state.history = [];
      renderHistory();
    });

    window.addEventListener("resize", () => {
      drawWaveform(state.waveformSamples, "grad");
      drawSparkline(state.chunkMpfHistory);
    });

    try {
      const resp = await fetch("/api/info");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.info = await resp.json();
      state.selectedMode = state.info.active_mode || "fast_w8_all";

      const langSel = document.getElementById("languageSelect");
      const upLangSel = document.getElementById("uploadLangSelect");
      langSel.innerHTML = "";
      upLangSel.innerHTML = "";
      (state.info.languages || []).forEach((l) => {
        langSel.add(new Option(l, l));
        upLangSel.add(new Option(l, l));
      });

      if (state.info.supports_instruct) {
        document.getElementById("instructField").classList.remove("hidden");
      }

      renderHeader();
      renderPersonas();
      renderPresets();
      renderModes();
      renderChatFeed();
      renderHistory();

      const firstPreset = state.info.presets?.[1] || state.info.presets?.[0];
      if (firstPreset) {
        document.getElementById("textInput").value = firstPreset.text;
        if ([...langSel.options].some((o) => o.value === firstPreset.language)) langSel.value = firstPreset.language;
        updateCharCount();
      }
      drawWaveform(null);
      drawSparkline([]);
    } catch (err) {
      showError(window.t("connError", { msg: err.message }));
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
