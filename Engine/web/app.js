(() => {
  "use strict";

  const SUBTITLE_EXTS = new Set([".srt", ".vtt", ".ass", ".ssa"]);
  const ALLOWED_EXTS = new Set([
    ".mp4", ".mkv", ".mov", ".avi", ".wmv", ".ts", ".webm",
    ".srt", ".vtt", ".ass", ".ssa",
  ]);
  const POLL_MS = 2000;

  const $ = (id) => document.getElementById(id);

  const el = {
    privacyBadge: $("privacyBadge"),
    profileChip: $("profileChip"),
    serverPill: $("serverPill"),
    serverPillText: $("serverPillText"),
    backendBadge: $("backendBadge"),
    gpuName: $("gpuName"),
    vramReadout: $("vramReadout"),
    vramTrack: $("vramTrack"),
    vramFill: $("vramFill"),
    vramFree: $("vramFree"),
    asrModel: $("asrModel"),
    llmModel: $("llmModel"),
    gpuLayers: $("gpuLayers"),
    serverUptime: $("serverUptime"),
    sessionCountBadge: $("sessionCountBadge"),
    sessionsList: $("sessionsList"),
    vramNotice: $("vramNotice"),
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    dropzonePrompt: $("dropzonePrompt"),
    selectedFileBox: $("selectedFileBox"),
    selectedFileName: $("selectedFileName"),
    selectedFileInfo: $("selectedFileInfo"),
    clearFileBtn: $("clearFileBtn"),
    offlineForm: $("offlineForm"),
    offSource: $("offSource"),
    offTarget: $("offTarget"),
    offPronouns: $("offPronouns"),
    offFast: $("offFast"),
    offBilingual: $("offBilingual"),
    offMux: $("offMux"),
    fastOptionWrap: $("fastOptionWrap"),
    muxOptionWrap: $("muxOptionWrap"),
    uploadProgressWrap: $("uploadProgressWrap"),
    uploadProgressLabel: $("uploadProgressLabel"),
    uploadProgressPct: $("uploadProgressPct"),
    uploadProgressFill: $("uploadProgressFill"),
    formFeedback: $("formFeedback"),
    startOfflineBtn: $("startOfflineBtn"),
    jobsCountBadge: $("jobsCountBadge"),
    jobsList: $("jobsList"),
    pollStamp: $("pollStamp"),
    quickTestForm: $("quickTestForm"),
    qtSource: $("qtSource"),
    qtTarget: $("qtTarget"),
    qtInput: $("qtInput"),
    qtSubmitBtn: $("qtSubmitBtn"),
    qtLatency: $("qtLatency"),
    qtOutput: $("qtOutput"),
  };

  let selectedFile = null;
  let isUploading = false;
  let quickTranslator = null;
  let quickOnline = false;
  let quickBusy = false;
  let openLogIds = new Set();

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let val = bytes;
    let idx = 0;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx += 1;
    }
    return `${val >= 10 || idx === 0 ? val.toFixed(0) : val.toFixed(1)} ${units[idx]}`;
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return `${h}h ${m}m ${r}s`;
    if (m > 0) return `${m}m ${r}s`;
    return `${r}s`;
  }

  function getFileExt(name) {
    const dot = name.lastIndexOf(".");
    return dot >= 0 ? name.slice(dot).toLowerCase() : "";
  }

  function setFeedback(text, kind = "") {
    el.formFeedback.textContent = text;
    el.formFeedback.className = "feedback-msg" + (kind ? ` is-${kind}` : "");
  }

  function applySelectedFile(file) {
    if (!file) {
      selectedFile = null;
      el.fileInput.value = "";
      el.dropzonePrompt.hidden = false;
      el.selectedFileBox.hidden = true;
      el.startOfflineBtn.disabled = true;
      el.offFast.disabled = false;
      el.offMux.disabled = false;
      el.fastOptionWrap.classList.remove("is-disabled");
      el.muxOptionWrap.classList.remove("is-disabled");
      return;
    }

    const ext = getFileExt(file.name);
    if (!ALLOWED_EXTS.has(ext)) {
      setFeedback(`Unsupported file "${ext || "(none)"}". Use video or .srt/.vtt/.ass/.ssa.`, "err");
      return;
    }

    selectedFile = file;
    const isSub = SUBTITLE_EXTS.has(ext);
    el.selectedFileName.textContent = file.name;
    el.selectedFileInfo.textContent = `${formatBytes(file.size)} • ${isSub ? "Subtitle file (direct LLM translation)" : "Video file (Audio → ASR → LLM)"}`;
    el.dropzonePrompt.hidden = true;
    el.selectedFileBox.hidden = false;
    el.startOfflineBtn.disabled = isUploading;

    if (isSub) {
      el.offFast.checked = false;
      el.offFast.disabled = true;
      el.offMux.checked = false;
      el.offMux.disabled = true;
      el.fastOptionWrap.classList.add("is-disabled");
      el.muxOptionWrap.classList.add("is-disabled");
    } else {
      el.offFast.disabled = false;
      el.offMux.disabled = false;
      el.fastOptionWrap.classList.remove("is-disabled");
      el.muxOptionWrap.classList.remove("is-disabled");
    }
    setFeedback("");
  }

  function setPrivacyBadge(text, style, translator = null, online = false) {
    el.privacyBadge.textContent = text;
    el.privacyBadge.className = `chip ${style}`;
    quickTranslator = translator;
    quickOnline = online;
    el.qtSubmitBtn.disabled = quickBusy || !quickTranslator;
  }

  function renderTelemetry(data) {
    const isOk = data.status === "ok";
    const route = data.effective_translator;
    const translator = { google: "Free Google Translate", openai: "OpenAI-compatible API" }[route];
    const unavailable = route === "local_unavailable" || route === "unavailable";
    if (unavailable) {
      setPrivacyBadge("OFFLINE · NO MODEL", "chip-danger");
    } else if (data.online_translation === true && route === "google") {
      setPrivacyBadge("ONLINE · GOOGLE", "chip-amber", route, true);
    } else if (data.online_translation === true && route === "openai") {
      setPrivacyBadge("REMOTE API", "chip-accent", route, true);
    } else if (data.online_translation === false && (route === "local" || route === "openai")) {
      setPrivacyBadge("100% LOCAL", "chip-ok", route);
    } else {
      setPrivacyBadge("CHECKING PRIVACY", "");
    }
    el.serverPill.className = `status-pill ${isOk ? "is-online" : "is-starting"}`;
    if (isOk) {
      el.serverPillText.textContent = translator ? `Ready • ${translator}` : "Ready";
    } else if (data.status === "degraded") {
      el.serverPillText.textContent = unavailable ? "Translator unavailable" : "ASR unavailable";
    } else {
      el.serverPillText.textContent = "Starting models…";
    }

    const backend = String(data.llama_backend || "cpu").toUpperCase();
    const prof = String(data.hardware_profile || "auto").toUpperCase();
    el.profileChip.textContent = translator ? prof : `${prof} • ${backend}`;
    el.backendBadge.textContent = translator || backend;

    el.gpuName.textContent = data.gpu_name || (backend === "CPU" ? "CPU Fallback Mode" : "NVIDIA GPU");
    el.asrModel.textContent = data.asr || "—";
    el.llmModel.textContent = data.llm || "—";
    el.llmModel.title = data.llm || "";

    const layers = Number(data.gpu_layers);
    if (translator) {
      el.gpuLayers.textContent = "0 (No Local LLM)";
    } else if (!Number.isFinite(layers) || layers <= 0) {
      el.gpuLayers.textContent = "0 (CPU)";
    } else if (layers >= 99) {
      el.gpuLayers.textContent = "Full GPU (99)";
    } else {
      el.gpuLayers.textContent = `${layers} layers (Hybrid)`;
    }

    el.serverUptime.textContent = formatDuration(data.uptime_sec);

    if (data.vram_total_mb && data.vram_used_mb !== null && data.vram_used_mb !== undefined) {
      const usedGib = data.vram_used_mb / 1024;
      const totalGib = data.vram_total_mb / 1024;
      const freeGib = (data.vram_free_mb ?? Math.max(0, data.vram_total_mb - data.vram_used_mb)) / 1024;
      const pct = Math.max(0, Math.min(100, Math.round((data.vram_used_mb / data.vram_total_mb) * 100)));
      el.vramReadout.textContent = `${usedGib.toFixed(1)} / ${totalGib.toFixed(1)} GiB (${pct}%)`;
      el.vramFree.textContent = `${freeGib.toFixed(1)} GiB free`;
      el.vramFill.style.width = `${pct}%`;
      el.vramTrack.setAttribute("aria-valuenow", String(pct));
      el.vramFill.className = "meter-fill" + (pct >= 90 ? " is-high" : pct >= 75 ? " is-warn" : "");
    } else {
      el.vramReadout.textContent = "N/A (CPU)";
      el.vramFree.textContent = "No NVIDIA GPU telemetry";
      el.vramFill.style.width = "0%";
      el.vramTrack.setAttribute("aria-valuenow", "0");
      el.vramFill.className = "meter-fill";
    }
  }

  function renderSessions(sessions, activeCount) {
    const count = Number(activeCount || 0);
    el.sessionCountBadge.textContent = `${count} active`;
    el.sessionCountBadge.className = `chip tabular ${count > 0 ? "chip-ok" : "chip-neutral"}`;
    el.vramNotice.hidden = count === 0;

    if (!Array.isArray(sessions) || sessions.length === 0) {
      el.sessionsList.innerHTML =
        '<p class="empty-state">No active browser tabs. Open any video in Chrome or Edge and click the <strong>SubLoom Live</strong> extension icon.</p>';
      return;
    }

    el.sessionsList.textContent = "";
    for (const s of sessions) {
      const card = document.createElement("div");
      card.className = "session-card";

      const top = document.createElement("div");
      top.className = "session-top";

      const idEl = document.createElement("span");
      idEl.className = "session-id tabular";
      idEl.textContent = `Session #${s.id}`;

      const stateChip = document.createElement("span");
      stateChip.className = `chip ${s.state === "processing" ? "chip-amber" : "chip-ok"}`;
      stateChip.textContent = s.state === "processing" ? "Processing" : "Listening";

      top.append(idEl, stateChip);

      const meta = document.createElement("div");
      meta.className = "session-meta tabular";
      const route = `${String(s.source_lang || "auto").toUpperCase()} → ${String(s.target_lang || "en").toUpperCase()}`;
      const latency = s.last_ms !== null && s.last_ms !== undefined ? `${s.last_ms} ms` : "—";
      meta.textContent = `${route} • ${s.cues || 0} cues • Last: ${latency}`;

      card.append(top, meta);
      el.sessionsList.appendChild(card);
    }
  }

  function statusChipClass(status) {
    if (status === "completed") return "chip-ok";
    if (status === "running") return "chip-accent";
    if (status === "failed") return "chip-danger";
    if (status === "queued") return "chip-amber";
    return "chip-neutral";
  }

  function renderJobs(jobs) {
    const list = Array.isArray(jobs) ? jobs : [];
    el.jobsCountBadge.textContent = `${list.length} ${list.length === 1 ? "job" : "jobs"}`;

    if (list.length === 0) {
      el.jobsList.innerHTML =
        '<p class="empty-state">No offline translation jobs yet. Drop a video or subtitle file above to generate 1-to-1 aligned <code>.srt</code> outputs locally.</p>';
      return;
    }

    el.jobsList.textContent = "";
    for (const job of list) {
      const card = document.createElement("div");
      card.className = "job-card";

      const head = document.createElement("div");
      head.className = "job-head";

      const name = document.createElement("div");
      name.className = "job-name";
      name.textContent = job.filename;

      const chip = document.createElement("span");
      chip.className = `chip ${statusChipClass(job.status)}`;
      chip.textContent = job.status.toUpperCase();

      head.append(name, chip);

      const sub = document.createElement("div");
      sub.className = "job-sub tabular";
      const parts = [
        `${String(job.source_lang).toUpperCase()} → ${String(job.target_lang).toUpperCase()}`,
        job.stage || job.status,
      ];
      if (job.elapsed_sec > 0) parts.push(`${job.elapsed_sec}s`);
      if (job.cues_count !== null && job.cues_count !== undefined) parts.push(`${job.cues_count} cues`);
      if (job.bilingual) parts.push("Bilingual");
      if (job.fast) parts.push("Fast");
      sub.textContent = parts.join(" • ");

      card.append(head, sub);

      if (job.error) {
        const errBox = document.createElement("div");
        errBox.className = "job-error";
        errBox.textContent = job.error;
        card.appendChild(errBox);
      }

      const actions = document.createElement("div");
      actions.className = "job-actions";

      if (job.status === "queued" || job.status === "running") {
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "btn btn-danger-outline";
        cancelBtn.textContent = "Cancel";
        cancelBtn.addEventListener("click", () => cancelJob(job.id));
        actions.appendChild(cancelBtn);
      }

      const dl = job.downloads || {};
      const dlDefs = [
        ["tgt", `Download .${job.target_lang}.srt`, "btn-primary"],
        ["bilingual", "Download .bilingual.srt", "btn-secondary"],
        ["src", "Source .srt", "btn-ghost"],
        ["mkv", "Soft-sub .mkv", "btn-secondary"],
        ["audit", "Audit JSON", "btn-ghost"],
      ];
      for (const [kind, label, cls] of dlDefs) {
        if (!dl[kind]) continue;
        const a = document.createElement("a");
        a.href = dl[kind];
        a.className = `btn btn-sm ${cls}`;
        a.textContent = label;
        a.setAttribute("download", "");
        actions.appendChild(a);
      }

      if (actions.children.length > 0) {
        card.appendChild(actions);
      }

      if (Array.isArray(job.logs) && job.logs.length > 0) {
        const details = document.createElement("details");
        details.className = "job-logs";
        if (openLogIds.has(job.id)) details.open = true;
        details.addEventListener("toggle", () => {
          if (details.open) openLogIds.add(job.id);
          else openLogIds.delete(job.id);
        });
        const summary = document.createElement("summary");
        summary.textContent = `Pipeline log (${job.logs.length} lines)`;
        const pre = document.createElement("pre");
        pre.textContent = job.logs.join("\n");
        details.append(summary, pre);
        card.appendChild(details);
      }

      el.jobsList.appendChild(card);
    }
  }

  async function cancelJob(jobId) {
    try {
      const res = await fetch(`/api/offline/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST",
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setFeedback(err.detail || "Could not cancel job.", "err");
      }
      await pollStatus();
    } catch {
      setFeedback("Failed to reach local server.", "err");
    }
  }

  async function pollStatus() {
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderTelemetry(data);
      renderSessions(data.sessions, data.active_sessions);
      renderJobs(data.jobs);
      el.pollStamp.textContent = `Updated ${new Date().toLocaleTimeString()}`;
    } catch {
      setPrivacyBadge("SERVER OFFLINE", "chip-danger");
      el.serverPill.className = "status-pill is-offline";
      el.serverPillText.textContent = "Server offline";
      el.pollStamp.textContent = "Disconnected — retrying…";
    }
  }

  function uploadOfflineFile(file) {
    const params = new URLSearchParams({
      source_lang: el.offSource.value,
      target_lang: el.offTarget.value,
      fast: el.offFast.checked ? "true" : "false",
      bilingual: el.offBilingual.checked ? "true" : "false",
      mux: el.offMux.checked ? "true" : "false",
      pronouns: el.offPronouns.value.trim(),
    });

    isUploading = true;
    el.startOfflineBtn.disabled = true;
    el.uploadProgressWrap.hidden = false;
    el.uploadProgressFill.style.width = "0%";
    el.uploadProgressPct.textContent = "0%";
    el.uploadProgressLabel.textContent = `Transferring ${file.name}…`;
    setFeedback("");

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/offline/jobs?${params.toString()}`);
    xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
    xhr.setRequestHeader("Content-Type", "application/octet-stream");

    xhr.upload.addEventListener("progress", (evt) => {
      if (!evt.lengthComputable) return;
      const pct = Math.min(100, Math.round((evt.loaded / evt.total) * 100));
      el.uploadProgressFill.style.width = `${pct}%`;
      el.uploadProgressPct.textContent = `${pct}%`;
    });

    xhr.addEventListener("load", () => {
      isUploading = false;
      el.uploadProgressWrap.hidden = true;
      if (xhr.status >= 200 && xhr.status < 300) {
        applySelectedFile(null);
        setFeedback("Queued offline translation job.", "ok");
        pollStatus();
      } else {
        el.startOfflineBtn.disabled = !selectedFile;
        let msg = `Upload failed (HTTP ${xhr.status}).`;
        try {
          const parsed = JSON.parse(xhr.responseText);
          if (parsed.detail) msg = parsed.detail;
        } catch {}
        setFeedback(msg, "err");
      }
    });

    xhr.addEventListener("error", () => {
      isUploading = false;
      el.uploadProgressWrap.hidden = true;
      el.startOfflineBtn.disabled = !selectedFile;
      setFeedback("Network error while sending file to local server.", "err");
    });

    xhr.send(file);
  }

  // Dropzone events
  el.dropzone.addEventListener("click", (evt) => {
    if (evt.target === el.clearFileBtn || el.clearFileBtn.contains(evt.target)) return;
    el.fileInput.click();
  });

  el.dropzone.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter" || evt.key === " ") {
      evt.preventDefault();
      el.fileInput.click();
    }
  });

  el.fileInput.addEventListener("change", () => {
    if (el.fileInput.files && el.fileInput.files[0]) {
      applySelectedFile(el.fileInput.files[0]);
    }
  });

  el.clearFileBtn.addEventListener("click", (evt) => {
    evt.stopPropagation();
    applySelectedFile(null);
  });

  ["dragenter", "dragover"].forEach((name) => {
    el.dropzone.addEventListener(name, (evt) => {
      evt.preventDefault();
      evt.stopPropagation();
      el.dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "dragend", "drop"].forEach((name) => {
    el.dropzone.addEventListener(name, (evt) => {
      evt.preventDefault();
      evt.stopPropagation();
      el.dropzone.classList.remove("is-dragover");
    });
  });

  el.dropzone.addEventListener("drop", (evt) => {
    const files = evt.dataTransfer && evt.dataTransfer.files;
    if (files && files[0]) {
      applySelectedFile(files[0]);
    }
  });

  el.offlineForm.addEventListener("submit", (evt) => {
    evt.preventDefault();
    if (!selectedFile || isUploading) return;
    uploadOfflineFile(selectedFile);
  });

  // Quick text translation test
  el.quickTestForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    const text = el.qtInput.value.trim();
    const translatorBackend = quickTranslator;
    if (!text || !translatorBackend || quickBusy) return;

    quickBusy = true;
    el.qtSubmitBtn.disabled = true;
    el.qtLatency.textContent = "Translating…";
    el.qtOutput.hidden = true;
    try {
      const res = await fetch("/api/translate-text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          source_lang: el.qtSource.value,
          target_lang: el.qtTarget.value,
          translator_backend: translatorBackend,
          online_translation: quickOnline,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        el.qtOutput.textContent = data.detail?.message || data.detail || `HTTP ${res.status}`;
        el.qtOutput.className = "qt-output is-err";
        el.qtOutput.hidden = false;
        el.qtLatency.textContent = "";
      } else {
        el.qtOutput.textContent = data.text || "(empty output)";
        el.qtOutput.className = "qt-output";
        el.qtOutput.hidden = false;
        el.qtLatency.textContent = `${String(data.lang || "?").toUpperCase()} → ${String(data.target_lang || "?").toUpperCase()} • ${data.llm_ms ?? 0} ms`;
      }
    } catch {
      el.qtOutput.textContent = "Could not connect to local server.";
      el.qtOutput.className = "qt-output is-err";
      el.qtOutput.hidden = false;
      el.qtLatency.textContent = "";
    } finally {
      quickBusy = false;
      el.qtSubmitBtn.disabled = !quickTranslator;
    }
  });

  pollStatus();
  window.setInterval(pollStatus, POLL_MS);
})();
