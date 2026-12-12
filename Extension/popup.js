const DEFAULT_PORT = 8766;
const LOCAL_UNAVAILABLE = "Local GPU LLM is unavailable on this server. Select an available translator.";

const DEFAULT_SETTINGS = {
  source_lang: "auto",
  target_lang: "en",
  translatorBackend: "auto",
  pronouns: "",
  vad_threshold: 0.35,
  showOriginal: true,
  showLatency: true,
  drafts: true,
  fastPathCc: true,
  serverPort: DEFAULT_PORT,
  fontSize: 24,
  bottomOffset: 48,
  exportMode: "target"
};

const el = {
  serverDot: document.getElementById("serverDot"),
  healthLine: document.getElementById("healthLine"),
  vramLine: document.getElementById("vramLine"),
  sourceLangSelect: document.getElementById("sourceLangSelect"),
  targetLangSelect: document.getElementById("targetLangSelect"),
  translatorSelect: document.getElementById("translatorSelect"),
  onlineNotice: document.getElementById("onlineNotice"),
  pronounsInput: document.getElementById("pronounsInput"),
  vadSelect: document.getElementById("vadSelect"),
  fontSizeRange: document.getElementById("fontSizeRange"),
  fontSizeVal: document.getElementById("fontSizeVal"),
  bottomOffsetRange: document.getElementById("bottomOffsetRange"),
  bottomOffsetVal: document.getElementById("bottomOffsetVal"),
  fastPathCc: document.getElementById("fastPathCc"),
  drafts: document.getElementById("drafts"),
  showOriginal: document.getElementById("showOriginal"),
  showLatency: document.getElementById("showLatency"),
  portInput: document.getElementById("portInput"),
  toggleBtn: document.getElementById("toggleBtn"),
  historyCount: document.getElementById("historyCount"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  exportModeSelect: document.getElementById("exportModeSelect"),
  exportSrtBtn: document.getElementById("exportSrtBtn"),
  statusMsg: document.getElementById("statusMsg")
};

let serverOnline = false;
let serverTranslator = null;
let availableTranslators = null;
let serverOnlineTranslation = false;
let isRunning = false;
let isBusy = false;
let healthSeq = 0;
let healthAbort = null;
let localErrorPinned = false;
let historyLineCount = 0;

function normalizePort(raw) {
  const num = Number(raw);
  return Number.isInteger(num) && num >= 1024 && num <= 65535 ? num : DEFAULT_PORT;
}

function getHealthUrl() {
  return `http://127.0.0.1:${normalizePort(el.portInput.value)}/health`;
}

function readFormSettings() {
  return {
    source_lang: el.sourceLangSelect.value || "auto",
    target_lang: el.targetLangSelect.value || "en",
    translatorBackend: el.translatorSelect.value || "auto",
    pronouns: el.pronounsInput.value.trim(),
    vad_threshold: Number(el.vadSelect.value),
    fontSize: Number(el.fontSizeRange.value),
    bottomOffset: Number(el.bottomOffsetRange.value),
    fastPathCc: el.fastPathCc.checked,
    drafts: el.drafts.checked,
    showOriginal: el.showOriginal.checked,
    showLatency: el.showLatency.checked,
    serverPort: normalizePort(el.portInput.value),
    exportMode: el.exportModeSelect.value === "bilingual" ? "bilingual" : "target"
  };
}

function applyFormSettings(s) {
  el.sourceLangSelect.value = s.source_lang || "auto";
  el.targetLangSelect.value = s.target_lang || "en";
  el.translatorSelect.value = s.translatorBackend === "external" ? "openai" : (s.translatorBackend || "auto");
  el.pronounsInput.value = s.pronouns || "";
  el.vadSelect.value = String(s.vad_threshold ?? 0.35);
  el.fontSizeRange.value = String(s.fontSize ?? 24);
  el.fontSizeVal.textContent = String(s.fontSize ?? 24);
  el.bottomOffsetRange.value = String(s.bottomOffset ?? 48);
  el.bottomOffsetVal.textContent = String(s.bottomOffset ?? 48);
  el.fastPathCc.checked = s.fastPathCc !== false;
  el.drafts.checked = s.drafts !== false;
  el.showOriginal.checked = s.showOriginal !== false;
  el.showLatency.checked = s.showLatency !== false;
  el.portInput.value = String(normalizePort(s.serverPort));
  el.exportModeSelect.value = s.exportMode === "bilingual" ? "bilingual" : "target";
}

function renderHistoryControls(count) {
  const safeCount = Math.max(0, Number(count) || 0);
  historyLineCount = safeCount;
  const label = safeCount === 1 ? "1 line" : `${safeCount} lines`;
  el.historyCount.textContent = `Session transcript: ${label}`;
  el.exportSrtBtn.disabled = safeCount === 0;
  el.clearHistoryBtn.disabled = safeCount === 0;
}

function triggerSrtDownload(filename, srtText) {
  const blob = new Blob([srtText], { type: "application/x-subrip;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function setStatus(text, isErr = false) {
  el.statusMsg.textContent = text || "";
  el.statusMsg.classList.toggle("err", Boolean(isErr));
}

function selectedTranslator() {
  const selected = el.translatorSelect.value;
  return selected === "auto" ? serverTranslator : selected;
}

function renderButton() {
  el.portInput.disabled = isRunning || isBusy;
  if (isBusy) {
    el.toggleBtn.disabled = true;
    return;
  }
  if (isRunning) {
    el.toggleBtn.disabled = false;
    el.toggleBtn.textContent = "Stop live subtitles";
    el.toggleBtn.classList.remove("primary");
    el.toggleBtn.classList.add("stop");
  } else {
    el.toggleBtn.disabled = !serverOnline ||
      (availableTranslators !== null && !availableTranslators.includes(selectedTranslator()));
    el.toggleBtn.textContent = "Start live subtitles on this tab";
    el.toggleBtn.classList.remove("stop");
    el.toggleBtn.classList.add("primary");
  }
}

function renderTranslatorHealth(data) {
  serverTranslator = data?.translator_backend || null;
  availableTranslators = Array.isArray(data?.available_translators) ? data.available_translators : null;
  serverOnlineTranslation = Boolean(data?.online_translation);
  const local = el.translatorSelect.querySelector('[value="local"]');
  local.disabled = availableTranslators !== null && !availableTranslators.includes("local");
  local.textContent = local.disabled ? "Local GPU LLM (Unavailable on this server)" : "Local GPU LLM (100% Offline)";
  const openai = el.translatorSelect.querySelector('[value="openai"]');
  openai.disabled = !availableTranslators?.includes("openai");
  openai.hidden = openai.disabled && el.translatorSelect.value !== "openai";
  renderTranslatorNotice();
}

function renderTranslatorNotice() {
  const selected = selectedTranslator();
  const unavailable = selected === "local" && availableTranslators !== null && !availableTranslators.includes("local");
  let notice = "";
  if (unavailable) {
    notice = LOCAL_UNAVAILABLE;
  } else if (selected === "google") {
    notice = "Online mode: sends transcript text to Google Translate (0 VRAM)";
  } else if (selected === "openai" && serverOnlineTranslation) {
    notice = "Online mode: sends transcript text to remote OpenAI-compatible API";
  }
  if (el.onlineNotice.textContent !== notice) {
    el.onlineNotice.textContent = notice;
  }
  el.onlineNotice.hidden = !notice;
  if (unavailable && !isRunning && !isBusy) {
    setStatus(LOCAL_UNAVAILABLE, true);
  } else if (el.statusMsg.textContent === LOCAL_UNAVAILABLE) {
    setStatus("");
  }
}

async function refreshHealth() {
  const seq = ++healthSeq;
  if (healthAbort) {
    healthAbort.abort();
  }
  const controller = new AbortController();
  healthAbort = controller;
  const port = normalizePort(el.portInput.value);
  try {
    const resp = await fetch(getHealthUrl(), { cache: "no-store", signal: controller.signal });
    if (seq !== healthSeq) {
      return;
    }
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = await resp.json();
    if (seq !== healthSeq) {
      return;
    }
    const isValidServer =
      (data.service === "subloom" || data.service === "subtitles-open") &&
      typeof data.asr === "string" &&
      data.asr.length > 0 &&
      typeof data.llm_profile === "string" &&
      data.llm_profile.length > 0;
    if (!isValidServer) {
      serverOnline = false;
      renderTranslatorHealth(null);
      el.serverDot.classList.remove("online");
      el.healthLine.textContent = `Port ${port} is used by another service (not SubLoom)`;
      el.vramLine.textContent = `Change port or stop the other app on port ${port}`;
      renderButton();
      return;
    }
    serverOnline = data.asr_ready ?? (data.asr_status ? data.asr_status === "ready" : data.status === "ok");
    renderTranslatorHealth(data);
    el.serverDot.classList.toggle("online", serverOnline);
    const tierTag = data.hardware_profile ? `[${data.hardware_profile}] ` : "";
    el.healthLine.textContent = serverOnline
      ? `${tierTag}${data.asr} • ${data.llm_profile}`
      : `Starting server (${data.status})…`;
    const hasLocalLlm = !serverTranslator || serverTranslator === "local";
    const backendTag = hasLocalLlm && data.llama_backend ? ` • ${String(data.llama_backend).toUpperCase()}` : "";
    if (data.vram_used_mb != null && data.vram_total_mb != null) {
      const usedG = (data.vram_used_mb / 1024).toFixed(1);
      const totalG = (data.vram_total_mb / 1024).toFixed(1);
      el.vramLine.textContent = `VRAM: ${usedG}/${totalG} GiB${backendTag} • Sessions: ${data.active_sessions ?? 0}`;
    } else {
      el.vramLine.textContent = `Sessions: ${data.active_sessions ?? 0}${backendTag}`;
    }
    renderButton();
  } catch (err) {
    if (seq !== healthSeq || (err && err.name === "AbortError")) {
      return;
    }
    serverOnline = false;
    renderTranslatorHealth(null);
    el.serverDot.classList.remove("online");
    el.healthLine.textContent = `Server offline (127.0.0.1:${port})`;
    el.vramLine.textContent = "Run SubLoomTray.exe from your SubLoom folder";
    renderButton();
  }
}

async function refreshBackgroundState() {
  if (isBusy) {
    return;
  }
  try {
    const state = await chrome.runtime.sendMessage({ type: "GET_STATE" });
    if (isBusy) {
      return;
    }
    if (state) {
      isRunning = Boolean(state.running);
      renderHistoryControls(state.historyCount ?? 0);
      if (state.lastError) {
        localErrorPinned = false;
        setStatus(state.lastError, true);
      } else if (isRunning) {
        localErrorPinned = false;
        const lat = state.lastLatencyMs != null ? ` • ${state.lastLatencyMs} ms` : "";
        setStatus(`Active (${state.lastStatus || "listening"}${lat})`);
      } else if (state.lastStatus === "ws_closed" && !localErrorPinned) {
        setStatus("WebSocket connection to local server closed.", true);
      } else if (!localErrorPinned) {
        setStatus("");
      }
      renderTranslatorNotice();
      renderButton();
    }
  } catch (_) {}
}

async function saveAndPushConfig() {
  const settings = readFormSettings();
  el.fontSizeVal.textContent = String(settings.fontSize);
  el.bottomOffsetVal.textContent = String(settings.bottomOffset);
  await chrome.storage.local.set({ subloomSettings: settings });
  await chrome.runtime.sendMessage({ type: "UPDATE_CONFIG", settings }).catch(() => {});
}

async function init() {
  const stored = await chrome.storage.local.get(["subloomSettings", "subtitlesOpenSettings", "subloomLiveHistory"]);
  const openai = document.createElement("option");
  openai.value = "openai";
  openai.textContent = "OpenAI-compatible API";
  openai.hidden = openai.disabled = true;
  el.translatorSelect.append(openai);
  applyFormSettings({ ...DEFAULT_SETTINGS, ...(stored.subtitlesOpenSettings || {}), ...(stored.subloomSettings || {}) });
  renderTranslatorNotice();
  if (stored.subloomLiveHistory) {
    const initialHistory = SubLoomSrtExport.normalizeHistory(stored.subloomLiveHistory);
    renderHistoryControls(initialHistory.entries.length);
  }

  for (const inputEl of [
    el.sourceLangSelect,
    el.targetLangSelect,
    el.translatorSelect,
    el.pronounsInput,
    el.vadSelect,
    el.fontSizeRange,
    el.bottomOffsetRange,
    el.fastPathCc,
    el.drafts,
    el.showOriginal,
    el.showLatency,
    el.portInput,
    el.exportModeSelect
  ]) {
    inputEl.addEventListener("change", () => {
      localErrorPinned = false;
      if (inputEl === el.translatorSelect) {
        renderTranslatorNotice();
        renderButton();
      }
      el.portInput.value = String(normalizePort(el.portInput.value));
      saveAndPushConfig().catch(() => {});
      if (inputEl === el.portInput) {
        refreshHealth().catch(() => {});
      }
    });
  }
  el.fontSizeRange.addEventListener("input", () => {
    el.fontSizeVal.textContent = el.fontSizeRange.value;
  });
  el.bottomOffsetRange.addEventListener("input", () => {
    el.bottomOffsetVal.textContent = el.bottomOffsetRange.value;
  });

  el.toggleBtn.addEventListener("click", async () => {
    if (isBusy) {
      return;
    }
    localErrorPinned = false;
    isBusy = true;
    renderButton();
    try {
      if (isRunning) {
        await chrome.runtime.sendMessage({ type: "STOP_LIVE" });
        isRunning = false;
        localErrorPinned = true;
        const stopped = await chrome.runtime.sendMessage({ type: "GET_STATE" }).catch(() => null);
        setStatus(
          stopped?.lastError || (historyLineCount > 0
            ? `Stopped. ${historyLineCount} line(s) ready to export.`
            : "Stopped."),
          Boolean(stopped?.lastError)
        );
      } else {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || tab.id == null) {
          throw new Error("No active browser tab found.");
        }
        const settings = readFormSettings();
        await chrome.storage.local.set({ subloomSettings: settings });
        const resp = await chrome.runtime.sendMessage({
          type: "START_LIVE",
          tabId: tab.id,
          tabTitle: tab.title || "",
          settings
        });
        if (!resp || !resp.ok) {
          throw new Error((resp && resp.error) || "Failed to start capture.");
        }
        isRunning = true;
        renderHistoryControls(0);
        setStatus("Capturing tab audio & translating live…");
      }
    } catch (err) {
      localErrorPinned = true;
      setStatus(err?.message || String(err), true);
    } finally {
      isBusy = false;
      renderButton();
      refreshBackgroundState().catch(() => {});
    }
  });

  el.exportSrtBtn.addEventListener("click", async () => {
    try {
      let history = null;
      try {
        const resp = await chrome.runtime.sendMessage({ type: "GET_HISTORY" });
        if (resp && resp.ok && resp.history) {
          history = resp.history;
        }
      } catch (_) {}
      if (!history && chrome.storage && chrome.storage.local) {
        const storedHistory = await chrome.storage.local.get("subloomLiveHistory");
        history = storedHistory && storedHistory.subloomLiveHistory;
      }
      const normalized = SubLoomSrtExport.normalizeHistory(history);
      renderHistoryControls(normalized.entries.length);
      if (normalized.entries.length === 0) {
        localErrorPinned = true;
        setStatus("No subtitles recorded yet.", true);
        return;
      }
      const bilingual = el.exportModeSelect.value === "bilingual";
      const srtText = SubLoomSrtExport.serializeLiveHistoryToSrt(normalized, { bilingual });
      if (!srtText) {
        localErrorPinned = true;
        setStatus("No valid subtitle lines to export.", true);
        return;
      }
      const filename = SubLoomSrtExport.buildExportFilename(normalized, { bilingual });
      triggerSrtDownload(filename, srtText);
      localErrorPinned = true;
      setStatus(`Exported ${normalized.entries.length} line(s) → ${filename}`);
    } catch (err) {
      localErrorPinned = true;
      setStatus(err?.message || String(err), true);
    }
  });

  el.clearHistoryBtn.addEventListener("click", async () => {
    try {
      await chrome.runtime.sendMessage({ type: "CLEAR_HISTORY" });
      renderHistoryControls(0);
      localErrorPinned = true;
      setStatus("Session transcript cleared.");
    } catch (err) {
      localErrorPinned = true;
      setStatus(err?.message || String(err), true);
    }
  });

  await Promise.all([refreshHealth(), refreshBackgroundState()]);
  setInterval(() => {
    refreshHealth();
    refreshBackgroundState();
  }, 2000);
}

init();
