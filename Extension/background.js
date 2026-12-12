importScripts("srt_export.js");

const DEFAULT_PORT = 8766;
const OFFSCREEN_PATH = "offscreen.html";
const SESSION_KEY = "subloomSession";
const HISTORY_KEY = "subloomLiveHistory";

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
  bottomOffset: 48
};

function normalizePort(port) {
  const num = Number(port);
  return Number.isInteger(num) && num >= 1024 && num <= 65535 ? num : DEFAULT_PORT;
}

function buildWsUrl(port) {
  return `ws://127.0.0.1:${normalizePort(port)}/ws/live`;
}

let stateLoaded = false;
let stateLoadPromise = null;
let lifecycleChain = Promise.resolve();
let historyWriteChain = Promise.resolve();
const mediaFrames = new Map();
let liveHistory = SubLoomSrtExport.createEmptyHistory();

const activeState = {
  running: false,
  tabId: null,
  sessionId: 0,
  settings: { ...DEFAULT_SETTINGS },
  lastLatencyMs: null,
  lastStatus: "idle",
  lastError: null
};

function serializeLifecycle(taskFn) {
  const next = lifecycleChain.then(taskFn, taskFn);
  lifecycleChain = next.catch(() => {});
  return next;
}

async function persistState() {
  if (!chrome.storage || !chrome.storage.session) {
    return;
  }
  await chrome.storage.session.set({
    [SESSION_KEY]: {
      running: activeState.running,
      tabId: activeState.tabId,
      sessionId: activeState.sessionId,
      settings: activeState.settings,
      lastLatencyMs: activeState.lastLatencyMs,
      lastStatus: activeState.lastStatus,
      lastError: activeState.lastError,
      mediaFrames: Array.from(mediaFrames)
    }
  }).catch(() => {});
}

function persistHistory() {
  if (!chrome.storage || !chrome.storage.local) {
    return Promise.resolve();
  }
  const snapshot = liveHistory;
  const next = historyWriteChain.then(
    () => chrome.storage.local.set({ [HISTORY_KEY]: snapshot }).catch(() => {}),
    () => chrome.storage.local.set({ [HISTORY_KEY]: snapshot }).catch(() => {})
  );
  historyWriteChain = next.catch(() => {});
  return next;
}

async function hasOffscreenDocument() {
  if (typeof chrome.runtime.getContexts === "function") {
    const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_PATH);
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ["OFFSCREEN_DOCUMENT"],
      documentUrls: [offscreenUrl]
    });
    return contexts.length > 0;
  }
  if (chrome.offscreen && typeof chrome.offscreen.hasDocument === "function") {
    return chrome.offscreen.hasDocument();
  }
  return false;
}

async function loadStateFromSession() {
  if (chrome.storage && chrome.storage.session) {
    try {
      const data = await chrome.storage.session.get(SESSION_KEY);
      const saved = data && data[SESSION_KEY];
      if (saved && typeof saved === "object") {
        activeState.running = Boolean(saved.running);
        activeState.tabId = saved.tabId ?? null;
        activeState.sessionId = Number(saved.sessionId || 0);
        activeState.settings = { ...DEFAULT_SETTINGS, ...(saved.settings || {}) };
        activeState.lastLatencyMs = saved.lastLatencyMs ?? null;
        activeState.lastStatus = saved.lastStatus || "idle";
        activeState.lastError = saved.lastError || null;
        mediaFrames.clear();
        if (Array.isArray(saved.mediaFrames)) {
          for (const [frameId, report] of saved.mediaFrames) {
            mediaFrames.set(frameId, report);
          }
        }
      }
    } catch (_) {}
  }
  if (chrome.storage && chrome.storage.local) {
    try {
      const hData = await chrome.storage.local.get(HISTORY_KEY);
      if (hData && hData[HISTORY_KEY]) {
        const saved = hData[HISTORY_KEY];
        liveHistory = SubLoomSrtExport.normalizeHistory(saved);
        if (Object.hasOwn(saved, "tabUrl")) {
          await persistHistory();
        }
      }
    } catch (_) {}
  }
  stateLoaded = true;
}

async function ensureStateLoaded() {
  if (!stateLoaded) {
    if (!stateLoadPromise) {
      stateLoadPromise = loadStateFromSession().finally(() => {
        stateLoadPromise = null;
      });
    }
    await stateLoadPromise;
  }

  if (activeState.running) {
    const offscreenAlive = await hasOffscreenDocument();
    if (activeState.running && !offscreenAlive) {
      const staleTabId = activeState.tabId;
      activeState.running = false;
      activeState.tabId = null;
      activeState.lastStatus = "idle";
      mediaFrames.clear();
      await persistState();
      await notifyContentTab(staleTabId, { type: "LIVE_CONTROL_OVERLAY", visible: false });
    }
  }
}

async function ensureOffscreenDocument() {
  if (await hasOffscreenDocument()) {
    return;
  }
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_PATH,
    reasons: ["USER_MEDIA"],
    justification: "Capture current tab audio via tabCapture and stream 16 kHz PCM to local live subtitle server."
  });
}

async function closeOffscreenDocument() {
  if (!(await hasOffscreenDocument())) {
    return;
  }
  await chrome.offscreen.closeDocument().catch(() => {});
}

async function notifyContentTab(tabId, message, frameId) {
  if (tabId == null) {
    return;
  }
  try {
    const options = frameId == null ? undefined : { frameId };
    await chrome.tabs.sendMessage(tabId, message, options);
  } catch (_) {
    // Tab may have closed or be a restricted page
  }
}

function getMediaOwner() {
  if (mediaFrames.has(0)) {
    return 0;
  }
  let owner = null;
  let largest = 0;
  for (const [frameId, report] of mediaFrames) {
    if (report.area > largest) {
      owner = frameId;
      largest = report.area;
    }
  }
  return owner;
}

async function stopLiveCapture(reason = "idle") {
  const prevTabId = activeState.tabId;
  activeState.running = false;
  activeState.tabId = null;
  activeState.lastStatus = reason;
  mediaFrames.clear();
  if (reason !== "error" && reason !== "ws_closed") {
    activeState.lastError = null;
  }
  await persistState();

  try {
    await chrome.runtime.sendMessage({ type: "OFFSCREEN_STOP" });
  } catch (_) {}
  activeState.sessionId += 1;
  await persistState();
  await closeOffscreenDocument();
  await notifyContentTab(prevTabId, { type: "LIVE_CONTROL_OVERLAY", visible: false });
}

async function startLiveCapture(tabId, settings, tabTitle) {
  if (activeState.running || (await hasOffscreenDocument())) {
    await stopLiveCapture("restarting");
  }
  mediaFrames.clear();
  const merged = { ...DEFAULT_SETTINGS, ...(settings || {}) };
  const newSessionId = activeState.sessionId + 1;
  activeState.sessionId = newSessionId;
  activeState.settings = merged;
  activeState.lastError = null;
  activeState.lastLatencyMs = null;

  let resp = null;
  try {
    await ensureOffscreenDocument();
    const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });

    resp = await chrome.runtime.sendMessage({
      type: "OFFSCREEN_START",
      sessionId: newSessionId,
      streamId,
      wsUrl: buildWsUrl(merged.serverPort),
      config: {
        source_lang: merged.source_lang || "auto",
        target_lang: merged.target_lang || "en",
        translator_backend: merged.translatorBackend || "auto",
        pronouns: merged.pronouns || "",
        vad_threshold: Number(merged.vad_threshold || 0.35),
        drafts: merged.drafts !== false
      }
    });
  } catch (err) {
    const errMsg = err?.message || String(err) || "Failed to start tab audio capture.";
    activeState.running = false;
    activeState.tabId = null;
    activeState.lastError = errMsg;
    activeState.lastStatus = "error";
    await persistState();
    await closeOffscreenDocument();
    throw new Error(errMsg);
  }

  if (!resp || !resp.ok) {
    const errMsg = (resp && resp.error) || "Failed to start tab audio capture.";
    activeState.running = false;
    activeState.tabId = null;
    activeState.lastError = errMsg;
    activeState.lastStatus = "error";
    await persistState();
    await closeOffscreenDocument();
    throw new Error(errMsg);
  }

  activeState.running = true;
  activeState.tabId = tabId;
  activeState.lastStatus = "listening";
  activeState.lastError = null;
  mediaFrames.clear();
  liveHistory = SubLoomSrtExport.createEmptyHistory({
    sessionStartedAt: Date.now(),
    tabTitle,
    sourceLang: merged.source_lang || "auto",
    targetLang: merged.target_lang || "en"
  });
  await Promise.all([persistState(), persistHistory()]);

  await chrome.runtime.sendMessage({ type: "OFFSCREEN_SET_ASR_PAUSED", paused: false }).catch(() => {});
  await notifyContentTab(tabId, {
    type: "LIVE_CONTROL_OVERLAY",
    visible: true,
    settings: merged
  });
}

chrome.tabs.onRemoved.addListener((closedTabId) => {
  serializeLifecycle(async () => {
    await ensureStateLoaded();
    if (activeState.running && closedTabId === activeState.tabId) {
      await stopLiveCapture("tab_closed");
    }
  });
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (changeInfo.status !== "loading") {
    return;
  }
  serializeLifecycle(async () => {
    await ensureStateLoaded();
    if (activeState.running && tabId === activeState.tabId) {
      mediaFrames.clear();
      await persistState();
      await chrome.runtime.sendMessage({
        type: "OFFSCREEN_SET_ASR_PAUSED",
        paused: false
      }).catch(() => {});
    }
  });
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string") {
    return false;
  }

  if (msg.type === "GET_STATE") {
    ensureStateLoaded()
      .catch(() => {})
      .finally(() => {
        sendResponse({
          running: activeState.running,
          tabId: activeState.tabId,
          settings: activeState.settings,
          lastLatencyMs: activeState.lastLatencyMs,
          lastStatus: activeState.lastStatus,
          lastError: activeState.lastError,
          historyCount: liveHistory.entries.length,
          historyTargetLang: liveHistory.targetLang
        });
      });
    return true;
  }

  if (msg.type === "GET_HISTORY") {
    ensureStateLoaded()
      .catch(() => {})
      .finally(() => {
        sendResponse({ ok: true, history: liveHistory });
      });
    return true;
  }

  if (msg.type === "CLEAR_HISTORY") {
    ensureStateLoaded()
      .then(async () => {
        liveHistory = SubLoomSrtExport.createEmptyHistory({
          sourceLang: activeState.settings.source_lang || "auto",
          targetLang: activeState.settings.target_lang || "en"
        });
        await persistHistory();
      })
      .catch(() => {})
      .finally(() => {
        sendResponse({ ok: true, historyCount: liveHistory.entries.length });
      });
    return true;
  }

  if (msg.type === "GET_OVERLAY_STATE") {
    ensureStateLoaded()
      .catch(() => {})
      .finally(() => {
        const visible = Boolean(
          activeState.running && sender.tab && sender.tab.id === activeState.tabId
        );
        sendResponse({ visible, settings: activeState.settings });
      });
    return true;
  }

  if (msg.type === "START_LIVE") {
    serializeLifecycle(async () => {
      await ensureStateLoaded();
      await startLiveCapture(msg.tabId, msg.settings, msg.tabTitle || "");
    })
      .then(() => sendResponse({ ok: true }))
      .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));
    return true;
  }

  if (msg.type === "STOP_LIVE") {
    serializeLifecycle(async () => {
      await ensureStateLoaded();
      await stopLiveCapture("stopped");
    })
      .then(() => sendResponse({ ok: true }))
      .catch(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "UPDATE_CONFIG") {
    ensureStateLoaded()
      .then(async () => {
        activeState.settings = { ...activeState.settings, ...(msg.settings || {}) };
        await persistState();
        if (activeState.running) {
          chrome.runtime.sendMessage({
            type: "OFFSCREEN_UPDATE_CONFIG",
            config: {
              source_lang: activeState.settings.source_lang || "auto",
              target_lang: activeState.settings.target_lang || "en",
              translator_backend: activeState.settings.translatorBackend || "auto",
              pronouns: activeState.settings.pronouns || "",
              vad_threshold: Number(activeState.settings.vad_threshold || 0.35),
              drafts: activeState.settings.drafts !== false
            }
          }).catch(() => {});
          await notifyContentTab(activeState.tabId, {
            type: "LIVE_CONTROL_OVERLAY",
            visible: true,
            settings: activeState.settings
          });
        }
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "VIDEO_EVENT") {
    ensureStateLoaded()
      .then(async () => {
        if (activeState.running && sender.tab?.id === activeState.tabId && getMediaOwner() === (sender.frameId ?? 0)) {
          if (msg.event === "seeked") {
            chrome.runtime.sendMessage({ type: "OFFSCREEN_RESET" }).catch(() => {});
            await notifyContentTab(activeState.tabId, { type: "LIVE_CLEAR_SUBTITLE" });
          } else if (msg.event === "pause") {
            chrome.runtime.sendMessage({ type: "OFFSCREEN_FLUSH" }).catch(() => {});
          }
        }
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "CC_STATUS") {
    ensureStateLoaded()
      .then(async () => {
        if (activeState.running && sender.tab && sender.tab.id === activeState.tabId) {
          const frameId = sender.frameId ?? 0;
          const previousOwner = getMediaOwner();
          const wasPaused = Boolean(mediaFrames.get(previousOwner)?.active);
          const area = Number(msg.area);
          if (Number.isFinite(area) && area > 0) {
            mediaFrames.set(frameId, { area, active: Boolean(msg.active) });
          } else {
            mediaFrames.delete(frameId);
          }
          const owner = getMediaOwner();
          const isPaused = Boolean(mediaFrames.get(owner)?.active);
          if (wasPaused !== isPaused) {
            chrome.runtime.sendMessage({
              type: "OFFSCREEN_SET_ASR_PAUSED",
              paused: isPaused
            }).catch(() => {});
          }
          if (previousOwner !== owner) {
            const notifications = [];
            if (previousOwner != null) {
              notifications.push(notifyContentTab(activeState.tabId, { type: "CC_OWNER", owned: false }, previousOwner));
            }
            if (owner != null) {
              notifications.push(notifyContentTab(activeState.tabId, { type: "CC_OWNER", owned: true }, owner));
            }
            await Promise.all(notifications);
          }
          await persistState();
        }
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "CC_CAPTION") {
    ensureStateLoaded()
      .then(() => {
        const frameId = sender.frameId ?? 0;
        if (activeState.running && sender.tab?.id === activeState.tabId &&
            getMediaOwner() === frameId && mediaFrames.get(frameId)?.active) {
          chrome.runtime.sendMessage({
            type: "OFFSCREEN_SEND_CC",
            text: msg.text || "",
            lang: msg.lang || null
          }).catch(() => {});
        }
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "OFFSCREEN_DRAFT") {
    ensureStateLoaded()
      .then(async () => {
        if (msg.sessionId != null && msg.sessionId !== activeState.sessionId) {
          return;
        }
        if (activeState.running && activeState.tabId != null) {
          await notifyContentTab(activeState.tabId, {
            type: "LIVE_DRAFT",
            payload: msg.payload || {},
            settings: activeState.settings
          });
        }
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "OFFSCREEN_SUBTITLE") {
    ensureStateLoaded()
      .then(async () => {
        if (msg.sessionId != null && msg.sessionId !== activeState.sessionId) {
          return;
        }
        const payload = msg.payload || {};
        activeState.lastLatencyMs = payload.total_ms ?? null;
        if (activeState.running) {
          activeState.lastStatus = "listening";
          activeState.lastError = null;
        }
        liveHistory = SubLoomSrtExport.appendHistoryEntry(liveHistory, payload, Date.now());
        await Promise.all([persistState(), persistHistory()]);
        if (activeState.running && activeState.tabId != null) {
          await notifyContentTab(activeState.tabId, {
            type: "LIVE_SUBTITLE",
            payload,
            settings: activeState.settings
          });
        }
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "OFFSCREEN_STATUS") {
    ensureStateLoaded()
      .then(async () => {
        if (msg.sessionId != null && msg.sessionId !== activeState.sessionId) {
          return;
        }
        activeState.lastStatus = msg.state || activeState.lastStatus;
        if (activeState.lastStatus === "listening") {
          activeState.lastError = null;
        }
        await persistState();
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "OFFSCREEN_ERROR") {
    ensureStateLoaded()
      .then(async () => {
        if (msg.sessionId != null && msg.sessionId !== activeState.sessionId) {
          return;
        }
        activeState.lastError = msg.message || "Local server connection error.";
        activeState.lastStatus = "error";
        await persistState();
        if (activeState.running && activeState.tabId != null) {
          await notifyContentTab(activeState.tabId, {
            type: "LIVE_ERROR",
            message: activeState.lastError
          });
        }
      })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "OFFSCREEN_WS_CLOSED") {
    serializeLifecycle(async () => {
      await ensureStateLoaded();
      if (msg.sessionId != null && msg.sessionId !== activeState.sessionId) {
        return;
      }
      if (activeState.running) {
        await stopLiveCapture("ws_closed");
      }
    })
      .catch(() => {})
      .finally(() => sendResponse({ ok: true }));
    return true;
  }

  return false;
});
