let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let ws = null;
let activeSessionId = 0;
let flushTimer = null;
let pendingFlushes = 0;
let stopDrain = null;
let stoppingCapture = null;
let finishWorkletFlush = null;
const WORKLET_FLUSH_TIMEOUT_MS = 500;
const SERVER_FLUSH_TIMEOUT_MS = 5000;
const SERVER_FLUSH_GRACE_MS = 1000;
const DRAIN_TIMEOUT_WARNING = "Timed out waiting for final subtitles.";
const DRAIN_CLOSED_WARNING = "Connection closed before final subtitles were confirmed.";
const subtitleRelays = new Set();
let currentConfig = {
  source_lang: "auto",
  target_lang: "en",
  translator_backend: "auto",
  pronouns: "",
  vad_threshold: 0.35,
  drafts: true
};

function sendControl(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function relay(message) {
  return chrome.runtime.sendMessage({ ...message, sessionId: activeSessionId }).catch(() => {});
}

function sendFlush() {
  if (ws?.readyState === WebSocket.OPEN) {
    sendControl({ type: "flush" });
    pendingFlushes += 1;
  }
}

function stopCapture() {
  if (!stoppingCapture) {
    stoppingCapture = drainCapture().finally(() => { stoppingCapture = null; });
  }
  return stoppingCapture;
}

function flushWorkletForStop() {
  if (!workletNode) {
    return Promise.resolve(true);
  }
  return new Promise((resolve) => {
    const deadline = setTimeout(() => finish(false), WORKLET_FLUSH_TIMEOUT_MS);
    function finish(acknowledged) {
      clearTimeout(deadline);
      finishWorkletFlush = null;
      resolve(acknowledged);
    }
    finishWorkletFlush = finish;
    try {
      workletNode.port.postMessage({ type: "flush", stop: true });
    } catch (_) {
      finish(false);
    }
  });
}

async function drainCapture() {
  let warning = null;
  const drain = { finish: null, warning: null };
  stopDrain = drain;
  try {
    if (ws?.readyState === WebSocket.OPEN) {
      clearTimeout(flushTimer);
      flushTimer = null;
      const workletFlushed = await flushWorkletForStop();
      if (ws?.readyState === WebSocket.OPEN) {
        warning = await new Promise((resolve) => {
          // A previously sent pause flush can still be ahead of Stop on the server.
          const timeout = (pendingFlushes + 1) * SERVER_FLUSH_TIMEOUT_MS + SERVER_FLUSH_GRACE_MS;
          const deadline = setTimeout(() => finish(DRAIN_TIMEOUT_WARNING), timeout);
          function finish(warning = drain.warning) {
            if (drain.finish === finish) {
              clearTimeout(deadline);
              drain.finish = null;
              resolve(warning);
            }
          }
          drain.finish = finish;
          try {
            sendFlush();
          } catch (_) {
            finish(DRAIN_CLOSED_WARNING);
          }
        });
      } else {
        warning = DRAIN_CLOSED_WARNING;
      }
      warning ||= workletFlushed ? null : "Timed out waiting for the final audio frame.";
    }
  } finally {
    stopDrain = null;
    await cleanupCapture();
  }
  if (warning) {
    await relay({ type: "OFFSCREEN_ERROR", message: warning });
  }
  return warning ? { ok: true, warning } : { ok: true };
}

async function cleanupCapture() {
  stopDrain?.finish?.(DRAIN_CLOSED_WARNING);
  finishWorkletFlush?.(false);
  pendingFlushes = 0;
  if (flushTimer) {
    clearTimeout(flushTimer);
    flushTimer = null;
  }
  if (workletNode) {
    try {
      workletNode.port.postMessage({ type: "stop" });
      workletNode.disconnect();
    } catch (_) {}
    workletNode = null;
  }
  if (sourceNode) {
    try {
      sourceNode.disconnect();
    } catch (_) {}
    sourceNode = null;
  }
  const context = audioCtx;
  audioCtx = null;
  if (mediaStream) {
    const stream = mediaStream;
    mediaStream = null;
    for (const track of stream.getTracks()) {
      track.stop();
    }
  }
  if (ws) {
    const socket = ws;
    ws = null;
    try {
      if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
        socket.close(1000, "Stopped");
      }
    } catch (_) {}
  }
  if (context) {
    try {
      await context.close();
    } catch (_) {}
  }
}

async function startCapture({ sessionId, streamId, wsUrl, config }) {
  await cleanupCapture();
  activeSessionId = Number(sessionId || 0);
  const sessionAtStart = activeSessionId;
  currentConfig = { ...currentConfig, ...(config || {}) };

  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: "tab",
        chromeMediaSourceId: streamId
      }
    },
    video: false
  });

  for (const track of mediaStream.getAudioTracks()) {
    track.addEventListener("ended", () => {
      if (activeSessionId === sessionAtStart && mediaStream) {
        stopCapture().finally(() => {
          chrome.runtime.sendMessage({
            type: "OFFSCREEN_WS_CLOSED",
            sessionId: sessionAtStart
          }).catch(() => {});
        });
      }
    });
  }

  audioCtx = new AudioContext();
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }
  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("pcm-worklet.js"));

  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  // Keep tab audio audible to the user while capturing!
  sourceNode.connect(audioCtx.destination);

  workletNode = new AudioWorkletNode(audioCtx, "pcm-16k-worklet");
  sourceNode.connect(workletNode);

  await new Promise((resolve, reject) => {
    let settled = false;
    let handshakeSucceeded = false;
    const socket = new WebSocket(wsUrl);
    socket.binaryType = "arraybuffer";
    ws = socket;

    const failStartup = (errMsg) => {
      clearTimeout(startupTimer);
      if (!settled) {
        settled = true;
        reject(new Error(errMsg));
      }
    };

    const startupTimer = setTimeout(() => {
      const errMsg = `Connection to ${wsUrl} timed out (8s). Start Live-Sub.bat first.`;
      relay({ type: "OFFSCREEN_ERROR", message: errMsg });
      failStartup(errMsg);
      try {
        socket.close(1000, "Handshake timeout");
      } catch (_) {}
    }, 8000);

    socket.onopen = () => {
      // Wait for the server to accept the capture configuration.
    };

    socket.onmessage = (event) => {
      if (ws !== socket || typeof event.data !== "string") {
        return;
      }
      try {
        const data = JSON.parse(event.data);
        const flushAck = (data.type === "status" && data.state === "flushed") ||
          (data.type === "error" && data.code === "flush_timeout");
        if (flushAck) {
          pendingFlushes = Math.max(0, pendingFlushes - 1);
          if (stoppingCapture) {
            if (stopDrain) {
              if (data.code === "flush_timeout") {
                stopDrain.warning = data.message || DRAIN_TIMEOUT_WARNING;
              }
              if (stopDrain.finish && pendingFlushes === 0) {
                const { finish } = stopDrain;
                Promise.all(subtitleRelays).then(() => finish());
              }
            }
            return;
          }
        }
        if (data.type === "ready") {
          sendControl({
            type: "config",
            source_lang: currentConfig.source_lang || "auto",
            target_lang: currentConfig.target_lang || "en",
            translator_backend: currentConfig.translator_backend || "auto",
            pronouns: currentConfig.pronouns || "",
            vad_threshold: Number(currentConfig.vad_threshold || 0.35),
            drafts: currentConfig.drafts !== false
          });
        } else if (data.type === "subtitle") {
          const delivery = relay({ type: "OFFSCREEN_SUBTITLE", payload: data });
          subtitleRelays.add(delivery);
          delivery.finally(() => subtitleRelays.delete(delivery));
        } else if (data.type === "subtitle_draft") {
          relay({ type: "OFFSCREEN_DRAFT", payload: data });
        } else if (data.type === "status") {
          if (!settled && data.state === "configured") {
            clearTimeout(startupTimer);
            handshakeSucceeded = true;
            settled = true;
            relay({ type: "OFFSCREEN_STATUS", state: "listening" });
            resolve();
          } else {
            relay({ type: "OFFSCREEN_STATUS", state: data.state, detail: data });
          }
        } else if (data.type === "error") {
          const errMsg = data.message || "Server error";
          if (data.code === "translator_unavailable" || data.code === "local_translator_unavailable") {
            failStartup(errMsg);
            const stopping = cleanupCapture();
            chrome.runtime.sendMessage({ type: "LIVE_ERROR", error: errMsg }).catch(() => {});
            const reporting = relay({ type: "OFFSCREEN_ERROR", message: errMsg });
            if (handshakeSucceeded) {
              Promise.all([stopping, reporting]).then(() => {
                if (activeSessionId === sessionAtStart && !ws) {
                  relay({ type: "OFFSCREEN_WS_CLOSED" });
                }
              }).catch(() => {});
            }
            return;
          }
          relay({ type: "OFFSCREEN_ERROR", message: errMsg });
          if (!settled) {
            failStartup(errMsg);
          }
        }
      } catch (_) {}
    };

    socket.onerror = () => {
      const errMsg = `Could not connect to ${wsUrl}. Start SubLoomTray.exe first.`;
      relay({ type: "OFFSCREEN_ERROR", message: errMsg });
      failStartup(errMsg);
    };

    socket.onclose = (event) => {
      clearTimeout(startupTimer);
      if (ws === socket) {
        ws = null;
        if (stopDrain?.finish) {
          const { finish } = stopDrain;
          Promise.all(subtitleRelays).then(() => finish(DRAIN_CLOSED_WARNING));
        } else if (handshakeSucceeded && !stoppingCapture) {
          relay({ type: "OFFSCREEN_WS_CLOSED" });
        }
      }
      if (!settled) {
        const closeDetail = event && event.reason ? ` (${event.reason})` : "";
        failStartup(`WebSocket closed before capture was configured${closeDetail}.`);
      }
    };
  });

  workletNode.port.onmessage = (event) => {
    if (event.data?.type === "flushed" && event.data.stopped) {
      finishWorkletFlush?.(true);
    } else if (event.data instanceof ArrayBuffer && ws?.readyState === WebSocket.OPEN &&
        (stoppingCapture ? finishWorkletFlush : ws.bufferedAmount < 524288)) {
      ws.send(event.data);
    }
  };
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string") {
    return false;
  }
  if (msg.type === "OFFSCREEN_START") {
    startCapture(msg)
      .then(() => sendResponse({ ok: true }))
      .catch(async (err) => {
        await cleanupCapture();
        sendResponse({ ok: false, error: err?.message || String(err) });
      });
    return true;
  }
  if (msg.type === "OFFSCREEN_STOP") {
    stopCapture()
      .then(sendResponse)
      .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));
    return true;
  }
  if (stoppingCapture) {
    return false;
  }
  if (msg.type === "OFFSCREEN_UPDATE_CONFIG") {
    currentConfig = { ...currentConfig, ...(msg.config || {}) };
    sendControl({
      type: "config",
      source_lang: currentConfig.source_lang || "auto",
      target_lang: currentConfig.target_lang || "en",
      translator_backend: currentConfig.translator_backend || "auto",
      pronouns: currentConfig.pronouns || "",
      vad_threshold: Number(currentConfig.vad_threshold || 0.35),
      drafts: currentConfig.drafts !== false
    });
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === "OFFSCREEN_RESET") {
    if (flushTimer) {
      clearTimeout(flushTimer);
      flushTimer = null;
    }
    if (workletNode) {
      workletNode.port.postMessage({ type: "reset" });
    }
    sendControl({ type: "reset" });
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === "OFFSCREEN_FLUSH") {
    if (workletNode) {
      workletNode.port.postMessage({ type: "flush" });
    }
    if (flushTimer) {
      clearTimeout(flushTimer);
    }
    const targetWs = ws;
    const sid = activeSessionId;
    flushTimer = setTimeout(() => {
      flushTimer = null;
      if (ws === targetWs && activeSessionId === sid) {
        sendFlush();
      }
    }, 25);
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === "OFFSCREEN_SET_ASR_PAUSED") {
    const paused = Boolean(msg.paused);
    if (workletNode) {
      workletNode.port.postMessage({ type: paused ? "pause" : "resume" });
    }
    if (paused) {
      sendControl({ type: "reset" });
    }
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === "OFFSCREEN_SEND_CC") {
    if (msg.text) {
      sendControl({
        type: "cc",
        text: String(msg.text),
        lang: msg.lang || null
      });
    }
    sendResponse({ ok: true });
    return false;
  }
  return false;
});
