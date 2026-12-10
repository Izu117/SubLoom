let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let ws = null;
let activeSessionId = 0;
let flushTimer = null;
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

async function cleanupCapture() {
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
        cleanupCapture().finally(() => {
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
          relay({ type: "OFFSCREEN_SUBTITLE", payload: data });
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
          if (data.code === "translator_unavailable") {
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
        if (handshakeSucceeded) {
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
    if (ws && ws.readyState === WebSocket.OPEN && ws.bufferedAmount < 524288) {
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
    cleanupCapture()
      .then(() => sendResponse({ ok: true }))
      .catch(() => sendResponse({ ok: true }));
    return true;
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
        sendControl({ type: "flush" });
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
