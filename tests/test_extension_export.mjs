import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const srtExportPath = path.resolve("Extension/srt_export.js");
const backgroundPath = path.resolve("Extension/background.js");
const srtExportCode = fs.readFileSync(srtExportPath, "utf8");
const backgroundCode = fs.readFileSync(backgroundPath, "utf8");

function loadSrtExport() {
  const ctx = vm.createContext({ Date, Math, Number, String, Array, Object });
  vm.runInContext(srtExportCode, ctx);
  assert.ok(ctx.SubLoomSrtExport, "SubLoomSrtExport global must be defined");
  return ctx.SubLoomSrtExport;
}

const exp = loadSrtExport();

// 1) Timestamp formatting edge cases
assert.equal(exp.formatSrtTimestamp(0), "00:00:00,000");
assert.equal(exp.formatSrtTimestamp(-5), "00:00:00,000");
assert.equal(exp.formatSrtTimestamp(Number.NaN), "00:00:00,000");
assert.equal(exp.formatSrtTimestamp(1.234), "00:00:01,234");
assert.equal(exp.formatSrtTimestamp(3661.005), "01:01:01,005");

// 2) History accumulation, empty filtering, ASR + CC non-overlapping cues, target & bilingual SRT
{
  const t0 = 1733550000000;
  let hist = exp.createEmptyHistory({
    sessionStartedAt: t0,
    tabTitle: "Episode 01: Rainy Day - YouTube",
    sourceLang: "ja",
    targetLang: "vi"
  });

  // Empty payload must be ignored
  hist = exp.appendHistoryEntry(hist, { id: 1, src: "   ", text: "" }, t0 + 1000);
  assert.equal(hist.entries.length, 0);

  // ASR cue: speech ended at 5.0s (received at 5.3s with 300ms latency), duration 2.0s -> [3.0s, 5.0s]
  hist = exp.appendHistoryEntry(
    hist,
    {
      id: 1,
      src: "おはようございます",
      text: "Chào buổi sáng",
      lang: "ja",
      target_lang: "vi",
      audio_sec: 2.0,
      total_ms: 300,
      asr_ms: 120
    },
    t0 + 5300
  );

  // Two rapid CC cues (audio_sec=0) arriving 0.8s apart must be clamped so they never overlap
  hist = exp.appendHistoryEntry(
    hist,
    {
      id: 2,
      src: "今日はいい天気ですね",
      text: "Hôm nay trời đẹp quá",
      lang: "ja",
      target_lang: "vi",
      audio_sec: 0,
      total_ms: 200,
      asr_ms: 0
    },
    t0 + 6200
  );
  hist = exp.appendHistoryEntry(
    hist,
    {
      id: 3,
      src: "OK",
      text: "OK",
      lang: "en",
      target_lang: "vi",
      audio_sec: 0,
      total_ms: 100,
      asr_ms: 0
    },
    t0 + 6900
  );

  const cues = exp.buildLiveSrtCues(hist);
  assert.equal(cues.length, 3);
  assert.ok(Math.abs(cues[0].start - 3.0) < 1e-6);
  assert.ok(Math.abs(cues[0].end - 5.0) < 1e-6);
  assert.ok(Math.abs(cues[1].start - 6.0) < 1e-6);
  assert.ok(Math.abs(cues[2].start - 6.8) < 1e-6);
  // Cue 1 end must be clamped cleanly to cue 2 start (no overlap!)
  assert.ok(cues[1].end <= cues[2].start + 1e-6, `Cue 1 end (${cues[1].end}) overlapped cue 2 start (${cues[2].start})`);

  const targetSrt = exp.serializeLiveHistoryToSrt(hist, { bilingual: false });
  assert.equal(
    targetSrt,
    [
      "1\n00:00:03,000 --> 00:00:05,000\nChào buổi sáng",
      "2\n00:00:06,000 --> 00:00:06,800\nHôm nay trời đẹp quá",
      "3\n00:00:06,800 --> 00:00:08,600\nOK"
    ].join("\n\n") + "\n"
  );

  const bilingualSrt = exp.serializeLiveHistoryToSrt(hist, { bilingual: true });
  assert.equal(
    bilingualSrt,
    [
      "1\n00:00:03,000 --> 00:00:05,000\nChào buổi sáng\nおはようございます",
      "2\n00:00:06,000 --> 00:00:06,800\nHôm nay trời đẹp quá\n今日はいい天気ですね",
      // Identical src and text ("OK") must not duplicate
      "3\n00:00:06,800 --> 00:00:08,600\nOK"
    ].join("\n\n") + "\n"
  );

  // Filename sanitization strips platform suffix and illegal Windows characters
  const fnameTarget = exp.buildExportFilename(hist, { bilingual: false });
  assert.match(fnameTarget, /^Episode-01-Rainy-Day_\d{8}-\d{4}\.vi\.srt$/);
  const fnameBilingual = exp.buildExportFilename(hist, { bilingual: true });
  assert.match(fnameBilingual, /^Episode-01-Rainy-Day_\d{8}-\d{4}\.vi\.bilingual\.srt$/);
}

// 3) Filename fallback & Windows invalid char stripping
{
  const badHist = exp.createEmptyHistory({
    sessionStartedAt: 1733550000000,
    tabTitle: '  <>:"/\\|?*  ',
    targetLang: "es"
  });
  assert.match(exp.buildExportFilename(badHist, { bilingual: false }), /^subloom-live_\d{8}-\d{4}\.es\.srt$/);
  assert.equal(exp.serializeLiveHistoryToSrt(badHist), "");
}

// 4) Background service worker lifecycle: record history, preserve across STOP_LIVE, preserve on failed START_LIVE, clear on CLEAR_HISTORY
async function testBackgroundHistoryLifecycle() {
  const localStore = {
    subloomLiveHistory: { tabTitle: "Legacy title", tabUrl: "https://example.test/private", entries: [] }
  };
  const sessionStore = {};
  const offscreenMessages = [];
  let messageListener = null;
  let offscreenExists = false;
  let nextOffscreenStartOk = true;
  let captureSessionId = null;
  let finalSubtitle = null;

  const chromeMock = {
    storage: {
      local: {
        get: async (key) => (typeof key === "string" ? { [key]: localStore[key] } : { ...localStore }),
        set: async (obj) => Object.assign(localStore, obj)
      },
      session: {
        get: async (key) => (typeof key === "string" ? { [key]: sessionStore[key] } : { ...sessionStore }),
        set: async (obj) => Object.assign(sessionStore, obj)
      }
    },
    offscreen: {
      hasDocument: async () => offscreenExists,
      createDocument: async () => {
        offscreenExists = true;
      },
      closeDocument: async () => {
        offscreenExists = false;
      }
    },
    tabCapture: {
      getMediaStreamId: async () => "mock-stream-id"
    },
    tabs: {
      onRemoved: { addListener: () => {} },
      onUpdated: { addListener: () => {} },
      sendMessage: async () => ({})
    },
    runtime: {
      getURL: (p) => `chrome-extension://mock/${p}`,
      getContexts: async () => (offscreenExists ? [{ contextType: "OFFSCREEN_DOCUMENT" }] : []),
      onMessage: {
        addListener: (fn) => {
          messageListener = fn;
        }
      },
      sendMessage: async (msg) => {
        offscreenMessages.push(msg);
        if (msg.type === "OFFSCREEN_START") {
          captureSessionId = msg.sessionId;
          return nextOffscreenStartOk ? { ok: true } : { ok: false, error: "Server offline" };
        }
        if (msg.type === "OFFSCREEN_STOP" && finalSubtitle) {
          await dispatch({ type: "OFFSCREEN_SUBTITLE", sessionId: captureSessionId, payload: finalSubtitle });
        }
        return { ok: true };
      }
    }
  };

  const ctx = vm.createContext({
    chrome: chromeMock,
    Date,
    Math,
    Number,
    String,
    Array,
    Object,
    Set,
    Promise,
    Error,
    console,
    importScripts: (file) => {
      const target = path.resolve("Extension", file);
      vm.runInContext(fs.readFileSync(target, "utf8"), ctx);
    }
  });
  ctx.globalThis = ctx;
  ctx.self = ctx;

  vm.runInContext(backgroundCode, ctx);
  assert.equal(typeof messageListener, "function", "background.js must register chrome.runtime.onMessage");

  const dispatch = (msg, sender = {}) =>
    new Promise((resolve) => {
      const handled = messageListener(msg, sender, resolve);
      if (!handled) {
        resolve(undefined);
      }
    });

  await testLegacyTabUrlIsRemoved(dispatch, localStore);

  // Start Live session on tab 7
  const startResp = await dispatch({
    type: "START_LIVE",
    tabId: 7,
    tabTitle: "Live Demo Clip - YouTube",
    tabUrl: "https://www.youtube.com/watch?v=demo",
    settings: { source_lang: "ja", target_lang: "en", serverPort: 8766 }
  });
  assert.equal(startResp.ok, true);

  // Receive 2 live subtitles
  await dispatch({
    type: "OFFSCREEN_SUBTITLE",
    payload: { id: 1, src: "こんにちは", text: "Hello", lang: "ja", target_lang: "en", audio_sec: 1.2, total_ms: 250, asr_ms: 100 }
  });
  await dispatch({
    type: "OFFSCREEN_SUBTITLE",
    payload: { id: 2, src: "ありがとう", text: "Thank you", lang: "ja", target_lang: "en", audio_sec: 1.0, total_ms: 200, asr_ms: 80 }
  });

  // Stop Live session -> history MUST remain intact for post-watch export!
  await dispatch({ type: "STOP_LIVE" });
  const stateAfterStop = await dispatch({ type: "GET_STATE" });
  assert.equal(stateAfterStop.running, false);
  assert.equal(stateAfterStop.historyCount, 2);

  const histResp = await dispatch({ type: "GET_HISTORY" });
  assert.equal(histResp.ok, true);
  assert.equal(histResp.history.entries.length, 2);
  assert.equal(histResp.history.tabTitle, "Live Demo Clip - YouTube");
  assert.equal(localStore.subloomLiveHistory.entries.length, 2);
  assert.equal(Object.hasOwn(localStore.subloomLiveHistory, "tabUrl"), false);

  // Failed START_LIVE attempt must NOT wipe previously recorded history!
  nextOffscreenStartOk = false;
  const failResp = await dispatch({
    type: "START_LIVE",
    tabId: 8,
    tabTitle: "Broken Session",
    settings: { source_lang: "ja", target_lang: "vi", serverPort: 8766 }
  });
  assert.equal(failResp.ok, false);
  const histAfterFail = await dispatch({ type: "GET_HISTORY" });
  assert.equal(histAfterFail.history.entries.length, 2);

  // Successful new START_LIVE resets history for the new session
  nextOffscreenStartOk = true;
  const restartResp = await dispatch({
    type: "START_LIVE",
    tabId: 9,
    tabTitle: "Next Video",
    settings: { source_lang: "ko", target_lang: "vi", serverPort: 8766 }
  });
  assert.equal(restartResp.ok, true);
  const histAfterRestart = await dispatch({ type: "GET_HISTORY" });
  assert.equal(histAfterRestart.history.entries.length, 0);
  assert.equal(histAfterRestart.history.tabTitle, "Next Video");

  // Append one line, then CLEAR_HISTORY wipes it cleanly
  await dispatch({
    type: "OFFSCREEN_SUBTITLE",
    payload: { id: 1, src: "안녕하세요", text: "Xin chào", lang: "ko", target_lang: "vi", audio_sec: 1.0, total_ms: 180, asr_ms: 0 }
  });
  const clearResp = await dispatch({ type: "CLEAR_HISTORY" });
  assert.equal(clearResp.ok, true);
  assert.equal(clearResp.historyCount, 0);
  assert.equal(localStore.subloomLiveHistory.entries.length, 0);

  await testBackgroundMediaOwnership(dispatch, offscreenMessages);
  finalSubtitle = { id: 2, src: "마지막", text: "Cuối cùng", lang: "ko", target_lang: "vi" };
  await testBackgroundKeepsSubtitleDuringStop(dispatch, finalSubtitle);
}

async function testLegacyTabUrlIsRemoved(dispatch, storage) {
  const { history } = await dispatch({ type: "GET_HISTORY" });
  assert.equal(history.tabTitle, "Legacy title");
  assert.equal(Object.hasOwn(history, "tabUrl"), false);
  assert.equal(Object.hasOwn(storage.subloomLiveHistory, "tabUrl"), false);
  const popupCode = fs.readFileSync(path.resolve("Extension/popup.js"), "utf8");
  assert.doesNotMatch(popupCode, /\btabUrl\b|\btab\.url\b/);
}

async function testBackgroundMediaOwnership(dispatch, messages) {
  const top = { tab: { id: 9 }, frameId: 0 };
  const iframe = { tab: { id: 9 }, frameId: 4 };
  const report = (sender, area, active) => dispatch({ type: "CC_STATUS", area, active }, sender);
  const modes = () => messages.filter((msg) => msg.type === "OFFSCREEN_SET_ASR_PAUSED").map((msg) => msg.paused);
  const captions = () => messages.filter((msg) => msg.type === "OFFSCREEN_SEND_CC").map((msg) => msg.text);
  const initialModes = modes().length;
  await report(top, 320000, false);
  await report(iframe, 100000, true);
  await dispatch({ type: "CC_CAPTION", text: "Secondary CC" }, iframe);
  assert.deepEqual(modes().slice(initialModes), []);
  assert.deepEqual(captions(), []);

  await report(top, 0, false);
  await dispatch({ type: "CC_CAPTION", text: "Embedded player CC" }, iframe);
  assert.deepEqual(modes().slice(initialModes), [true]);
  assert.deepEqual(captions(), ["Embedded player CC"]);
  await report(iframe, 0, false);
  assert.deepEqual(modes().slice(initialModes), [true, false]);
}

async function testBackgroundKeepsSubtitleDuringStop(dispatch, subtitle) {
  await dispatch({ type: "STOP_LIVE" });
  const { history } = await dispatch({ type: "GET_HISTORY" });
  assert.equal(history.entries.length, 1);
  assert.equal(history.entries[0].text, subtitle.text);
  assert.equal((await dispatch({ type: "GET_STATE" })).lastStatus, "stopped");
}

function mockTimers() {
  const entries = new Map();
  let nextId = 0;
  return {
    setTimeout(fn, ms) {
      entries.set(++nextId, { fn, ms });
      return nextId;
    },
    clearTimeout(id) { entries.delete(id); },
    delays() { return Array.from(entries.values(), (timer) => timer.ms); },
    run(ms) {
      const entry = Array.from(entries).find(([, timer]) => timer.ms === ms);
      assert.ok(entry, `Expected pending ${ms}ms timer`);
      entries.delete(entry[0]);
      entry[1].fn();
    }
  };
}

async function testPopupStartUsesAsrAndSelectedTranslatorAvailability() {
  const elements = new Map();
  const options = new Map([["auto", {}], ["local", {}], ["google", {}]]);
  const translator = {
    querySelector: (selector) => options.get(selector.match(/"([^"]+)"/)[1]),
    append: (option) => options.set(option.value, option)
  };
  const health = {
    service: "subloom", asr: "whisper-small", llm_profile: "local-model",
    status: "degraded", asr_ready: true, translator_backend: "local",
    available_translators: ["google"]
  };
  let initFinished;
  const initialized = new Promise((resolve) => { initFinished = resolve; });
  const ctx = vm.createContext({
    AbortController,
    setInterval: initFinished,
    fetch: async () => ({ ok: true, json: async () => health }),
    document: {
      createElement: () => ({}),
      getElementById(id) {
        const element = {
          value: "",
          classList: { add() {}, remove() {}, toggle() {} },
          addEventListener: (event, callback) => { element[event] = callback; },
          ...(id === "translatorSelect" ? translator : {})
        };
        elements.set(id, element);
        return element;
      }
    },
    chrome: {
      storage: { local: { get: async () => ({}), set: async () => {} } },
      runtime: { sendMessage: async () => null }
    }
  });
  vm.runInContext(fs.readFileSync(path.resolve("Extension/popup.js"), "utf8"), ctx);
  await initialized;
  const select = elements.get("translatorSelect");
  const start = elements.get("toggleBtn");
  assert.equal(start.disabled, true);
  for (const [backend, disabled] of [["local", true], ["google", false], ["openai", true]]) {
    select.value = backend;
    select.change();
    assert.equal(start.disabled, disabled);
  }
  health.available_translators.push("openai");
  await ctx.refreshHealth();
  assert.equal(start.disabled, false);
  health.asr_ready = false;
  await ctx.refreshHealth();
  assert.equal(start.disabled, true);
}

function testWorkletFlushAcknowledgesAfterFinalPcm() {
  let processor;
  const messages = [];
  const ctx = vm.createContext({
    sampleRate: 16000,
    AudioWorkletProcessor: class {
      port = { postMessage: (message) => messages.push(message) };
    },
    registerProcessor: (_, cls) => { processor = new cls(); }
  });
  vm.runInContext(fs.readFileSync(path.resolve("Extension/pcm-worklet.js"), "utf8"), ctx);
  assert.equal(processor.process([[new Float32Array(128).fill(0.5)]]), true);
  processor.port.onmessage({ data: { type: "flush", stop: true } });
  assert.equal(messages.length, 2);
  assert.equal(new Int16Array(messages[0]).length, 128);
  assert.equal(messages[1].type, "flushed");
  assert.equal(messages[1].stopped, true);
  assert.equal(processor.process([[new Float32Array(128)]]), false);
}

async function testOffscreenStopDrainsBeforeClosing(ack) {
  const timers = mockTimers();
  const controls = [];
  const relays = [];
  let listener;
  let socket;
  let worklet;
  let deliverSubtitle;
  let stopFlushRequested = false;
  class Socket {
    static OPEN = 1;
    static CONNECTING = 0;
    constructor() { socket = this; this.readyState = Socket.OPEN; this.bufferedAmount = 0; }
    send(data) { controls.push(typeof data === "string" ? JSON.parse(data).type : "pcm"); }
    close() { this.readyState = 3; }
    receive(data) { this.onmessage({ data: JSON.stringify(data) }); }
  }
  const track = { addEventListener() {}, stop() {} };
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  const ctx = vm.createContext({
    ...timers,
    ArrayBuffer,
    WebSocket: Socket,
    navigator: { mediaDevices: { getUserMedia: async () => stream } },
    AudioContext: class {
      audioWorklet = { addModule: async () => {} };
      createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
      async close() {}
    },
    AudioWorkletNode: class {
      constructor() { worklet = this; }
      port = {
        postMessage: ({ type, stop }) => {
          if (type === "flush") {
            this.port.onmessage({ data: new ArrayBuffer(2) });
            stopFlushRequested ||= Boolean(stop);
          }
        }
      };
      disconnect() {}
    },
    chrome: { runtime: {
      getURL: (file) => file,
      onMessage: { addListener: (fn) => { listener = fn; } },
      sendMessage: async (msg) => {
        relays.push(msg);
        if (msg.type === "OFFSCREEN_SUBTITLE") {
          await new Promise((resolve) => { deliverSubtitle = resolve; });
        }
      }
    } }
  });
  vm.runInContext(fs.readFileSync(path.resolve("Extension/offscreen.js"), "utf8"), ctx);
  const dispatch = (msg) => new Promise((resolve) => listener(msg, {}, resolve));
  const starting = dispatch({ type: "OFFSCREEN_START", sessionId: 12 });
  for (let i = 0; i < 10 && !socket; i += 1) await Promise.resolve();
  socket.receive({ type: "ready" });
  socket.receive({ type: "status", state: "configured" });
  assert.equal((await starting).ok, true);
  assert.equal(typeof worklet.port.onmessage, "function");

  if (ack === "flushed") {
    // A prior pause flush can be outstanding when Stop is clicked.
    await dispatch({ type: "OFFSCREEN_FLUSH" });
    timers.run(25);
  }
  const flushCount = controls.filter((control) => control === "flush").length;
  const stopping = dispatch({ type: "OFFSCREEN_STOP" });
  assert.equal(socket.readyState, Socket.OPEN);
  assert.equal(stopFlushRequested, true);
  worklet.port.onmessage({ data: { type: "flushed", stopped: false } });
  await Promise.resolve();
  assert.equal(controls.filter((control) => control === "flush").length, flushCount);
  if (ack === "worklet-timeout") {
    timers.run(500);
  } else {
    worklet.port.onmessage({ data: { type: "flushed", stopped: true } });
  }
  await Promise.resolve();
  assert.deepEqual(controls.slice(-2), ["pcm", "flush"]);
  assert.equal(socket.readyState, Socket.OPEN);
  const server = fs.readFileSync(path.resolve("Engine/live_server.py"), "utf8");
  const serverTimeout = Number(server.match(/^_FLUSH_TIMEOUT_SEC = ([\d.]+)/m)[1]) * 1000;
  const [drainDeadline] = timers.delays();
  assert.ok(drainDeadline >= (flushCount + 1) * serverTimeout + 1000);
  if (ack === "flushed") {
    socket.receive({ type: "status", state: "flushed" });
    await Promise.resolve();
    assert.equal(socket.readyState, Socket.OPEN);
    socket.receive({ type: "subtitle", text: "Final cue" });
    socket.receive({ type: "status", state: "flushed" });
    await Promise.resolve();
    assert.equal(socket.readyState, Socket.OPEN);
    assert.equal(relays.at(-1).payload.text, "Final cue");
    deliverSubtitle();
  } else if (ack === "flush_timeout") {
    socket.receive({ type: "error", code: "flush_timeout" });
  } else if (ack === "worklet-timeout") {
    socket.receive({ type: "status", state: "flushed" });
  } else {
    timers.run(drainDeadline);
  }
  const stopped = await stopping;
  assert.equal(stopped.ok, true);
  assert.equal(socket.readyState, 3);
  if (ack === "flushed") {
    assert.equal(stopped.warning, undefined);
  } else {
    assert.match(stopped.warning, /Timed out waiting for the final audio frame|Timed out waiting for final subtitles/);
    assert.equal(relays.at(-1).type, "OFFSCREEN_ERROR");
    assert.equal(relays.at(-1).message, stopped.warning);
  }
}

async function testContentUsesOnlyVisiblePlayingMediaAndCueTiming() {
  const timers = mockTimers();
  const messages = [];
  let listener;
  let intersection;
  const eventTarget = (properties) => {
    const handlers = new Map();
    return {
      ...properties,
      addEventListener: (name, fn) => handlers.set(name, fn),
      fire: (name) => handlers.get(name)?.()
    };
  };
  const track = () => eventTarget({ kind: "captions", mode: "showing", activeCues: [], language: "en" });
  const video = (width, paused) => {
    const textTracks = Object.assign([track()], eventTarget({}));
    return eventTarget({ paused, readyState: 4, volume: 1, textTracks,
      getBoundingClientRect: () => ({ width, height: 200, left: 0, top: 0, right: width, bottom: 200 }) });
  };
  const primary = video(600, false);
  primary.textTracks[0].mode = "disabled";
  const secondary = video(350, false);
  const paused = video(800, true);
  const document = { documentElement: {}, querySelectorAll: () => [primary, secondary, paused] };
  const ctx = vm.createContext({
    ...timers, document,
    location: { hostname: "example.test" },
    window: eventTarget({ top: {}, innerWidth: 1000, innerHeight: 600 }),
    getComputedStyle: () => ({ visibility: "visible", opacity: "1" }),
    MutationObserver: class { observe() {} },
    IntersectionObserver: class {
      constructor(fn) { intersection = fn; }
      observe(target) { assert.equal(target, primary); }
      disconnect() {}
    },
    chrome: { runtime: {
      onMessage: { addListener: (fn) => { listener = fn; } },
      sendMessage: async (msg) => { messages.push(msg); }
    } }
  });
  vm.runInContext(fs.readFileSync(path.resolve("Extension/content.js"), "utf8"), ctx);
  listener({ type: "LIVE_CONTROL_OVERLAY", visible: true });
  const status = () => Array.from(messages.filter((msg) => msg.type === "CC_STATUS"), (msg) => [msg.area, msg.active]);
  const intersect = (isVisible) => intersection([{ isIntersecting: true, isVisible, intersectionRect: { width: 600, height: 200 } }]);
  intersect(false);
  assert.deepEqual(status(), []);
  intersect(true);
  assert.deepEqual(status(), [[120000, false]]);
  listener({ type: "CC_OWNER", owned: true });
  primary.textTracks[0].mode = "showing";
  primary.textTracks.fire("change");
  assert.deepEqual(status(), [[120000, false], [120000, true]]);
  assert.equal(primary.textTracks[0].mode, "hidden");
  assert.equal(secondary.textTracks[0].mode, "showing");
  assert.equal(paused.textTracks[0].mode, "showing");
  function showCue(video, text, startTime) {
    const track = video.textTracks[0];
    track.activeCues = [{ text, startTime, endTime: startTime + 0.3 }];
    track.fire("cuechange");
  }
  showCue(secondary, "Advertisement", 1);
  showCue(paused, "Paused text", 1);
  showCue(primary, "Yes", 1);
  showCue(primary, "Yes", 1);
  showCue(primary, "Yes", 1.4);
  await new Promise(setImmediate);
  assert.deepEqual(messages.filter((msg) => msg.type === "CC_CAPTION").map((msg) => msg.text), ["Yes", "Yes"]);

  primary.paused = secondary.paused = true;
  primary.fire("pause");
  timers.run(200);
  assert.deepEqual(status(), [[120000, false], [120000, true], [0, false]]);
  assert.equal(primary.textTracks[0].mode, "showing");
}

await testBackgroundHistoryLifecycle();
await testPopupStartUsesAsrAndSelectedTranslatorAvailability();
testWorkletFlushAcknowledgesAfterFinalPcm();
for (const ack of ["flushed", "flush_timeout", "no-reply", "worklet-timeout"]) {
  await testOffscreenStopDrainsBeforeClosing(ack);
}
await testContentUsesOnlyVisiblePlayingMediaAndCueTiming();
console.log("test_extension_export.mjs PASSED");
