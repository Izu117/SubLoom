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
  const localStore = {};
  const sessionStore = {};
  let messageListener = null;
  let offscreenExists = false;
  let nextOffscreenStartOk = true;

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
        if (msg.type === "OFFSCREEN_START") {
          return nextOffscreenStartOk ? { ok: true } : { ok: false, error: "Server offline" };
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
}

await testBackgroundHistoryLifecycle();
console.log("test_extension_export.mjs PASSED");
