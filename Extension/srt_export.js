(function (root) {
  "use strict";

  const MAX_HISTORY_ENTRIES = 5000;
  const MIN_CUE_DURATION_SEC = 0.2;
  const MIN_CLAMPED_DURATION_SEC = 0.05;

  function pad2(n) {
    return String(Math.floor(Math.max(0, n))).padStart(2, "0");
  }

  function pad3(n) {
    return String(Math.floor(Math.max(0, n))).padStart(3, "0");
  }

  function formatSrtTimestamp(seconds) {
    const safeSec = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
    const totalMs = Math.max(0, Math.round(safeSec * 1000));
    const hours = Math.floor(totalMs / 3600000);
    const remH = totalMs % 3600000;
    const minutes = Math.floor(remH / 60000);
    const remM = remH % 60000;
    const secs = Math.floor(remM / 1000);
    const ms = remM % 1000;
    return `${pad2(hours)}:${pad2(minutes)}:${pad2(secs)},${pad3(ms)}`;
  }

  function createEmptyHistory(meta) {
    const info = meta && typeof meta === "object" ? meta : {};
    return {
      sessionStartedAt: Number(info.sessionStartedAt || 0) || null,
      tabTitle: typeof info.tabTitle === "string" ? info.tabTitle : "",
      tabUrl: typeof info.tabUrl === "string" ? info.tabUrl : "",
      sourceLang: typeof info.sourceLang === "string" && info.sourceLang ? info.sourceLang : "auto",
      targetLang: typeof info.targetLang === "string" && info.targetLang ? info.targetLang : "en",
      entries: []
    };
  }

  function normalizeHistory(raw) {
    if (!raw || typeof raw !== "object") {
      return createEmptyHistory();
    }
    const base = createEmptyHistory(raw);
    if (Array.isArray(raw.entries)) {
      base.entries = raw.entries
        .filter((item) => item && typeof item === "object")
        .slice(-MAX_HISTORY_ENTRIES)
        .map((item, idx) => ({
          id: Number(item.id || idx + 1),
          src: String(item.src || "").trim(),
          text: String(item.text || "").trim(),
          lang: String(item.lang || "").trim(),
          targetLang: String(item.targetLang || item.target_lang || base.targetLang || "en").trim(),
          receivedAt: Number(item.receivedAt || 0),
          audioSec: Math.max(0, Number(item.audioSec || 0)),
          totalMs: Math.max(0, Number(item.totalMs || 0)),
          asrMs: Math.max(0, Number(item.asrMs || 0))
        }))
        .filter((item) => item.text || item.src);
    }
    return base;
  }

  function appendHistoryEntry(history, payload, receivedAt) {
    const current = normalizeHistory(history);
    const p = payload && typeof payload === "object" ? payload : {};
    const text = String(p.text || p.vi || "").trim();
    const src = String(p.src || "").trim();
    if (!text && !src) {
      return current;
    }

    const nowMs = Number.isFinite(receivedAt) ? Number(receivedAt) : Date.now();
    if (!current.sessionStartedAt) {
      current.sessionStartedAt = nowMs;
    }

    const targetLang = String(p.target_lang || p.targetLang || current.targetLang || "en")
      .trim()
      .toLowerCase();
    if (targetLang) {
      current.targetLang = targetLang;
    }

    const entry = {
      id: Number(p.id || current.entries.length + 1),
      src,
      text,
      lang: String(p.lang || "").trim().toLowerCase(),
      targetLang: targetLang || "en",
      receivedAt: nowMs,
      audioSec: Math.max(0, Number(p.audio_sec ?? p.audioSec ?? 0) || 0),
      totalMs: Math.max(0, Number(p.total_ms ?? p.totalMs ?? 0) || 0),
      asrMs: Math.max(0, Number(p.asr_ms ?? p.asrMs ?? 0) || 0)
    };

    const nextEntries = current.entries.concat(entry);
    if (nextEntries.length > MAX_HISTORY_ENTRIES) {
      nextEntries.splice(0, nextEntries.length - MAX_HISTORY_ENTRIES);
    }

    return {
      ...current,
      entries: nextEntries
    };
  }

  function buildLiveSrtCues(history) {
    const normalized = normalizeHistory(history);
    const entries = normalized.entries;
    if (entries.length === 0) {
      return [];
    }

    const baseMs = Number(normalized.sessionStartedAt) || Number(entries[0].receivedAt) || 0;
    const cues = [];

    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const recvMs = Number(e.receivedAt) || baseMs;
      const elapsedSec = Math.max(0, (recvMs - baseMs - e.totalMs) / 1000);
      let startSec = 0;
      let endSec = 0;

      if (e.audioSec > 0) {
        const dur = Math.max(MIN_CUE_DURATION_SEC, e.audioSec);
        startSec = Math.max(0, elapsedSec - dur);
        endSec = Math.max(startSec + dur, elapsedSec);
      } else {
        startSec = elapsedSec;
        const charCount = (e.text || e.src).length;
        const estDur = Math.min(6.0, Math.max(1.8, charCount * 0.085));
        endSec = startSec + estDur;
      }

      if (cues.length > 0) {
        const prev = cues[cues.length - 1];
        if (startSec < prev.start + MIN_CLAMPED_DURATION_SEC) {
          startSec = prev.start + MIN_CLAMPED_DURATION_SEC;
        }
        if (prev.end > startSec) {
          prev.end = Math.max(prev.start + MIN_CLAMPED_DURATION_SEC, startSec);
        }
        if (endSec < startSec + MIN_CUE_DURATION_SEC) {
          endSec = startSec + MIN_CUE_DURATION_SEC;
        }
      }

      cues.push({
        index: i + 1,
        start: startSec,
        end: Math.max(startSec + MIN_CUE_DURATION_SEC, endSec),
        src: e.src,
        text: e.text,
        lang: e.lang,
        targetLang: e.targetLang
      });
    }

    return cues;
  }

  function serializeLiveHistoryToSrt(history, options) {
    const opts = options && typeof options === "object" ? options : {};
    const bilingual = Boolean(opts.bilingual);
    const translatedFirst = opts.translatedFirst !== false;
    const cues = buildLiveSrtCues(history);
    if (cues.length === 0) {
      return "";
    }

    const blocks = [];
    for (let i = 0; i < cues.length; i += 1) {
      const cue = cues[i];
      let body = "";
      if (bilingual && cue.src && cue.text && cue.src !== cue.text) {
        body = translatedFirst ? `${cue.text}\n${cue.src}` : `${cue.src}\n${cue.text}`;
      } else {
        body = cue.text || cue.src;
      }
      if (!body) {
        continue;
      }
      const startTs = formatSrtTimestamp(cue.start);
      const endTs = formatSrtTimestamp(Math.max(cue.end, cue.start + MIN_CLAMPED_DURATION_SEC));
      blocks.push(`${blocks.length + 1}\n${startTs} --> ${endTs}\n${body}`);
    }
    return blocks.length > 0 ? `${blocks.join("\n\n")}\n` : "";
  }

  function sanitizeFilenameSegment(raw) {
    const stripped = String(raw || "")
      .replace(/\s*[-|•]\s*(YouTube|Bilibili|Twitch|Vimeo)\s*$/i, "")
      .replace(/[<>:"/\\|?*\x00-\x1F]+/g, " ")
      .replace(/\s+/g, "-")
      .replace(/-+/g, "-")
      .replace(/^[.\-_]+|[.\-_]+$/g, "")
      .slice(0, 48)
      .replace(/[.\-_]+$/g, "");
    return stripped || "subloom-live";
  }

  function buildExportFilename(history, options) {
    const normalized = normalizeHistory(history);
    const opts = options && typeof options === "object" ? options : {};
    const bilingual = Boolean(opts.bilingual);
    const base = sanitizeFilenameSegment(normalized.tabTitle);
    const dt = new Date(normalized.sessionStartedAt || Date.now());
    const stamp = `${dt.getFullYear()}${pad2(dt.getMonth() + 1)}${pad2(dt.getDate())}-${pad2(dt.getHours())}${pad2(dt.getMinutes())}`;
    const langRaw = String(normalized.targetLang || "en")
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, "");
    const langTag = langRaw || "en";
    const suffix = bilingual ? `${langTag}.bilingual.srt` : `${langTag}.srt`;
    return `${base}_${stamp}.${suffix}`;
  }

  const api = {
    MAX_HISTORY_ENTRIES,
    formatSrtTimestamp,
    createEmptyHistory,
    normalizeHistory,
    appendHistoryEntry,
    buildLiveSrtCues,
    serializeLiveHistoryToSrt,
    sanitizeFilenameSegment,
    buildExportFilename
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.SubLoomSrtExport = api;
})(typeof globalThis !== "undefined" ? globalThis : self);
