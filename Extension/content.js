(() => {
  const HOST_ID = "subloom-host";
  const YT_STYLE_ID = "subloom-yt-hide";
  const CLEAR_DELAY_MS = 8000;
  const CHILDLESS_TAGS = new Set(["AUDIO", "CANVAS", "EMBED", "IFRAME", "IMG", "OBJECT", "VIDEO"]);
  const isTopFrame = window === window.top;
  const isYouTube = /(?:^|\.)youtube\.com$/i.test(location.hostname);

  let hostEl = null;
  let portalEl = null;
  let boxEl = null;
  let outEl = null;
  let draftEl = null;
  let srcEl = null;
  let badgeEl = null;
  let clearTimer = null;
  let scanTimer = null;
  let isActive = false;
  let observer = null;
  let anchorVideo = null;
  let videoResizeObserver = null;
  let positionRaf = 0;
  let manualOffset = null; // { dx, dy } relative to auto-anchored position when user drags box
  let dragState = null;

  const hookedVideos = new WeakSet();
  const boundTrackLists = new WeakSet();
  const boundTracks = new WeakSet();
  const hiddenTrackModes = new WeakMap();
  let suppressTrackChange = false;

  // Fast-path CC gating state
  let ccVideo = null;
  let ccIntersection = null;
  let ccIntersectedArea = 0;
  let ccOwned = false;
  let ccActive = false;
  let reportedArea = 0;
  let ccReport = Promise.resolve();
  let html5CcCount = 0;
  let ytCcActive = false;
  let ccCooldownUntil = 0;
  let lastTrackCues = new WeakMap();
  let ytObserver = null;
  let ytPlayerObserved = null;
  let ytPending = "";
  let ytLastSent = "";
  let ytLastSentAt = 0;
  let ytLastSegments = [];
  let ytLastRendered = "";
  let ytDebounceTimer = null;
  let ytMaxWaitTimer = null;
  let ytWatchdogTimer = null;
  let ytLastMutationAt = 0;

  let currentSettings = {
    showOriginal: true,
    showLatency: true,
    drafts: true,
    fastPathCc: true,
    fontSize: 24,
    bottomOffset: 48
  };

  function deepFullscreenElement(doc) {
    let el = doc.fullscreenElement || doc.webkitFullscreenElement || null;
    while (el && el.shadowRoot && el.shadowRoot.fullscreenElement) {
      el = el.shadowRoot.fullscreenElement;
    }
    return el;
  }

  function ensurePortal() {
    if (portalEl) {
      return portalEl;
    }
    const p = document.createElement("div");
    p.setAttribute("popover", "manual");
    p.style.cssText = [
      "all: initial !important",
      "display: block !important",
      "position: fixed !important",
      "inset: 0 !important",
      "width: 100vw !important",
      "height: 100vh !important",
      "max-width: none !important",
      "max-height: none !important",
      "margin: 0 !important",
      "padding: 0 !important",
      "border: 0 !important",
      "background: transparent !important",
      "overflow: visible !important",
      "pointer-events: none !important"
    ].join(";");
    const pShadow = p.attachShadow({ mode: "closed" });
    const style = document.createElement("style");
    style.textContent = ":host::before,:host::after{content:none!important;display:none!important;}";
    pShadow.append(style, document.createElement("slot"));
    portalEl = p;
    return portalEl;
  }

  function teardownPortal() {
    if (!portalEl) {
      return;
    }
    try {
      portalEl.hidePopover();
    } catch (_) {}
    portalEl.remove();
  }

  function ensureHostCreated() {
    if (hostEl) {
      return;
    }
    hostEl = document.createElement("div");
    hostEl.id = HOST_ID;
    hostEl.style.all = "initial";
    hostEl.style.position = "fixed";
    hostEl.style.left = "0";
    hostEl.style.right = "0";
    hostEl.style.bottom = "48px";
    hostEl.style.zIndex = "2147483647";
    hostEl.style.pointerEvents = "none";
    hostEl.style.display = "flex";
    hostEl.style.justifyContent = "center";
    hostEl.style.padding = "0 24px";

    const shadow = hostEl.attachShadow({ mode: "closed" });
    shadow.innerHTML = `
      <style>
        .wrap {
          max-width: min(86vw, 960px);
          display: none;
          flex-direction: column;
          align-items: center;
          text-align: center;
          gap: 4px;
          padding: 10px 18px;
          border-radius: 10px;
          background: rgba(10, 12, 16, 0.80);
          backdrop-filter: blur(6px);
          box-shadow: 0 8px 28px rgba(0, 0, 0, 0.50);
          border: 1px solid rgba(255, 255, 255, 0.14);
          font-family: "Segoe UI", "Noto Sans", Arial, sans-serif;
          pointer-events: auto;
          cursor: grab;
          user-select: text;
        }
        .wrap.dragging {
          cursor: grabbing;
          user-select: none;
          border-color: rgba(245, 158, 11, 0.55);
        }
        .wrap.visible {
          display: flex;
        }
        .out {
          color: #ffffff;
          font-size: 24px;
          font-weight: 600;
          line-height: 1.32;
          text-shadow: 0 2px 6px rgba(0, 0, 0, 0.9);
          word-break: break-word;
        }
        .out:empty {
          display: none;
        }
        .draft {
          color: #c2cfe2;
          font-size: 16px;
          font-style: italic;
          line-height: 1.3;
          opacity: 0.86;
          word-break: break-word;
        }
        .draft:empty {
          display: none;
        }
        .src {
          color: rgba(215, 224, 238, 0.84);
          font-size: 14px;
          line-height: 1.3;
          word-break: break-word;
        }
        .src:empty {
          display: none;
        }
        .badge {
          color: #8ce99a;
          font-size: 11px;
          letter-spacing: 0.2px;
          opacity: 0.9;
        }
        .badge:empty {
          display: none;
        }
        .error .out {
          color: #ff8787;
          font-size: 16px;
        }
      </style>
      <div class="wrap" id="box">
        <div class="out" id="out"></div>
        <div class="draft" id="draft"></div>
        <div class="src" id="src"></div>
        <div class="badge" id="badge"></div>
      </div>
    `;
    boxEl = shadow.getElementById("box");
    outEl = shadow.getElementById("out");
    draftEl = shadow.getElementById("draft");
    srcEl = shadow.getElementById("src");
    badgeEl = shadow.getElementById("badge");
    boxEl.title = "Drag to reposition • Double-click to auto-anchor to video";

    boxEl.addEventListener("dblclick", (ev) => {
      ev.stopPropagation();
      manualOffset = null;
      positionOverlayToVideo();
    });

    boxEl.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) {
        return;
      }
      const startDx = manualOffset ? manualOffset.dx : 0;
      const startDy = manualOffset ? manualOffset.dy : 0;
      dragState = {
        pointerId: ev.pointerId,
        startX: ev.clientX,
        startY: ev.clientY,
        baseDx: startDx,
        baseDy: startDy,
        moved: false
      };
      try {
        boxEl.setPointerCapture(ev.pointerId);
      } catch (_) {}
    });

    boxEl.addEventListener("pointermove", (ev) => {
      if (!dragState || ev.pointerId !== dragState.pointerId) {
        return;
      }
      const dx = ev.clientX - dragState.startX;
      const dy = ev.clientY - dragState.startY;
      if (!dragState.moved && Math.hypot(dx, dy) < 5) {
        return;
      }
      dragState.moved = true;
      boxEl.classList.add("dragging");
      manualOffset = { dx: dragState.baseDx + dx, dy: dragState.baseDy + dy };
      positionOverlayToVideo();
    });

    const endDrag = (ev) => {
      if (!dragState || ev.pointerId !== dragState.pointerId) {
        return;
      }
      try {
        boxEl.releasePointerCapture(ev.pointerId);
      } catch (_) {}
      boxEl.classList.remove("dragging");
      dragState = null;
    };
    boxEl.addEventListener("pointerup", endDrag);
    boxEl.addEventListener("pointercancel", endDrag);
  }

  function visibleVideoArea(video) {
    const vw = window.innerWidth || document.documentElement.clientWidth || 0;
    const vh = window.innerHeight || document.documentElement.clientHeight || 0;
    const rect = video.getBoundingClientRect();
    const style = getComputedStyle(video);
    if (rect.width < 180 || rect.height < 100 || style.visibility !== "visible" ||
        Number(style.opacity) === 0 || video.checkVisibility?.({ checkOpacity: true, checkVisibilityCSS: true }) === false) {
      return 0;
    }
    const visW = Math.max(0, Math.min(rect.right, vw) - Math.max(rect.left, 0));
    const visH = Math.max(0, Math.min(rect.bottom, vh) - Math.max(rect.top, 0));
    return visW * visH;
  }

  function findPrimaryVideo(playingOnly = false) {
    let best = null;
    let bestScore = -1;
    for (const video of document.querySelectorAll("video")) {
      const visArea = visibleVideoArea(video);
      const playing = !video.paused && !video.ended && video.readyState >= 2;
      const audible = !video.muted && video.volume > 0;
      if (visArea < 16000 || (playingOnly && (!playing || !audible))) {
        continue;
      }
      const score = visArea + (playing ? 1e9 : 0) + (audible ? 1e8 : 0);
      if (score > bestScore) {
        bestScore = score;
        best = video;
      }
    }
    return best;
  }

  function bindAnchorVideo(video) {
    if (video === anchorVideo) {
      return;
    }
    if (videoResizeObserver) {
      videoResizeObserver.disconnect();
      videoResizeObserver = null;
    }
    anchorVideo = video;
    if (anchorVideo && typeof ResizeObserver === "function") {
      videoResizeObserver = new ResizeObserver(() => {
        schedulePositionOverlay();
      });
      videoResizeObserver.observe(anchorVideo);
    }
  }

  function positionOverlayToVideo() {
    if (!isTopFrame || !hostEl || !boxEl) {
      return;
    }
    const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
    const vh = window.innerHeight || document.documentElement.clientHeight || 720;
    const userBottom = Math.max(8, Math.min(240, Number(currentSettings.bottomOffset ?? 48)));
    const fsEl = deepFullscreenElement(document);

    if (fsEl) {
      hostEl.style.left = "0px";
      hostEl.style.right = "0px";
      hostEl.style.width = "100vw";
      hostEl.style.bottom = `${userBottom}px`;
      boxEl.style.maxWidth = "min(86vw, 960px)";
    } else {
      const video = findPrimaryVideo();
      bindAnchorVideo(video);
      if (video) {
        const rect = video.getBoundingClientRect();
        const clampedLeft = Math.max(0, Math.min(vw - 220, Math.round(rect.left)));
        const clampedRight = Math.min(vw, Math.max(clampedLeft + 220, Math.round(rect.right)));
        const width = clampedRight - clampedLeft;
        const clampedBottomEdge = Math.min(vh, Math.max(120, rect.bottom));
        const smartPad = Math.min(userBottom, Math.max(12, Math.round(rect.height * 0.25)));
        const bottomPx = Math.max(8, Math.round(vh - clampedBottomEdge) + smartPad);

        hostEl.style.left = `${clampedLeft}px`;
        hostEl.style.right = "auto";
        hostEl.style.width = `${width}px`;
        hostEl.style.bottom = `${bottomPx}px`;
        boxEl.style.maxWidth = `${Math.max(220, Math.min(width - 28, 960))}px`;
      } else {
        hostEl.style.left = "0px";
        hostEl.style.right = "0px";
        hostEl.style.width = "100vw";
        hostEl.style.bottom = `${userBottom}px`;
        boxEl.style.maxWidth = "min(86vw, 960px)";
      }
    }

    if (manualOffset) {
      const clampedDx = Math.max(-vw * 0.45, Math.min(vw * 0.45, manualOffset.dx));
      const clampedDy = Math.max(-vh * 0.85, Math.min(vh * 0.35, manualOffset.dy));
      boxEl.style.transform = `translate(${Math.round(clampedDx)}px, ${Math.round(clampedDy)}px)`;
    } else {
      boxEl.style.transform = "";
    }
  }

  function schedulePositionOverlay() {
    if (!isTopFrame || !isActive || positionRaf) {
      return;
    }
    positionRaf = requestAnimationFrame(() => {
      positionRaf = 0;
      positionOverlayToVideo();
    });
  }

  function syncOverlayMount(forceRepromote = false) {
    if (!isTopFrame) {
      return;
    }
    ensureHostCreated();
    const fsEl = deepFullscreenElement(document);
    if (fsEl && typeof HTMLElement.prototype.showPopover === "function") {
      const portal = ensurePortal();
      const container = !CHILDLESS_TAGS.has(fsEl.tagName) ? fsEl : document.documentElement;
      let moved = false;
      if (container && portal.parentNode !== container) {
        container.append(portal);
        moved = true;
      }
      if (hostEl.parentNode !== portal) {
        portal.append(hostEl);
      }
      let isOpen = false;
      try {
        isOpen = portal.matches(":popover-open");
      } catch (_) {}
      if (!isOpen || forceRepromote || moved) {
        try {
          portal.hidePopover();
        } catch (_) {}
        try {
          portal.showPopover();
          applyStyleSettings();
          return;
        } catch (_) {
          portal.remove();
        }
      } else {
        applyStyleSettings();
        return;
      }
    }

    teardownPortal();
    const fallbackTarget =
      fsEl && !CHILDLESS_TAGS.has(fsEl.tagName)
        ? fsEl
        : document.body || document.documentElement;
    if (fallbackTarget && hostEl.parentElement !== fallbackTarget) {
      fallbackTarget.appendChild(hostEl);
    }
    applyStyleSettings();
  }

  function applyStyleSettings() {
    if (!outEl || !srcEl || !badgeEl || !draftEl) {
      return;
    }
    positionOverlayToVideo();
    const px = Number(currentSettings.fontSize || 24);
    outEl.style.fontSize = `${px}px`;
    draftEl.style.fontSize = `${Math.max(13, Math.round(px * 0.68))}px`;
    srcEl.style.fontSize = `${Math.max(12, Math.round(px * 0.58))}px`;
    srcEl.style.display = currentSettings.showOriginal ? "" : "none";
    draftEl.style.display = currentSettings.drafts !== false ? "" : "none";
    badgeEl.style.display = currentSettings.showLatency ? "" : "none";
  }

  function clearSubtitle() {
    if (clearTimer) {
      clearTimeout(clearTimer);
      clearTimer = null;
    }
    if (!boxEl) {
      return;
    }
    boxEl.classList.remove("visible", "error");
    outEl.textContent = "";
    draftEl.textContent = "";
    srcEl.textContent = "";
    badgeEl.textContent = "";
    if (!isActive && hostEl && hostEl.parentElement) {
      hostEl.parentElement.removeChild(hostEl);
    }
  }

  function scheduleClear() {
    if (clearTimer) {
      clearTimeout(clearTimer);
    }
    clearTimer = setTimeout(clearSubtitle, CLEAR_DELAY_MS);
  }

  function updateCcGate() {
    const area = isActive && ccVideo && ccIntersectedArea >= 16000 ? Math.round(ccIntersectedArea) : 0;
    const active = area > 0 && currentSettings.fastPathCc !== false && (html5CcCount > 0 || ytCcActive);
    if (area === reportedArea && active === ccActive) {
      return;
    }
    if (ccActive && !active) {
      ccCooldownUntil = Date.now() + 1500;
    }
    reportedArea = area;
    ccActive = active;
    ccReport = chrome.runtime.sendMessage({ type: "CC_STATUS", area, active }).catch(() => {});
  }

  function sendCcCaption(text, lang) {
    const clean = (text || "").trim();
    if (!clean) {
      return;
    }
    const video = ccVideo;
    ccReport.then(() => {
      if (ccOwned && ccActive && ccVideo === video) {
        chrome.runtime.sendMessage({ type: "CC_CAPTION", text: clean, lang: lang || null }).catch(() => {});
      }
    });
  }

  function extractCueText(cue) {
    if (!cue) {
      return "";
    }
    try {
      if (typeof cue.getCueAsHTML === "function") {
        const frag = cue.getCueAsHTML();
        return (frag.textContent || "")
          .replace(/[\u200B-\u200D\uFEFF]/g, "")
          .replace(/^>>\s*/gm, "")
          .replace(/\s+/g, " ")
          .trim();
      }
    } catch (_) {}
    return String(cue.text || "")
      .replace(/<[^>]+>/g, " ")
      .replace(/[\u200B-\u200D\uFEFF]/g, "")
      .replace(/^>>\s*/gm, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function restoreHiddenTracks(video) {
    if (!video || !video.textTracks) {
      return;
    }
    suppressTrackChange = true;
    try {
      for (const track of video.textTracks) {
        if (hiddenTrackModes.has(track)) {
          track.mode = hiddenTrackModes.get(track);
          hiddenTrackModes.delete(track);
        }
      }
    } finally {
      suppressTrackChange = false;
    }
  }

  function canUseCaptionTracks(video) {
    return video === ccVideo && document.pictureInPictureElement !== video &&
      !(isYouTube && video.closest(".ad-showing"));
  }

  function evaluateVideoTracks(video) {
    if (!video || !video.textTracks) {
      return;
    }
    const enableFastPath = ccOwned && currentSettings.fastPathCc !== false && canUseCaptionTracks(video);
    if (!enableFastPath) {
      restoreHiddenTracks(video);
    }

    suppressTrackChange = true;
    try {
      for (const track of video.textTracks) {
        const isSub = track.kind === "subtitles" || track.kind === "captions";
        if (!isSub || track.mode === "disabled") {
          if (track.mode === "disabled") {
            hiddenTrackModes.delete(track);
          }
          continue;
        }
        if (enableFastPath && track.mode === "showing") {
          hiddenTrackModes.set(track, "showing");
          track.mode = "hidden";
        }
        bindTextTrack(video, track);
      }
    } finally {
      suppressTrackChange = false;
    }
  }

  function recountHtml5Cc() {
    let count = 0;
    if (ccVideo?.textTracks && canUseCaptionTracks(ccVideo)) {
      for (const track of ccVideo.textTracks) {
        if ((track.kind === "subtitles" || track.kind === "captions") &&
            (track.mode === "showing" || (track.mode === "hidden" &&
              (hiddenTrackModes.has(track) || track.activeCues?.length > 0)))) {
          count += 1;
        }
      }
    }
    html5CcCount = count;
    updateCcGate();
  }

  function sendActiveCues(video, track) {
    if (!ccOwned || !ccActive || !canUseCaptionTracks(video) || video.paused || video.ended || track.mode === "disabled") {
      return;
    }
    const cues = Array.from(track.activeCues || [], (cue) => [cue.startTime, cue.endTime, extractCueText(cue)])
      .filter((cue) => cue[2]);
    if (!cues.length) {
      return;
    }
    const key = JSON.stringify(cues);
    if (lastTrackCues.get(track) === key) {
      return;
    }
    lastTrackCues.set(track, key);
    sendCcCaption(Array.from(new Set(cues.map((cue) => cue[2]))).join(" "), track.language);
  }

  function bindTextTrack(video, track) {
    if (boundTracks.has(track)) {
      return;
    }
    boundTracks.add(track);
    track.addEventListener("cuechange", () => {
      if (video !== ccVideo || !isActive || currentSettings.fastPathCc === false) {
        return;
      }
      recountHtml5Cc();
      sendActiveCues(video, track);
    });
  }

  // --- YouTube DOM MutationObserver Fast-Path CC ---
  function setYouTubeHideStyle(enable) {
    if (!isYouTube || !isTopFrame) {
      return;
    }
    const existing = document.getElementById(YT_STYLE_ID);
    if (enable) {
      if (!existing && (document.head || document.documentElement)) {
        const style = document.createElement("style");
        style.id = YT_STYLE_ID;
        style.textContent = ".ytp-caption-window-container { opacity: 0 !important; pointer-events: none !important; }";
        (document.head || document.documentElement).appendChild(style);
      }
    } else if (existing) {
      existing.remove();
    }
  }

  function clearYtTimers() {
    if (ytDebounceTimer) {
      clearTimeout(ytDebounceTimer);
      ytDebounceTimer = null;
    }
    if (ytMaxWaitTimer) {
      clearTimeout(ytMaxWaitTimer);
      ytMaxWaitTimer = null;
    }
  }

  function flushYtPending() {
    clearYtTimers();
    const txt = ytPending.trim();
    ytPending = "";
    if (!txt || (txt === ytLastSent && Date.now() - ytLastSentAt < 400)) {
      return;
    }
    ytLastSent = txt;
    ytLastSentAt = Date.now();
    sendCcCaption(txt, "");
  }

  function deactivateYouTubeCc() {
    clearYtTimers();
    ytPending = "";
    ytLastSent = "";
    ytLastRendered = "";
    ytLastSegments = [];
    ytCcActive = false;
    setYouTubeHideStyle(false);
    updateCcGate();
  }

  function stopYouTubeCcObserver() {
    if (ytWatchdogTimer) {
      clearInterval(ytWatchdogTimer);
      ytWatchdogTimer = null;
    }
    if (ytObserver) {
      ytObserver.disconnect();
      ytObserver = null;
    }
    ytPlayerObserved = null;
    deactivateYouTubeCc();
  }

  function getActiveYouTubePlayer() {
    if (location.pathname.startsWith("/shorts/")) {
      return document.getElementById("shorts-player");
    }
    return document.getElementById("movie_player");
  }

  function inspectYouTubePlayer() {
    if (!isYouTube || !isTopFrame || !isActive || currentSettings.fastPathCc === false) {
      stopYouTubeCcObserver();
      return;
    }
    const player = getActiveYouTubePlayer();
    if (!player) {
      if (ytCcActive) {
        stopYouTubeCcObserver();
      }
      return;
    }
    if (player !== ytPlayerObserved) {
      if (ytObserver) {
        ytObserver.disconnect();
      }
      ytPlayerObserved = player;
      ytObserver = new MutationObserver(() => {
        inspectYouTubeCaptions(ytPlayerObserved);
      });
      ytObserver.observe(player, {
        childList: true,
        subtree: true,
        characterData: true,
        attributes: true,
        attributeFilter: ["aria-pressed", "class"]
      });
    }
    if (!ytWatchdogTimer) {
      ytLastMutationAt = Date.now();
      const checkWatchdog = () => {
        const activePlayer = ytPlayerObserved;
        if (!activePlayer || !activePlayer.isConnected) {
          deactivateYouTubeCc();
          return;
        }
        inspectYouTubeCaptions(activePlayer);
        if (ytCcActive && Date.now() - ytLastMutationAt > 8000) {
          ytCcActive = false;
          setYouTubeHideStyle(false);
          updateCcGate();
        }
      };
      ytWatchdogTimer = setInterval(checkWatchdog, 2000);
    }
    inspectYouTubeCaptions(player);
  }

  function inspectYouTubeCaptions(player) {
    if (!player || !ccOwned || !ccVideo || !player.contains(ccVideo) || ccVideo.paused ||
        player.classList.contains("ad-showing") || currentSettings.fastPathCc === false) {
      deactivateYouTubeCc();
      return;
    }
    const ccBtn = player.querySelector(".ytp-subtitles-button");
    const ccPressed = ccBtn ? ccBtn.getAttribute("aria-pressed") === "true" : true;
    if (!ccPressed) {
      deactivateYouTubeCc();
      return;
    }

    const segments = Array.from(player.querySelectorAll(".ytp-caption-window-container .ytp-caption-segment"));
    const parts = [];
    for (let i = 0; i < segments.length; i += 1) {
      const t = (segments[i].textContent || "").replace(/\s+/g, " ").trim();
      if (t) {
        parts.push(t);
      }
    }
    const text = parts.join(" ").trim();
    if (!text) {
      if (ytPending) {
        flushYtPending();
      }
      ytLastSent = "";
      ytLastRendered = "";
      ytLastSegments = [];
      return;
    }
    if (text === ytLastRendered && segments.length === ytLastSegments.length &&
        segments.every((segment, i) => segment === ytLastSegments[i])) {
      return;
    }
    if (Date.now() < ccCooldownUntil) {
      return;
    }
    ytLastRendered = text;
    ytLastSegments = segments;
    ytLastMutationAt = Date.now();

    if (!ytCcActive) {
      ytCcActive = true;
      setYouTubeHideStyle(true);
      updateCcGate();
    }
    if (!ytCcActive || text === ytPending) {
      return;
    }

    if (ytPending && !text.startsWith(ytPending)) {
      flushYtPending();
    }
    ytPending = text;
    if (ytDebounceTimer) {
      clearTimeout(ytDebounceTimer);
    }
    ytDebounceTimer = setTimeout(flushYtPending, 260);
    if (!ytMaxWaitTimer) {
      ytMaxWaitTimer = setTimeout(flushYtPending, 1400);
    }
  }

  function setCcVideo(video) {
    if (video === ccVideo) {
      if (isTopFrame && video) {
        ccIntersectedArea = visibleVideoArea(video);
      }
      return;
    }
    const previous = ccVideo;
    ccVideo = video;
    ccIntersection?.disconnect();
    ccIntersection = null;
    ccIntersectedArea = isTopFrame && video ? visibleVideoArea(video) : 0;
    lastTrackCues = new WeakMap();
    if (previous) {
      restoreHiddenTracks(previous);
    }
    if (video && !isTopFrame) {
      // The implicit root clips the media against the embedding page, even across origins.
      ccIntersection = new IntersectionObserver(([entry]) => {
        if (ccVideo === video) {
          const { width, height } = entry.intersectionRect;
          ccIntersectedArea = entry.isIntersecting && entry.isVisible !== false ? width * height : 0;
          updateCcGate();
        }
      }, { trackVisibility: true, delay: 100, threshold: [0, 0.1, 0.25, 0.5, 0.75, 1] });
      ccIntersection.observe(video);
    }
  }

  function hookVideoElement(video) {
    if (!video || hookedVideos.has(video)) {
      return;
    }
    hookedVideos.add(video);
    video.addEventListener("seeked", () => {
      if (isActive && ccOwned && video === ccVideo) {
        lastTrackCues = new WeakMap();
        deactivateYouTubeCc();
        chrome.runtime.sendMessage({ type: "VIDEO_EVENT", event: "seeked" }).catch(() => {});
      }
    });
    video.addEventListener("pause", () => {
      if (isActive && ccOwned && !ccActive && video === ccVideo) {
        chrome.runtime.sendMessage({ type: "VIDEO_EVENT", event: "pause" }).catch(() => {});
      }
      scheduleScanVideos();
    });
    for (const event of ["play", "playing", "ended", "volumechange", "loadeddata", "resize"]) {
      video.addEventListener(event, scheduleScanVideos);
    }
    video.addEventListener("emptied", () => {
      restoreHiddenTracks(video);
      scheduleScanVideos();
    });
    video.addEventListener("enterpictureinpicture", () => {
      restoreHiddenTracks(video);
      recountHtml5Cc();
    });
    video.addEventListener("leavepictureinpicture", () => {
      if (isActive) {
        evaluateVideoTracks(video);
        recountHtml5Cc();
      }
    });

    if (video.textTracks && !boundTrackLists.has(video.textTracks)) {
      boundTrackLists.add(video.textTracks);
      const refresh = () => {
        if (!suppressTrackChange) {
          evaluateVideoTracks(video);
          recountHtml5Cc();
        }
      };
      video.textTracks.addEventListener("addtrack", refresh);
      video.textTracks.addEventListener("removetrack", refresh);
      video.textTracks.addEventListener("change", refresh);
    }
  }

  function scanVideos() {
    const previousVideo = ccVideo;
    setCcVideo(findPrimaryVideo(true));
    for (const video of document.querySelectorAll("video")) {
      hookVideoElement(video);
      evaluateVideoTracks(video);
    }
    recountHtml5Cc();
    if (previousVideo !== ccVideo) {
      for (const track of ccVideo?.textTracks || []) {
        sendActiveCues(ccVideo, track);
      }
    }
    if (isYouTube && isTopFrame) {
      inspectYouTubePlayer();
    }
    if (isTopFrame) {
      positionOverlayToVideo();
    }
  }

  function scheduleScanVideos() {
    if (!isActive || scanTimer) {
      return;
    }
    scanTimer = setTimeout(() => {
      scanTimer = null;
      if (isActive) {
        scanVideos();
      }
    }, 200);
  }

  function setActive(active) {
    isActive = active;
    if (active) {
      if (isTopFrame) {
        syncOverlayMount();
      }
      scanVideos();
      if (!observer && document.documentElement) {
        observer = new MutationObserver((changes) => {
          if (changes.some(({ type, target }) => type === "childList" ||
              target.tagName === "VIDEO" || (ccVideo && target.contains(ccVideo)))) {
            scheduleScanVideos();
          }
        });
        observer.observe(document.documentElement, {
          childList: true, subtree: true, attributes: true, attributeFilter: ["class", "style", "hidden"]
        });
      }
    } else {
      if (scanTimer) {
        clearTimeout(scanTimer);
        scanTimer = null;
      }
      for (const video of document.querySelectorAll("video")) {
        restoreHiddenTracks(video);
      }
      html5CcCount = 0;
      setCcVideo(null);
      stopYouTubeCcObserver();
      ccOwned = false;
      updateCcGate();

      if (isTopFrame) {
        bindAnchorVideo(null);
        manualOffset = null;
        clearSubtitle();
        teardownPortal();
      }
      if (observer) {
        observer.disconnect();
        observer = null;
      }
      if (hostEl && hostEl.parentElement) {
        hostEl.parentElement.removeChild(hostEl);
      }
    }
  }

  function handleFullscreenChange() {
    if (isTopFrame && isActive) {
      syncOverlayMount(true);
    }
  }

  if (isTopFrame) {
    document.addEventListener("fullscreenchange", handleFullscreenChange);
    document.addEventListener("webkitfullscreenchange", handleFullscreenChange);
    window.addEventListener("scroll", schedulePositionOverlay, { passive: true });
    window.addEventListener("resize", schedulePositionOverlay, { passive: true });
  }
  window.addEventListener("scroll", scheduleScanVideos, { passive: true });
  window.addEventListener("resize", scheduleScanVideos, { passive: true });

  window.addEventListener("pagehide", () => {
    setCcVideo(null);
    ccOwned = false;
    updateCcGate();
  });

  window.addEventListener("pageshow", (event) => {
    if (event.persisted && isActive) {
      scanVideos();
    }
  });

  chrome.runtime.onMessage.addListener((msg) => {
    if (!msg || typeof msg.type !== "string") {
      return;
    }

    if (msg.type === "LIVE_CONTROL_OVERLAY") {
      if (msg.settings) {
        currentSettings = { ...currentSettings, ...msg.settings };
      }
      setActive(Boolean(msg.visible));
      if (isTopFrame) {
        applyStyleSettings();
      }
      return;
    }

    if (msg.type === "CC_OWNER") {
      ccOwned = isActive && Boolean(msg.owned);
      lastTrackCues = new WeakMap();
      if (ccVideo) {
        evaluateVideoTracks(ccVideo);
        recountHtml5Cc();
        for (const track of ccVideo.textTracks || []) {
          sendActiveCues(ccVideo, track);
        }
      }
      if (isYouTube && isTopFrame) {
        inspectYouTubePlayer();
      }
      return;
    }

    if (!isTopFrame) {
      return;
    }

    if (msg.type === "LIVE_CLEAR_SUBTITLE") {
      clearSubtitle();
      return;
    }

    if (msg.type === "LIVE_DRAFT") {
      if (msg.settings) {
        currentSettings = { ...currentSettings, ...msg.settings };
      }
      if (currentSettings.drafts === false) {
        return;
      }
      if (!isActive) {
        setActive(true);
      } else {
        syncOverlayMount();
      }
      const p = msg.payload || {};
      const committed = p.committed || "";
      const draft = p.draft || "";
      const join = committed && draft ? (p.lang === "ja" || p.lang === "zh" ? "" : " ") : "";
      const text = `${committed}${join}${draft}`.trim();
      if (!text) {
        return;
      }
      if (boxEl.classList.contains("error")) {
        boxEl.classList.remove("error");
        outEl.textContent = "";
        srcEl.textContent = "";
        badgeEl.textContent = "";
      }
      boxEl.classList.add("visible");
      draftEl.textContent = text;
      scheduleClear();
      return;
    }

    if (msg.type === "LIVE_SUBTITLE") {
      if (msg.settings) {
        currentSettings = { ...currentSettings, ...msg.settings };
      }
      if (!isActive) {
        setActive(true);
      } else {
        syncOverlayMount();
      }
      const p = msg.payload || {};
      boxEl.classList.remove("error");
      boxEl.classList.add("visible");
      draftEl.textContent = "";
      outEl.textContent = p.text || p.vi || "";
      srcEl.textContent = currentSettings.showOriginal ? (p.src || "") : "";
      if (currentSettings.showLatency && p.total_ms != null) {
        const spkTag = p.speaker ? `[${p.speaker}] ` : "";
        const langTag = (p.lang || "").toUpperCase();
        const tgtTag = p.target_lang ? `→${String(p.target_lang).toUpperCase()}` : "";
        const modeTag = p.asr_ms === 0 ? "CC" : `ASR ${p.asr_ms ?? 0}`;
        badgeEl.textContent = `${spkTag}${langTag}${tgtTag} • ${p.total_ms} ms (${modeTag} + LLM ${p.llm_ms ?? 0})`;
      } else {
        badgeEl.textContent = "";
      }
      schedulePositionOverlay();
      scheduleClear();
      return;
    }

    if (msg.type === "LIVE_ERROR") {
      syncOverlayMount();
      boxEl.classList.add("visible", "error");
      draftEl.textContent = "";
      outEl.textContent = `[SubLoom] ${msg.message || "Local server connection error"}`;
      srcEl.textContent = "";
      badgeEl.textContent = "";
      scheduleClear();
    }
  });

  chrome.runtime.sendMessage({ type: "GET_OVERLAY_STATE" })
    .then((state) => {
      if (state && state.visible) {
        if (state.settings) {
          currentSettings = { ...currentSettings, ...state.settings };
        }
        setActive(true);
        if (isTopFrame) {
          applyStyleSettings();
        }
      }
    })
    .catch(() => {});
})();
