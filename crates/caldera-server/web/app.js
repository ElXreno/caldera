(function () {
  const MAX_SPARK = 60;
  const MAX_LOGS = 500;
  const ACTIVE_PREVIEW_CAP = 16384;
  const UI_FLUSH_MS = 80;
  const RESYNC_MIN_INTERVAL_MS = 1000;

  const appState = {
    decodeSeries: [],
    prefillSeries: [],
    activeReqs: new Map(),
    monitorEnabled: true,
    lastTelActiveReqs: 0,
    logs: [],
    logFilter: "all",
    logSearch: "",
    autoScrollLogs: true,
    sse: null,
    reconnectTimer: null,
    dirtyActiveReqs: new Set(),
    dirtyLogs: false,
    pendingDecodeVal: null,
    pendingPrefill: null,
    flushTimer: null,
    flushRaf: 0,
    fetchStateInFlight: false,
    fetchStateQueued: false,
    lastResyncAt: 0,
  };

  function isConsoleActive() {
    const view = document.getElementById("view-console");
    return !!(view && view.classList.contains("active"));
  }

  function isConsoleTabActive(tabId) {
    if (!isConsoleActive()) return false;
    const pane = document.getElementById(tabId);
    return !!(pane && pane.classList.contains("active"));
  }

  function scheduleFlush() {
    if (document.hidden) return;
    if (appState.flushTimer || appState.flushRaf) return;
    appState.flushTimer = setTimeout(() => {
      appState.flushTimer = null;
      appState.flushRaf = requestAnimationFrame(() => {
        appState.flushRaf = 0;
        flushPendingUi();
      });
    }, UI_FLUSH_MS);
  }

  function flushPendingUi() {
    if (document.hidden) return;
    if (appState.pendingDecodeVal != null) {
      const decEl = document.getElementById("decode-val");
      if (decEl) decEl.textContent = fmt(appState.pendingDecodeVal, 1);
      appState.pendingDecodeVal = null;
    }
    if (appState.pendingPrefill) {
      const p = appState.pendingPrefill;
      appState.pendingPrefill = null;
      const preVal = document.getElementById("prefill-val");
      if (preVal) preVal.textContent = fmt(p.aggPre, 1);
      const preLbl = document.getElementById("prefill-progress-label");
      if (preLbl) preLbl.textContent = fmtInt(p.done) + " / " + fmtInt(p.total) + " new";
      const preBar = document.getElementById("prefill-progress-bar");
      if (preBar) {
        const pct = p.total > 0 ? Math.min(100, (p.done / p.total) * 100) : 0;
        preBar.style.width = pct.toFixed(1) + "%";
      }
    }
    if (appState.dirtyActiveReqs.size > 0 && isConsoleTabActive("ctab-active")) {
      const ids = Array.from(appState.dirtyActiveReqs);
      appState.dirtyActiveReqs.clear();
      for (let i = 0; i < ids.length; i++) {
        updateActiveRequestCard(ids[i]);
      }
    }
    if (appState.dirtyLogs && isConsoleTabActive("ctab-logs")) {
      appState.dirtyLogs = false;
      renderLogs();
    }
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(v, d) {
    if (v == null || Number.isNaN(Number(v))) return "0.0";
    return Number(v).toFixed(d);
  }

  function fmtInt(v) {
    const n = Math.round(Number(v) || 0);
    return n.toLocaleString("en-US");
  }

  function fmtCtx(n) {
    const v = Number(n || 0);
    if (v <= 0) return "--";
    if (v >= 1048576 && v % 1048576 === 0) return (v / 1048576) + "M";
    if (v >= 1024 && v % 1024 === 0) return (v / 1024) + "K";
    return fmtInt(v);
  }

  function fmtUptime(secs) {
    const s = Math.max(0, Math.floor(secs || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return h + "h " + m + "m";
    if (m > 0) return m + "m " + r + "s";
    return r + "s";
  }

  function residencyLabel(res) {
    switch (res) {
      case "CoResidentVram":
        return "VRAM";
      case "WarmRam":
        return "Warm RAM";
      case "Cold":
        return "Cold";
      case "Loading":
        return "Loading";
      case "Demoting":
        return "Demoting";
      case "Promoting":
        return "Promoting";
      default:
        return res || "Cold";
    }
  }

  function setConn(status, text) {
    const badge = document.getElementById("conn-badge");
    const label = document.getElementById("conn-text");
    if (badge) badge.className = "conn-badge " + status;
    if (label) label.textContent = text;
  }

  function syncActiveReqCount() {
    const count = Math.max(appState.lastTelActiveReqs, appState.activeReqs.size);
    const hero = document.getElementById("hero-active-reqs");
    const tab = document.getElementById("tab-active-count");
    if (hero) hero.textContent = String(count);
    if (tab) tab.textContent = String(appState.activeReqs.size);
  }

  function renderSparkline(svgId, values, color, height) {
    const svg = document.getElementById(svgId);
    if (!svg) return 0;
    const w = 320;
    const h = height || 64;
    const padTop = 6;
    const padBot = 5;
    const pts = values.length > 0 ? values : [0, 0];
    const peak = Math.max(0, ...pts);
    const scale = Math.max(1, peak);
    const step = pts.length > 1 ? w / (pts.length - 1) : w;
    const coords = pts.map((v, i) => {
      const x = +(i * step).toFixed(1);
      const y = +(h - padBot - (Math.max(0, v) / scale) * (h - padTop - padBot)).toFixed(1);
      return [x, y];
    });
    const linePath = coords.map((c, i) => (i === 0 ? "M" : "L") + c[0] + " " + c[1]).join(" ");
    const areaPath =
      linePath +
      " L" +
      coords[coords.length - 1][0] +
      " " +
      (h - padBot) +
      " L" +
      coords[0][0] +
      " " +
      (h - padBot) +
      " Z";
    svg.innerHTML =
      '<line x1="0" y1="' +
      (h * 0.5).toFixed(1) +
      '" x2="' +
      w +
      '" y2="' +
      (h * 0.5).toFixed(1) +
      '" stroke="#1e1e26" stroke-dasharray="2 3" stroke-width="1"/>' +
      '<path d="' +
      areaPath +
      '" fill="' +
      color +
      '" fill-opacity="0.09"/>' +
      '<path d="' +
      linePath +
      '" fill="none" stroke="' +
      color +
      '" stroke-width="1.5" stroke-linejoin="round"/>';
    return peak;
  }

  function pushSeries(arr, val) {
    arr.push(Number(val) || 0);
    if (arr.length > MAX_SPARK) arr.shift();
  }

  function renderPrefillHeader(liveTokS, lastTokS, avgTokS, done, total, cached) {
    const valEl = document.getElementById("prefill-val");
    const subEl = document.getElementById("prefill-sub");
    const progEl = document.getElementById("prefill-progress-label");
    const barEl = document.getElementById("prefill-progress-bar");
    if (valEl) valEl.textContent = fmt(liveTokS, 1);
    if (subEl) {
      subEl.textContent = "last " + fmt(lastTokS, 1) + " / avg " + fmt(avgTokS, 1);
    }
    const pct = total > 0 ? Math.min(100, (done / total) * 100) : 0;
    if (barEl) barEl.style.width = pct.toFixed(1) + "%";
    if (progEl) {
      if (total > 0 && done < total) {
        progEl.textContent = fmtInt(done) + " / " + fmtInt(total) + " new";
      } else if (total > 0 && cached > 0) {
        progEl.textContent = fmtInt(total) + " new / " + fmtInt(cached) + " cached";
      } else if (total > 0) {
        progEl.textContent = fmtInt(total) + " tok";
      } else if (cached > 0) {
        progEl.textContent = fmtInt(cached) + " cached (100%)";
      } else {
        progEl.textContent = "idle";
      }
    }
  }

  function renderTelemetry(data, skipPush) {
    const tel = data.telemetry || {};
    const stats = data.stats || {};
    const dec = Number(data.decode_tok_s || 0);
    const avgDec = Number(data.avg_decode_tok_s != null ? data.avg_decode_tok_s : stats.avg_decode_tok_s || 0);
    const pre = Number(data.prefill_tok_s || 0);
    const lastPre = Number(data.last_prefill_tok_s != null ? data.last_prefill_tok_s : pre);
    const avgPre = Number(stats.avg_prefill_tok_s || 0);
    const preDone = Number(data.prefill_done || 0);
    const preTotal = Number(data.prefill_total || 0);
    const preCached = Number(data.prefill_cached || 0);

    if (!skipPush) {
      pushSeries(appState.decodeSeries, dec);
      pushSeries(appState.prefillSeries, pre);
    }
    appState.lastTelActiveReqs = Number(tel.active_requests || 0);
    appState.lastTelemetry = data;
    if (document.hidden) return;

    document.getElementById("decode-val").textContent = fmt(dec, 1);
    const decPeak = renderSparkline("spark-decode", appState.decodeSeries, "#6c92be", 64);
    document.getElementById("decode-sub").textContent =
      "avg " + fmt(avgDec, 1) + " / peak " + fmt(decPeak, 1);

    renderPrefillHeader(pre, lastPre, avgPre, preDone, preTotal, preCached);
    renderSparkline("spark-prefill", appState.prefillSeries, "#e56b38", 50);

    const hit = Number(tel.expert_hit_pct || 0);
    document.getElementById("expert-hit-val").textContent = fmt(hit, 1);
    document.getElementById("expert-hit-bar").style.width =
      Math.min(100, Math.max(0, hit)).toFixed(1) + "%";
    document.getElementById("expert-sub").textContent =
      "loop breaker " + (tel.loop_breaker_events || 0);

    appState.lastTelActiveReqs = Number(tel.active_requests || 0);
    if (Array.isArray(data.active_request_ids)) {
      const serverIds = new Set(data.active_request_ids);
      let changed = false;
      appState.activeReqs.forEach((_, id) => {
        if (!serverIds.has(id)) {
          appState.activeReqs.delete(id);
          changed = true;
        }
      });
      if (changed) renderActiveRequests();
      let missing = false;
      serverIds.forEach((id) => {
        if (!appState.activeReqs.has(id)) missing = true;
      });
      if (missing) fetchState();
    }
    syncActiveReqCount();
    const vTotal = (data.hardware && data.hardware.vram_total_mib) || 0;
    document.getElementById("hero-vram-used").textContent =
      vTotal > 0
        ? fmtInt(tel.vram_used_mib || 0) + " / " + fmtInt(vTotal) + " MiB"
        : fmtInt(tel.vram_used_mib || 0) + " MiB";
    document.getElementById("hero-ram-pool").textContent = fmtInt(tel.ram_pool_mib || 0) + " MiB";
    const fbReads = Number(tel.disk_fallback_reads || 0);
    const fbMs = Number(tel.disk_fallback_ms || 0);
    document.getElementById("hero-disk-fb").textContent =
      fbReads > 0 ? fmtInt(fbReads) + " (" + fmt(fbMs, 0) + " ms)" : "0";

    document.getElementById("top-active-model").textContent = tel.active_model || "idle";
    if (data.uptime_s != null) {
      document.getElementById("top-uptime").textContent = fmtUptime(data.uptime_s);
    }

    if (Array.isArray(data.models)) renderModels(data.models);
    if (Array.isArray(data.slots) && isConsoleTabActive("ctab-slots")) renderSlots(data.slots);
    if (
      isConsoleTabActive("ctab-hardware") &&
      (data.hardware || data.vram_broker || data.host_memory_broker || data.gpu_scheduler || data.telemetry)
    ) {
      renderHardware(
        data.hardware || {},
        data.vram_broker || null,
        data.host_memory_broker || null,
        data.gpu_scheduler || null,
        tel
      );
    }
    if (data.stats && isConsoleTabActive("ctab-stats")) renderStats(data.stats);
  }

  function renderModels(models) {
    const body = document.getElementById("models-tbody");
    const meta = document.getElementById("models-meta");
    if (!body) return;
    if (meta) meta.textContent = models.length + " configured";
    if (!models.length) {
      body.innerHTML = '<tr><td colspan="7" class="empty-state">No models registered</td></tr>';
      return;
    }
    body.innerHTML = models
      .map((m) => {
        const res = m.residency || "Cold";
        const role = m.role || (m.kv_dtype ? "llm" : "aux");
        const isLlm = role === "llm";
        const hostRam = m.host_ram_mib != null ? m.host_ram_mib : m.ram_mib || 0;
        const transitioning = res === "Loading" || res === "Demoting" || res === "Promoting";
        const loadDisabled = transitioning || res === "CoResidentVram" ? " disabled" : "";
        const demoteDisabled = transitioning || res !== "CoResidentVram" ? " disabled" : "";
        const unloadDisabled = transitioning || res === "Cold" ? " disabled" : "";
        const ctxParts = [];
        if (m.ctx_size) ctxParts.push(fmtCtx(m.ctx_size));
        if (m.kv_dtype) ctxParts.push(m.kv_dtype);
        const ctxStr = ctxParts.length ? ctxParts.join(" / ") : "--";
        const actionsHtml = isLlm
          ? '<div class="model-actions">' +
            '<button class="btn btn-sm" data-model-load="' + esc(m.id) + '"' + loadDisabled + ">Load</button>" +
            '<button class="btn btn-sm btn-warn-ghost" data-model-demote="' + esc(m.id) + '"' + demoteDisabled + ">Demote</button>" +
            '<button class="btn btn-sm btn-danger-ghost" data-model-unload="' + esc(m.id) + '"' + unloadDisabled + ">Unload</button>" +
            "</div>"
          : '<span class="muted-dash">auto</span>';
        return (
          "<tr>" +
          '<td><span class="model-name-cell">' +
          '<span class="model-name" title="' + esc(m.id) + '">' + esc(m.id) + "</span>" +
          '<span class="role-tag ' + esc(role) + '">' + esc(role) + "</span>" +
          (m.is_default ? '<span class="default-mark">default</span>' : "") +
          "</span></td>" +
          '<td><span class="state-cell ' + esc(res) + '"><span class="state-dot"></span>' + esc(residencyLabel(res)) + "</span></td>" +
          '<td class="num">' + (m.vram_mib ? fmtInt(m.vram_mib) + " MiB" : "0") + "</td>" +
          '<td class="num">' + (hostRam ? fmtInt(hostRam) + " MiB" : "0") + "</td>" +
          "<td>" + esc(ctxStr) + "</td>" +
          '<td class="num">' + String(m.active_requests || 0) + "</td>" +
          '<td class="actions-col">' + actionsHtml + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function wireModelActions() {
    const body = document.getElementById("models-tbody");
    if (!body) return;
    body.addEventListener("click", async (ev) => {
      const target = ev.target && ev.target.closest ? ev.target.closest("button") : null;
      if (!target || target.disabled) return;
      let action = null;
      let id = null;
      if (target.hasAttribute("data-model-load")) {
        action = "/load";
        id = target.getAttribute("data-model-load");
      } else if (target.hasAttribute("data-model-demote")) {
        action = "/demote";
        id = target.getAttribute("data-model-demote");
      } else if (target.hasAttribute("data-model-unload")) {
        action = "/unload";
        id = target.getAttribute("data-model-unload");
      }
      if (!action || !id) return;
      target.disabled = true;
      try {
        await fetch("/api/ui/models/" + encodeURIComponent(id) + action, { method: "POST" });
      } finally {
        fetchState();
      }
    });
  }

  function appendCappedPreview(cur, delta) {
    const next = (cur || "") + delta;
    if (next.length <= ACTIVE_PREVIEW_CAP + 4096) return next;
    const cut = next.indexOf("\n", next.length - ACTIVE_PREVIEW_CAP);
    return cut >= 0 && cut < next.length - 1 ? next.slice(cut + 1) : next.slice(-ACTIVE_PREVIEW_CAP);
  }

  function formatActiveReqPreview(r) {
    const parts = [];
    if (r.reasoning) parts.push("[thinking] " + r.reasoning);
    if (r.output) parts.push(r.output);
    if (r.tool_args) parts.push("[tool] " + r.tool_args);
    const text = parts.join("\n");
    if (!text) {
      return r.prefill_total > 0 ? "Prefilling prompt..." : "Waiting for first token...";
    }
    if (text.length <= ACTIVE_PREVIEW_CAP) return text;
    const cut = text.indexOf("\n", text.length - ACTIVE_PREVIEW_CAP);
    return cut >= 0 && cut < text.length - 1 ? text.slice(cut + 1) : text.slice(-ACTIVE_PREVIEW_CAP);
  }

  function formatActiveReqRate(r) {
    if (r.prefill_total > 0 && (r.output_tokens || 0) === 0) {
      return (
        "prefill " +
        fmtInt(r.prefill_done || 0) +
        " / " +
        fmtInt(r.prefill_total) +
        " (" +
        fmt(r.prefill_tok_s || 0, 0) +
        " tok/s)"
      );
    }
    return fmt(r.win_tok_s || 0, 1) + " tok/s / " + fmtInt(r.output_tokens || 0) + " tok";
  }

  function sumActiveDecodeTokS() {
    let total = 0;
    appState.activeReqs.forEach((r) => {
      total += Number(r.win_tok_s || 0);
    });
    return total;
  }

  function sumActivePrefillTokS() {
    let total = 0;
    appState.activeReqs.forEach((r) => {
      if ((r.output_tokens || 0) === 0 && Number(r.prefill_tok_s || 0) > 0) {
        total += Number(r.prefill_tok_s || 0);
      }
    });
    return total;
  }

  function buildActiveReqCard(r) {
    const card = document.createElement("div");
    card.className = "active-req-card";
    card.setAttribute("data-req-id", r.id);
    card.innerHTML =
      '<div class="active-req-head">' +
      '<div class="active-req-meta">' +
      '<code class="req-id-code">' + esc(r.id) + "</code>" +
      '<span class="meta-inline">' + esc(r.model || "--") + "</span>" +
      '<span class="meta-inline">' + esc(r.path || "") + "</span>" +
      "</div>" +
      '<div class="active-req-meta">' +
      '<span class="meta-inline" data-req-rate>' + esc(formatActiveReqRate(r)) + "</span>" +
      '<button class="btn btn-sm" data-open-req="' + esc(r.id) + '">Inspect</button>' +
      '<button class="btn btn-sm btn-danger" data-cancel-req="' + esc(r.id) + '">Cancel</button>' +
      "</div>" +
      "</div>" +
      '<pre class="active-req-preview"></pre>';
    const reqId = r.id;
    const pre = card.querySelector(".active-req-preview");
    if (pre) {
      if (r._stickBottom == null) r._stickBottom = true;
      pre.textContent = formatActiveReqPreview(r);
      pre.addEventListener("scroll", () => {
        if (pre.clientHeight > 0) {
          const cur = appState.activeReqs.get(reqId);
          if (cur) {
            cur._stickBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
          }
        }
      });
    }
    const openBtn = card.querySelector("[data-open-req]");
    if (openBtn) {
      openBtn.addEventListener("click", () => {
        window.CalderaMonitor.openRequest(r.id);
      });
    }
    const cancelBtn = card.querySelector("[data-cancel-req]");
    if (cancelBtn) {
      cancelBtn.addEventListener("click", () => {
        window.CalderaMonitor.cancelRequest(r.id);
      });
    }
    return card;
  }

  function updateActiveRequestCard(id) {
    const r = appState.activeReqs.get(id);
    const host = document.getElementById("active-requests-list");
    if (!r || !host) return;
    let card = null;
    for (let i = 0; i < host.children.length; i++) {
      if (host.children[i].getAttribute("data-req-id") === id) {
        card = host.children[i];
        break;
      }
    }
    if (!card) {
      renderActiveRequests();
      return;
    }
    const rateEl = card.querySelector("[data-req-rate]");
    if (rateEl) rateEl.textContent = formatActiveReqRate(r);
    const pre = card.querySelector(".active-req-preview");
    if (pre) {
      const visible = pre.clientHeight > 0;
      if (visible) {
        r._stickBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
      } else if (r._stickBottom == null) {
        r._stickBottom = true;
      }
      const nextText = formatActiveReqPreview(r);
      if (pre.textContent !== nextText) {
        pre.textContent = nextText;
        if (visible && r._stickBottom) {
          pre.scrollTop = pre.scrollHeight;
        }
      }
    }
  }

  function renderActiveRequests() {
    syncActiveReqCount();
    const host = document.getElementById("active-requests-list");
    if (!host) return;
    if (appState.activeReqs.size === 0) {
      const msg = appState.monitorEnabled
        ? "No active requests"
        : "Request monitor disabled (--no-ui-monitor)";
      host.innerHTML = '<div class="empty-state">' + msg + "</div>";
      return;
    }
    const empty = host.querySelector(".empty-state");
    if (empty) empty.remove();

    const existing = new Map();
    Array.from(host.children).forEach((el) => {
      const id = el.getAttribute("data-req-id");
      if (id && appState.activeReqs.has(id)) {
        existing.set(id, el);
      } else {
        el.remove();
      }
    });

    appState.activeReqs.forEach((r, id) => {
      if (existing.has(id)) {
        updateActiveRequestCard(id);
      } else {
        const card = buildActiveReqCard(r);
        host.appendChild(card);
        const pre = card.querySelector(".active-req-preview");
        if (pre) pre.scrollTop = pre.scrollHeight;
      }
    });
  }

  function renderStats(stats) {
    const grid = document.getElementById("stats-grid");
    if (!grid) return;
    const cachePct =
      stats.total_prompt_tokens > 0
        ? (stats.total_cached_tokens / stats.total_prompt_tokens) * 100
        : 0;
    const tiles = [
      ["Total Requests", fmtInt(stats.total_requests || 0)],
      ["Active", fmtInt(stats.active_requests || 0)],
      ["Errors", fmtInt(stats.error_requests || 0)],
      ["Cancelled", fmtInt(stats.cancelled_requests || 0)],
      ["Prompt Tokens", fmtInt(stats.total_prompt_tokens || 0)],
      ["Cached Tokens", fmtInt(stats.total_cached_tokens || 0)],
      ["Prefix Cache Hit", fmt(cachePct, 1) + "%"],
      ["Output Tokens", fmtInt(stats.total_completion_tokens || 0)],
      ["Avg TTFT", fmt(stats.avg_ttft_ms || 0, 1) + " ms"],
      ["Avg Decode", fmt(stats.avg_decode_tok_s || 0, 1) + " tok/s"],
      ["Avg Prefill", fmt(stats.avg_prefill_tok_s || 0, 1) + " tok/s"],
    ];
    grid.innerHTML = tiles
      .map(
        (t) =>
          '<div class="stat-tile"><span class="stat-tile-label">' +
          esc(t[0]) +
          '</span><span class="stat-tile-val">' +
          esc(t[1]) +
          "</span></div>"
      )
      .join("");
  }

  function renderSlots(slots) {
    const body = document.getElementById("slots-tbody");
    if (!body) return;
    if (!slots.length) {
      body.innerHTML = '<tr><td colspan="5" class="empty-state">No slot telemetry</td></tr>';
      return;
    }
    body.innerHTML = slots
      .map(
        (s) =>
          "<tr>" +
          "<td>#" + esc(s.id) + "</td>" +
          "<td>" + esc(s.state) + "</td>" +
          "<td>" + esc(s.model || "--") + "</td>" +
          '<td class="num">' + fmtInt(s.prompt_tokens || 0) + "</td>" +
          '<td class="num">' + fmtCtx(s.ctx_size || 0) + "</td>" +
          "</tr>"
      )
      .join("");
  }

  function renderStacked(barId, legendId, total, segments) {
    const bar = document.getElementById(barId);
    const legend = document.getElementById(legendId);
    if (!bar || !legend) return;
    const denom = Math.max(1, total);
    bar.innerHTML = segments
      .filter((s) => s.val > 0)
      .map((s) => {
        const text = s.display != null ? s.display : fmtInt(s.val) + " MiB";
        return (
          '<div class="stack-seg" style="width:' +
          ((s.val / denom) * 100).toFixed(2) +
          "%;background:" +
          s.color +
          '" title="' +
          esc(s.label + ": " + text) +
          '"></div>'
        );
      })
      .join("");
    legend.innerHTML = segments
      .map((s) => {
        const text = s.display != null ? s.display : fmtInt(s.val) + " MiB";
        return (
          '<span class="legend-item"><span class="legend-dot" style="background:' +
          s.color +
          '"></span>' +
          esc(s.label) +
          " " +
          esc(text) +
          "</span>"
        );
      })
      .join("");
  }

  function renderDl(id, rows) {
    const el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = rows
      .map(
        (r) =>
          '<div class="hw-dl-row' +
          (r[2] ? " " + r[2] : "") +
          '"><span class="hw-dl-k">' +
          esc(r[0]) +
          '</span><span class="hw-dl-v">' +
          esc(r[1]) +
          "</span></div>"
      )
      .join("");
  }

  function formatRamEvent(ev) {
    if (!ev) return "none";
    const mib = Number(ev.bytes || 0) / (1024 * 1024);
    const mibStr = mib >= 1 ? fmtInt(mib) + " MiB" : fmt(mib, 2) + " MiB";
    const tierStr = ev.tier != null ? " T" + ev.tier : "";
    return (ev.kind || "event") + " / " + (ev.reason || "pressure") + " / " + mibStr + tierStr;
  }

  function renderHardware(hw, vramBroker, hostBroker, gpuSched, tel) {
    const t = tel || {};
    const vTotal = Math.max(hw.vram_total_mib || 0, (hw.vram_used_mib || 0) + (hw.vram_free_mib || 0));
    const weights = hw.vram_weights_mib || 0;
    const experts = hw.vram_experts_mib || 0;
    const kv = hw.vram_kv_mib || 0;
    const otherUsed = Math.max(0, (hw.vram_used_mib || 0) - weights - experts - kv);
    const vFree = Math.max(0, hw.vram_free_mib || vTotal - (hw.vram_used_mib || 0));
    document.getElementById("hw-vram-summary").textContent =
      fmtInt(hw.vram_used_mib || 0) + " / " + fmtInt(vTotal) + " MiB";
    renderStacked("hw-vram-bar", "hw-vram-legend", vTotal, [
      { label: "Weights", val: weights, color: "#6c92be" },
      { label: "Experts", val: experts, color: "#e56b38" },
      { label: "KV Cache", val: kv, color: "#43b579" },
      { label: "CUDA & Other", val: otherUsed, color: "#d69c3a" },
      { label: "Free", val: vFree, color: "#26262f" },
    ]);

    const rTotal = hw.ram_total_mib || hw.cgroup_limit_mib || 0;
    const rPool = hw.ram_pool_mib || 0;
    const rArc = hw.zfs_arc_mib || 0;
    const rAvail = hw.ram_available_mib || 0;
    const rOther = Math.max(0, rTotal - rPool - rArc - rAvail);
    document.getElementById("hw-ram-summary").textContent =
      "used " + fmtInt(Math.max(0, rTotal - rAvail)) + " / " + fmtInt(rTotal) + " MiB";
    renderStacked("hw-ram-bar", "hw-ram-legend", rTotal, [
      { label: "Caldera Pool", val: rPool, color: "#e56b38" },
      { label: "ZFS ARC", val: rArc, color: "#6c92be" },
      { label: "System", val: rOther, color: "#d69c3a" },
      { label: "Available", val: rAvail, color: "#26262f" },
    ]);

    const vbSum = document.getElementById("hw-vram-broker-summary");
    if (vramBroker) {
      const totalSlabs = Number(vramBroker.total_physical_slabs || 0);
      const freeSlabs = Number(vramBroker.free_physical_slabs || 0);
      const transientSlabs = Number(vramBroker.transient_slabs || 0);
      const leasedSlabs = Math.max(0, totalSlabs - freeSlabs - transientSlabs);
      const slabMib = Number(vramBroker.slab_mib || 256);
      const slabDisp = (n) =>
        n + " slabs (" + fmtInt(n * slabMib) + " MiB)";
      if (vbSum) {
        vbSum.textContent =
          leasedSlabs + " / " + totalSlabs + " slabs (" + slabMib + " MiB/slab)";
      }
      renderStacked("hw-vram-broker-bar", "hw-vram-broker-legend", Math.max(1, totalSlabs), [
        { label: "Leased", val: leasedSlabs, display: slabDisp(leasedSlabs), color: "#6c92be" },
        { label: "Transient", val: transientSlabs, display: slabDisp(transientSlabs), color: "#d69c3a" },
        { label: "Free", val: freeSlabs, display: slabDisp(freeSlabs), color: "#26262f" },
      ]);
      renderDl("hw-vram-broker-stats", [
        ["Budget", fmtInt(vramBroker.budget_mib || 0) + " MiB"],
        ["Headroom", fmtInt(vramBroker.headroom_mib || 0) + " MiB"],
        ["Swaps", fmtInt(vramBroker.swap_count || 0)],
        ["Reclaims", fmtInt(vramBroker.reclaim_count || 0)],
      ]);
    } else if (vbSum) {
      vbSum.textContent = "unavailable";
      renderDl("hw-vram-broker-stats", []);
    }

    const hbSum = document.getElementById("hw-host-broker-summary");
    if (hostBroker) {
      const tiers = Array.isArray(hostBroker.tier_mib) ? hostBroker.tier_mib : [0, 0, 0, 0];
      const evicts = Array.isArray(hostBroker.evictions_by_tier)
        ? hostBroker.evictions_by_tier
        : [0, 0, 0, 0];
      const t0 = Number(tiers[0] || 0);
      const t1 = Number(tiers[1] || 0);
      const t2 = Number(tiers[2] || 0);
      const t3 = Number(tiers[3] || 0);
      const tracked = t0 + t1 + t2 + t3;
      const psiLabel =
        hostBroker.psi_some_avg10 != null ? fmt(hostBroker.psi_some_avg10, 2) + "%" : "--";
      const cgStr =
        hostBroker.cgroup_current_mib != null && hostBroker.cgroup_max_mib != null
          ? fmtInt(hostBroker.cgroup_current_mib) + " / " + fmtInt(hostBroker.cgroup_max_mib) + " MiB"
          : hostBroker.cgroup_max_mib != null
            ? "max " + fmtInt(hostBroker.cgroup_max_mib) + " MiB"
            : "unbounded";
      const vmmMapped = Number(t.host_vmm_mapped_mib || 0);
      const vmmTotal = Number(t.host_vmm_total_mib || 0);
      const fbReads = Number(t.disk_fallback_reads || 0);
      const fbMs = Number(t.disk_fallback_ms || 0);
      if (hbSum) {
        hbSum.textContent = "PSI " + psiLabel + " / cgroup " + cgStr;
      }
      renderStacked("hw-host-broker-bar", "hw-host-broker-legend", Math.max(1, tracked), [
        { label: "HostExpertVmm", val: t2, color: "#e56b38" },
        { label: "AccountedPinned", val: t3, color: "#6c92be" },
        { label: "PrefixRam", val: t0, color: "#43b579" },
        { label: "WarmRamStandby", val: t1, color: "#d69c3a" },
      ]);
      renderDl("hw-host-broker-stats", [
        ["HostVmm", fmtInt(vmmMapped) + " / " + fmtInt(vmmTotal) + " MiB"],
        ["Disk Fallback", fmtInt(fbReads) + " reads (" + fmt(fbMs, 1) + " ms)"],
        ["Cgroup", cgStr],
        ["MemAvailable", fmtInt(hostBroker.mem_available_mib || rAvail) + " MiB"],
        ["PSI some_avg10", psiLabel],
        ["Evictions T0..T3", evicts.join(" / ")],
        ["Last RAM Event", formatRamEvent(hostBroker.last_ram_event), "wide"],
      ]);
    } else if (hbSum) {
      hbSum.textContent = "unavailable";
      renderDl("hw-host-broker-stats", []);
    }

    const gsSum = document.getElementById("hw-sched-summary");
    if (gpuSched) {
      if (gsSum) {
        gsSum.textContent = fmtInt(gpuSched.total_quanta || 0) + " quanta";
      }
      renderDl("hw-sched-stats", [
        [
          "Queued I / A / B",
          (gpuSched.queued_interactive || 0) +
            " / " +
            (gpuSched.queued_aux || 0) +
            " / " +
            (gpuSched.queued_background || 0),
        ],
        ["RR Switches", fmtInt(gpuSched.round_robin_switches || 0)],
        ["Aux Promotions", fmtInt(gpuSched.aux_promotions || 0)],
        ["Total Quanta", fmtInt(gpuSched.total_quanta || 0)],
      ]);
    } else if (gsSum) {
      gsSum.textContent = "unavailable";
      renderDl("hw-sched-stats", []);
    }
  }

  function renderLogs() {
    const vp = document.getElementById("logs-viewport");
    if (!vp) return;
    const filtered = appState.logs.filter((entry) => {
      if (appState.logFilter === "warn" && entry.level !== "WARN" && entry.level !== "ERROR") {
        return false;
      }
      if (appState.logSearch) {
        const hay = (entry.target + " " + entry.message + " " + entry.level).toLowerCase();
        if (!hay.includes(appState.logSearch)) return false;
      }
      return true;
    });
    if (!filtered.length) {
      vp.innerHTML = '<div class="empty-state">No log entries</div>';
      return;
    }
    vp.innerHTML = filtered
      .map((l) => {
        const d = new Date(l.ts_ms || Date.now());
        const ts = d.toISOString().slice(11, 23);
        return (
          '<div class="log-line">' +
          '<span class="log-ts">' + ts + "</span>" +
          '<span class="log-lvl ' + esc(l.level) + '">' + esc(l.level) + "</span>" +
          '<span class="log-target">[' + esc(l.target) + "]</span>" +
          "<span>" + esc(l.message) + "</span>" +
          "</div>"
        );
      })
      .join("");
    if (appState.autoScrollLogs) {
      vp.scrollTop = vp.scrollHeight;
    }
  }

  function pushLog(entry) {
    appState.logs.push(entry);
    if (appState.logs.length > MAX_LOGS) appState.logs.shift();
    appState.dirtyLogs = true;
    scheduleFlush();
  }

  async function fetchState() {
    if (appState.fetchStateInFlight) {
      appState.fetchStateQueued = true;
      return;
    }
    appState.fetchStateInFlight = true;
    try {
      const resp = await fetch("/api/ui/state");
      if (!resp.ok) return;
      const snap = await resp.json();
      appState.monitorEnabled = snap.enabled !== false;
      if (Array.isArray(snap.sparkline_history) && snap.sparkline_history.length) {
        appState.decodeSeries = snap.sparkline_history.map((p) => Number(p.decode_tok_s || 0));
        appState.prefillSeries = snap.sparkline_history.map((p) => Number(p.prefill_tok_s || 0));
      }
      appState.activeReqs.clear();
      if (Array.isArray(snap.active_requests)) {
        snap.active_requests.forEach((r) => appState.activeReqs.set(r.id, r));
      }
      appState.dirtyActiveReqs.clear();
      if (Array.isArray(snap.recent_logs)) {
        appState.logs = snap.recent_logs.slice(-MAX_LOGS);
      }
      renderTelemetry(snap);
      renderActiveRequests();
      if (isConsoleTabActive("ctab-logs")) {
        appState.dirtyLogs = false;
        renderLogs();
      } else {
        appState.dirtyLogs = true;
      }
    } catch (_) {
    } finally {
      appState.fetchStateInFlight = false;
      if (appState.fetchStateQueued) {
        appState.fetchStateQueued = false;
        setTimeout(() => {
          fetchState();
        }, 250);
      }
    }
  }

  function connectSse() {
    if (appState.sse) {
      appState.sse.close();
      appState.sse = null;
    }
    setConn("connecting", "Connecting");
    const es = new EventSource("/api/ui/events");
    appState.sse = es;

    es.onopen = () => {
      setConn("connected", "Live");
    };

    es.onerror = () => {
      setConn("disconnected", "Reconnecting");
      es.close();
      if (!appState.reconnectTimer) {
        appState.reconnectTimer = setTimeout(() => {
          appState.reconnectTimer = null;
          fetchState();
          window.CalderaMonitor.refreshList();
          connectSse();
        }, 2000);
      }
    };

    const bind = (eventName, handler) => {
      es.addEventListener(eventName, (ev) => {
        try {
          handler(JSON.parse(ev.data));
        } catch (_) {}
      });
    };

    bind("telemetry", (data) => {
      renderTelemetry(data);
    });

    bind("request_start", (data) => {
      appState.activeReqs.set(data.id, {
        id: data.id,
        path: data.path,
        model: data.model,
        output: "",
        reasoning: "",
        tool_args: "",
        _stickBottom: true,
        win_tok_s: 0,
        output_tokens: 0,
        prefill_done: 0,
        prefill_total: 0,
        prefill_tok_s: 0,
      });
      renderActiveRequests();
      window.CalderaMonitor.handleSseEvent("request_start", data);
    });

    bind("request_delta", (data) => {
      const cur = appState.activeReqs.get(data.id);
      if (cur) {
        if (data.kind === "output" && data.text) cur.output = appendCappedPreview(cur.output, data.text);
        if (data.kind === "reasoning" && data.text) cur.reasoning = appendCappedPreview(cur.reasoning, data.text);
        if (data.kind === "tool_args" && data.text) cur.tool_args = appendCappedPreview(cur.tool_args, data.text);
        if (data.win_tok_s != null) cur.win_tok_s = Number(data.win_tok_s);
        if (data.output_tokens != null) cur.output_tokens = Number(data.output_tokens);
        appState.dirtyActiveReqs.add(data.id);
      }
      const aggDec =
        data.aggregate_tok_s != null ? Number(data.aggregate_tok_s) : sumActiveDecodeTokS();
      if (aggDec > 0) {
        appState.pendingDecodeVal = aggDec;
      }
      scheduleFlush();
      window.CalderaMonitor.handleSseEvent("request_delta", data);
    });

    bind("resync", () => {
      const now = Date.now();
      if (now - appState.lastResyncAt < RESYNC_MIN_INTERVAL_MS) return;
      appState.lastResyncAt = now;
      fetchState();
      if (!isConsoleActive()) {
        window.CalderaMonitor.refreshList();
      }
    });

    bind("prefill_progress", (data) => {
      const tokS = Number(data.tok_s || 0);
      const done = Number(data.done || 0);
      const total = Number(data.total || 0);
      const cur = appState.activeReqs.get(data.id);
      if (cur) {
        cur.prefill_done = done;
        cur.prefill_total = total;
        cur.prefill_tok_s = tokS;
        appState.dirtyActiveReqs.add(data.id);
      }
      const aggPre =
        data.aggregate_tok_s != null ? Number(data.aggregate_tok_s) : sumActivePrefillTokS() || tokS;
      appState.pendingPrefill = { aggPre, done, total };
      scheduleFlush();
      window.CalderaMonitor.handleSseEvent("prefill_progress", data);
    });

    bind("request_finish", (data) => {
      appState.activeReqs.delete(data.id);
      appState.dirtyActiveReqs.delete(data.id);
      renderActiveRequests();
      window.CalderaMonitor.handleSseEvent("request_finish", data);
    });

    bind("log", (data) => {
      pushLog(data);
    });

    bind("models_changed", (data) => {
      if (Array.isArray(data.models)) renderModels(data.models);
    });
  }

  function restoreActivePreviewScroll() {
    const host = document.getElementById("active-requests-list");
    if (!host) return;
    host.querySelectorAll(".active-req-card").forEach((card) => {
      const id = card.getAttribute("data-req-id");
      const r = id ? appState.activeReqs.get(id) : null;
      const pre = card.querySelector(".active-req-preview");
      if (pre && pre.clientHeight > 0 && (!r || r._stickBottom !== false)) {
        pre.scrollTop = pre.scrollHeight;
      }
    });
  }

  function wireUi() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const view = btn.getAttribute("data-view");
        document.querySelectorAll(".nav-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
        const target = document.getElementById("view-" + view);
        if (target) target.classList.add("active");
        if (view === "requests") {
          window.CalderaMonitor.refreshList();
        } else if (view === "console") {
          flushPendingUi();
          restoreActivePreviewScroll();
        }
      });
    });

    document.querySelectorAll("[data-console-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.getAttribute("data-console-tab");
        document.querySelectorAll("[data-console-tab]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        document.querySelectorAll(".ctab-pane").forEach((p) => p.classList.remove("active"));
        const target = document.getElementById("ctab-" + tab);
        if (target) target.classList.add("active");
        if (tab === "active") {
          flushPendingUi();
          restoreActivePreviewScroll();
        } else if (tab === "logs") {
          appState.dirtyLogs = false;
          renderLogs();
        } else if (appState.lastTelemetry) {
          const d = appState.lastTelemetry;
          if (tab === "slots" && Array.isArray(d.slots)) renderSlots(d.slots);
          if (tab === "stats" && d.stats) renderStats(d.stats);
          if (tab === "hardware") {
            renderHardware(
              d.hardware || {},
              d.vram_broker || null,
              d.host_memory_broker || null,
              d.gpu_scheduler || null,
              d.telemetry || {}
            );
          }
        }
      });
    });

    wireModelActions();

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        if (appState.lastTelemetry) renderTelemetry(appState.lastTelemetry, true);
        flushPendingUi();
        if (isConsoleTabActive("ctab-active")) {
          restoreActivePreviewScroll();
        }
      }
    });

    document.querySelectorAll("[data-log-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-log-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        appState.logFilter = btn.getAttribute("data-log-filter") || "all";
        renderLogs();
      });
    });

    const logSearch = document.getElementById("log-search");
    if (logSearch) {
      logSearch.addEventListener("input", () => {
        appState.logSearch = logSearch.value.trim().toLowerCase();
        renderLogs();
      });
    }

    const vp = document.getElementById("logs-viewport");
    if (vp) {
      vp.addEventListener("scroll", () => {
        appState.autoScrollLogs = vp.scrollTop + vp.clientHeight >= vp.scrollHeight - 24;
      });
    }

    const jumpBtn = document.getElementById("logs-jump-btn");
    if (jumpBtn && vp) {
      jumpBtn.addEventListener("click", () => {
        appState.autoScrollLogs = true;
        vp.scrollTop = vp.scrollHeight;
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireUi();
    window.CalderaMonitor.init();
    fetchState().finally(() => {
      connectSse();
    });
    window.CalderaMonitor.refreshList();
  });
})();
