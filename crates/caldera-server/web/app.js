(function () {
  const MAX_SPARK = 60;
  const MAX_LOGS = 500;

  const appState = {
    decodeSeries: [],
    prefillSeries: [],
    activeReqs: new Map(),
    logs: [],
    logFilter: "all",
    logSearch: "",
    autoScrollLogs: true,
    sse: null,
    reconnectTimer: null,
  };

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

  function fmtUptime(secs) {
    const s = Math.max(0, Math.floor(secs || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return h + "h " + m + "m";
    if (m > 0) return m + "m " + r + "s";
    return r + "s";
  }

  function setConn(status, text) {
    const badge = document.getElementById("conn-badge");
    const label = document.getElementById("conn-text");
    if (badge) badge.className = "conn-badge " + status;
    if (label) label.textContent = text;
  }

  function renderSparkline(svgId, values, color, height) {
    const svg = document.getElementById(svgId);
    if (!svg) return;
    const w = 320;
    const h = height || 72;
    const pad = 4;
    const pts = values.length > 0 ? values : [0, 0];
    const maxV = Math.max(1, ...pts);
    const step = pts.length > 1 ? w / (pts.length - 1) : w;
    const coords = pts.map((v, i) => {
      const x = +(i * step).toFixed(1);
      const y = +(h - pad - (Math.max(0, v) / maxV) * (h - pad * 2)).toFixed(1);
      return [x, y];
    });
    const linePath = coords.map((c, i) => (i === 0 ? "M" : "L") + c[0] + " " + c[1]).join(" ");
    const areaPath =
      linePath +
      " L" +
      coords[coords.length - 1][0] +
      " " +
      h +
      " L" +
      coords[0][0] +
      " " +
      h +
      " Z";
    const gradId = svgId + "-grad";
    svg.innerHTML =
      '<defs><linearGradient id="' +
      gradId +
      '" x1="0" y1="0" x2="0" y2="1">' +
      '<stop offset="0%" stop-color="' +
      color +
      '" stop-opacity="0.35"/>' +
      '<stop offset="100%" stop-color="' +
      color +
      '" stop-opacity="0.02"/>' +
      "</linearGradient></defs>" +
      '<line x1="0" y1="' +
      (h * 0.5).toFixed(1) +
      '" x2="' +
      w +
      '" y2="' +
      (h * 0.5).toFixed(1) +
      '" stroke="#263147" stroke-dasharray="3 3" stroke-width="1"/>' +
      '<path d="' +
      areaPath +
      '" fill="url(#' +
      gradId +
      ')"/>' +
      '<path d="' +
      linePath +
      '" fill="none" stroke="' +
      color +
      '" stroke-width="2" stroke-linejoin="round"/>' +
      '<text x="' +
      (w - 4) +
      '" y="12" text-anchor="end" fill="#64748b" font-size="9" font-family="monospace">max ' +
      fmt(maxV, 1) +
      "</text>";
  }

  function pushSeries(arr, val) {
    arr.push(Number(val) || 0);
    if (arr.length > MAX_SPARK) arr.shift();
  }

  function renderTelemetry(data) {
    const tel = data.telemetry || {};
    const dec = Number(data.decode_tok_s || 0);
    const avgDec = Number(data.avg_decode_tok_s || dec);
    const pre = Number(data.prefill_tok_s || 0);
    const preDone = Number(data.prefill_done || 0);
    const preTotal = Number(data.prefill_total || 0);
    const pct = preTotal > 0 ? Math.min(100, (preDone / preTotal) * 100) : 0;

    pushSeries(appState.decodeSeries, dec);
    pushSeries(appState.prefillSeries, pre);

    document.getElementById("decode-val").textContent = fmt(dec, 1);
    document.getElementById("decode-sub").textContent =
      "win " + fmt(dec, 1) + " / avg " + fmt(avgDec, 1) + " tok/s";
    renderSparkline("spark-decode", appState.decodeSeries, "#38bdf8", 72);

    document.getElementById("prefill-val").textContent = fmt(pre, 1);
    document.getElementById("prefill-progress-label").textContent = preDone + " / " + preTotal + " tok";
    document.getElementById("prefill-progress-bar").style.width = pct.toFixed(1) + "%";
    renderSparkline("spark-prefill", appState.prefillSeries, "#a78bfa", 56);

    const hit = Number(tel.expert_hit_pct || 0);
    document.getElementById("expert-hit-val").textContent = fmt(hit, 1);
    document.getElementById("expert-hit-bar").style.width = Math.min(100, Math.max(0, hit)).toFixed(1) + "%";
    const fbReads = Number(tel.disk_fallback_reads || 0);
    const fbMs = Number(tel.disk_fallback_ms || 0);
    document.getElementById("expert-sub").textContent =
      fbReads > 0
        ? "disk fb: " + fbReads + " (" + fmt(fbMs, 1) + " ms) | loop: " + (tel.loop_breaker_events || 0)
        : "loop breaker: " + (tel.loop_breaker_events || 0);

    const activeCount = Math.max(Number(tel.active_requests || 0), appState.activeReqs.size);
    document.getElementById("hero-active-reqs").textContent = String(activeCount);
    document.getElementById("hero-vram-used").textContent = (tel.vram_used_mib || 0) + " MiB";
    document.getElementById("hero-ram-pool").textContent = (tel.ram_pool_mib || 0) + " MiB";

    document.getElementById("top-active-model").textContent =
      "Model: " + (tel.active_model || "idle");
    if (data.uptime_s != null) {
      document.getElementById("top-uptime").textContent = "Up: " + fmtUptime(data.uptime_s);
    }

    if (Array.isArray(data.models)) renderModels(data.models);
    if (Array.isArray(data.slots)) renderSlots(data.slots);
    if (data.hardware || data.vram_broker || data.host_memory_broker || data.gpu_scheduler || data.telemetry) {
      renderHardware(
        data.hardware || {},
        data.vram_broker || null,
        data.host_memory_broker || null,
        data.gpu_scheduler || null,
        tel
      );
    }
    if (data.stats) renderStats(data.stats);
  }

  function renderModels(models) {
    const bar = document.getElementById("models-bar");
    const meta = document.getElementById("models-meta");
    if (!bar) return;
    if (meta) meta.textContent = models.length + " configured";
    if (!models.length) {
      bar.innerHTML = '<div class="empty-state">No models registered</div>';
      return;
    }
    bar.innerHTML = models
      .map((m) => {
        const res = m.residency || "Cold";
        const hostRam = m.host_ram_mib != null ? m.host_ram_mib : m.ram_mib || 0;
        const transitioning = res === "Loading" || res === "Demoting" || res === "Promoting";
        const cardCls =
          res === "CoResidentVram" || m.active
            ? " is-active"
            : res === "WarmRam"
              ? " is-warm"
              : "";
        const loadDisabled = transitioning || res === "CoResidentVram" ? " disabled" : "";
        const demoteDisabled = transitioning || res !== "CoResidentVram" ? " disabled" : "";
        const unloadDisabled = transitioning || res === "Cold" ? " disabled" : "";
        return (
          '<div class="model-card' +
          cardCls +
          '">' +
          '<div class="model-top">' +
          '<span class="model-id" title="' +
          esc(m.id) +
          '">' +
          esc(m.id) +
          "</span>" +
          '<span class="res-badge ' +
          esc(res) +
          '">' +
          esc(res) +
          "</span>" +
          "</div>" +
          '<div class="model-metrics">' +
          "<span>VRAM " +
          (m.vram_mib || 0) +
          " MiB</span>" +
          "<span>Host RAM " +
          hostRam +
          " MiB</span>" +
          (m.ctx_size ? "<span>ctx " + m.ctx_size + "</span>" : "") +
          (m.kv_dtype ? "<span>kv " + esc(m.kv_dtype) + "</span>" : "") +
          "<span>reqs " +
          (m.active_requests || 0) +
          "</span>" +
          "</div>" +
          '<div class="model-actions">' +
          '<button class="btn btn-sm" data-model-load="' +
          esc(m.id) +
          '"' +
          loadDisabled +
          ">Load</button>" +
          '<button class="btn btn-sm btn-warn-ghost" data-model-demote="' +
          esc(m.id) +
          '"' +
          demoteDisabled +
          ">Demote</button>" +
          '<button class="btn btn-sm btn-danger-ghost" data-model-unload="' +
          esc(m.id) +
          '"' +
          unloadDisabled +
          ">Unload</button>" +
          "</div>" +
          "</div>"
        );
      })
      .join("");

    bar.querySelectorAll("[data-model-load]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-model-load");
        btn.disabled = true;
        try {
          await fetch("/api/ui/models/" + encodeURIComponent(id) + "/load", { method: "POST" });
        } finally {
          btn.disabled = false;
          fetchState();
        }
      });
    });

    bar.querySelectorAll("[data-model-demote]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-model-demote");
        btn.disabled = true;
        try {
          await fetch("/api/ui/models/" + encodeURIComponent(id) + "/demote", { method: "POST" });
        } finally {
          btn.disabled = false;
          fetchState();
        }
      });
    });

    bar.querySelectorAll("[data-model-unload]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-model-unload");
        btn.disabled = true;
        try {
          await fetch("/api/ui/models/" + encodeURIComponent(id) + "/unload", { method: "POST" });
        } finally {
          btn.disabled = false;
          fetchState();
        }
      });
    });
  }

  function renderActiveRequests() {
    const host = document.getElementById("active-requests-list");
    const tabCnt = document.getElementById("tab-active-count");
    if (tabCnt) tabCnt.textContent = String(appState.activeReqs.size);
    if (!host) return;
    if (appState.activeReqs.size === 0) {
      host.innerHTML = '<div class="empty-state">No active requests</div>';
      return;
    }
    const items = Array.from(appState.activeReqs.values());
    host.innerHTML = items
      .map((r) => {
        const preview = (r.reasoning ? "[thinking] " + r.reasoning + "\n" : "") + (r.output || "");
        return (
          '<div class="active-req-card">' +
          '<div class="active-req-head">' +
          '<div><code class="req-id-code">' +
          esc(r.id) +
          '</code> <span class="meta-chip">' +
          esc(r.model || "--") +
          '</span> <span class="meta-chip">' +
          esc(r.path || "") +
          "</span></div>" +
          '<div><span class="meta-chip">' +
          fmt(r.win_tok_s || 0, 1) +
          " tok/s | " +
          (r.output_tokens || 0) +
          " tok</span> " +
          '<button class="btn btn-sm" data-open-req="' +
          esc(r.id) +
          '">Inspect</button> ' +
          '<button class="btn btn-sm btn-danger" data-cancel-req="' +
          esc(r.id) +
          '">Cancel</button></div>' +
          "</div>" +
          '<pre class="active-req-preview">' +
          esc(preview.slice(-600) || "Waiting for first token...") +
          "</pre>" +
          "</div>"
        );
      })
      .join("");

    host.querySelectorAll("[data-cancel-req]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-cancel-req");
        if (id) window.CalderaMonitor.cancelRequest(id);
      });
    });

    host.querySelectorAll("[data-open-req]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-open-req");
        if (id) window.CalderaMonitor.openRequest(id);
      });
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
      ["Total Requests", String(stats.total_requests || 0)],
      ["Active", String(stats.active_requests || 0)],
      ["Errors", String(stats.error_requests || 0)],
      ["Cancelled", String(stats.cancelled_requests || 0)],
      ["Prompt Tokens", String(stats.total_prompt_tokens || 0)],
      ["Cached Tokens", String(stats.total_cached_tokens || 0)],
      ["Prefix Cache Hit", fmt(cachePct, 1) + "%"],
      ["Output Tokens", String(stats.total_completion_tokens || 0)],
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
      body.innerHTML = '<tr><td colspan="8" class="empty-state">No slot telemetry reported</td></tr>';
      return;
    }
    body.innerHTML = slots
      .map(
        (s) =>
          "<tr>" +
          "<td>" +
          esc(s.id) +
          "</td>" +
          "<td>" +
          esc(s.state) +
          "</td>" +
          "<td>" +
          esc(s.request_id || "--") +
          "</td>" +
          "<td>" +
          esc(s.model || "--") +
          "</td>" +
          "<td>" +
          (s.prompt_tokens || 0) +
          "</td>" +
          "<td>" +
          (s.cached_tokens || 0) +
          "</td>" +
          "<td>" +
          (s.generated_tokens || 0) +
          "</td>" +
          "<td>" +
          (s.ctx_size || "--") +
          "</td>" +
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
      .map(
        (s) =>
          '<div class="stack-seg" style="width:' +
          ((s.val / denom) * 100).toFixed(2) +
          "%;background:" +
          s.color +
          '" title="' +
          esc(s.label + ": " + s.val + " MiB") +
          '"></div>'
      )
      .join("");
    legend.innerHTML = segments
      .map(
        (s) =>
          '<span class="legend-item"><span class="legend-dot" style="background:' +
          s.color +
          '"></span>' +
          esc(s.label) +
          ": " +
          s.val +
          " MiB</span>"
      )
      .join("");
  }

  function renderKvGrid(id, rows) {
    const el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = rows
      .map(
        (r) =>
          '<div class="hw-kv' +
          (r[2] ? " " + r[2] : "") +
          '"><span class="hw-kv-label">' +
          esc(r[0]) +
          '</span><span class="hw-kv-val">' +
          esc(r[1]) +
          "</span></div>"
      )
      .join("");
  }

  function formatRamEvent(ev) {
    if (!ev) return "none";
    const mib = (Number(ev.bytes || 0) / (1024 * 1024));
    const mibStr = mib >= 1 ? Math.round(mib) + " MiB" : fmt(mib, 2) + " MiB";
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
      (hw.vram_used_mib || 0) + " / " + vTotal + " MiB";
    renderStacked("hw-vram-bar", "hw-vram-legend", vTotal, [
      { label: "Weights", val: weights, color: "#38bdf8" },
      { label: "Experts", val: experts, color: "#a78bfa" },
      { label: "KV Cache", val: kv, color: "#34d399" },
      { label: "Runtime", val: otherUsed, color: "#fbbf24" },
      { label: "Free", val: vFree, color: "#1f293d" },
    ]);

    const rCap = hw.cgroup_limit_mib || hw.ram_total_mib || 0;
    const rPool = hw.ram_pool_mib || 0;
    const rArc = hw.zfs_arc_mib || 0;
    const rAvail = hw.ram_available_mib || 0;
    const rOther = Math.max(0, rCap - rPool - rArc - rAvail);
    document.getElementById("hw-ram-summary").textContent =
      "pool " +
      rPool +
      " MiB | avail " +
      rAvail +
      " MiB" +
      (hw.cgroup_limit_mib ? " | cgroup " + hw.cgroup_limit_mib + " MiB" : " / " + rCap + " MiB");
    renderStacked("hw-ram-bar", "hw-ram-legend", rCap, [
      { label: "Expert Pool", val: rPool, color: "#38bdf8" },
      { label: "ZFS ARC", val: rArc, color: "#a78bfa" },
      { label: "System", val: rOther, color: "#fbbf24" },
      { label: "Available", val: rAvail, color: "#1f293d" },
    ]);
    const vmmMapped = Number(t.host_vmm_mapped_mib || 0);
    const vmmTotal = Number(t.host_vmm_total_mib || 0);
    const fbReads = Number(t.disk_fallback_reads || 0);
    const fbMs = Number(t.disk_fallback_ms || 0);
    renderKvGrid("hw-ram-stats", [
      ["HostVmm", vmmMapped + " / " + vmmTotal + " MiB"],
      ["Disk Fallback", fbReads + " reads / " + fmt(fbMs, 1) + " ms"],
      ["Last RAM Event", formatRamEvent(hostBroker ? hostBroker.last_ram_event : null), "hw-kv-wide"],
    ]);

    const vbSum = document.getElementById("hw-vram-broker-summary");
    if (vramBroker) {
      const totalSlabs = Number(vramBroker.total_physical_slabs || 0);
      const freeSlabs = Number(vramBroker.free_physical_slabs || 0);
      const transientSlabs = Number(vramBroker.transient_slabs || 0);
      const leasedSlabs = Math.max(0, totalSlabs - freeSlabs - transientSlabs);
      if (vbSum) {
        vbSum.textContent =
          "free " +
          freeSlabs +
          " / total " +
          totalSlabs +
          " slabs | budget " +
          (vramBroker.budget_mib || 0) +
          " MiB";
      }
      renderStacked("hw-vram-broker-bar", "hw-vram-broker-legend", Math.max(1, totalSlabs), [
        { label: "Leased", val: leasedSlabs, color: "#38bdf8" },
        { label: "Transient", val: transientSlabs, color: "#fbbf24" },
        { label: "Free", val: freeSlabs, color: "#1f293d" },
      ]);
      renderKvGrid("hw-vram-broker-stats", [
        ["Budget", (vramBroker.budget_mib || 0) + " MiB"],
        ["Headroom", (vramBroker.headroom_mib || 0) + " MiB"],
        ["Free / Total", freeSlabs + " / " + totalSlabs],
        ["Transient", String(transientSlabs)],
        ["Swaps", String(vramBroker.swap_count || 0)],
        ["Reclaims", String(vramBroker.reclaim_count || 0)],
      ]);
    } else if (vbSum) {
      vbSum.textContent = "unavailable";
      renderKvGrid("hw-vram-broker-stats", []);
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
      const cgMax =
        hostBroker.cgroup_max_mib != null ? hostBroker.cgroup_max_mib + " MiB" : "unbounded";
      const cgCur =
        hostBroker.cgroup_current_mib != null ? hostBroker.cgroup_current_mib + " MiB" : "--";
      if (hbSum) {
        hbSum.textContent =
          "PSI some_avg10 " + psiLabel + " | MemoryMax " + cgMax;
      }
      renderStacked("hw-host-broker-bar", "hw-host-broker-legend", Math.max(1, tracked), [
        { label: "PrefixRam", val: t0, color: "#34d399" },
        { label: "WarmRamStandby", val: t1, color: "#fbbf24" },
        { label: "HostExpertVmm", val: t2, color: "#38bdf8" },
        { label: "AccountedPinned", val: t3, color: "#a78bfa" },
      ]);
      renderKvGrid("hw-host-broker-stats", [
        ["PrefixRam", t0 + " MiB (ev " + (evicts[0] || 0) + ")"],
        ["WarmRamStandby", t1 + " MiB (ev " + (evicts[1] || 0) + ")"],
        ["HostExpertVmm", t2 + " MiB (ev " + (evicts[2] || 0) + ")"],
        ["AccountedPinned", t3 + " MiB (ev " + (evicts[3] || 0) + ")"],
        ["MemAvailable", (hostBroker.mem_available_mib || 0) + " MiB"],
        ["Cgroup Current", cgCur],
        ["Cgroup Max", cgMax],
        ["PSI some_avg10", psiLabel],
        ["Last RAM Event", formatRamEvent(hostBroker.last_ram_event), "hw-kv-wide"],
      ]);
    } else if (hbSum) {
      hbSum.textContent = "unavailable";
      renderKvGrid("hw-host-broker-stats", []);
    }

    const gsSum = document.getElementById("hw-sched-summary");
    if (gpuSched) {
      if (gsSum) {
        gsSum.textContent =
          "quanta " +
          (gpuSched.total_quanta || 0) +
          " | switches " +
          (gpuSched.round_robin_switches || 0) +
          " | aux promo " +
          (gpuSched.aux_promotions || 0);
      }
      renderKvGrid("hw-sched-stats", [
        ["Queued Interactive", String(gpuSched.queued_interactive || 0)],
        ["Queued Aux", String(gpuSched.queued_aux || 0)],
        ["Queued Background", String(gpuSched.queued_background || 0)],
        ["Total Quanta", String(gpuSched.total_quanta || 0)],
        ["RR Switches", String(gpuSched.round_robin_switches || 0)],
        ["Aux Promotions", String(gpuSched.aux_promotions || 0)],
      ]);
    } else if (gsSum) {
      gsSum.textContent = "unavailable";
      renderKvGrid("hw-sched-stats", []);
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
          '<span class="log-ts">' +
          ts +
          "</span>" +
          '<span class="log-lvl ' +
          esc(l.level) +
          '">' +
          esc(l.level) +
          "</span>" +
          '<span class="log-target">[' +
          esc(l.target) +
          "]</span>" +
          "<span>" +
          esc(l.message) +
          "</span>" +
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
    renderLogs();
  }

  async function fetchState() {
    try {
      const resp = await fetch("/api/ui/state");
      if (!resp.ok) return;
      const snap = await resp.json();
      if (Array.isArray(snap.sparkline_history) && snap.sparkline_history.length) {
        appState.decodeSeries = snap.sparkline_history.map((p) => Number(p.decode_tok_s || 0));
        appState.prefillSeries = snap.sparkline_history.map((p) => Number(p.prefill_tok_s || 0));
      }
      appState.activeReqs.clear();
      if (Array.isArray(snap.active_requests)) {
        snap.active_requests.forEach((r) => appState.activeReqs.set(r.id, r));
      }
      if (Array.isArray(snap.recent_logs)) {
        appState.logs = snap.recent_logs.slice(-MAX_LOGS);
      }
      renderTelemetry(snap);
      renderActiveRequests();
      renderLogs();
    } catch (_) {}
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
        win_tok_s: 0,
        output_tokens: 0,
      });
      renderActiveRequests();
      window.CalderaMonitor.handleSseEvent("request_start", data);
    });

    bind("request_delta", (data) => {
      const cur = appState.activeReqs.get(data.id);
      if (cur) {
        if (data.kind === "output" && data.text) cur.output += data.text;
        if (data.kind === "reasoning" && data.text) cur.reasoning += data.text;
        cur.win_tok_s = data.win_tok_s || cur.win_tok_s;
        cur.output_tokens = data.output_tokens || cur.output_tokens;
        renderActiveRequests();
      }
      window.CalderaMonitor.handleSseEvent("request_delta", data);
    });

    bind("prefill_progress", (data) => {
      document.getElementById("prefill-val").textContent = fmt(data.tok_s || 0, 1);
      document.getElementById("prefill-progress-label").textContent =
        (data.done || 0) + " / " + (data.total || 0) + " tok";
      const pct = data.total > 0 ? Math.min(100, (data.done / data.total) * 100) : 0;
      document.getElementById("prefill-progress-bar").style.width = pct.toFixed(1) + "%";
      window.CalderaMonitor.handleSseEvent("prefill_progress", data);
    });

    bind("request_finish", (data) => {
      appState.activeReqs.delete(data.id);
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
      });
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
    fetchState();
    window.CalderaMonitor.refreshList();
    connectSse();
  });
})();
