(function () {
  const FLUSH_MS = 120;

  const state = {
    summaries: [],
    selectedId: null,
    selectedRecord: null,
    filter: "all",
    search: "",
    activeTab: "output",
    dirtyList: false,
    dirtyDetail: false,
    flushTimer: null,
    flushRaf: 0,
    refreshInFlight: false,
  };

  const els = {};

  function isRequestsViewActive() {
    const view = document.getElementById("view-requests");
    return !!(view && view.classList.contains("active"));
  }

  function scheduleFlush() {
    if (document.hidden || !isRequestsViewActive()) return;
    if (state.flushTimer || state.flushRaf) return;
    state.flushTimer = setTimeout(() => {
      state.flushTimer = null;
      state.flushRaf = requestAnimationFrame(() => {
        state.flushRaf = 0;
        flushPending();
      });
    }, FLUSH_MS);
  }

  function flushPending() {
    if (document.hidden || !isRequestsViewActive()) return;
    if (state.dirtyList) {
      state.dirtyList = false;
      renderList();
    }
    if (state.dirtyDetail) {
      state.dirtyDetail = false;
      renderDetail();
    }
  }

  function appendCappedText(cur, delta) {
    const next = cur + delta;
    const cap = 163840;
    if (next.length <= cap) return next;
    const cut = next.indexOf("\n", next.length - 131072);
    return cut >= 0 && cut < next.length - 1 ? next.slice(cut + 1) : next.slice(-131072);
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, digits) {
    if (v == null || Number.isNaN(Number(v))) return "--";
    return Number(v).toFixed(digits);
  }

  function fmtInt(v) {
    return Math.round(Number(v) || 0).toLocaleString("en-US");
  }

  function init() {
    els.search = document.getElementById("req-search");
    els.listMeta = document.getElementById("req-list-meta");
    els.list = document.getElementById("req-list");
    els.clearBtn = document.getElementById("req-clear-btn");
    els.detStatus = document.getElementById("det-status");
    els.detId = document.getElementById("det-id");
    els.detModel = document.getElementById("det-model");
    els.detRoute = document.getElementById("det-route");
    els.detCancel = document.getElementById("det-cancel-btn");
    els.detCopy = document.getElementById("det-copy-btn");
    els.detPane = document.getElementById("det-pane");
    els.detTimings = document.getElementById("det-timings-body");
    els.navCount = document.getElementById("nav-req-count");

    if (els.list) {
      els.list.addEventListener("click", (ev) => {
        const row = ev.target && ev.target.closest ? ev.target.closest("[data-rid]") : null;
        if (!row) return;
        const id = row.getAttribute("data-rid");
        if (id) loadDetail(id);
      });
    }

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && isRequestsViewActive()) {
        flushPending();
      }
    });

    if (els.search) {
      els.search.addEventListener("input", () => {
        state.search = els.search.value.trim().toLowerCase();
        renderList();
      });
    }

    document.querySelectorAll("[data-req-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-req-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.filter = btn.getAttribute("data-req-filter") || "all";
        renderList();
      });
    });

    document.querySelectorAll("[data-req-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-req-tab]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeTab = btn.getAttribute("data-req-tab") || "output";
        renderDetailPane();
      });
    });

    if (els.clearBtn) {
      els.clearBtn.addEventListener("click", async () => {
        await fetch("/api/ui/requests/clear", { method: "POST" });
        await refreshList();
      });
    }

    if (els.detCancel) {
      els.detCancel.addEventListener("click", async () => {
        if (!state.selectedId) return;
        await cancelRequest(state.selectedId);
      });
    }

    if (els.detCopy) {
      els.detCopy.addEventListener("click", async () => {
        const text = getActiveTabText();
        try {
          await navigator.clipboard.writeText(text);
          els.detCopy.textContent = "Copied";
          setTimeout(() => {
            els.detCopy.textContent = "Copy";
          }, 1200);
        } catch (_) {
          els.detCopy.textContent = "Failed";
          setTimeout(() => {
            els.detCopy.textContent = "Copy";
          }, 1200);
        }
      });
    }
  }

  async function cancelRequest(id) {
    try {
      await fetch("/api/ui/requests/" + encodeURIComponent(id) + "/cancel", {
        method: "POST",
      });
    } catch (_) {}
  }

  async function refreshList() {
    if (state.refreshInFlight) return;
    state.refreshInFlight = true;
    try {
      const resp = await fetch("/api/ui/requests");
      if (!resp.ok) return;
      const data = await resp.json();
      state.summaries = Array.isArray(data.requests) ? data.requests : [];
      if (els.navCount) els.navCount.textContent = String(state.summaries.length);
      if (isRequestsViewActive()) {
        state.dirtyList = false;
        renderList();
      } else {
        state.dirtyList = true;
      }
      if (state.selectedId) {
        const stillExists = state.summaries.some((r) => r.id === state.selectedId);
        if (stillExists) {
          if (isRequestsViewActive()) {
            await loadDetail(state.selectedId);
          } else {
            state.dirtyDetail = true;
          }
        } else {
          state.selectedId = null;
          state.selectedRecord = null;
          if (isRequestsViewActive()) renderDetail();
        }
      }
    } catch (_) {
    } finally {
      state.refreshInFlight = false;
    }
  }

  async function loadDetail(id) {
    state.selectedId = id;
    renderList();
    try {
      const resp = await fetch("/api/ui/requests/" + encodeURIComponent(id));
      if (!resp.ok) return;
      state.selectedRecord = await resp.json();
      renderDetail();
    } catch (_) {}
  }

  function filteredSummaries() {
    return state.summaries.filter((r) => {
      if (state.filter === "active" && r.status !== "active") return false;
      if (state.filter === "errors" && r.status !== "error") return false;
      if (state.search) {
        const hay = ((r.id || "") + " " + (r.path || "") + " " + (r.model || "")).toLowerCase();
        if (!hay.includes(state.search)) return false;
      }
      return true;
    });
  }

  function renderList() {
    if (!els.list) return;
    const rows = filteredSummaries();
    if (els.listMeta) {
      els.listMeta.textContent = rows.length + " / " + state.summaries.length + " requests";
    }
    if (rows.length === 0) {
      els.list.innerHTML = '<div class="empty-state">No matching requests</div>';
      return;
    }
    els.list.innerHTML = rows
      .map((r) => {
        const sel = r.id === state.selectedId ? " selected" : "";
        const tokRate = r.status === "active" ? r.win_tok_s || r.decode_tok_s : r.decode_tok_s;
        return (
          '<div class="req-row' + sel + '" data-rid="' + esc(r.id) + '">' +
          '<div class="req-row-top">' +
          '<span class="req-row-id">' + esc(r.id) + "</span>" +
          '<span class="status-tag ' + esc(r.status) + '">' + esc(r.status) + "</span>" +
          "</div>" +
          '<div class="req-row-bot">' +
          '<span class="req-row-sub">' + esc(r.method + " " + r.path) + "</span>" +
          '<span class="req-row-sub">' + esc(r.model || "--") + "</span>" +
          "</div>" +
          '<div class="req-row-bot">' +
          '<span class="req-row-sub">' +
          fmtNum(tokRate, 1) + " tok/s / " +
          fmtInt(r.prompt_tokens || 0) + " in / " +
          fmtInt(r.completion_tokens || 0) + " out" +
          "</span>" +
          '<span class="req-row-sub">' + fmtInt(r.duration_ms || 0) + " ms</span>" +
          "</div>" +
          "</div>"
        );
      })
      .join("");
  }

  function getActiveTabText() {
    const rec = state.selectedRecord;
    if (!rec) return "";
    switch (state.activeTab) {
      case "output":
        return rec.output || "";
      case "reasoning":
        return rec.reasoning || "";
      case "tool_calls":
        return rec.tool_calls && rec.tool_calls.length
          ? JSON.stringify(rec.tool_calls, null, 2)
          : "";
      case "offered_tools":
        return rec.offered_tools && rec.offered_tools.length
          ? JSON.stringify(rec.offered_tools, null, 2)
          : "";
      case "input":
        return rec.input != null ? JSON.stringify(rec.input, null, 2) : "";
      case "raw_response":
        return rec.raw_response || "";
      default:
        return "";
    }
  }

  function renderDetailPane() {
    if (!els.detPane) return;
    if (!state.selectedRecord) {
      els.detPane.textContent = "No request selected.";
      return;
    }
    const text = getActiveTabText();
    els.detPane.textContent = text || "(empty)";
  }

  function renderDetail() {
    const rec = state.selectedRecord;
    if (!rec) {
      if (els.detStatus) {
        els.detStatus.textContent = "--";
        els.detStatus.className = "status-tag";
      }
      if (els.detId) els.detId.textContent = "Select a request";
      if (els.detModel) els.detModel.textContent = "--";
      if (els.detRoute) els.detRoute.textContent = "--";
      if (els.detCancel) els.detCancel.hidden = true;
      if (els.detTimings) els.detTimings.innerHTML = "";
      renderDetailPane();
      return;
    }

    if (els.detStatus) {
      els.detStatus.textContent = rec.status;
      els.detStatus.className = "status-tag " + rec.status;
    }
    if (els.detId) els.detId.textContent = rec.id;
    if (els.detModel) els.detModel.textContent = rec.model || "--";
    if (els.detRoute) els.detRoute.textContent = rec.method + " " + rec.path + " (" + rec.http_status + ")";
    if (els.detCancel) els.detCancel.hidden = rec.status !== "active";

    const t = rec.timings || {};
    const prefillLabel =
      t.prefill_tok_s > 0
        ? fmtNum(t.prefill_tok_s, 1) + " tok/s"
        : t.cached_tok > 0
          ? "cached"
          : "--";
    const rows = [
      ["ttft_ms", fmtNum(t.ttft_ms, 1)],
      ["prefill", prefillLabel],
      ["prefill_new", fmtInt(t.prefill_total || 0)],
      ["cached_tok", fmtInt(t.cached_tok || 0)],
      ["prompt_tok", fmtInt(t.prompt_tokens || 0)],
      ["output_tok", fmtInt(t.completion_tokens || 0)],
      ["decode_tok_s", fmtNum(t.decode_tok_s, 1)],
      ["win_tok_s", fmtNum(t.win_tok_s, 1)],
      ["expert_hit", fmtNum(t.expert_hit_pct, 1) + "%"],
      ["mtp_acc", fmtNum(t.mtp_acc, 2)],
      ["batch", String(t.batch || 1)],
      ["duration_ms", fmtNum(rec.duration_ms, 1)],
      ["finish_reason", t.finish_reason || "--"],
      ["error", t.error || "--"],
    ];
    if (els.detTimings) {
      els.detTimings.innerHTML = rows
        .map((r) => "<tr><td>" + esc(r[0]) + "</td><td>" + esc(r[1]) + "</td></tr>")
        .join("");
    }
    renderDetailPane();
  }

  function handleSseEvent(kind, payload) {
    if (kind === "request_start") {
      const summary = {
        id: payload.id,
        method: payload.method,
        path: payload.path,
        model: payload.model,
        stream: payload.stream,
        status: "active",
        http_status: 200,
        started_at_ms: payload.started_at_ms,
        duration_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        decode_tok_s: 0,
        win_tok_s: 0,
        finish_reason: null,
        error: null,
      };
      state.summaries = [summary].concat(state.summaries.filter((r) => r.id !== payload.id)).slice(0, 100);
      if (els.navCount) els.navCount.textContent = String(state.summaries.length);
      state.dirtyList = true;
      scheduleFlush();
    } else if (kind === "request_delta") {
      const s = state.summaries.find((r) => r.id === payload.id);
      if (s) {
        s.win_tok_s = payload.win_tok_s || s.win_tok_s;
        s.decode_tok_s = payload.avg_tok_s || s.decode_tok_s;
        s.completion_tokens = payload.output_tokens || s.completion_tokens;
      }
      if (state.selectedRecord && state.selectedRecord.id === payload.id) {
        if (payload.kind === "output" && payload.text) {
          state.selectedRecord.output = appendCappedText(state.selectedRecord.output || "", payload.text);
        } else if (payload.kind === "reasoning" && payload.text) {
          state.selectedRecord.reasoning = appendCappedText(state.selectedRecord.reasoning || "", payload.text);
        } else if (payload.kind === "tool_call" && payload.tool_call) {
          if (!Array.isArray(state.selectedRecord.tool_calls)) state.selectedRecord.tool_calls = [];
          const idx = state.selectedRecord.tool_calls.findIndex((c) => c.id === payload.tool_call.id);
          if (idx >= 0) state.selectedRecord.tool_calls[idx] = payload.tool_call;
          else state.selectedRecord.tool_calls.push(payload.tool_call);
        }
        if (!state.selectedRecord.timings) state.selectedRecord.timings = {};
        state.selectedRecord.timings.win_tok_s = payload.win_tok_s || 0;
        state.selectedRecord.timings.avg_tok_s = payload.avg_tok_s || 0;
        state.selectedRecord.timings.decode_tok_s = payload.avg_tok_s || 0;
        state.selectedRecord.timings.completion_tokens = payload.output_tokens || 0;
        state.dirtyDetail = true;
      }
      state.dirtyList = true;
      scheduleFlush();
    } else if (kind === "prefill_progress") {
      if (state.selectedRecord && state.selectedRecord.id === payload.id) {
        if (!state.selectedRecord.timings) state.selectedRecord.timings = {};
        state.selectedRecord.timings.prefill_done = payload.done || 0;
        state.selectedRecord.timings.prefill_total = payload.total || 0;
        state.selectedRecord.timings.prefill_tok_s = payload.tok_s || 0;
        state.dirtyDetail = true;
        scheduleFlush();
      }
    } else if (kind === "request_finish") {
      const s = state.summaries.find((r) => r.id === payload.id);
      if (s) {
        s.status = payload.status;
        s.http_status = payload.http_status;
        s.finish_reason = payload.finish_reason;
        s.error = payload.error;
        if (payload.timings) {
          s.decode_tok_s = payload.timings.decode_tok_s || 0;
          s.prompt_tokens = payload.timings.prompt_tokens || 0;
          s.completion_tokens = payload.timings.completion_tokens || 0;
        }
        if (payload.duration_ms != null) s.duration_ms = payload.duration_ms;
      }
      state.dirtyList = true;
      scheduleFlush();
      if (state.selectedId === payload.id && isRequestsViewActive()) {
        loadDetail(payload.id);
      } else if (state.selectedId === payload.id) {
        state.dirtyDetail = true;
      }
    }
  }

  function openRequest(id) {
    document.querySelectorAll(".nav-btn").forEach((b) => {
      const isReq = b.getAttribute("data-view") === "requests";
      b.classList.toggle("active", isReq);
      b.setAttribute("aria-selected", String(isReq));
    });
    document.getElementById("view-console").classList.remove("active");
    document.getElementById("view-requests").classList.add("active");
    loadDetail(id);
  }

  window.CalderaMonitor = {
    init,
    refreshList,
    handleSseEvent,
    cancelRequest,
    openRequest,
  };
})();
