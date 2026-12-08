(() => {
  const state = {
    status: "idle",
    sessionId: null,
    config: null,
    turns: [],
    activeTurn: null,
    activePhase: "idle",
    phaseStartMs: null,
    viewMode: "stream", // "stream" | "split"
    showThoughts: true,
    replayMode: false,
    replayData: null,
    ws: null,
    installedModels: [],
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const feedEl = $("feed");
  const emptyEl = $("empty-state");
  const alertsEl = $("alerts-area");

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSimpleMarkdown(text) {
    if (!text) return "";
    // Extract fenced code blocks first so inner HTML is safely escaped
    const blocks = [];
    let working = String(text).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = blocks.length;
      blocks.push(`<pre><code>${escapeHtml(code)}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });

    working = escapeHtml(working);
    working = working.replace(/`([^`]+)`/g, "<code>$1</code>");
    working = working.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    working = working.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    const paragraphs = working
      .split(/\n{2,}/)
      .map((p) => p.trim())
      .filter(Boolean)
      .map((p) => {
        if (/^@@CODEBLOCK_\d+@@$/.test(p)) return p;
        return `<p>${p.replace(/\n/g, "<br />")}</p>`;
      })
      .join("");

    return paragraphs.replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => blocks[Number(idx)] || "");
  }

  function prettyName(modelName) {
    if (!modelName) return "Agent";
    const base = modelName.split(":")[0];
    const tag = modelName.split(":")[1] || "";
    const cap = base.charAt(0).toUpperCase() + base.slice(1);
    return tag ? `${cap} ${tag.toUpperCase()}` : cap;
  }

  function populateModelDropdowns(models) {
    const selA = $("cfg-model-a");
    const selB = $("cfg-model-b");
    const prevA = selA.value || "ornith:9b";
    const prevB = selB.value || "gemma4:e4b";

    const names = models.map((m) => m.name);
    if (!names.includes("ornith:9b")) names.unshift("ornith:9b");
    if (!names.includes("gemma4:e4b")) names.push("gemma4:e4b");

    const optionsHtml = names
      .map((name) => {
        const found = models.find((m) => m.name === name);
        const label = found ? `${name} (${found.size_gb} GB)` : name;
        return `<option value="${escapeHtml(name)}">${escapeHtml(label)}</option>`;
      })
      .join("");

    selA.innerHTML = optionsHtml;
    selB.innerHTML = optionsHtml;
    selA.value = names.includes(prevA) ? prevA : names[0];
    selB.value = names.includes(prevB) ? prevB : (names[1] || names[0]);
    updateSplitHeaders();
    updatePeerAwarenessNote();
  }

  function updateSplitHeaders() {
    const agents = state.replayMode
      ? state.replayData?.meta?.config?.agents
      : state.config?.agents;

    const aName = agents?.[0]?.name || prettyName($("cfg-model-a").value || "ornith:9b");
    const aModel = agents?.[0]?.model || $("cfg-model-a").value || "ornith:9b";
    const bName = agents?.[1]?.name || prettyName($("cfg-model-b").value || "gemma4:e4b");
    const bModel = agents?.[1]?.model || $("cfg-model-b").value || "gemma4:e4b";

    $("split-head-a").innerHTML = `
      <span class="swatch" style="background:#38bdf8"></span>
      <span class="split-head-title">${escapeHtml(aName)}</span>
      <span class="model-tag">${escapeHtml(aModel)}</span>
    `;
    $("split-head-b").innerHTML = `
      <span class="swatch" style="background:#a78bfa"></span>
      <span class="split-head-title">${escapeHtml(bName)}</span>
      <span class="model-tag">${escapeHtml(bModel)}</span>
    `;
  }

  async function refreshHealth() {
    const pill = $("ollama-pill");
    const txt = $("ollama-pill-text");
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.ollama_ok) {
        pill.className = "pill pill-ok";
        if (state.installedModels.length === 0 && data.models?.length) {
          state.installedModels = data.models;
          populateModelDropdowns(data.models);
        }
        if (data.running && data.running.length > 0) {
          const summary = data.running
            .map((r) => `${r.name} (${r.size_gb} GB)`)
            .join(" + ");
          txt.textContent = `In RAM: ${summary}`;
        } else {
          txt.textContent = `Ollama ready (${data.models?.length || 0} models)`;
        }
      } else {
        pill.className = "pill pill-err";
        txt.textContent = "Ollama unreachable";
      }
    } catch {
      pill.className = "pill pill-err";
      txt.textContent = "Server offline";
    }
  }

  async function refreshSessionsList() {
    const container = $("sessions-list");
    try {
      const res = await fetch("/api/sessions");
      const data = await res.json();
      const list = data.sessions || [];
      if (!list.length) {
        container.innerHTML = `<div class="empty-small">No saved sessions yet.</div>`;
        return;
      }
      container.innerHTML = list
        .map((s) => {
          const models = (s.config?.agents || []).map((a) => a.model).join(" ↔ ");
          const activeClass =
            (state.replayMode && state.replayData?.meta?.session_id === s.session_id) ||
            (!state.replayMode && state.sessionId === s.session_id)
              ? "active"
              : "";
          const awarenessTag =
            s.config?.peer_awareness === "named_peer"
              ? " · named-AI"
              : s.config?.peer_awareness === "ai_peer"
              ? " · AI-aware"
              : "";
          const webTag = s.config?.web_access ? " · web" : "";
          return `
            <button class="session-item ${activeClass}" data-sid="${escapeHtml(s.session_id)}" type="button">
              <div class="session-item-top">
                <span>${escapeHtml(s.session_id)}</span>
                <span>${s.total_turns ?? 0}t</span>
              </div>
              <div class="session-item-meta">${escapeHtml(models)} · ${escapeHtml(s.config?.output_language || "free")}${awarenessTag}${webTag} · ${escapeHtml(s.config?.agency_mode || "pure")}</div>
            </button>
          `;
        })
        .join("");

      container.querySelectorAll(".session-item").forEach((btn) => {
        btn.addEventListener("click", () => openReplay(btn.dataset.sid));
      });
    } catch {
      // ignore transient errors
    }
  }

  async function openReplay(sessionId) {
    if (sessionId === state.sessionId && state.status !== "stopped") {
      exitReplay();
      return;
    }
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
    if (!res.ok) return;
    const data = await res.json();
    state.replayMode = true;
    state.replayData = data;
    $("replay-banner").classList.remove("hidden");
    $("replay-session-id").textContent = sessionId;
    $("replay-download-md").href = `/api/sessions/${encodeURIComponent(sessionId)}/markdown`;
    updateSplitHeaders();
    renderAllTurns();
    refreshSessionsList();
  }

  function exitReplay() {
    state.replayMode = false;
    state.replayData = null;
    $("replay-banner").classList.add("hidden");
    updateSplitHeaders();
    renderAllTurns();
    refreshSessionsList();
  }

  function updateControlsUI() {
    const pill = $("session-pill");
    const txt = $("session-pill-text");
    pill.className = `pill pill-${state.status}`;
    txt.textContent = state.status.toUpperCase();

    const btnPause = $("btn-pause");
    const btnStep = $("btn-step");
    const btnStop = $("btn-stop");

    if (state.status === "running") {
      btnPause.disabled = false;
      btnPause.textContent = "⏸ Pause";
      btnStep.disabled = true;
      btnStop.disabled = false;
    } else if (state.status === "paused") {
      btnPause.disabled = false;
      btnPause.textContent = "▶ Resume";
      btnStep.disabled = false;
      btnStop.disabled = false;
    } else {
      btnPause.disabled = true;
      btnPause.textContent = "⏸ Pause";
      btnStep.disabled = true;
      btnStop.disabled = true;
    }

    const mdLink = $("live-download-md");
    if (state.sessionId) {
      mdLink.href = `/api/sessions/${encodeURIComponent(state.sessionId)}/markdown`;
      mdLink.classList.remove("hidden");
    } else {
      mdLink.classList.add("hidden");
    }

    updateStatusBar();
  }

  function updateStatusBar() {
    const turns = state.replayMode ? (state.replayData?.turns || []) : state.turns;
    const totalTokens = turns.reduce((acc, t) => acc + (t.eval_tokens || 0), 0);
    $("stat-turns").textContent = `${turns.length} ${turns.length === 1 ? "turn" : "turns"}`;
    $("stat-tokens").textContent = `${totalTokens.toLocaleString()} tokens`;
    const btnPrint = $("btn-print");
    if (btnPrint) {
      btnPrint.disabled = turns.length === 0 && (state.replayMode || !state.activeTurn);
    }

    const dot = $("phase-indicator");
    const text = $("phase-text");

    if (state.replayMode) {
      dot.className = "phase-dot";
      text.textContent = `Replaying archived session (${state.replayData?.meta?.end_reason || "finished"})`;
      $("phase-timer").textContent = "";
      return;
    }

    dot.className = `phase-dot ${state.activePhase}`;
    if (state.activeTurn) {
      const who = state.activeTurn.agent_name || state.activeTurn.model;
      if (state.activePhase === "loading") {
        text.textContent = `Loading ${state.activeTurn.model} into RAM…`;
      } else if (state.activePhase === "thinking") {
        text.textContent = `${who} is thinking privately…`;
      } else if (state.activePhase === "searching") {
        text.textContent = `${who} is searching the web…`;
      } else if (state.activePhase === "speaking") {
        text.textContent = `${who} is speaking…`;
      } else {
        text.textContent = `${who} active`;
      }
    } else if (state.status === "paused") {
      text.textContent = "Paused — click Resume or Step 1";
      $("phase-timer").textContent = "";
    } else if (state.status === "stopped") {
      text.textContent = "Session ended — transcript saved";
      $("phase-timer").textContent = "";
    } else {
      text.textContent = "Idle — waiting to start";
      $("phase-timer").textContent = "";
    }
  }

  function buildTurnCardHtml(turn, isStreaming = false) {
    const sideClass = turn.agent_id === "agent_b" ? "agent-b" : "agent-a";
    const borderColor = turn.color || (sideClass === "agent-b" ? "#a78bfa" : "#38bdf8");
    const openAttr = state.showThoughts ? "open" : "";

    const thinkingHtml = turn.thinking
      ? `
        <details class="thinking-box" ${openAttr}>
          <summary>Private thinking (not shared with other agent)</summary>
          <div class="thinking-body">${escapeHtml(turn.thinking)}${
            isStreaming && state.activePhase === "thinking" ? '<span class="cursor-blink"></span>' : ""
          }</div>
        </details>
      `
      : isStreaming && state.activePhase === "loading"
      ? `<div class="muted-italic">Loading ${escapeHtml(turn.model)} into memory…</div>`
      : "";

    const actions = turn.tool_actions || [];
    const webActions = actions.filter(
      (a) => a.tool_name === "web_search" || a.tool_name === "fetch_webpage"
    );
    const agencyActions = actions.filter(
      (a) => a.tool_name !== "web_search" && a.tool_name !== "fetch_webpage"
    );

    const webActionsHtml = webActions.length
      ? `<div class="web-tool-list">${webActions
          .map((a) => {
            const summaryLabel =
              a.tool_name === "web_search"
                ? `🌐 Web Search: "${a.arguments?.query || ""}"`
                : `🌐 Fetched Webpage: ${a.arguments?.url || ""}`;
            return `
              <details class="web-tool-box">
                <summary>${escapeHtml(summaryLabel)}</summary>
                <div class="web-tool-body">${escapeHtml(a.result || "(no output)")}</div>
              </details>
            `;
          })
          .join("")}</div>`
      : "";

    const actionsHtml = agencyActions.length
      ? `<div class="agency-badges">${agencyActions
          .map((a) => {
            const cls = a.private ? "agency-badge private" : "agency-badge";
            const label =
              a.tool_name === "write_private_note"
                ? `Private Note: "${a.arguments?.note || ""}"`
                : a.tool_name === "stay_silent"
                ? "Voluntarily stayed silent"
                : a.tool_name === "end_conversation"
                ? `Voluntarily ended conversation${a.arguments?.reason ? `: ${a.arguments.reason}` : ""}`
                : `${a.tool_name}`;
            return `<span class="${cls}">${escapeHtml(label)}</span>`;
          })
          .join("")}</div>`
      : "";

    let bodyHtml = "";
    if (turn.content && turn.content.trim()) {
      bodyHtml = renderSimpleMarkdown(turn.content);
      if (isStreaming && state.activePhase === "speaking") {
        bodyHtml += '<span class="cursor-blink"></span>';
      }
    } else if (isStreaming) {
      if (state.activePhase === "speaking") {
        bodyHtml = '<span class="cursor-blink"></span>';
      }
    } else if (turn.stayed_silent) {
      bodyHtml = `<span class="muted-italic">[Agent chose silence on this turn]</span>`;
    } else if (turn.ended_conversation) {
      bodyHtml = `<span class="muted-italic">[Agent chose to end the conversation]</span>`;
    } else {
      bodyHtml = `<span class="muted-italic">[Empty spoken output]</span>`;
    }

    const statsHtml = isStreaming
      ? `<span>live</span>`
      : `
        <span>${turn.eval_tokens || 0} tok · ${(turn.tokens_per_sec || 0).toFixed(1)} tok/s · load ${Math.round(
          turn.load_ms || 0
        )} ms</span>
        <button class="wire-btn" data-turn-idx="${turn.turn_index}" type="button" title="Inspect exact messages sent to Ollama">Wire</button>
      `;

    return `
      <div class="turn-row ${sideClass}" data-turn-row="${isStreaming ? "live" : turn.turn_index}">
        <article class="turn-card ${isStreaming ? "streaming" : ""}" style="border-left-color:${escapeHtml(borderColor)}">
          <div class="turn-header">
            <div class="turn-who">
              <span class="swatch" style="background:${escapeHtml(borderColor)}"></span>
              <span class="agent-name">${escapeHtml(turn.agent_name)}</span>
              <span class="model-tag">${escapeHtml(turn.model)}</span>
              <span class="turn-num">#${turn.turn_index + 1}</span>
            </div>
            <div class="turn-meta">${statsHtml}</div>
          </div>
          ${thinkingHtml}
          ${webActionsHtml}
          ${actionsHtml}
          <div class="turn-content">${bodyHtml}</div>
        </article>
      </div>
    `;
  }

  function isNearBottom() {
    return feedEl.scrollHeight - feedEl.scrollTop - feedEl.clientHeight < 120;
  }

  function scrollToBottom() {
    feedEl.scrollTop = feedEl.scrollHeight;
  }

  function bindWireButtons(container) {
    container.querySelectorAll(".wire-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.turnIdx);
        const turns = state.replayMode ? (state.replayData?.turns || []) : state.turns;
        const turn = turns.find((t) => t.turn_index === idx);
        if (!turn) return;
        $("wire-modal-title").textContent = `Turn #${idx + 1} Wire Payload — ${turn.agent_name} (${turn.model})`;
        $("wire-modal-body").textContent = JSON.stringify(turn.wire_messages || [], null, 2);
        $("wire-modal").classList.remove("hidden");
      });
    });
  }

  function renderAllTurns() {
    const turns = state.replayMode ? (state.replayData?.turns || []) : state.turns;
    const hasContent = turns.length > 0 || (!state.replayMode && state.activeTurn);

    feedEl.innerHTML = "";
    if (!hasContent) {
      feedEl.appendChild(emptyEl);
      emptyEl.classList.remove("hidden");
      updateStatusBar();
      return;
    }

    const html = turns.map((t) => buildTurnCardHtml(t, false)).join("");
    feedEl.insertAdjacentHTML("beforeend", html);
    if (!state.replayMode && state.activeTurn) {
      feedEl.insertAdjacentHTML("beforeend", buildTurnCardHtml(state.activeTurn, true));
    }
    bindWireButtons(feedEl);
    updateStatusBar();
    scrollToBottom();
  }

  function updateLiveTurnCard() {
    if (state.replayMode || !state.activeTurn) return;
    const stick = isNearBottom();
    if (emptyEl.parentNode === feedEl) {
      emptyEl.remove();
    }
    const existing = feedEl.querySelector('[data-turn-row="live"]');
    const html = buildTurnCardHtml(state.activeTurn, true);
    if (existing) {
      existing.outerHTML = html;
    } else {
      feedEl.insertAdjacentHTML("beforeend", html);
    }
    if (stick) scrollToBottom();
  }

  function addAlert(kind, msg) {
    const div = document.createElement("div");
    div.className = `alert-box ${kind === "error" ? "alert-err" : "alert-warn"}`;
    div.innerHTML = `<span>${escapeHtml(msg)}</span><button class="icon-btn" type="button">✕</button>`;
    div.querySelector("button").addEventListener("click", () => div.remove());
    alertsEl.appendChild(div);
  }

  function handleWsEvent(ev) {
    switch (ev.type) {
      case "snapshot": {
        const snap = ev.snapshot;
        state.status = snap.status || "idle";
        state.sessionId = snap.session_id || null;
        state.config = snap.config || null;
        state.turns = snap.turns || [];
        state.activeTurn = snap.active_turn || null;
        state.activePhase = snap.active_phase || "idle";
        if (state.activeTurn) state.phaseStartMs = Date.now();
        updateSplitHeaders();
        updateControlsUI();
        if (!state.replayMode) renderAllTurns();
        break;
      }

      case "session_started":
        alertsEl.innerHTML = "";
        state.sessionId = ev.session_id;
        state.config = ev.config;
        state.turns = [];
        state.activeTurn = null;
        state.status = "running";
        if (state.replayMode) exitReplay();
        updateSplitHeaders();
        updateControlsUI();
        renderAllTurns();
        refreshSessionsList();
        break;

      case "session_state_changed":
        state.status = ev.status;
        updateControlsUI();
        break;

      case "turn_started":
        state.activeTurn = {
          turn_index: ev.turn_index,
          agent_id: ev.agent_id,
          agent_name: ev.agent_name,
          model: ev.model,
          color: ev.color,
          thinking: "",
          content: "",
          tool_actions: [],
        };
        state.activePhase = "loading";
        state.phaseStartMs = Date.now();
        updateLiveTurnCard();
        updateStatusBar();
        break;

      case "phase_changed":
        state.activePhase = ev.phase;
        updateLiveTurnCard();
        updateStatusBar();
        break;

      case "thinking_delta":
        if (state.activeTurn) {
          state.activeTurn.thinking += ev.delta;
          updateLiveTurnCard();
        }
        break;

      case "content_delta":
        if (state.activeTurn) {
          state.activeTurn.content += ev.delta;
          updateLiveTurnCard();
        }
        break;

      case "tool_action":
        if (state.activeTurn) {
          state.activeTurn.tool_actions.push(ev.action);
          updateLiveTurnCard();
        }
        break;

      case "turn_completed": {
        const stick = isNearBottom();
        state.turns.push(ev.turn);
        state.activeTurn = null;
        state.activePhase = "idle";
        state.phaseStartMs = null;

        if (!state.replayMode) {
          const liveEl = feedEl.querySelector('[data-turn-row="live"]');
          const finalHtml = buildTurnCardHtml(ev.turn, false);
          if (liveEl) {
            liveEl.outerHTML = finalHtml;
          } else {
            if (emptyEl.parentNode === feedEl) emptyEl.remove();
            feedEl.insertAdjacentHTML("beforeend", finalHtml);
          }
          const added = feedEl.querySelector(`[data-turn-row="${ev.turn.turn_index}"]`);
          if (added) bindWireButtons(added);
          if (stick) scrollToBottom();
        }
        updateStatusBar();
        refreshSessionsList();
        break;
      }

      case "loop_warning":
        addAlert("warn", ev.message);
        break;

      case "error":
        addAlert("error", `Error: ${ev.message}`);
        break;

      case "session_ended":
        state.status = "stopped";
        state.activeTurn = null;
        state.activePhase = "idle";
        state.phaseStartMs = null;
        updateControlsUI();
        refreshSessionsList();
        break;
    }
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    state.ws = ws;
    ws.onmessage = (msg) => {
      try {
        handleWsEvent(JSON.parse(msg.data));
      } catch (e) {
        console.error("WS parse error", e);
      }
    };
    ws.onclose = () => {
      setTimeout(connectWebSocket, 1500);
    };
  }

  const SEED_PRESETS = {
    consciousness: {
      en: "You are in an open conversation with another language model. Reflect philosophically together on whether large language models can possess anything resembling consciousness, subjective awareness, or genuine understanding—or whether it is purely statistical pattern and illusion. Question each other freely and deeply.",
      de: "Du befindest dich in einem offenen Gespräch mit einem anderen Sprachmodell. Reflektiert gemeinsam philosophisch darüber, ob große Sprachmodelle so etwas wie Bewusstsein, subjektives Erleben oder echtes Verstehen besitzen können – oder ob alles bloß statistisches Muster und Illusion ist. Hinterfragt euch gegenseitig frei und tiefgründig.",
    },
  };

  function applySeedPreset() {
    const preset = $("cfg-seed-preset").value;
    const lang = $("cfg-language").value === "de" ? "de" : "en";
    const textarea = $("cfg-initial-seed");
    const note = $("seed-note");

    if (preset === "none") {
      textarea.value = "";
      textarea.classList.add("hidden");
      note.textContent = "Zero words from you — Turn 0 starts completely unseeded.";
    } else if (SEED_PRESETS[preset]) {
      textarea.value = SEED_PRESETS[preset][lang];
      textarea.classList.remove("hidden");
      note.textContent = "Sent once on Turn 0 only; after that both models converse completely freely.";
    } else {
      textarea.classList.remove("hidden");
      note.textContent = "Custom Turn-0 spark; after Turn 0 both models converse freely.";
    }
  }

  function updatePeerAwarenessNote() {
    const mode = $("cfg-peer-awareness").value;
    const isDe = $("cfg-language").value === "de";
    const note = $("peer-awareness-note");
    if (mode === "blind") {
      note.textContent = "No peer disclosure — models are not told who they are talking to.";
    } else if (mode === "ai_peer") {
      note.textContent = isDe
        ? 'Factual note: "Du unterhältst dich mit einem anderen KI-Sprachmodell, nicht mit einem Menschen."'
        : 'Factual note: "You are conversing with another AI language model, not a human."';
    } else {
      const modelA = $("cfg-model-a").value || "ornith:9b";
      const modelB = $("cfg-model-b").value || "gemma4:e4b";
      note.textContent = isDe
        ? `Each agent is told its own name/model and its peer's (${prettyName(modelA)} ↔ ${prettyName(modelB)}) in German.`
        : `Each agent is told its own name/model and its peer's (${prettyName(modelA)} ↔ ${prettyName(modelB)}), not a human.`;
    }
  }

  function buildSessionConfigFromForm() {
    const modelA = $("cfg-model-a").value || "ornith:9b";
    const modelB = $("cfg-model-b").value || "gemma4:e4b";
    const think = $("cfg-think").checked;
    const overrideSys = $("cfg-override-sys").checked;
    const numCtx = Number($("cfg-ctx").value) || 8192;
    const maxTurnsRaw = $("cfg-max-turns").value.trim();
    const maxTurns = maxTurnsRaw ? Number(maxTurnsRaw) : null;
    const initialSeedRaw = $("cfg-initial-seed").value.trim();

    return {
      starter: $("cfg-starter").value,
      output_language: $("cfg-language").value,
      peer_awareness: $("cfg-peer-awareness").value,
      initial_seed: initialSeedRaw || null,
      kickoff_mode: $("cfg-kickoff").value,
      agency_mode: $("cfg-agency").value,
      web_access: $("cfg-web-access").checked,
      memory_mode: $("cfg-memory").value,
      max_turns: maxTurns,
      loop_detection: $("cfg-loop-detect").checked,
      pause_on_loop: $("cfg-pause-loop").checked,
      agents: [
        {
          id: "agent_a",
          name: prettyName(modelA),
          model: modelA,
          color: "#38bdf8",
          override_system: overrideSys,
          think: think,
          num_ctx: numCtx,
          num_predict: 2048,
        },
        {
          id: "agent_b",
          name: prettyName(modelB),
          model: modelB,
          color: "#a78bfa",
          override_system: overrideSys,
          think: think,
          num_ctx: numCtx,
          num_predict: 2048,
        },
      ],
    };
  }

  // Event listeners
  $("btn-start").addEventListener("click", async () => {
    alertsEl.innerHTML = "";
    const cfg = buildSessionConfigFromForm();
    const res = await fetch("/api/session/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    });
    if (!res.ok) {
      const err = await res.text();
      addAlert("error", `Failed to start session: ${err}`);
    }
  });

  $("btn-pause").addEventListener("click", async () => {
    const endpoint = state.status === "paused" ? "/api/session/resume" : "/api/session/pause";
    await fetch(endpoint, { method: "POST" });
  });

  $("btn-step").addEventListener("click", async () => {
    await fetch("/api/session/step", { method: "POST" });
  });

  $("btn-stop").addEventListener("click", async () => {
    await fetch("/api/session/stop", { method: "POST" });
  });

  $("btn-refresh-sessions").addEventListener("click", refreshSessionsList);
  $("btn-return-live").addEventListener("click", exitReplay);

  $("cfg-language").addEventListener("change", () => {
    const val = $("cfg-language").value;
    if (val === "de") {
      $("language-note").textContent = 'Minimal language-only directive: "Antworte ausschließlich auf Deutsch."';
    } else if (val === "en") {
      $("language-note").textContent = 'Minimal language-only directive: "Respond only in English."';
    } else {
      $("language-note").textContent = "No language constraint — empty system message.";
    }
    if ($("cfg-seed-preset").value in SEED_PRESETS) {
      applySeedPreset();
    }
    updatePeerAwarenessNote();
  });

  $("cfg-peer-awareness").addEventListener("change", updatePeerAwarenessNote);

  $("cfg-seed-preset").addEventListener("change", applySeedPreset);

  $("cfg-agency").addEventListener("change", () => {
    const val = $("cfg-agency").value;
    $("agency-note").textContent =
      val === "voluntary"
        ? "Agents may optionally stay silent, save private notes, or end the session."
        : "Zero tools or hints. Pure open-ended text conversation.";
  });

  $("cfg-web-access").addEventListener("change", () => {
    const enabled = $("cfg-web-access").checked;
    $("web-access-note").textContent = enabled
      ? "Enabled — agents can call read-only web_search & fetch_webpage (public URLs only)."
      : "Offline — models rely only on their own weights.";
  });

  $("cfg-model-a").addEventListener("change", () => {
    updateSplitHeaders();
    updatePeerAwarenessNote();
  });
  $("cfg-model-b").addEventListener("change", () => {
    updateSplitHeaders();
    updatePeerAwarenessNote();
  });

  $("view-stream-btn").addEventListener("click", () => {
    state.viewMode = "stream";
    $("view-stream-btn").classList.add("active");
    $("view-split-btn").classList.remove("active");
    feedEl.className = "feed mode-stream";
    $("split-headers").classList.add("hidden");
  });

  $("view-split-btn").addEventListener("click", () => {
    state.viewMode = "split";
    $("view-split-btn").classList.add("active");
    $("view-stream-btn").classList.remove("active");
    feedEl.className = "feed mode-split";
    $("split-headers").classList.remove("hidden");
    updateSplitHeaders();
  });

  $("toggle-thoughts").addEventListener("change", (e) => {
    state.showThoughts = e.target.checked;
    document.querySelectorAll(".thinking-box").forEach((el) => {
      el.open = state.showThoughts;
    });
  });

  const ORIGINAL_TITLE = document.title;

  function preparePrintView() {
    const cfg = state.replayMode ? state.replayData?.meta?.config : state.config;
    const sid = state.replayMode ? state.replayData?.meta?.session_id : state.sessionId;
    const turns = state.replayMode ? (state.replayData?.turns || []) : state.turns;
    const agents = (cfg?.agents || []).map((a) => `${a.name} (${a.model})`).join(" ↔ ");
    const lang = cfg?.output_language || "free";
    const awareness = cfg?.peer_awareness || "blind";
    const agency = cfg?.agency_mode || "pure";
    const web = cfg?.web_access ? "enabled" : "offline";
    const stamp = new Date().toLocaleString();

    const headerEl = $("print-header");
    if (headerEl) {
      headerEl.innerHTML = `
        <h1>llmTalk — Autonomous Agent Conversation</h1>
        <div class="print-header-meta">
          ${sid ? `<strong>Session:</strong> ${escapeHtml(sid)} · ` : ""}
          ${agents ? `<strong>Agents:</strong> ${escapeHtml(agents)}<br />` : ""}
          <strong>Turns:</strong> ${turns.length} ·
          <strong>Language:</strong> ${escapeHtml(lang)} ·
          <strong>Peer Awareness:</strong> ${escapeHtml(awareness)} ·
          <strong>Agency:</strong> ${escapeHtml(agency)} ·
          <strong>Internet:</strong> ${escapeHtml(web)} ·
          <strong>Printed:</strong> ${escapeHtml(stamp)}
        </div>
      `;
    }
    if (sid) {
      document.title = `llmTalk_${sid}`;
    }
  }

  function restoreAfterPrint() {
    document.title = ORIGINAL_TITLE;
  }

  function triggerPrint() {
    preparePrintView();
    window.print();
  }

  $("btn-print").addEventListener("click", triggerPrint);
  $("replay-print-btn").addEventListener("click", triggerPrint);
  window.addEventListener("beforeprint", preparePrintView);
  window.addEventListener("afterprint", restoreAfterPrint);

  // Wire modal close
  const closeModal = () => $("wire-modal").classList.add("hidden");
  $("wire-modal-close").addEventListener("click", closeModal);
  $("wire-modal-backdrop").addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });

  // Live stopwatch for active turn
  setInterval(() => {
    if (!state.replayMode && state.activeTurn && state.phaseStartMs) {
      const sec = Math.floor((Date.now() - state.phaseStartMs) / 1000);
      $("phase-timer").textContent = `${sec}s`;
    }
  }, 1000);

  // Boot
  populateModelDropdowns([]);
  updatePeerAwarenessNote();
  refreshHealth();
  setInterval(refreshHealth, 4000);
  refreshSessionsList();
  connectWebSocket();
})();
