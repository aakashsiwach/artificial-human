/* Living layer: vital signs, brain state, stream of thought and code evolution.
 *
 * Design rule: nothing moves without a real event behind it.
 *  - Heartbeat beats come from successful /api/health replies.
 *  - Neural trace, thinking and learning come from /monitor/neural snapshots (owner only).
 *  - Processing comes from an in-flight /brain/respond request; the stage values shown
 *    afterwards come from the returned cognitive trace.
 *  - Code evolution comes from the public GitHub commits API.
 * Flatline is shown only when the backend stops answering.
 */
(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const REPO = "aakashsiwach/artificial-human";
  const HEALTH_INTERVAL_MS = 10000;
  const HEALTH_TIMEOUT_MS = 8000;
  const FLATLINE_AFTER_MS = 35000;
  const COMMITS_INTERVAL_MS = 5 * 60 * 1000;
  const STAGES = [
    ["perceive", "Perceive"], ["recall", "Recall"], ["attend", "Attend"], ["hold", "Hold"],
    ["predict", "Predict"], ["decide", "Decide"], ["speak", "Speak"]
  ];

  const vitals = byId("vitals");
  if (!vitals) return;
  const modeLabel = byId("vital-mode");
  const modeDetail = byId("vital-detail");
  const traceLabel = byId("vital-trace-label");
  const traceCanvas = byId("vital-canvas");
  const feed = byId("thought-feed");
  const commitList = byId("evolution-list");
  const rail = byId("cycle-rail");
  const askForm = byId("mind-ask");
  const askInput = byId("mind-ask-input");
  const askButton = byId("mind-ask-send");
  const askNote = byId("mind-ask-note");
  const chatInput = byId("chat-input");
  const chatForm = byId("chat-form");
  const loginToggle = byId("owner-login-toggle");
  const dashboard = byId("dashboard");

  const state = {
    lastBeatAt: 0,
    firstCheck: true,
    failures: 0,
    latency: null,
    signedIn: false,
    processing: false,
    transient: null,          // {mode, until, detail}
    lastNeural: null,
    neuralWindow: {spikes: 0, neurons: new Set(), since: Date.now()},
    lastCommitSha: null,
    lastCommitAt: null,
    camera: false,
    mode: "connecting"
  };

  // ------------------------------------------------------------------ helpers
  const fmtAgo = (ms) => {
    if (!Number.isFinite(ms) || ms < 0) return "—";
    const s = Math.round(ms / 1000);
    if (s < 60) return s + "s ago";
    const m = Math.round(s / 60);
    if (m < 60) return m + " min ago";
    const h = Math.round(m / 60);
    if (h < 48) return h + " h ago";
    return Math.round(h / 24) + " d ago";
  };
  const setText = (id, text) => { const node = byId(id); if (node) node.textContent = text; };
  const plural = (n, one, many) => n + " " + (Number(n) === 1 ? one : many);
  const emit = (name, detail) => window.dispatchEvent(new CustomEvent(name, {detail}));

  // ------------------------------------------------------------- thought feed
  const KIND_LABEL = {
    heartbeat: "HEARTBEAT", neural: "NEURONS", learning: "LEARNING", ask: "ASKED",
    answer: "ANSWERED", stage: "PROCESSING", code: "CODE", sense: "SENSES", alarm: "VITALS"
  };
  function addThought(kind, text, at = Date.now()) {
    if (!feed) return;
    feed.querySelector(".thought-empty")?.remove();
    const item = document.createElement("li");
    item.className = "thought thought-" + kind;
    const time = document.createElement("time");
    time.dateTime = new Date(at).toISOString();
    time.textContent = new Date(at).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
    const tag = document.createElement("b");
    tag.textContent = KIND_LABEL[kind] || kind.toUpperCase();
    const body = document.createElement("span");
    body.textContent = text;
    item.append(tag, body, time);
    feed.prepend(item);
    while (feed.children.length > 40) feed.lastElementChild.remove();
  }

  // ------------------------------------------------------------- brain state
  const MODE_COPY = {
    connecting: ["Connecting", "Listening for a heartbeat…"],
    waking: ["Waking up", "The backend is starting. Free hosting sleeps when nobody is watching."],
    thinking: ["Thinking", ""],
    processing: ["Processing", "Your question is moving through the cognitive cycle."],
    learning: ["Learning", ""],
    evolving: ["Code evolving", ""],
    flatline: ["Flatline", "No heartbeat. The backend is not answering — it may be asleep or down."]
  };
  function currentMode() {
    const now = Date.now();
    if (state.firstCheck) return "connecting";
    if (state.failures > 0 && (!state.lastBeatAt || now - state.lastBeatAt > FLATLINE_AFTER_MS)) return "flatline";
    if (state.failures > 0) return "waking";
    if (state.processing) return "processing";
    if (state.transient && state.transient.until > now) return state.transient.mode;
    return "thinking";
  }
  function thinkingDetail() {
    if (!state.signedIn) {
      return "Alive — heartbeat verified " + fmtAgo(Date.now() - state.lastBeatAt) + ". Sign in to watch its neurons fire.";
    }
    const n = state.lastNeural;
    if (!n) return "Alive. Waiting for the first neural snapshot…";
    return "Runtime " + n.state + " · tick " + n.tick.toLocaleString() + " · " + n.spikesPerSecond.toFixed(1) + " spikes/s";
  }
  function renderMode() {
    const mode = currentMode();
    const [label, fixed] = MODE_COPY[mode];
    const detail = mode === "thinking" ? thinkingDetail()
      : (mode === "learning" || mode === "evolving") ? (state.transient?.detail || fixed) : fixed;
    vitals.dataset.mode = mode;
    document.body.dataset.brainMode = mode;
    if (modeLabel) modeLabel.textContent = label;
    if (modeDetail) modeDetail.textContent = detail;
    if (mode !== state.mode) {
      if (mode === "flatline") addThought("alarm", "Flatline — no heartbeat for " + Math.round(FLATLINE_AFTER_MS / 1000) + "s.");
      if (state.mode === "flatline" && mode !== "flatline") addThought("heartbeat", "Heartbeat restored.");
      state.mode = mode;
      emit("organism:mode", {mode});
    }
    const beating = mode !== "flatline" && mode !== "waking" && mode !== "connecting";
    setText("sense-heartbeat", beating ? "verified" : mode === "flatline" ? "no signal" : "checking");
    byId("sense-heartbeat")?.closest("li")?.classList.toggle("is-on", beating);
    setText("vital-last", state.lastBeatAt ? fmtAgo(Date.now() - state.lastBeatAt) : "—");
    setText("vital-latency", state.latency === null ? "—" : Math.round(state.latency) + " ms");
    setText("vital-code", state.lastCommitAt ? fmtAgo(Date.now() - state.lastCommitAt) : "—");
    setText("vital-tick", state.signedIn && state.lastNeural ? state.lastNeural.tick.toLocaleString() : state.signedIn ? "…" : "owner only");
    if (traceLabel) traceLabel.textContent = state.signedIn && state.lastNeural
      ? "NEURAL ACTIVITY · SPIKES PER SNAPSHOT" : "HEARTBEAT · ONE BEAT PER VERIFIED /health REPLY";
  }
  function flash(mode, detail, ms = 3500) {
    state.transient = {mode, detail, until: Date.now() + ms};
    renderMode();
  }

  // ---------------------------------------------------------- vital trace
  const ctx = traceCanvas ? traceCanvas.getContext("2d") : null;
  const samples = new Float32Array(240);
  let sampleHead = 0;
  let pendingWave = [];
  let traceFrame = 0;
  let lastSampleAt = 0;
  const QRS = [0, .04, .08, .02, -.12, 1, -.38, .02, .06, .14, .2, .16, .08, .02, 0];
  function queueBeat(amplitude = 1) { pendingWave.push(...QRS.map((v) => v * amplitude)); }
  let neuralScale = 1;
  function queueNeural(spikes) {
    // Scale to recent activity (slowly decaying peak) so bursts stay readable.
    neuralScale = Math.max(spikes, neuralScale * 0.97, 1);
    const v = Math.max(0.05, Math.min(1, spikes / neuralScale * 0.9));
    pendingWave.push(v * .35, v * .8, v, v * .55, v * .2);
  }
  function sizeTrace() {
    if (!traceCanvas || !ctx) return;
    const rect = traceCanvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    traceCanvas.width = Math.max(1, Math.round(rect.width * dpr));
    traceCanvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function drawTrace(now) {
    traceFrame = 0;
    if (!ctx || !traceCanvas || document.hidden) return;
    if (now - lastSampleAt >= 33) {
      lastSampleAt = now;
      samples[sampleHead] = pendingWave.length ? pendingWave.shift() : 0;
      sampleHead = (sampleHead + 1) % samples.length;
    }
    const w = traceCanvas.clientWidth, h = traceCanvas.clientHeight;
    ctx.clearRect(0, 0, w, h);
    const mode = state.mode;
    const colour = mode === "flatline" ? "#ff8f8f" : mode === "processing" ? "#9fb4ff"
      : mode === "learning" ? "#f0c97e" : mode === "waking" || mode === "connecting" ? "#8aa0ad" : "#8ee3be";
    ctx.strokeStyle = "rgba(120,150,170,.12)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 24) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    const mid = h * 0.62, amp = h * 0.5;
    ctx.beginPath();
    for (let i = 0; i < samples.length; i++) {
      const v = samples[(sampleHead + i) % samples.length];
      const x = i / (samples.length - 1) * w;
      const y = mid - v * amp;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = colour;
    ctx.lineWidth = 1.8;
    ctx.shadowColor = colour;
    ctx.shadowBlur = mode === "flatline" ? 0 : 8;
    ctx.stroke();
    ctx.shadowBlur = 0;
    const lastY = mid - samples[(sampleHead + samples.length - 1) % samples.length] * amp;
    ctx.beginPath();
    ctx.arc(w - 2, lastY, 3, 0, Math.PI * 2);
    ctx.fillStyle = colour;
    ctx.fill();
    traceFrame = window.requestAnimationFrame(drawTrace);
  }
  function startTrace() { if (!traceFrame && !document.hidden) traceFrame = window.requestAnimationFrame(drawTrace); }

  // ------------------------------------------------------------- heartbeat
  async function checkHealth() {
    if (document.hidden) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
    const started = performance.now();
    const wakingHint = window.setTimeout(() => {
      if (state.firstCheck) { state.firstCheck = false; state.failures = 1; renderMode(); }
    }, 3000);
    try {
      const response = await fetch("/api/health", {cache: "no-store", signal: controller.signal, credentials: "same-origin"});
      const body = await response.json().catch(() => ({}));
      if (!response.ok || body.status !== "ok") throw new Error("HTTP " + response.status);
      const wasDown = state.failures > 0 || state.firstCheck;
      state.latency = performance.now() - started;
      state.lastBeatAt = Date.now();
      state.failures = 0;
      if (wasDown && !state.lastNeural) addThought("heartbeat", "Heartbeat verified in " + Math.round(state.latency) + " ms.");
      queueBeat(1);
      emit("organism:pulse", {kind: "heartbeat"});
    } catch {
      state.failures += 1;
    } finally {
      state.firstCheck = false;
      window.clearTimeout(timer);
      window.clearTimeout(wakingHint);
      renderMode();
    }
  }

  // --------------------------------------------------------- neural feed
  window.addEventListener("organism:snapshot", (event) => {
    const runtime = event.detail?.organism?.continuous_runtime;
    const network = runtime?.organism?.neural?.network;
    if (!runtime || !network) return;
    state.signedIn = true;
    const now = Date.now();
    const previous = state.lastNeural;
    const total = Number(network.total_spikes || 0);
    const changed = Number(network.changed_synapse_count || 0);
    const tick = Number(runtime.tick_count || 0);
    const spikesNow = previous ? Math.max(0, total - previous.total) : 0;
    const seconds = previous ? Math.max(0.2, (now - previous.at) / 1000) : 1;
    const spiking = runtime.organism?.neural?.last_activity?.spikes;
    if (Array.isArray(spiking)) spiking.forEach((id) => state.neuralWindow.neurons.add(id));
    state.neuralWindow.spikes += spikesNow;
    state.lastNeural = {
      at: now, total, changed, tick, state: String(runtime.state || "unknown"),
      spikesPerSecond: previous ? spikesNow / seconds : 0,
      weightChange: Number(network.total_absolute_weight_change || 0)
    };
    state.lastBeatAt = now;
    state.failures = 0;
    queueNeural(spikesNow);
    if (previous && changed > previous.changed) {
      const delta = state.lastNeural.weightChange - previous.weightChange;
      const text = (changed - previous.changed) + " synapse" + (changed - previous.changed === 1 ? "" : "s")
        + " changed weight (Σ|Δw| +" + delta.toFixed(3) + ").";
      addThought("learning", text);
      flash("learning", "Plasticity just changed " + text.replace(/\.$/, "").toLowerCase() + ".");
      emit("organism:pulse", {kind: "learning"});
    }
    if (now - state.neuralWindow.since >= 6000) {
      const w = state.neuralWindow;
      if (w.spikes > 0) {
        addThought("neural", w.spikes + " spikes across " + w.neurons.size + " neuron"
          + (w.neurons.size === 1 ? "" : "s") + " in the last " + Math.round((now - w.since) / 1000) + "s.");
      }
      state.neuralWindow = {spikes: 0, neurons: new Set(), since: now};
    }
    renderMode();
  });
  window.addEventListener("organism:signed-out", () => {
    state.signedIn = false;
    state.lastNeural = null;
    renderMode();
    syncAsk();
  });

  // ------------------------------------------------------ cognitive rail
  let stageTimer = 0;
  let stageIndex = 0;
  function setRail(activeIndex, values = {}) {
    if (!rail) return;
    rail.querySelectorAll("li").forEach((node, index) => {
      node.classList.toggle("is-active", index === activeIndex);
      node.classList.toggle("is-done", activeIndex === -2 || (activeIndex >= 0 && index < activeIndex));
      const value = node.querySelector("small");
      if (value) value.textContent = values[STAGES[index][0]] ?? "";
    });
    rail.dataset.state = activeIndex === -1 ? "idle" : activeIndex === -2 ? "done" : "running";
  }
  function startProcessing(message) {
    state.processing = true;
    stageIndex = 0;
    addThought("ask", "“" + (message.length > 90 ? message.slice(0, 88) + "…" : message) + "”");
    setRail(0);
    emit("organism:pulse", {kind: "stage", stage: STAGES[0][0]});
    window.clearInterval(stageTimer);
    // The backend answers in one response; this sweep marks the request as in flight
    // in cognitive-cycle order. Real per-stage values replace it when the trace arrives.
    stageTimer = window.setInterval(() => {
      stageIndex = (stageIndex + 1) % STAGES.length;
      setRail(stageIndex);
      emit("organism:pulse", {kind: "stage", stage: STAGES[stageIndex][0]});
    }, 520);
    renderMode();
  }
  function finishProcessing(payload, error) {
    window.clearInterval(stageTimer);
    state.processing = false;
    if (error) {
      setRail(-1);
      addThought("alarm", error);
    } else {
      const trace = payload?.cognitive_trace || {};
      const values = {
        perceive: trace.perception?.token_count != null ? plural(trace.perception.token_count, "token", "tokens") : "",
        recall: trace.memory?.attended_count != null ? plural(trace.memory.attended_count, "memory", "memories") : "",
        attend: trace.attention?.selected_count != null ? plural(trace.attention.selected_count, "item", "items") : "",
        hold: trace.working_memory?.item_count != null ? trace.working_memory.item_count + " in WM" : "",
        predict: trace.prediction?.comparable ? "novelty " + Number(trace.prediction.novelty).toFixed(2) : trace.prediction ? "no prior" : "",
        decide: trace.executive_control?.step_count != null ? plural(trace.executive_control.step_count, "step", "steps") : "",
        speak: payload?.model ? String(payload.model).split("/").pop() : ""
      };
      setRail(-2, values);
      const parts = [];
      if (values.attend) parts.push("attended " + values.attend);
      if (values.recall) parts.push("recalled " + values.recall);
      if (values.predict) parts.push(values.predict);
      addThought("answer", "Answered" + (payload?.model ? " via " + values.speak : "") + (parts.length ? " · " + parts.join(" · ") : "") + ".");
      emit("organism:pulse", {kind: "answer"});
    }
    renderMode();
  }
  window.addEventListener("organism:thinking", (event) => {
    const detail = event.detail || {};
    if (detail.phase === "start") startProcessing(String(detail.message || ""));
    if (detail.phase === "end") finishProcessing(detail.payload, null);
    if (detail.phase === "error") finishProcessing(null, String(detail.error || "The request failed."));
  });
  window.addEventListener("organism:sense", (event) => {
    const camera = Boolean(event.detail?.camera);
    if (camera === state.camera) return;
    state.camera = camera;
    setText("sense-camera", camera ? "on · local only" : "off");
    byId("sense-camera")?.closest("li")?.classList.toggle("is-on", camera);
    addThought("sense", camera
      ? "Eyes open — camera preview runs in this tab only; frames are not sent to the organism."
      : "Eyes closed — camera stopped.");
  });

  // ------------------------------------------------------------- ask bar
  function syncAsk() {
    if (!askForm) return;
    const signedIn = Boolean(dashboard && !dashboard.hidden);
    const ready = signedIn && chatInput && !chatInput.disabled;
    askInput.disabled = !ready || state.processing;
    askButton.disabled = !ready || state.processing;
    askForm.classList.toggle("is-locked", !signedIn);
    if (askNote) askNote.textContent = !signedIn ? "Owner sign-in required to talk to the brain."
      : !ready ? "The language interface is not configured on this instance."
      : "Watch the cycle light up while it works. Messages are not saved to long-term memory.";
    setText("sense-chat", ready ? "ready" : signedIn ? "not configured" : "owner only");
    byId("sense-chat")?.closest("li")?.classList.toggle("is-on", Boolean(ready));
    setText("sense-neural", state.signedIn ? "streaming" : "owner only");
    byId("sense-neural")?.closest("li")?.classList.toggle("is-on", state.signedIn);
  }
  if (askForm) {
    askForm.addEventListener("submit", (event) => {
      event.preventDefault();
      const message = askInput.value.trim();
      if (!message || !chatForm || !chatInput || chatInput.disabled) return;
      // One chat implementation: hand the message to the existing conversation form.
      chatInput.value = message;
      askInput.value = "";
      chatForm.requestSubmit();
    });
    byId("mind-ask-login")?.addEventListener("click", () => loginToggle?.click());
    if (chatInput) new MutationObserver(syncAsk).observe(chatInput, {attributes: true, attributeFilter: ["disabled"]});
    if (dashboard) new MutationObserver(syncAsk).observe(dashboard, {attributes: true, attributeFilter: ["hidden"]});
  }

  // ---------------------------------------------------------- evolution
  async function loadCommits() {
    if (!commitList || document.hidden) return;
    let commits = null;
    try {
      const cached = JSON.parse(window.sessionStorage.getItem("ah-commits") || "null");
      if (cached && Date.now() - cached.at < COMMITS_INTERVAL_MS - 5000) commits = cached.items;
    } catch { /* storage unavailable */ }
    if (!commits) {
      try {
        const response = await fetch("https://api.github.com/repos/" + REPO + "/commits?per_page=6", {
          headers: {Accept: "application/vnd.github+json"}, cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer"
        });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const data = await response.json();
        commits = (Array.isArray(data) ? data : []).map((item) => ({
          sha: String(item.sha || ""),
          message: String(item.commit?.message || "").split("\n")[0],
          date: String(item.commit?.author?.date || ""),
          url: String(item.html_url || "")
        })).filter((item) => /^[0-9a-f]{7,40}$/.test(item.sha) && item.url.startsWith("https://github.com/"));
        try { window.sessionStorage.setItem("ah-commits", JSON.stringify({at: Date.now(), items: commits})); } catch { /* ignore */ }
      } catch {
        if (!commitList.children.length || commitList.querySelector(".evolution-empty")) {
          commitList.replaceChildren(Object.assign(document.createElement("li"), {
            className: "evolution-empty", textContent: "GitHub is not reachable right now. Code history will reappear when it is."
          }));
        }
        return;
      }
    }
    if (!commits.length) return;
    const newest = commits[0];
    if (state.lastCommitSha && state.lastCommitSha !== newest.sha) {
      addThought("code", "New code: " + newest.message);
      flash("evolving", "Its source just changed: " + newest.message, 6000);
      emit("organism:pulse", {kind: "evolve"});
    } else if (!state.lastCommitSha) {
      addThought("code", "Latest change " + fmtAgo(Date.now() - Date.parse(newest.date)) + ": " + newest.message, Date.parse(newest.date) || Date.now());
    }
    state.lastCommitSha = newest.sha;
    state.lastCommitAt = Date.parse(newest.date) || null;
    const weekAgo = Date.now() - 7 * 864e5;
    setText("evolution-count", commits.filter((c) => Date.parse(c.date) > weekAgo).length + (commits.length >= 6 ? "+" : "") + " changes this week");
    commitList.replaceChildren(...commits.map((commit) => {
      const li = document.createElement("li");
      const link = document.createElement("a");
      link.href = commit.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      const sha = document.createElement("code");
      sha.textContent = commit.sha.slice(0, 7);
      const text = document.createElement("span");
      text.textContent = commit.message;
      const when = document.createElement("time");
      when.dateTime = commit.date;
      when.textContent = fmtAgo(Date.now() - Date.parse(commit.date));
      link.append(sha, text, when);
      li.append(link);
      return li;
    }));
    renderMode();
  }

  // ------------------------------------------------------------ lifecycle
  if (rail) {
    rail.replaceChildren(...STAGES.map(([key, label]) => {
      const li = document.createElement("li");
      li.dataset.stage = key;
      const name = document.createElement("span");
      name.textContent = label;
      const value = document.createElement("small");
      li.append(name, value);
      return li;
    }));
    setRail(-1);
  }
  if (feed && !feed.children.length) {
    feed.append(Object.assign(document.createElement("li"), {className: "thought-empty", textContent: "Listening for the first signal…"}));
  }
  sizeTrace();
  if (window.ResizeObserver && traceCanvas) new ResizeObserver(sizeTrace).observe(traceCanvas);
  startTrace();
  renderMode();
  syncAsk();
  checkHealth();
  loadCommits();
  window.setInterval(checkHealth, HEALTH_INTERVAL_MS);
  window.setInterval(loadCommits, COMMITS_INTERVAL_MS);
  window.setInterval(renderMode, 1000);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    startTrace();
    checkHealth();
    loadCommits();
  });
})();
