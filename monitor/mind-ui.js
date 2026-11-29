(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const dashboard = byId("dashboard");
  const publicHome = byId("public-home");
  const loginPanel = byId("login-panel");
  const loginScrim = byId("login-scrim");
  const loginToggle = byId("owner-login-toggle");
  const sidebar = byId("sidebar");
  const sidebarScrim = byId("sidebar-scrim");

  // -------------------------------------------------- source-verified modules
  const moduleSets = {
    active: [
      ["Continuous in-memory runtime", "The composition-owned loop advances without request or LLM calls.", "runtime.py · bounded RAM"],
      ["12-neuron developmental LIF substrate", "Membrane state, spike counters and event propagation are inspectable.", "development/program.py"],
      ["Excitatory and inhibitory synapses", "Source-defined weighted connections carry delayed events.", "neural/simulation.py"],
      ["STDP-inspired synaptic plasticity", "Spike timing changes bounded weights under a developmental gate.", "development/program.py"],
      ["Homeostatic regulation", "Activity regulation adjusts input gain within configured bounds.", "neural/homeostasis.py"],
      ["Connectivity growth and pruning", "Development adds candidate projections and can prune unused connections.", "development/program.py"],
      ["Synthetic sensory event path", "Tactile, vestibular, auditory, vision, proprioception and interoception are simulated inputs.", "organism_loop.py"],
      ["Attention and working memory", "A bounded workspace and attention selection condition each loop tick.", "organism_loop.py"],
      ["Episodic engram circuit", "Sparse cue binding, partial completion and interference controls are implemented.", "neural/episodic.py"],
      ["Prediction and feedback", "A software world model receives observed outcome and prediction error.", "organism_loop.py"],
      ["Learned action selection", "A fixed allowlist selects actions in the simulated body.", "action_selection.py"],
      ["Internal scheduling and resource limits", "Backpressure, tick budgets, health and bounded traces are enforced.", "runtime.py"]
    ],
    partial: [
      ["Owner-scoped long-term memory", "Consent-aware volatile personal memory is separate from the organism's synthetic episodic memory.", "LIMITED SOFTWARE MODEL"],
      ["Hippocampal-inspired engram", "A sparse episodic circuit exists; it is not a full hippocampal formation or human autobiographical memory.", "PARTIAL MAPPING"],
      ["Cerebellar-inspired adaptive control", "A forward controller and prediction-error adaptation exist, not a modeled cerebellum.", "PARTIAL MAPPING"],
      ["Visual pathway", "A synthetic visual modality and LIF input channel exist; no camera frames enter the neural network.", "SYNTHETIC INPUT ONLY"],
      ["Auditory pathway", "A synthetic auditory modality and LIF input channel exist; no microphone or audio encoder is connected.", "SYNTHETIC INPUT ONLY"],
      ["Text language interface", "An optional replaceable model adapter handles language requests; it is not the brain.", "OPTIONAL PROVIDER"],
      ["Safe self-development", "Proposal authoring and isolated checks are opt-in and require human review.", "OWNER REVIEW REQUIRED"],
      ["2D sensor-mapped navigation", "A bounded single-static-obstacle evaluation simulator is separate from the continuous organism loop.", "EXPERIMENTAL · NOT INTEGRATED"]
    ],
    dormant: [
      ["Live visual perception", "No camera stream is encoded into the organism.", "NOT CONNECTED"],
      ["Live auditory perception", "No microphone or continuous audio encoder is connected.", "NOT BUILT"],
      ["Physical touch and vestibular sensing", "Current signals are synthetic fixtures, not physical devices.", "NOT CONNECTED"],
      ["Affective and emotional appraisal", "No integrated affective-state circuit is implemented.", "NOT BUILT"],
      ["Intrinsic needs and motivation", "No autonomous biological-style drive system is implemented.", "NOT BUILT"],
      ["Hypothalamus / brainstem circuits", "No dedicated neural circuit for these structures is implemented.", "NOT BUILT"],
      ["Physical embodiment and motor control", "The body and navigation environments are simulated; no actuator is connected.", "SIMULATION ONLY"],
      ["Speech and voice generation", "Browser speech synthesis can read replies aloud; no organism voice model exists.", "NOT BUILT"],
      ["Autonomous source-code rewriting", "The organism cannot silently alter, adopt, merge or deploy its source.", "DISABLED BY DESIGN"],
      ["Whole-brain emulation or consciousness", "No complete human-brain model or evidence of subjective experience exists.", "NOT IMPLEMENTED"]
    ]
  };
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  Object.entries(moduleSets).forEach(([kind, items]) => {
    const root = byId(kind + "-module-grid");
    if (!root) return;
    root.replaceChildren(...items.map(([title, description, evidence]) => {
      const card = el("article", "module-card " + kind);
      const dot = el("span", "module-indicator");
      dot.setAttribute("aria-hidden", "true");
      const copy = el("div", "module-copy");
      const meta = el("div", "module-meta");
      meta.append(el("span", "", kind.toUpperCase()), el("span", "", evidence));
      copy.append(el("b", "", title), el("p", "", description), meta);
      card.append(dot, copy);
      return card;
    }));
    const count = byId(kind + "-count");
    if (count) count.textContent = items.length;
  });

  // ------------------------------------------------------------ navigation
  const tabs = Array.from(document.querySelectorAll(".view-tab"));
  const setSidebar = (open) => {
    document.body.classList.toggle("sidebar-open", open);
    sidebarScrim.hidden = !open;
  };
  function selectView(name) {
    tabs.forEach((tab) => {
      const selected = tab.dataset.view === name;
      tab.classList.toggle("is-active", selected);
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    document.querySelectorAll(".view-panel").forEach((panel) => {
      panel.hidden = panel.id !== name + "-view";
    });
    setSidebar(false);
    if (name === "chat") byId("chat-input")?.focus({preventScroll: true});
    syncRenderLoop();
    window.dispatchEvent(new CustomEvent("organism:view", {detail: {view: name}}));
  }
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => selectView(tab.dataset.view));
    tab.addEventListener("keydown", (event) => {
      const forward = event.key === "ArrowDown" || event.key === "ArrowRight";
      const backward = event.key === "ArrowUp" || event.key === "ArrowLeft";
      if (!forward && !backward) return;
      event.preventDefault();
      const next = tabs[(tabs.indexOf(tab) + (forward ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      selectView(next.dataset.view);
    });
  });
  byId("sidebar-open")?.addEventListener("click", () => setSidebar(true));
  byId("sidebar-close")?.addEventListener("click", () => setSidebar(false));
  sidebarScrim?.addEventListener("click", () => setSidebar(false));
  window.addEventListener("organism:new-chat", () => selectView("chat"));

  // ------------------------------------------------------ live LIF network
  // Display positions only (fractions of the canvas, inputs left → output right);
  // neuron identifiers, synapses and values all come from the runtime snapshot.
  const nodePositions = {
    sensory_visual: [0.10, 0.12], sensory_auditory: [0.10, 0.27], sensory_tactile: [0.10, 0.42],
    sensory_proprioceptive: [0.10, 0.57], sensory_vestibular: [0.10, 0.72], sensory_interoceptive: [0.10, 0.87],
    integration: [0.38, 0.42], association: [0.58, 0.22], sequence: [0.58, 0.62],
    inhibitory: [0.38, 0.82], prediction: [0.74, 0.42], motor: [0.90, 0.58]
  };
  const nodeNames = {
    sensory_tactile: "Tactile input", sensory_vestibular: "Vestibular input", sensory_auditory: "Auditory input",
    sensory_visual: "Visual input", sensory_proprioceptive: "Proprioceptive input", sensory_interoceptive: "Interoceptive input",
    integration: "Integration", association: "Association", sequence: "Sequence",
    prediction: "Prediction", inhibitory: "Inhibitory", motor: "Motor output"
  };
  const SPIKE_WINDOW_MS = 180;

  const root = byId("brain-visual");
  const canvas = byId("brain-canvas");
  const ctx = canvas ? canvas.getContext("2d", {alpha: true}) : null;
  let currentPayload = null;
  let selectedNeuron = "integration";
  let selectedSynapse = null;
  let projectedNodes = [];
  let projectedEdges = [];
  let frameHandle = 0;
  let lastFrameTime = 0;
  let pixelWidth = 900;
  let pixelHeight = 600;

  const neuralState = () => currentPayload?.organism?.continuous_runtime?.organism?.neural || null;
  const networkData = () => neuralState()?.network || null;
  const neuronData = () => (Array.isArray(networkData()?.neurons) ? networkData().neurons : []);
  const synapseData = () => (Array.isArray(networkData()?.synapses) ? networkData().synapses : []);

  function resizeCanvas() {
    if (!canvas || !ctx) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    pixelWidth = rect.width;
    pixelHeight = rect.height;
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function spikeAge(neuron, network) {
    const latest = neuralState()?.last_activity?.spikes;
    if (Array.isArray(latest) && latest.includes(neuron.id)) return 0;
    if (neuron.last_spike_time_ms === null || neuron.last_spike_time_ms === undefined) return Infinity;
    return Math.max(0, Number(network?.time_ms || 0) - Number(neuron.last_spike_time_ms));
  }

  function drawScene() {
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, pixelWidth, pixelHeight);
    const network = networkData();
    const neurons = neuronData();
    const neuronById = new Map(neurons.map((item) => [item.id, item]));
    const positions = new Map();
    neurons.forEach((neuron) => {
      const [x, y] = nodePositions[neuron.id] || [0.5, 0.5];
      positions.set(neuron.id, {x: pixelWidth * x, y: pixelHeight * (0.04 + y * 0.88)});
    });
    projectedEdges = [];
    synapseData().filter((edge) => edge.active !== false).forEach((edge) => {
      const from = positions.get(edge.source);
      const to = positions.get(edge.target);
      if (!from || !to) return;
      const selected = edge.id === selectedSynapse;
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.strokeStyle = edge.polarity === "inhibitory"
        ? (selected ? "rgba(232,190,130,.95)" : "rgba(218,174,116,.55)")
        : (selected ? "rgba(150,230,200,.95)" : "rgba(126,207,176,.5)");
      ctx.lineWidth = Math.max(1, Math.min(3.5, 0.8 + Math.abs(Number(edge.weight || 0)) * 1.6)) + (selected ? 1.5 : 0);
      ctx.stroke();
      projectedEdges.push({id: edge.id, start: from, end: to});
      const source = neuronById.get(edge.source);
      const age = source ? spikeAge(source, network) : Infinity;
      if (age <= SPIKE_WINDOW_MS) {
        const t = Math.min(1, age / SPIKE_WINDOW_MS);
        ctx.beginPath();
        ctx.arc(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t, 3.3, 0, Math.PI * 2);
        ctx.fillStyle = "#effff6";
        ctx.fill();
      }
    });
    projectedNodes = [];
    neurons.forEach((neuron) => {
      const point = positions.get(neuron.id);
      if (!point) return;
      const firing = spikeAge(neuron, network) <= SPIKE_WINDOW_MS;
      const selected = neuron.id === selectedNeuron;
      const radius = selected ? 10 : firing ? 8 : 6;
      ctx.beginPath();
      ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = firing ? "#d8ffe9" : "#85cbb0";
      ctx.fill();
      ctx.strokeStyle = selected ? "#f4d89d" : "rgba(220,255,239,.7)";
      ctx.lineWidth = selected ? 2.5 : 1;
      ctx.stroke();
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillStyle = "#b9c4cc";
      ctx.textAlign = "center";
      ctx.fillText(neuron.id.replaceAll("_", " "), point.x, point.y + 23);
      projectedNodes.push({id: neuron.id, x: point.x, y: point.y, r: radius});
    });
    if (!neurons.length) {
      ctx.fillStyle = "#8a96a3";
      ctx.font = "13px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("Waiting for the live neural network…", pixelWidth / 2, pixelHeight / 2);
    }
  }

  const statGrid = (rows) => {
    const stats = el("div", "neuron-inspect-grid");
    rows.forEach(([name, value, colour]) => {
      const item = el("div");
      const metric = el("strong", "", value);
      if (colour) metric.style.color = colour;
      item.append(el("small", "", name), metric);
      stats.append(item);
    });
    return stats;
  };

  function syncChipList(list, items, idKey, selectedId, build, update) {
    const same = list.children.length === items.length
      && items.every((item, index) => list.children[index]?.dataset[idKey] === item.id);
    if (!same) list.replaceChildren(...items.map(build));
    items.forEach((item, index) => {
      const button = list.children[index];
      button.classList.toggle("selected", item.id === selectedId);
      button.setAttribute("aria-pressed", String(item.id === selectedId));
      update(button, item);
    });
  }

  function updateSelectedNeuron() {
    const list = byId("neuron-list");
    const panel = byId("selected-neuron");
    const neurons = neuronData();
    const edges = synapseData().filter((edge) => edge.active !== false);
    const connectedIds = new Set(edges.flatMap((edge) => [edge.source, edge.target]));
    const connected = neurons.filter((neuron) => connectedIds.has(neuron.id)).length;
    const summary = byId("network-summary");
    if (summary) summary.textContent = neurons.length
      ? neurons.length + " neurons · " + connected + " connected · " + (neurons.length - connected) + " isolated · " + edges.length + " active synapses"
      : "Waiting for live network data";
    if (!neurons.some((neuron) => neuron.id === selectedNeuron)) selectedNeuron = neurons[0]?.id || "integration";
    const selected = neurons.find((neuron) => neuron.id === selectedNeuron);
    if (panel) {
      if (!selected) panel.replaceChildren(el("span", "", "Sign in to inspect live neuron state."));
      else panel.replaceChildren(el("b", "", nodeNames[selected.id] || selected.id), el("code", "", selected.id), statGrid([
        ["Membrane", Number(selected.membrane_potential_mV || 0).toFixed(2) + " mV"],
        ["Spikes", Number(selected.spike_count || 0).toLocaleString()],
        ["Input gain", Number(selected.input_gain || 0).toFixed(3)],
        ["Last spike", selected.last_spike_time_ms == null ? "—" : Number(selected.last_spike_time_ms).toFixed(1) + " ms"]
      ]));
    }
    if (!list) return;
    if (!neurons.length) {
      list.replaceChildren(el("span", "neuron-list-empty", "Live unit list appears after sign-in."));
      return;
    }
    syncChipList(list, neurons, "neuronId", selectedNeuron, (neuron) => {
      const button = el("button", "neuron-chip");
      button.type = "button";
      button.dataset.neuronId = neuron.id;
      button.append(el("i", "neuron-chip-dot"), el("span", "", neuron.id.replaceAll("_", " ")), el("b"));
      button.addEventListener("click", () => { selectedNeuron = neuron.id; updateSelectedNeuron(); });
      return button;
    }, (button, neuron) => { button.querySelector("b").textContent = Number(neuron.spike_count || 0).toLocaleString(); });
  }

  function updateSelectedSynapse() {
    const synapses = synapseData();
    const panel = byId("selected-synapse");
    const list = byId("synapse-list");
    if (!synapses.some((item) => item.id === selectedSynapse)) selectedSynapse = synapses[0]?.id || null;
    const selected = synapses.find((item) => item.id === selectedSynapse);
    if (panel) {
      if (!selected) panel.replaceChildren(el("span", "", "Live synapse state appears after owner sign-in."));
      else {
        const delta = Number(selected.weight_delta || 0);
        panel.replaceChildren(el("b", "", selected.source + " → " + selected.target), el("code", "", selected.id), statGrid([
          ["Weight", Number(selected.weight || 0).toFixed(4)],
          ["Initial", Number(selected.initial_weight || 0).toFixed(4)],
          ["Δ weight", (delta >= 0 ? "+" : "") + delta.toFixed(4), delta >= 0 ? "#7fd8b7" : "#d9b77c"],
          ["Polarity", String(selected.polarity || "unknown").toUpperCase()],
          ["Delay", String(selected.delay_steps ?? "—") + " steps"],
          ["State", selected.active ? "ACTIVE" : "PRUNED"]
        ]));
      }
    }
    if (!list) return;
    if (!synapses.length) {
      list.replaceChildren(el("span", "neuron-list-empty", "Live synapse list appears after sign-in."));
      return;
    }
    syncChipList(list, synapses, "synapseId", selectedSynapse, (synapse) => {
      const button = el("button", "neuron-chip synapse-chip");
      button.type = "button";
      button.dataset.synapseId = synapse.id;
      button.append(el("i", "neuron-chip-dot " + (synapse.polarity === "inhibitory" ? "inhibitory" : "excitatory")),
        el("span", "", synapse.id.replaceAll("_", " ")), el("b"));
      button.addEventListener("click", () => { selectedSynapse = synapse.id; updateSelectedSynapse(); });
      return button;
    }, (button, synapse) => { button.querySelector("b").textContent = Number(synapse.weight || 0).toFixed(1); });
  }

  function setSnapshot(payload) {
    currentPayload = payload;
    const network = networkData();
    const runtime = payload?.organism?.continuous_runtime || {};
    const organism = runtime.organism || {};
    const observability = organism.observability || {};
    const activity = organism.neural?.last_activity || {};
    const setText = (id, value) => { const node = byId(id); if (node) node.textContent = value; };
    const badge = byId("brain-live-badge");
    if (badge) {
      const state = !network ? "preview" : runtime.state === "running" ? "live" : "paused";
      badge.className = "brain-live-badge " + state;
      badge.textContent = !network ? "PREVIEW" : runtime.state === "running" ? "LIVE RUNTIME" : String(runtime.state || "SNAPSHOT").toUpperCase();
    }
    const count = (value) => (network ? Number(value || 0).toLocaleString() : "—");
    setText("brain-simulation-time", network ? "SIM " + network.simulation_step + " · " + Number(network.time_ms).toFixed(0) + " ms" : "WAITING FOR NETWORK");
    setText("brain-neuron-count", network?.neuron_count ?? "—");
    setText("brain-synapse-count", network?.synapse_count ?? "—");
    setText("brain-active-synapses", network ? count(network.active_synapse_count) + " active" : "—");
    setText("brain-spike-count", count(network?.total_spikes));
    setText("brain-learning-count", network ? count(network.changed_synapse_count) + " changed" : "—");
    setText("brain-weight-change", network ? Number(network.total_absolute_weight_change || 0).toFixed(3) : "—");
    setText("brain-experience-count", count(network?.experience_count));
    setText("brain-episode-count", count(observability.episodic_memory_count ?? organism.episodes));
    setText("brain-working-count", count(observability.working_memory_items ?? organism.working_memory?.item_count));
    setText("brain-action-updates", count(observability.action_learning_updates ?? organism.action_selection?.updates));
    setText("brain-plasticity-gate", network ? Number(network.plasticity_gate || 0).toFixed(3) : "—");
    setText("brain-maturity", network ? (Number(network.maturity || 0) * 100).toFixed(1) + "%" : "—");
    setText("brain-activity-line", network
      ? String(activity.modality || "internal") + " input · " + (Array.isArray(activity.spikes) ? activity.spikes.length : 0)
        + " spikes · action " + String(activity.action ?? "—") + " · prediction error " + Number(activity.prediction_error || 0).toFixed(3)
        + " · reward " + Number(activity.reward || 0).toFixed(3)
      : "Live network data appears after the first snapshot.");
    setText("brain-runtime-state", network
      ? "RUNTIME " + String(runtime.state || "SNAPSHOT").toUpperCase() + " · " + String(runtime.health || "STATUS").toUpperCase()
      : "AWAITING OWNER SESSION");
    setText("brain-tick", "TICK " + String(runtime.tick_count ?? "—"));
    updateSelectedNeuron();
    updateSelectedSynapse();
    syncRenderLoop();
  }

  const isVisible = () => Boolean(root && root.getClientRects().length > 0 && !document.hidden);
  function renderLoop(now) {
    if (!isVisible()) { frameHandle = 0; return; }
    if (now - lastFrameTime >= 33) {
      drawScene();
      lastFrameTime = now;
    }
    frameHandle = window.requestAnimationFrame(renderLoop);
  }
  function syncRenderLoop() {
    if (!isVisible()) {
      if (frameHandle) window.cancelAnimationFrame(frameHandle);
      frameHandle = 0;
      return;
    }
    resizeCanvas();
    if (!frameHandle) {
      lastFrameTime = 0;
      frameHandle = window.requestAnimationFrame(renderLoop);
    }
  }

  if (canvas && ctx) {
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(resizeCanvas).observe(canvas);
    else window.addEventListener("resize", resizeCanvas);
    canvas.addEventListener("click", (event) => {
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      const hit = projectedNodes.slice().reverse().find((node) => Math.hypot(node.x - x, node.y - y) <= node.r + 7);
      if (hit) {
        selectedNeuron = hit.id;
        updateSelectedNeuron();
        return;
      }
      const edgeHit = projectedEdges.slice().reverse().find((item) => {
        const dx = item.end.x - item.start.x;
        const dy = item.end.y - item.start.y;
        const t = Math.max(0, Math.min(1, ((x - item.start.x) * dx + (y - item.start.y) * dy) / (dx * dx + dy * dy || 1)));
        return Math.hypot(x - (item.start.x + t * dx), y - (item.start.y + t * dy)) < 8;
      });
      if (edgeHit) {
        selectedSynapse = edgeHit.id;
        updateSelectedSynapse();
      }
    });
  }

  // ------------------------------------------------- developing-view trace
  let traceItems = [];
  let traceCursor = 0;
  const stream = byId("code-stream");
  const traceLine = ([kind, text, meta]) => {
    const row = el("div", "trace-line");
    row.append(el("span", "trace-kind", kind), el("span", "trace-text", text), el("span", "trace-meta", meta || ""));
    return row;
  };
  function showTraceItem() {
    if (!stream || traceItems.length === 0 || stream.closest("[hidden]")) return;
    stream.querySelector(".trace-empty")?.remove();
    stream.append(traceLine(traceItems[traceCursor % traceItems.length]));
    traceCursor += 1;
    while (stream.children.length > 9) stream.firstElementChild.remove();
  }
  const loopItem = (runtime) => ["LOOP", "ContinuousOrganismRuntime · " + (runtime.state || "snapshot"), "tick " + (runtime.tick_count ?? "—")];
  const neuralItem = (neural) => ["NEURAL", "DevelopmentalProgram · " + (neural.neuron_count ?? neural.network?.neuron_count ?? "—")
    + " neurons / " + (neural.synapse_count ?? neural.network?.synapse_count ?? "—") + " synapses",
  (neural.total_spikes ?? neural.network?.total_spikes ?? 0) + " spikes"];
  function updateOverviewTrace(payload) {
    const organism = payload?.organism || {};
    const runtime = organism.continuous_runtime || {};
    const loop = runtime.organism || {};
    const neural = loop.neural || {};
    const associations = organism.associative_memory || {};
    traceItems = [
      loopItem(runtime),
      neuralItem(neural),
      ["LEARN", "Experience events · " + (neural.experience_count ?? 0), "bounded plasticity"],
      ["SIGNAL", "Processed events · " + (runtime.processed_events ?? 0), "pending " + (runtime.pending_events ?? 0)],
      ["MEMORY", "Synthetic episodes · " + (loop.episodes ?? 0), "process RAM"],
      ["WORKING", "Workspace items · " + (loop.working_memory?.item_count ?? "bounded"), "volatile state"],
      ["ACTION", "Selection updates · " + (loop.action_selection?.updates ?? 0), "fixed allowlist"],
      ["ASSOC", "Associative links · " + (associations.association_count ?? 0), "co-activations " + (associations.coactivations ?? 0)],
      ["HEALTH", "Runtime health · " + (runtime.health || "unknown"), "dropped " + (runtime.dropped_events ?? 0)]
    ];
    if (stream) {
      stream.replaceChildren(...traceItems.slice(0, 6).map(traceLine));
      traceCursor = 6;
    }
  }
  function updateNeuralTrace(payload) {
    if (traceItems.length === 0) return;
    const runtime = payload?.organism?.continuous_runtime || {};
    const neural = runtime.organism?.neural || {};
    traceItems[0] = loopItem(runtime);
    traceItems[1] = neuralItem(neural);
    traceItems[2] = ["LEARN", "Experience events · " + (neural.experience_count ?? neural.network?.experience_count ?? 0),
      "weight deltas " + (neural.network?.changed_synapse_count ?? 0)];
    if (runtime.health) traceItems[8] = ["HEALTH", "Runtime health · " + runtime.health, "live telemetry"];
  }
  window.setInterval(showTraceItem, 1600);

  // -------------------------------------------------------- surface + login
  function openLogin(open) {
    loginPanel.hidden = !open;
    loginScrim.hidden = !open;
    if (open) window.setTimeout(() => byId("login-username")?.focus(), 30);
  }
  function syncSurface() {
    const signedIn = Boolean(dashboard && !dashboard.hidden);
    document.body.classList.toggle("signed-in", signedIn);
    if (publicHome) publicHome.hidden = signedIn;
    if (loginToggle) loginToggle.hidden = signedIn;
    openLogin(false);
    setSidebar(false);
    if (signedIn) selectView("chat");
    else syncRenderLoop();
  }
  if (dashboard) new MutationObserver(syncSurface).observe(dashboard, {attributes: true, attributeFilter: ["hidden"]});
  loginToggle?.addEventListener("click", () => openLogin(loginPanel.hidden));
  byId("public-sign-in")?.addEventListener("click", () => openLogin(true));
  byId("login-close")?.addEventListener("click", () => openLogin(false));
  loginScrim?.addEventListener("click", () => openLogin(false));
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!loginPanel.hidden) openLogin(false);
    else if (document.body.classList.contains("sidebar-open")) setSidebar(false);
  });

  document.addEventListener("visibilitychange", syncRenderLoop);
  window.addEventListener("organism:snapshot", (event) => {
    const payload = event.detail || {};
    setSnapshot(payload);
    updateNeuralTrace(payload);
  });
  window.addEventListener("organism:overview", (event) => updateOverviewTrace(event.detail || {}));
  window.addEventListener("organism:signed-out", () => {
    setSnapshot({});
    traceItems = [];
    traceCursor = 0;
    if (stream) stream.replaceChildren(el("div", "trace-empty", "Waiting for an authenticated runtime snapshot…"));
  });
  window.addEventListener("pagehide", () => { if (frameHandle) window.cancelAnimationFrame(frameHandle); });

  document.querySelectorAll(".copy-command").forEach((button) => {
    button.addEventListener("click", async () => {
      const command = button.dataset.copy || "";
      const feedback = byId("copy-feedback");
      try {
        if (!navigator.clipboard || !window.isSecureContext) throw new Error("clipboard unavailable");
        await navigator.clipboard.writeText(command);
        if (feedback) feedback.textContent = "Copied: " + command;
      } catch {
        if (feedback) feedback.textContent = "Clipboard unavailable. Select and copy manually: " + command;
      }
    });
  });

  syncSurface();
  setSnapshot({});
})();
