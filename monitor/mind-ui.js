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

  // --------------------------------------------- biological neuron catalogue
  // This reference catalogue is separate from live LIF runtime telemetry.
  const taxonomyGroups = [
    {title: "By brain region", items: [
      ["Cerebellum", "≈ 69 billion", "≈ 80% of reference total"],
      ["Cerebral cortex", "≈ 16 billion", "≈ 19% of reference total"],
      ["Rest of brain", "≈ 700 million", "Brainstem, thalamus, basal ganglia and others"]
    ]},
    {title: "By function", items: [
      ["Interneurons", "Local processing", "Connect neurons within CNS circuits"],
      ["Sensory afferents", "Receptor → CNS", "Carry touch, vision, hearing, taste, smell and pain signals"],
      ["Motor efferents", "CNS → effectors", "Carry commands to muscles and glands"],
      ["Projection neurons", "Long-range", "Connect distant brain and spinal-cord regions"],
      ["Neuromodulatory", "Circuit regulation", "Adjust network state and responsiveness"]
    ]},
    {title: "By structure", items: [
      ["Multipolar", "One axon · many dendrites", "Common in the mature human CNS"],
      ["Bipolar", "One axon · one dendrite", "Specialized sensory pathways"],
      ["Pseudounipolar", "One bifurcating process", "Many primary sensory neurons"],
      ["Unipolar", "One process", "Uncommon in mature humans; developmental context"]
    ]},
    {title: "By neurotransmitter", items: [
      ["Glutamatergic", "Glutamate", "Major excitatory class · ≈ 80% of cerebral cortex neurons"],
      ["GABAergic", "GABA", "Major inhibitory class · ≈ 15–20% of cerebral cortex neurons"],
      ["Dopaminergic", "Dopamine", "Midbrain estimate ≈ 400k–600k neurons"],
      ["Serotonergic", "Serotonin", "Raphe nuclei in brainstem"],
      ["Cholinergic", "Acetylcholine", "Muscle activation, attention and memory"],
      ["Noradrenergic", "Norepinephrine", "Locus coeruleus; alertness and stress"],
      ["Glycinergic", "Glycine", "Important inhibitory signaling, especially spinal cord and brainstem"]
    ]}
  ];
  const taxonomyRoot = byId("neuron-taxonomy-grid");
  if (taxonomyRoot) {
    taxonomyRoot.replaceChildren(...taxonomyGroups.map((group) => {
      const card = el("article", "taxonomy-card");
      card.append(el("h3", "", group.title));
      const list = el("ul", "taxonomy-items");
      group.items.forEach(([name, value, detail]) => {
        const item = el("li", "taxonomy-item");
        const top = el("div", "taxonomy-item-top");
        top.append(el("b", "", name), el("span", "", value));
        item.append(top, el("p", "", detail));
        list.append(item);
      });
      card.append(list);
      return card;
    }));
  }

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

  // The overview and compact neural endpoints intentionally have different
  // envelopes. Accept both shapes so a harmless response-wrapper change cannot
  // make the entire workbench look empty.
  const neuralState = () => {
    const organism = currentPayload?.organism || {};
    return organism.continuous_runtime?.organism?.neural
      || organism.neural
      || organism.continuous_runtime?.neural
      || null;
  };
  const networkData = () => {
    const neural = neuralState();
    if (neural?.network && typeof neural.network === "object") return neural.network;
    return Array.isArray(neural?.neurons) ? neural : null;
  };
  const neuronData = () => {
    const network = networkData();
    if (Array.isArray(network?.neurons)) return network.neurons;
    if (Array.isArray(network?.neuron_states)) {
      return network.neuron_states.map((item) => ({...item, id: item.id || item.identifier}));
    }
    return [];
  };
  const synapseData = () => {
    const network = networkData();
    if (Array.isArray(network?.synapses)) return network.synapses;
    if (Array.isArray(network?.connections)) return network.connections;
    return [];
  };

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
      // Known source identifiers use curated display positions. New source
      // neurons are placed deterministically around a ring instead of stacking
      // invisibly at the canvas centre.
      const index = neurons.indexOf(neuron);
      const angle = (Math.PI * 2 * index / Math.max(1, neurons.length)) - Math.PI / 2;
      const fallback = [0.5 + Math.cos(angle) * 0.36, 0.5 + Math.sin(angle) * 0.36];
      const [x, y] = nodePositions[neuron.id] || fallback;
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
      const angle = Math.atan2(to.y - from.y, to.x - from.x);
      const arrowX = to.x - Math.cos(angle) * 12;
      const arrowY = to.y - Math.sin(angle) * 12;
      ctx.beginPath();
      ctx.moveTo(arrowX, arrowY);
      ctx.lineTo(arrowX - Math.cos(angle - 0.45) * 6, arrowY - Math.sin(angle - 0.45) * 6);
      ctx.lineTo(arrowX - Math.cos(angle + 0.45) * 6, arrowY - Math.sin(angle + 0.45) * 6);
      ctx.closePath();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fill();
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
      if (firing) {
        ctx.beginPath();
        ctx.arc(point.x, point.y, radius + 5, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(154,229,200,.35)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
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
      if (!selected) panel.replaceChildren(el("span", "", "Waiting for authenticated live neuron telemetry…"));
      else panel.replaceChildren(el("b", "", nodeNames[selected.id] || selected.id), el("code", "", selected.id), statGrid([
        ["Membrane", Number(selected.membrane_potential_mV || 0).toFixed(2) + " mV"],
        ["Spikes", Number(selected.spike_count || 0).toLocaleString()],
        ["Input gain", Number(selected.input_gain || 0).toFixed(3)],
        ["Last spike", selected.last_spike_time_ms == null ? "—" : Number(selected.last_spike_time_ms).toFixed(1) + " ms"]
      ]));
    }
    if (!list) return;
    if (!neurons.length) {
      list.replaceChildren(el("span", "neuron-list-empty", "No neuron records in the latest runtime snapshot."));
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
      if (!selected) panel.replaceChildren(el("span", "", "Waiting for live synapse telemetry…"));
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
      list.replaceChildren(el("span", "neuron-list-empty", "No synapse records in the latest runtime snapshot."));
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
    updateRegionActivity(organism);
    syncRenderLoop();
  }

  function updateRegionActivity(organism) {
    const grid = byId("region-bars-grid");
    const summary = byId("activity-budget-summary");
    if (!grid) return;
    const regions = organism?.multi_region;
    const ctrl = organism?.activity_controller;
    if (!regions && !ctrl) {
      const tile = el("article", "system-tile");
      tile.append(el("div", "system-name", "Multi-region telemetry"), el("div", "system-state", "Waiting for live runtime snapshot"));
      grid.replaceChildren(tile);
      if (summary) summary.textContent = "Target ≤ 10.0% active";
      return;
    }
    const targetPct = Number(ctrl?.target_activity ?? 0.1) * 100;
    const globalPct = Number(ctrl?.global_rolling_activity ?? 0) * 100;
    const budgetPct = Number(ctrl?.effective_budget ?? ctrl?.target_activity ?? 0.1) * 100;
    if (summary) {
      summary.textContent = "Global " + globalPct.toFixed(1) + "% · Budget " + budgetPct.toFixed(1) + "% (target ≤ " + targetPct.toFixed(1) + "%)";
    }
    const regionMap = ctrl?.region_rolling_activity || {};
    const names = Array.isArray(regions?.region_ids) && regions.region_ids.length
      ? regions.region_ids
      : Object.keys(regionMap);
    const tiles = [];
    const meta = el("article", "system-tile");
    meta.append(
      el("div", "system-name", "144-neuron substrate"),
      el("div", "system-state",
        String(regions?.total_neurons ?? 144) + " neurons · "
        + String(regions?.projection_count ?? 6) + " projections · expansions "
        + String(ctrl?.expansions ?? 0))
    );
    tiles.push(meta);
    names.forEach((regionId) => {
      const rate = Number(regionMap[regionId] ?? 0);
      const tile = el("article", "system-tile");
      const track = el("div", "bar-track");
      const fill = el("div", "bar-fill");
      fill.style.width = Math.max(0, Math.min(100, rate * 100)) + "%";
      track.append(fill);
      tile.append(
        el("div", "system-name", "region · " + String(regionId).replaceAll("_", " ")),
        track,
        el("div", "system-state", (rate * 100).toFixed(1) + "% rolling")
      );
      tiles.push(tile);
    });
    const motor = organism?.multi_region_motor_decode;
    if (motor && typeof motor === "object") {
      const mTile = el("article", "system-tile");
      mTile.append(
        el("div", "system-name", "motor spike decoder"),
        el("div", "system-state",
          "action " + String(motor.action ?? 0)
          + " · L:" + String(motor.left_spikes ?? 0)
          + " R:" + String(motor.right_spikes ?? 0)
          + " · conf " + Number(motor.confidence ?? 0).toFixed(2))
      );
      tiles.push(mTile);
    }
    grid.replaceChildren(...tiles);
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
    if (signedIn) selectView(document.body.classList.contains("public-view") ? "brain" : "chat");
    else syncRenderLoop();
  }
  if (dashboard) new MutationObserver(syncSurface).observe(dashboard, {attributes: true, attributeFilter: ["hidden"]});
  loginToggle?.addEventListener("click", () => openLogin(loginPanel.hidden));
  byId("public-sign-in")?.addEventListener("click", () => openLogin(true));
  byId("public-neural-open")?.addEventListener("click", () => {
    document.body.classList.add("public-view");
    if (dashboard) dashboard.hidden = false;
    selectView("brain");
  });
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
  window.addEventListener("organism:open-view", (event) => {
    const view = event.detail?.view;
    if (typeof view === "string" && view) selectView(view);
  });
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
