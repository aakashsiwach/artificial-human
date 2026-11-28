(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const dashboard = byId("dashboard");
  const publicHome = byId("public-home");
  const brainVisual = byId("brain-visual");
  const publicHost = byId("public-brain-host");
  const dashboardHost = byId("brain-view-host");
  const loginPanel = byId("login-panel");
  const loginScrim = byId("login-scrim");
  const loginToggle = byId("owner-login-toggle");
  const refreshButton = byId("refresh-button");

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
      ["Speech and voice generation", "No speech synthesis or active voice interface is connected.", "NOT BUILT"],
      ["Autonomous source-code rewriting", "The organism cannot silently alter, adopt, merge or deploy its source.", "DISABLED BY DESIGN"],
      ["Whole-brain emulation or consciousness", "No complete human-brain model or evidence of subjective experience exists.", "NOT IMPLEMENTED"]
    ]
  };

  Object.entries(moduleSets).forEach(([kind, items]) => {
    const root = byId(kind + "-module-grid");
    if (!root) return;
    root.replaceChildren();
    items.forEach((item) => {
      const card = document.createElement("article");
      card.className = "module-card " + kind;
      const dot = document.createElement("span");
      dot.className = "module-indicator";
      dot.setAttribute("aria-hidden", "true");
      const copy = document.createElement("div");
      copy.className = "module-copy";
      const title = document.createElement("b");
      title.textContent = item[0];
      const description = document.createElement("p");
      description.textContent = item[1];
      const meta = document.createElement("div");
      meta.className = "module-meta";
      const status = document.createElement("span");
      status.textContent = kind.toUpperCase();
      const evidence = document.createElement("span");
      evidence.textContent = item[2];
      meta.append(status, evidence);
      copy.append(title, description, meta);
      card.append(dot, copy);
      root.append(card);
    });
    const count = byId(kind + "-count");
    if (count) count.textContent = items.length;
  });

  function selectView(name) {
    document.querySelectorAll(".view-tab").forEach((tab) => {
      const selected = tab.dataset.view === name;
      tab.classList.toggle("is-active", selected);
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    document.querySelectorAll(".view-panel").forEach((panel) => {
      panel.hidden = panel.id !== name + "-view";
    });
    if (refreshButton) refreshButton.hidden = name !== "developing";
    syncRenderLoop();
  }

  document.querySelectorAll(".view-tab").forEach((tab) => {
    tab.addEventListener("click", () => selectView(tab.dataset.view));
    tab.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const tabs = Array.from(document.querySelectorAll(".view-tab"));
      const index = tabs.indexOf(tab);
      const next = tabs[(index + (event.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      selectView(next.dataset.view);
    });
  });

  const moduleStatus = {
    frontal: {status:"partial", detail:"Prediction and motor-output units are present; a frontal-cortex circuit is not."},
    parietal: {status:"partial", detail:"Synthetic tactile and proprioceptive inputs have approximate display positions; no parietal lobe is simulated."},
    temporal: {status:"partial", detail:"A synthetic auditory input and sequence unit exist; no temporal-lobe model is implemented."},
    occipital: {status:"partial", detail:"A synthetic visual input unit exists; no live visual pathway is connected."},
    insula: {status:"partial", detail:"An interoceptive input unit exists; no insular circuit is implemented."},
    hippocampus: {status:"partial", detail:"A separate engram circuit provides limited episodic binding and retrieval."},
    cerebellum: {status:"partial", detail:"Adaptive forward-control software exists outside the LIF network; no cerebellar circuit is modeled."},
    brainstem: {status:"dormant", detail:"No dedicated brainstem neural circuit is implemented."},
    hypothalamus: {status:"dormant", detail:"No hypothalamic or integrated intrinsic-drive circuit is implemented."}
  };

  const nodePositions = {
    sensory_tactile: [-0.18, 0.42, 0.24],
    sensory_vestibular: [-0.02, 0.24, -0.35],
    sensory_auditory: [-0.46, 0.12, 0.36],
    sensory_visual: [-0.76, 0.17, -0.04],
    sensory_proprioceptive: [0.05, 0.38, -0.34],
    sensory_interoceptive: [-0.02, -0.02, -0.04],
    integration: [0.02, 0.25, 0.02],
    association: [0.23, 0.30, -0.08],
    sequence: [-0.30, -0.16, -0.10],
    prediction: [0.43, 0.26, 0.03],
    inhibitory: [0.05, -0.20, 0.28],
    motor: [0.68, 0.06, 0.05]
  };

  const nodeDescriptors = {
    sensory_tactile: ["Tactile input", "Parietal-side display position"],
    sensory_vestibular: ["Vestibular input", "Posterior sensory display position"],
    sensory_auditory: ["Auditory input", "Temporal-side display position"],
    sensory_visual: ["Visual input", "Occipital-side display position"],
    sensory_proprioceptive: ["Proprioceptive input", "Parietal-side display position"],
    sensory_interoceptive: ["Interoceptive input", "Deep sensory display position"],
    integration: ["Integration", "Distributed integration unit"],
    association: ["Association", "Association unit"],
    sequence: ["Sequence", "Sequence unit"],
    prediction: ["Prediction", "Prediction unit"],
    inhibitory: ["Inhibitory", "Inhibitory unit"],
    motor: ["Motor output", "Motor-output unit"]
  };

  const regions = [
    ["frontal", "Frontal", "Prediction + motor"],
    ["parietal", "Parietal", "Touch + proprioception"],
    ["temporal", "Temporal", "Auditory + sequence"],
    ["occipital", "Occipital", "Synthetic vision"],
    ["insula", "Insula", "Interoception"],
    ["hippocampus", "Hippocampal", "Episodic engram"],
    ["cerebellum", "Cerebellar", "Adaptive control"],
    ["brainstem", "Brainstem", "Not implemented"],
    ["hypothalamus", "Hypothalamic", "Not implemented"]
  ];

  const root = brainVisual;
  const canvas = byId("brain-canvas");
  const ctx = canvas ? canvas.getContext("2d", {alpha:true}) : null;
  let currentPayload = null;
  let autoRotate = !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  let showConnections = true;
  let showNeurons = true;
  let yaw = 0.0;
  let pitch = 0.16;
  let zoom = 1;
  let drag = null;
  let selectedNeuron = "integration";
  let selectedSynapse = null;
  let projectedEdges = [];
  let projectedNodes = [];
  let frameHandle = 0;
  let resizeObserver = null;
  let pixelWidth = 900;
  let pixelHeight = 600;
  let lastFrameTime = 0;
  // Brain state from living.js. Pulses are drawn only for real events (heartbeat
  // replies, processing stages of an in-flight request, weight changes, commits).
  let brainMode = "connecting";
  let pulses = [];
  const MODE_TINT = {
    connecting: [120, 160, 170], waking: [110, 150, 175], thinking: [96, 200, 176],
    processing: [128, 150, 255], learning: [232, 192, 120], evolving: [176, 150, 240],
    flatline: [120, 124, 130]
  };
  const STAGE_POSITIONS = {
    perceive: [-0.66, 0.18, 0.02], recall: [-0.22, -0.12, 0.30], attend: [0.08, 0.52, 0.02],
    hold: [0.40, 0.36, 0.0], predict: [0.58, 0.22, 0.0], decide: [0.70, 0.08, 0.0],
    speak: [-0.05, -0.06, 0.48]
  };
  let lastStage = null;

  const makeEllipsoid = (center, radii, material, foldScale, bands) => {
    const rows = 20;
    const columns = 34;
    const vertices = [];
    const triangles = [];
    for (let i = 0; i <= rows; i++) {
      const phi = -Math.PI / 2 + Math.PI * i / rows;
      for (let j = 0; j <= columns; j++) {
        const theta = 2 * Math.PI * j / columns;
        const ridge = foldScale * (
          0.60 * Math.sin(bands * theta + 1.4 * Math.sin(5 * phi))
          + 0.27 * Math.sin((bands + 7) * theta - 8 * phi)
          + 0.13 * Math.cos(15 * phi + 3 * theta)
        );
        const latitude = Math.max(0, Math.cos(phi));
        const scale = 1 + ridge * latitude;
        vertices.push([
          center[0] + radii[0] * Math.cos(phi) * Math.cos(theta) * scale,
          center[1] + radii[1] * Math.sin(phi) * (1 + ridge * 0.26),
          center[2] + radii[2] * Math.cos(phi) * Math.sin(theta) * scale,
          ridge
        ]);
      }
    }
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < columns; j++) {
        const a = i * (columns + 1) + j;
        const b = a + columns + 1;
        triangles.push([a, b, a + 1, material], [a + 1, b, b + 1, material]);
      }
    }
    return {vertices, triangles};
  };

  const makeBrainStem = () => {
    const vertices = [];
    const triangles = [];
    const rings = 18;
    const sides = 24;
    for (let r = 0; r <= rings; r++) {
      const t = r / rings;
      const y = -0.28 - 0.56 * t;
      const rx = 0.115 * (1 - 0.30 * t) + 0.012 * Math.sin(t * Math.PI);
      const rz = 0.105 * (1 - 0.22 * t);
      for (let s = 0; s <= sides; s++) {
        const a = 2 * Math.PI * s / sides;
        vertices.push([-0.16 - 0.06 * t + rx * Math.cos(a), y, rz * Math.sin(a), 0]);
      }
    }
    for (let r = 0; r < rings; r++) {
      for (let s = 0; s < sides; s++) {
        const a = r * (sides + 1) + s;
        const b = a + sides + 1;
        triangles.push([a, b, a + 1, "stem"], [a + 1, b, b + 1, "stem"]);
      }
    }
    return {vertices, triangles};
  };

  const meshes = [];
  [-1, 1].forEach((side) => {
    meshes.push(makeEllipsoid([0.03, 0.12, side * 0.38], [0.81, 0.57, 0.36], side < 0 ? "cortexA" : "cortexB", 0.045, 13));
  });
  meshes.push(makeEllipsoid([-0.55, -0.40, 0], [0.31, 0.20, 0.52], "cerebellum", 0.05, 26));
  meshes.push(makeBrainStem());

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

  function rotatePoint(point) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = point[0] * cy + point[2] * sy;
    const z1 = -point[0] * sy + point[2] * cy;
    const y = point[1] * cp - z1 * sp;
    const z = point[1] * sp + z1 * cp;
    return [x, y, z];
  }

  function projectRotated(p) {
    const camera = 4.1;
    const factor = camera / Math.max(2.0, camera - p[2]);
    // Fit whichever dimension is tighter; the model is ~1.8 units wide and ~1.5 tall.
    const scale = Math.min(pixelWidth * 0.42, pixelHeight * 0.53) * zoom;
    return {x:pixelWidth/2+p[0]*scale*factor,y:pixelHeight*0.49-p[1]*scale*factor,z:p[2],scale:factor};
  }

  function project(point) {
    return projectRotated(rotatePoint(point));
  }

  function shade(hex, amount) {
    const n = parseInt(hex.slice(1), 16);
    const r = Math.max(0, Math.min(255, (n >> 16) + amount));
    const g = Math.max(0, Math.min(255, ((n >> 8) & 255) + amount));
    const b = Math.max(0, Math.min(255, (n & 255) + amount));
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function networkData() {
    return currentPayload?.organism?.continuous_runtime?.organism?.neural?.network || null;
  }

  function neuronData() {
    const network = networkData();
    return Array.isArray(network?.neurons) ? network.neurons : [];
  }

  function synapseData() {
    const network = networkData();
    return Array.isArray(network?.synapses) ? network.synapses : [];
  }

  function nodePosition(id) {
    return nodePositions[id] || [0, 0, 0];
  }

  function recentSpike(neuron, network) {
    if (!neuron || !network) return 0;
    const latestSpikes = currentPayload?.organism?.continuous_runtime?.organism?.neural?.last_activity?.spikes;
    if (Array.isArray(latestSpikes) && latestSpikes.includes(neuron.id)) return 1;
    if (neuron.last_spike_time_ms === null || neuron.last_spike_time_ms === undefined) return 0;
    const age = Math.max(0, Number(network.time_ms || 0) - Number(neuron.last_spike_time_ms));
    return age <= 180 ? Math.max(0, 1 - age / 180) : 0;
  }

  function drawScene(now, deltaMs = 16) {
    if (!canvas || !ctx) return;
    const rotationRate = brainMode === "flatline" ? 0 : brainMode === "processing" ? 0.00019 : 0.000085;
    if (autoRotate && !drag) yaw += deltaMs * rotationRate;
    ctx.clearRect(0, 0, pixelWidth, pixelHeight);
    const glow = ctx.createRadialGradient(pixelWidth * 0.51, pixelHeight * 0.47, 12, pixelWidth * 0.51, pixelHeight * 0.47, Math.min(pixelWidth, pixelHeight) * 0.62);
    glow.addColorStop(0, "rgba(93,144,145,.15)");
    glow.addColorStop(0.62, "rgba(53,92,107,.045)");
    glow.addColorStop(1, "rgba(6,14,24,0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, pixelWidth, pixelHeight);

    const triangles = [];
    meshes.forEach((mesh) => {
      mesh.triangles.forEach((tri) => {
        const a = rotatePoint(mesh.vertices[tri[0]]);
        const b = rotatePoint(mesh.vertices[tri[1]]);
        const c = rotatePoint(mesh.vertices[tri[2]]);
        const pa = projectRotated(a);
        const pb = projectRotated(b);
        const pc = projectRotated(c);
        const depth = (a[2] + b[2] + c[2]) / 3;
        const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const nz = ux * vy - uy * vx;
        const length = Math.hypot(nx, ny, nz) || 1;
        const diffuse = Math.max(0, (nx * -0.28 + ny * 0.66 + Math.abs(nz) * 0.70) / length);
        const rim = 1 - Math.abs(nz) / length;
        const material = tri[3];
        const modeTint = MODE_TINT[brainMode] || MODE_TINT.thinking;
        const tint = material === "stem" ? modeTint.map((v) => v * 0.85)
          : material === "cerebellum" ? modeTint.map((v, i) => v * (i === 2 ? 1.05 : 0.9)) : modeTint;
        const relief = (mesh.vertices[tri[0]][3] + mesh.vertices[tri[1]][3] + mesh.vertices[tri[2]][3]) / 3;
        const light = 0.55 + 0.45 * diffuse + relief * 4;
        const back = depth < 0 ? 0.55 : 1;
        const vitality = brainMode === "flatline" ? 0.45 : brainMode === "connecting" || brainMode === "waking" ? 0.7 : 1;
        const alpha = (0.035 + 0.20 * rim * rim + 0.05 * diffuse) * back * vitality;
        const rgb = tint.map((v) => Math.round(Math.min(255, v * light)));
        triangles.push({depth, pa, pb, pc,
          fill:"rgba(" + rgb.join(",") + "," + alpha.toFixed(3) + ")",
          edge:"rgba(" + rgb.join(",") + "," + ((0.035 + 0.16 * rim) * back).toFixed(3) + ")"});
      });
    });
    triangles.sort((a, b) => a.depth - b.depth);
    triangles.forEach((tri) => {
      ctx.beginPath();
      ctx.moveTo(tri.pa.x, tri.pa.y);
      ctx.lineTo(tri.pb.x, tri.pb.y);
      ctx.lineTo(tri.pc.x, tri.pc.y);
      ctx.closePath();
      ctx.fillStyle = tri.fill;
      ctx.fill();
      ctx.strokeStyle = tri.edge;
      ctx.lineWidth = 0.5;
      ctx.stroke();
    });
    drawPulses(now);
    drawConnections(now);
    drawNeurons();
    drawAnatomyLabels();
  }

  function drawPulses(now) {
    pulses = pulses.filter((pulse) => now - pulse.start < pulse.duration);
    const base = Math.min(pixelWidth, pixelHeight);
    pulses.forEach((pulse) => {
      const t = (now - pulse.start) / pulse.duration;
      const p = project(pulse.position);
      const colour = pulse.colour;
      if (pulse.kind === "ripple") {
        const radius = base * (0.04 + pulse.reach * t);
        ctx.beginPath();
        ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(" + colour + "," + (0.55 * (1 - t)).toFixed(3) + ")";
        ctx.lineWidth = 2.2 * (1 - t) + 0.4;
        ctx.stroke();
      } else {
        const radius = base * 0.11 * (0.6 + 0.4 * Math.sin(Math.PI * t));
        const glow = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, radius);
        glow.addColorStop(0, "rgba(" + colour + "," + (0.55 * (1 - t * 0.6)).toFixed(3) + ")");
        glow.addColorStop(1, "rgba(" + colour + ",0)");
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
        ctx.fill();
        if (pulse.from) {
          const q = project(pulse.from);
          const u = Math.min(1, t * 1.8);
          ctx.beginPath();
          ctx.arc(q.x + (p.x - q.x) * u, q.y + (p.y - q.y) * u, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(" + colour + "," + (1 - t).toFixed(3) + ")";
          ctx.fill();
        }
      }
    });
  }

  function addPulse(detail) {
    const now = performance.now();
    if (pulses.length > 24) pulses.shift();
    const kind = detail?.kind;
    if (kind === "heartbeat") pulses.push({kind: "ripple", position: [0.02, 0.12, 0], colour: "142,227,190", start: now, duration: 1500, reach: 0.42});
    if (kind === "learning") pulses.push({kind: "ripple", position: [0.02, 0.2, 0], colour: "240,201,126", start: now, duration: 1800, reach: 0.5});
    if (kind === "evolve") {
      pulses.push({kind: "ripple", position: [0.02, 0.12, 0], colour: "190,165,255", start: now, duration: 2200, reach: 0.6});
      pulses.push({kind: "ripple", position: [0.02, 0.12, 0], colour: "190,165,255", start: now + 400, duration: 2200, reach: 0.6});
    }
    if (kind === "answer") pulses.push({kind: "ripple", position: STAGE_POSITIONS.speak, colour: "159,180,255", start: now, duration: 1600, reach: 0.35});
    if (kind === "stage" && STAGE_POSITIONS[detail.stage]) {
      pulses.push({kind: "glow", position: STAGE_POSITIONS[detail.stage], from: lastStage ? STAGE_POSITIONS[lastStage] : null,
        colour: "159,180,255", start: now, duration: 900});
      lastStage = detail.stage;
    }
    syncRenderLoop();
  }


  function drawConnections(now) {
    projectedEdges = [];
    if (!showConnections || !currentPayload) return;
    const network = networkData();
    if (!network) return;
    const neurons = new Map(neuronData().map((n) => [n.id, n]));
    synapseData().forEach((edge, index) => {
      if (edge.active === false) return;
      const start = project(nodePosition(edge.source));
      const end = project(nodePosition(edge.target));
      const a = neurons.get(edge.source);
      const b = neurons.get(edge.target);
      const activity = Math.max(recentSpike(a, network), recentSpike(b, network));
      const maxWeight = Math.max(1, Number(edge.initial_weight || 0), Number(edge.weight || 0), 180);
      const width = 0.65 + Math.min(2.0, Number(edge.weight || 0) / maxWeight * 1.7);
      const colour = edge.polarity === "inhibitory" ? "#b09acb" : "#74cdb0";
      const curve = {
        x: (start.x + end.x) / 2,
        y: (start.y + end.y) / 2 - 16 * Math.min(1, start.scale + end.scale) / 2
      };
      projectedEdges.push({id:edge.id,edge,start,end,curve});
      const selected = edge.id === selectedSynapse;
      ctx.beginPath();
      ctx.moveTo(start.x, start.y);
      ctx.quadraticCurveTo(curve.x, curve.y, end.x, end.y);
      ctx.strokeStyle = selected ? "#f0c87d" : colour;
      ctx.globalAlpha = selected ? 0.96 : 0.12 + 0.24 * (Number(edge.weight || 0) / maxWeight) + 0.52 * activity;
      ctx.lineWidth = width + activity * 1.6 + (selected ? 1.6 : 0);
      ctx.setLineDash(edge.polarity === "inhibitory" ? [4,4] : []);
      ctx.stroke();
      ctx.setLineDash([]);
      if (Math.abs(Number(edge.weight_delta || 0)) > 0.0001) {
        ctx.beginPath();
        ctx.arc(curve.x, curve.y, 1.5 + Math.min(3, Math.abs(Number(edge.weight_delta)) * 0.15), 0, Math.PI * 2);
        ctx.fillStyle = "#e6bd78";
        ctx.globalAlpha = 0.74;
        ctx.fill();
      }
      if (activity > 0.08) {
        const t = ((now / 950 + index * 0.17) % 1);
        const u = 1 - t;
        const x = u*u*start.x + 2*u*t*curve.x + t*t*end.x;
        const y = u*u*start.y + 2*u*t*curve.y + t*t*end.y;
        ctx.beginPath();
        ctx.arc(x, y, 2 + activity * 2.0, 0, Math.PI * 2);
        ctx.fillStyle = colour;
        ctx.globalAlpha = activity;
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    });
  }

  function drawNeurons() {
    projectedNodes = [];
    if (!showNeurons) return;
    const network = networkData();
    const neurons = neuronData();
    if (!network || neurons.length === 0) {
      projectedNodes = [];
      Object.values(nodePositions).forEach((position) => {
        const p = project(position);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(160,190,196,.22)";
        ctx.strokeStyle = "rgba(205,225,228,.45)";
        ctx.lineWidth = 0.8;
        ctx.fill();
        ctx.stroke();
      });
      return;
    }
    projectedNodes = neurons.map((neuron) => {
      const p = project(nodePosition(neuron.id));
      const activity = recentSpike(neuron, network);
      const potential = Number(neuron.membrane_potential_mV ?? -70);
      const depolarization = Math.max(0, Math.min(1, (potential + 70) / 25));
      const spikes = Number(neuron.spike_count || 0);
      const radius = 4 + depolarization * 2.4 + activity * 3;
      const selected = neuron.id === selectedNeuron;
      if (activity > 0.02 || selected) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, radius * (2.1 + activity), 0, Math.PI * 2);
        ctx.fillStyle = activity > 0 ? "rgba(111,216,183," + (0.05 + activity * 0.20) + ")" : "rgba(191,207,217,.05)";
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius + (selected ? 1.5 : 0), 0, Math.PI * 2);
      ctx.fillStyle = activity > 0.02 ? "#a3f0ce" : depolarization > 0.25 ? "#d9b77c" : spikes > 0 ? "#87aeb0" : "#7b8990";
      ctx.strokeStyle = selected ? "#f0d09a" : "rgba(226,238,237,.72)";
      ctx.lineWidth = selected ? 1.7 : 0.9;
      ctx.fill();
      ctx.stroke();
      if (selected) {
        ctx.font = "600 10px ui-monospace, monospace";
        ctx.fillStyle = "#e9f0ec";
        ctx.fillText(neuron.id.replaceAll("_", " "), p.x + 10, p.y - 10);
      }
      return {id:neuron.id,x:p.x,y:p.y,r:radius+8,activity,neuron};
    });
  }

  function drawAnatomyLabels() {
    const landmarks = [
      ["FRONTAL", [0.60, 0.26, 0.02]],
      ["PARIETAL", [0.08, 0.60, 0.02]],
      ["OCCIPITAL", [-0.66, 0.18, 0.02]],
      ["TEMPORAL", [-0.12, -0.10, 0.54]],
      ["CEREBELLUM", [-0.62, -0.46, 0.36]],
      ["BRAINSTEM", [-0.20, -0.80, 0.06]]
    ];
    ctx.save();
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "middle";
    landmarks.forEach(([label, point]) => {
      const projected = project(point);
      const facing = Math.max(0.25, Math.min(1, 0.6 + projected.z));
      const width = ctx.measureText(label).width + 12;
      ctx.globalAlpha = facing;
      ctx.fillStyle = "rgba(8,18,26,.72)";
      ctx.strokeStyle = "rgba(120,190,175,.35)";
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(projected.x - width / 2, projected.y - 9, width, 18, 9);
      else ctx.rect(projected.x - width / 2, projected.y - 9, width, 18);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "rgba(214,234,228,.92)";
      ctx.fillText(label, projected.x - width / 2 + 6, projected.y + 0.5);
    });
    ctx.globalAlpha = 1;
    ctx.restore();
  }

  function updateSelectedNeuron() {
    const list = byId("neuron-list");
    if (!list) return;
    const neurons = neuronData();
    if (!neurons.some((n) => n.id === selectedNeuron)) selectedNeuron = neurons[0]?.id || "integration";
    const selected = neurons.find((n) => n.id === selectedNeuron);
    const panel = byId("selected-neuron");
    if (panel) {
      panel.replaceChildren();
      if (!selected) {
        panel.textContent = "Sign in to inspect live neuron state.";
      } else {
        const title = document.createElement("b");
        title.textContent = nodeDescriptors[selected.id]?.[0] || selected.id;
        const id = document.createElement("code");
        id.textContent = selected.id;
        const stats = document.createElement("div");
        stats.className = "neuron-inspect-grid";
        [
          ["Membrane", Number(selected.membrane_potential_mV || 0).toFixed(2) + " mV"],
          ["Spikes", Number(selected.spike_count || 0).toLocaleString()],
          ["Input gain", Number(selected.input_gain || 0).toFixed(3)],
          ["Last spike", selected.last_spike_time_ms == null ? "—" : Number(selected.last_spike_time_ms).toFixed(1) + " ms"]
        ].forEach(([name,value]) => {
          const item = document.createElement("div");
          const label = document.createElement("small");
          label.textContent = name;
          const metric = document.createElement("strong");
          metric.textContent = value;
          item.append(label, metric);
          stats.append(item);
        });
        panel.append(title, id, stats);
      }
    }
    const sameTopology = list.children.length === neurons.length
      && neurons.every((neuron, index) => list.children[index]?.dataset.neuronId === neuron.id);
    if (!sameTopology) {
      list.replaceChildren();
      neurons.forEach((neuron) => {
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.neuronId = neuron.id;
        button.className = "neuron-chip" + (neuron.id === selectedNeuron ? " selected" : "");
        const dot = document.createElement("i");
        dot.className = "neuron-chip-dot";
        const copy = document.createElement("span");
        copy.textContent = neuron.id.replaceAll("_", " ");
        const count = document.createElement("b");
        count.textContent = Number(neuron.spike_count || 0).toLocaleString();
        button.append(dot, copy, count);
        button.addEventListener("click", () => { selectedNeuron = neuron.id; updateSelectedNeuron(); });
        list.append(button);
      });
    } else {
      neurons.forEach((neuron, index) => {
        const button = list.children[index];
        button.classList.toggle("selected", neuron.id === selectedNeuron);
        const count = button.querySelector("b");
        if (count) count.textContent = Number(neuron.spike_count || 0).toLocaleString();
      });
    }
  }

  function updateSelectedSynapse() {
    const synapses = synapseData();
    if (!synapses.some((item) => item.id === selectedSynapse)) selectedSynapse = synapses[0]?.id || null;
    const selected = synapses.find((item) => item.id === selectedSynapse);
    const panel = byId("selected-synapse");
    const list = byId("synapse-list");
    if (panel) {
      panel.replaceChildren();
      if (!selected) {
        panel.textContent = "Live synapse state appears after owner sign-in.";
      } else {
        const title = document.createElement("b");
        title.textContent = selected.source + " → " + selected.target;
        const id = document.createElement("code");
        id.textContent = selected.id;
        const stats = document.createElement("div");
        stats.className = "neuron-inspect-grid";
        [
          ["Weight",Number(selected.weight || 0).toFixed(4)],
          ["Initial",Number(selected.initial_weight || 0).toFixed(4)],
          ["Δ weight",(Number(selected.weight_delta || 0) >= 0 ? "+" : "") + Number(selected.weight_delta || 0).toFixed(4)],
          ["Polarity",String(selected.polarity || "unknown").toUpperCase()],
          ["Delay",String(selected.delay_steps ?? "—") + " steps"],
          ["State",selected.active ? "ACTIVE" : "PRUNED"]
        ].forEach(([name,value]) => {
          const item = document.createElement("div");
          const label = document.createElement("small"); label.textContent = name;
          const metric = document.createElement("strong"); metric.textContent = value;
          if (name === "Δ weight") metric.style.color = Number(selected.weight_delta || 0) >= 0 ? "#7fd8b7" : "#d9b77c";
          item.append(label,metric); stats.append(item);
        });
        panel.append(title,id,stats);
      }
    }
    if (list) {
      const sameTopology = list.children.length === synapses.length
        && synapses.every((synapse, index) => list.children[index]?.dataset.synapseId === synapse.id);
      if (!sameTopology) {
        list.replaceChildren();
        synapses.forEach((synapse) => {
          const button = document.createElement("button");
          button.type = "button";
          button.dataset.synapseId = synapse.id;
          button.className = "neuron-chip synapse-chip" + (synapse.id === selectedSynapse ? " selected" : "");
          const dot = document.createElement("i"); dot.className = "neuron-chip-dot " + (synapse.polarity === "inhibitory" ? "inhibitory" : "excitatory");
          const copy = document.createElement("span"); copy.textContent = synapse.id.replaceAll("_"," ");
          const value = document.createElement("b"); value.textContent = Number(synapse.weight || 0).toFixed(1);
          button.append(dot,copy,value);
          button.addEventListener("click",() => { selectedSynapse = synapse.id; updateSelectedSynapse(); });
          list.append(button);
        });
      } else {
        synapses.forEach((synapse, index) => {
          const button = list.children[index];
          button.classList.toggle("selected", synapse.id === selectedSynapse);
          const value = button.querySelector("b");
          if (value) value.textContent = Number(synapse.weight || 0).toFixed(1);
        });
      }
    }
  }

  function updateRegionBoard() {
    const board = byId("region-board");
    if (!board) return;
    board.replaceChildren();
    regions.forEach(([key,label,subtitle]) => {
      const data = moduleStatus[key];
      const item = document.createElement("article");
      item.className = "region-status " + data.status;
      const top = document.createElement("div");
      top.className = "region-status-top";
      const title = document.createElement("b");
      title.textContent = label;
      const status = document.createElement("span");
      status.textContent = data.status === "dormant" ? "NOT BUILT" : "PARTIAL MAP";
      top.append(title, status);
      const name = document.createElement("small");
      name.textContent = subtitle;
      const detail = document.createElement("p");
      detail.textContent = data.detail;
      item.append(top, name, detail);
      board.append(item);
    });
  }

  function setSnapshot(payload) {
    currentPayload = payload;
    const network = networkData();
    const runtime = payload?.organism?.continuous_runtime || {};
    const organism = runtime.organism || {};
    const neural = organism.neural || {};
    const observability = organism.observability || {};
    const activity = neural.last_activity || {};
    const badge = byId("brain-live-badge");
    const preview = !network;
    if (preview) {
      projectedNodes = [];
      projectedEdges = [];
      selectedNeuron = "integration";
      selectedSynapse = null;
    }
    if (badge) {
      badge.className = "brain-live-badge " + (preview ? "preview" : runtime.state === "running" ? "live" : "paused");
      badge.textContent = preview ? "PREVIEW" : runtime.state === "running" ? "LIVE RUNTIME" : String(runtime.state || "SNAPSHOT").toUpperCase();
    }
    const setText = (id,value) => { const node=byId(id); if(node) node.textContent=value; };
    setText("brain-simulation-time", network ? "SIM " + network.simulation_step + " · " + Number(network.time_ms).toFixed(0) + " ms" : "SIGN IN TO LOAD NETWORK");
    setText("brain-neuron-count", network?.neuron_count ?? "—");
    setText("brain-synapse-count", network?.synapse_count ?? "—");
    setText("brain-active-synapses", network ? Number(network.active_synapse_count || 0).toLocaleString() + " active" : "—");
    setText("brain-spike-count", Number(network?.total_spikes || 0).toLocaleString());
    setText("brain-learning-count", network ? Number(network.changed_synapse_count || 0).toLocaleString() + " changed" : "—");
    setText("brain-weight-change", network ? Number(network.total_absolute_weight_change || 0).toFixed(3) : "—");
    setText("brain-experience-count", network ? Number(network.experience_count || 0).toLocaleString() : "—");
    setText("brain-episode-count", network ? Number(observability.episodic_memory_count ?? organism.episodes ?? 0).toLocaleString() : "—");
    setText("brain-working-count", network ? Number(observability.working_memory_items ?? organism.working_memory?.item_count ?? 0).toLocaleString() : "—");
    setText("brain-action-updates", network ? Number(observability.action_learning_updates ?? organism.action_selection?.updates ?? 0).toLocaleString() : "—");
    setText("brain-plasticity-gate", network ? Number(network.plasticity_gate || 0).toFixed(3) : "—");
    setText("brain-maturity", network ? (Number(network.maturity || 0) * 100).toFixed(1) + "%" : "—");
    const predictionError = Number(activity.prediction_error || 0);
    setText("brain-activity-line", network
      ? String(activity.modality || "internal") + " input · " + (Array.isArray(activity.spikes) ? activity.spikes.length : 0)
        + " spikes · action " + String(activity.action ?? "—") + " · prediction error " + predictionError.toFixed(3)
        + " · reward " + Number(activity.reward || 0).toFixed(3)
      : "Illustrative anatomy only — live network data appears after owner sign-in.");
    setText("brain-runtime-state", network
      ? "RUNTIME " + String(runtime.state || "SNAPSHOT").toUpperCase() + " · " + String(runtime.health || "STATUS").toUpperCase()
      : "AWAITING OWNER SESSION");
    setText("brain-tick", "TICK " + String(runtime.tick_count ?? "—"));
    updateSelectedNeuron();
    updateSelectedSynapse();
    if (canvas) resizeCanvas();
    syncRenderLoop();
  }

  function renderLoop(now) {
    if (!root || root.getClientRects().length === 0 || document.hidden) {
      frameHandle = 0;
      return;
    }
    if (now - lastFrameTime >= 33) {
      const delta = lastFrameTime ? now - lastFrameTime : 33;
      drawScene(now, Math.min(50, delta));
      lastFrameTime = now;
    }
    frameHandle = window.requestAnimationFrame(renderLoop);
  }

  function syncRenderLoop() {
    const visible = Boolean(root && root.getClientRects().length > 0 && !document.hidden);
    if (!visible) {
      if (frameHandle) window.cancelAnimationFrame(frameHandle);
      frameHandle = 0;
      return;
    }
    if (!frameHandle) {
      lastFrameTime = 0;
      frameHandle = window.requestAnimationFrame(renderLoop);
    }
  }

  function syncSurface() {
    const signedIn = dashboard && !dashboard.hidden;
    if (publicHome) publicHome.hidden = signedIn;
    if (loginToggle) loginToggle.hidden = signedIn;
    if (loginPanel) loginPanel.hidden = true;
    if (loginScrim) loginScrim.hidden = true;
    if (refreshButton) refreshButton.hidden = true;
    if (brainVisual) {
      const desiredHost = signedIn ? dashboardHost : publicHost;
      if (desiredHost && brainVisual.parentElement !== desiredHost) desiredHost.appendChild(brainVisual);
    }
    if (signedIn) selectView("brain");
    resizeCanvas();
    syncRenderLoop();
  }

  if (dashboard) {
    const observer = new MutationObserver(syncSurface);
    observer.observe(dashboard,{attributes:true,attributeFilter:["hidden"]});
  }
  syncSurface();
  updateRegionBoard();

  function openLogin(open) {
    loginPanel.hidden = !open;
    loginScrim.hidden = !open;
    if (open) {
      const input = byId("login-username");
      if (input) window.setTimeout(() => input.focus(), 60);
    }
  }
  if (loginToggle) loginToggle.addEventListener("click", () => openLogin(loginPanel.hidden));
  if (loginScrim) loginScrim.addEventListener("click", () => openLogin(false));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && loginPanel && !loginPanel.hidden) openLogin(false);
  });

  let traceItems = [];
  let traceCursor = 0;
  function addTrace(kind, text, meta) {
    const row = document.createElement("div");
    row.className = "trace-line";
    const label = document.createElement("span");
    label.className = "trace-kind";
    label.textContent = kind;
    const value = document.createElement("span");
    value.className = "trace-text";
    value.textContent = text;
    const tail = document.createElement("span");
    tail.className = "trace-meta";
    tail.textContent = meta || "";
    row.append(label, value, tail);
    return row;
  }
  function showTraceItem() {
    const stream = byId("code-stream");
    if (!stream || traceItems.length === 0) return;
    if (stream.querySelector(".trace-empty")) stream.replaceChildren();
    const item = traceItems[traceCursor % traceItems.length];
    stream.append(addTrace(item[0], item[1], item[2]));
    traceCursor += 1;
    while (stream.children.length > 9) stream.removeChild(stream.firstElementChild);
    stream.scrollTop = stream.scrollHeight;
  }
  function updateOverviewTrace(payload) {
    const organism = payload?.organism || {};
    const runtime = organism.continuous_runtime || {};
    const loop = runtime.organism || {};
    const neural = loop.neural || {};
    const working = loop.working_memory || {};
    const action = loop.action_selection || {};
    const associations = organism.associative_memory || {};
    traceItems = [
      ["LOOP", "ContinuousOrganismRuntime · " + (runtime.state || "snapshot"), "tick " + (runtime.tick_count ?? "—")],
      ["NEURAL", "DevelopmentalProgram · " + (neural.neuron_count ?? "—") + " neurons / " + (neural.synapse_count ?? "—") + " synapses", (neural.total_spikes ?? 0) + " spikes"],
      ["LEARN", "Experience events · " + (neural.experience_count ?? 0), "bounded plasticity"],
      ["SIGNAL", "Processed events · " + (runtime.processed_events ?? 0), "pending " + (runtime.pending_events ?? 0)],
      ["MEMORY", "Synthetic episodes · " + (loop.episodes ?? 0), "process RAM"],
      ["WORKING", "Workspace items · " + (working.item_count ?? "bounded"), "volatile state"],
      ["ACTION", "Selection updates · " + (action.updates ?? 0), "fixed allowlist"],
      ["ASSOC", "Associative links · " + (associations.association_count ?? 0), "co-activations " + (associations.coactivations ?? 0)],
      ["HEALTH", "Runtime health · " + (runtime.health || "unknown"), "dropped " + (runtime.dropped_events ?? 0)]
    ];
    const stream = byId("code-stream");
    if (stream) {
      stream.replaceChildren();
      traceCursor = 0;
      for (let i = 0; i < Math.min(6, traceItems.length); i++) showTraceItem();
    }
  }
  function updateNeuralTrace(payload) {
    if (traceItems.length === 0) return;
    const runtime = payload?.organism?.continuous_runtime || {};
    const loop = runtime.organism || {};
    const neural = loop.neural || {};
    if (traceItems[0]) traceItems[0] = ["LOOP", "ContinuousOrganismRuntime · " + (runtime.state || "snapshot"), "tick " + (runtime.tick_count ?? "—")];
    if (traceItems[1]) traceItems[1] = ["NEURAL", "DevelopmentalProgram · " + (neural.neuron_count ?? "—") + " neurons / " + (neural.synapse_count ?? "—") + " synapses", (neural.total_spikes ?? 0) + " spikes"];
    if (traceItems[2]) traceItems[2] = ["LEARN", "Experience events · " + (neural.experience_count ?? 0), "weight deltas " + (neural.network?.changed_synapse_count ?? 0)];
    if (traceItems[8]) traceItems[8] = ["HEALTH", "Runtime health · " + (runtime.health || "unknown"), "live telemetry"];
  }

  if (canvas && ctx) {
    resizeCanvas();
    if (typeof ResizeObserver !== "undefined") {
      const observer = new ResizeObserver(resizeCanvas);
      observer.observe(canvas);
    } else window.addEventListener("resize", resizeCanvas);
    canvas.addEventListener("pointerdown", (event) => {
      drag = {x:event.clientX,y:event.clientY};
      canvas.setPointerCapture?.(event.pointerId);
      canvas.classList.add("dragging");
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!drag) return;
      yaw += (event.clientX - drag.x) * 0.008;
      pitch = Math.max(-1.35, Math.min(1.35, pitch + (event.clientY - drag.y) * 0.006));
      drag.x = event.clientX;
      drag.y = event.clientY;
    });
    const finishDrag = () => { drag=null; canvas.classList.remove("dragging"); };
    canvas.addEventListener("pointerup", finishDrag);
    canvas.addEventListener("pointercancel", finishDrag);
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      zoom = Math.max(0.72, Math.min(1.45, zoom * (event.deltaY > 0 ? 0.93 : 1.07)));
      const slider = byId("brain-zoom");
      if (slider) slider.value = String(zoom);
    }, {passive:false});
    canvas.addEventListener("keydown", (event) => {
      const key = event.key;
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "+", "=", "-", "Home"].includes(key)) return;
      event.preventDefault();
      if (key === "ArrowLeft") yaw -= 0.12;
      else if (key === "ArrowRight") yaw += 0.12;
      else if (key === "ArrowUp") pitch = Math.min(1.35, pitch + 0.10);
      else if (key === "ArrowDown") pitch = Math.max(-1.35, pitch - 0.10);
      else if (key === "+" || key === "=") zoom = Math.min(1.45, zoom + 0.06);
      else if (key === "-") zoom = Math.max(0.72, zoom - 0.06);
      else if (key === "Home") { yaw = 0.0; pitch = 0.16; zoom = 1; }
      const control = byId("brain-zoom");
      if (control) control.value = String(zoom);
    });
    canvas.addEventListener("click", (event) => {
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left, y = event.clientY - rect.top;
      const hit = projectedNodes.slice().reverse().find((node) => Math.hypot(node.x-x,node.y-y) <= node.r+7);
      if (hit) {
        selectedNeuron = hit.id;
        updateSelectedNeuron();
        return;
      }
      const edgeHit = projectedEdges.slice().reverse().find((item) => {
        const dx = item.end.x - item.start.x;
        const dy = item.end.y - item.start.y;
        const length = dx*dx + dy*dy || 1;
        const t = Math.max(0,Math.min(1,((x-item.start.x)*dx+(y-item.start.y)*dy)/length));
        return Math.hypot(x-(item.start.x+t*dx),y-(item.start.y+t*dy)) < 10;
      });
      if (edgeHit) { selectedSynapse = edgeHit.id; updateSelectedSynapse(); }
    });
  }

  const rotateButton = byId("brain-rotate");
  if (rotateButton) rotateButton.addEventListener("click", () => {
    autoRotate = !autoRotate;
    rotateButton.textContent = autoRotate ? "AUTO ROTATE · ON" : "AUTO ROTATE · OFF";
    rotateButton.setAttribute("aria-pressed", String(autoRotate));
  });
  const connectionsButton = byId("brain-connections");
  if (connectionsButton) connectionsButton.addEventListener("click", () => {
    showConnections = !showConnections;
    connectionsButton.classList.toggle("is-active", showConnections);
    connectionsButton.setAttribute("aria-pressed", String(showConnections));
  });
  const neuronsButton = byId("brain-neurons");
  if (neuronsButton) neuronsButton.addEventListener("click", () => {
    showNeurons = !showNeurons;
    neuronsButton.classList.toggle("is-active", showNeurons);
    neuronsButton.setAttribute("aria-pressed", String(showNeurons));
  });
  const resetButton = byId("brain-reset");
  if (resetButton) resetButton.addEventListener("click", () => {
    yaw = 0.0; pitch = 0.16; zoom = 1;
    viewPresets.forEach(([id]) => byId(id)?.classList.toggle("is-active", id === "brain-view-lateral"));
    const slider = byId("brain-zoom");
    if (slider) slider.value = "1";
  });
  const slider = byId("brain-zoom");
  if (slider) slider.addEventListener("input", () => { zoom = Number(slider.value); });
  const viewPresets = [
    ["brain-view-lateral", 0.0, 0.16],
    ["brain-view-frontal", -Math.PI / 2, 0.12],
    ["brain-view-posterior", Math.PI / 2, 0.12],
    ["brain-view-superior", Math.PI / 2, 1.35]
  ];
  viewPresets.forEach(([id, presetYaw, presetPitch]) => {
    const button = byId(id);
    if (button) button.addEventListener("click", () => {
      yaw = presetYaw;
      pitch = presetPitch;
      viewPresets.forEach(([otherId]) => byId(otherId)?.classList.toggle("is-active", otherId === id));
    });
  });
  byId("brain-view-lateral")?.classList.add("is-active");

  document.addEventListener("visibilitychange", syncRenderLoop);
  window.addEventListener("organism:snapshot", (event) => {
    const payload = event.detail || {};
    setSnapshot(payload);
    updateNeuralTrace(payload);
  });
  window.addEventListener("organism:overview", (event) => updateOverviewTrace(event.detail || {}));
  window.addEventListener("organism:mode", (event) => {
    brainMode = String(event.detail?.mode || "thinking");
    if (brainMode !== "processing") lastStage = null;
  });
  window.addEventListener("organism:pulse", (event) => addPulse(event.detail || {}));
  window.addEventListener("organism:signed-out", () => {
    setSnapshot({});
    selectedSynapse = null;
    traceItems = [];
    traceCursor = 0;
    const stream = byId("code-stream");
    if (stream) {
      const empty = document.createElement("div");
      empty.className = "trace-empty";
      empty.textContent = "Waiting for an authenticated runtime snapshot…";
      stream.replaceChildren(empty);
    }
  });
  window.setInterval(showTraceItem, 1600);
  window.addEventListener("pagehide", () => {
    if (frameHandle) window.cancelAnimationFrame(frameHandle);
  });
  updateSelectedNeuron();
  syncRenderLoop();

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
})();
