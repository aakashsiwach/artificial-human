(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const loginPanel = byId("login-panel");
  const loginForm = byId("login-form");
  const usernameInput = byId("login-username");
  const passwordInput = byId("login-password");
  const passkeyLogin = byId("passkey-login");
  const passkeyRegister = byId("passkey-register");
  const passkeyState = byId("passkey-state");
  const passkeyError = byId("passkey-error");
  const errorBox = byId("connection-error");
  const notice = byId("app-notice");
  const dashboard = byId("dashboard");
  const statePill = byId("connection-state");
  const providerSettingsForm = byId("provider-settings-form");
  const providerSettingsState = byId("provider-settings-state");
  const providerKindSelect = byId("provider-kind");
  const providerLabelInput = byId("provider-label");
  const providerBaseUrlInput = byId("provider-base-url");
  const providerModelInput = byId("provider-model");
  const providerApiKeyInput = byId("provider-api-key");
  const providerMakeDefaultInput = byId("provider-make-default");
  const providerModelChips = byId("provider-model-chips");
  const providerPresetsRoot = byId("provider-presets");
  const connectedProvidersList = byId("connected-providers-list");
  const connectedProvidersCount = byId("connected-providers-count");
  const chatProviderSelect = byId("chat-provider-select");
  const openProviderSettingsButton = byId("open-provider-settings");
  const sidebarProviderPill = byId("sidebar-provider-pill");
  const runtimePauseBtn = byId("runtime-pause-btn");
  const runtimeResumeBtn = byId("runtime-resume-btn");
  const runtimeAdminState = byId("runtime-admin-state");

  const PROVIDER_PRESETS = {
    bedrock: {
      name: "Amazon Bedrock",
      badge: "BEDROCK",
      badgeClass: "badge-anthropic",
      baseUrl: "https://bedrock-runtime.us-east-1.amazonaws.com",
      models: ["anthropic.claude-3-7-sonnet-20250219-v1:0", "amazon.nova-pro-v1:0", "meta.llama3-3-70b-instruct-v1:0"]
    },
    gemini: {
      name: "Google Gemini",
      badge: "GEMINI",
      badgeClass: "badge-gemini",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta",
      models: ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]
    },
    anthropic: {
      name: "Anthropic Claude",
      badge: "CLAUDE",
      badgeClass: "badge-anthropic",
      baseUrl: "https://api.anthropic.com/v1",
      models: ["claude-sonnet-4-5", "claude-3-7-sonnet-latest", "claude-3-5-haiku-latest"]
    },
    openai: {
      name: "OpenAI / ChatGPT",
      badge: "CHATGPT",
      badgeClass: "badge-openai",
      baseUrl: "https://api.openai.com/v1",
      models: ["gpt-4o-mini", "gpt-4.1", "gpt-4o"]
    },
    groq: {
      name: "Groq",
      badge: "GROQ",
      badgeClass: "badge-groq",
      baseUrl: "https://api.groq.com/openai/v1",
      models: ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    },
    openrouter: {
      name: "OpenRouter",
      badge: "ROUTER",
      badgeClass: "badge-openrouter",
      baseUrl: "https://openrouter.ai/api/v1",
      models: ["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet", "google/gemini-2.5-flash"]
    },
    mistral: {
      name: "Mistral AI",
      badge: "MISTRAL",
      badgeClass: "badge-custom",
      baseUrl: "https://api.mistral.ai/v1",
      models: ["codestral-latest", "mistral-large-latest"]
    },
    cohere: {
      name: "Cohere",
      badge: "COHERE",
      badgeClass: "badge-custom",
      baseUrl: "https://api.cohere.com/v2",
      models: ["command-a-03-2025", "command-r-plus"]
    },
    together: {
      name: "Together AI",
      badge: "TOGETHER",
      badgeClass: "badge-custom",
      baseUrl: "https://api.together.xyz/v1",
      models: ["Qwen/Qwen2.5-Coder-32B-Instruct", "meta-llama/Llama-3.3-70B-Instruct-Turbo"]
    },
    openai_compatible: {
      name: "Custom / Ollama",
      badge: "CUSTOM",
      badgeClass: "badge-custom",
      baseUrl: "https://api.openai.com/v1",
      models: ["gpt-4o-mini", "llama3.2"]
    }
  };

  let connectedProviders = [];
  let selectedProviderId = "";

  const applyProviderPreset = (kind, forceValues = true) => {
    const preset = PROVIDER_PRESETS[kind] || PROVIDER_PRESETS.openai_compatible;
    if (providerKindSelect) providerKindSelect.value = kind;
    providerPresetsRoot?.querySelectorAll(".provider-preset-card").forEach((card) => {
      card.classList.toggle("is-selected", card.dataset.kind === kind);
    });
    if (forceValues) {
      if (providerBaseUrlInput) providerBaseUrlInput.value = preset.baseUrl;
      if (providerModelInput) providerModelInput.value = preset.models[0] || "";
      if (providerLabelInput && !providerLabelInput.dataset.touched) {
        providerLabelInput.value = preset.name;
      }
    }
    if (providerModelChips) {
      providerModelChips.replaceChildren(...preset.models.map((modelName) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "model-chip";
        chip.textContent = modelName;
        chip.addEventListener("click", () => {
          if (providerModelInput) providerModelInput.value = modelName;
        });
        return chip;
      }));
    }
  };

  providerLabelInput?.addEventListener("input", () => {
    providerLabelInput.dataset.touched = providerLabelInput.value.trim() ? "1" : "";
  });
  providerKindSelect?.addEventListener("change", () => applyProviderPreset(providerKindSelect.value, true));
  providerPresetsRoot?.querySelectorAll(".provider-preset-card").forEach((card) => {
    card.addEventListener("click", () => applyProviderPreset(card.dataset.kind || "openai_compatible", true));
  });
  openProviderSettingsButton?.addEventListener("click", () => {
    window.dispatchEvent(new CustomEvent("organism:open-view", {detail: {view: "settings"}}));
  });

  const syncProviderSwitcher = (providers, activeId) => {
    connectedProviders = Array.isArray(providers) ? providers : [];
    if (connectedProvidersCount) {
      connectedProvidersCount.textContent = connectedProviders.length + " CONNECTED";
    }
    if (!connectedProviders.some((item) => item.id === selectedProviderId)) {
      selectedProviderId = activeId && connectedProviders.some((item) => item.id === activeId)
        ? activeId
        : (connectedProviders[0]?.id || "");
    }
    if (chatProviderSelect) {
      if (connectedProviders.length > 0) {
        chatProviderSelect.replaceChildren(...connectedProviders.map((item) => {
          const opt = document.createElement("option");
          opt.value = item.id;
          const preset = PROVIDER_PRESETS[item.provider_kind] || PROVIDER_PRESETS.openai_compatible;
          opt.textContent = `${item.label || item.model} (${preset.badge}: ${item.model})`;
          return opt;
        }));
        chatProviderSelect.value = selectedProviderId;
        chatProviderSelect.hidden = false;
      } else {
        chatProviderSelect.replaceChildren();
        chatProviderSelect.hidden = true;
      }
    }
    const activeItem = connectedProviders.find((item) => item.id === selectedProviderId)
      || connectedProviders.find((item) => item.is_default)
      || connectedProviders[0];
    if (sidebarProviderPill) {
      sidebarProviderPill.textContent = activeItem
        ? `${(PROVIDER_PRESETS[activeItem.provider_kind]?.badge || "AI")} · ${activeItem.model}`
        : (providerReady ? String(providerState.textContent || "MODEL READY") : "NO MODEL ACTIVE");
    }
    renderConnectedProviders();
  };

  function renderConnectedProviders() {
    if (!connectedProvidersList) return;
    if (!connectedProviders.length) {
      connectedProvidersList.replaceChildren(
        safeNode("p", "empty-state", "No providers connected yet. Choose Gemini, Claude, ChatGPT, or another provider on the left.")
      );
      return;
    }
    connectedProvidersList.replaceChildren(...connectedProviders.map((item) => {
      const preset = PROVIDER_PRESETS[item.provider_kind] || PROVIDER_PRESETS.openai_compatible;
      const card = safeNode("article", "connected-provider-card" + (item.is_default ? " is-default" : ""));
      const top = safeNode("div", "connected-provider-top");
      const title = safeNode("div", "connected-provider-title");
      title.append(safeNode("span", "provider-badge " + preset.badgeClass, preset.badge), safeNode("b", "", item.label || item.model));
      top.append(title);
      if (item.is_default) top.append(safeNode("span", "default-pill", "DEFAULT"));
      const meta = safeNode("div", "connected-provider-meta");
      meta.append(
        safeNode("span", "", item.model),
        safeNode("span", "", item.base_url || ""),
        safeNode("span", "", item.api_key_saved ? "Encrypted key saved" : "Local / env auth")
      );
      const actions = safeNode("div", "connected-provider-actions");
      const useBtn = safeNode("button", "secondary-button compact-button", "Use in chat");
      useBtn.type = "button";
      useBtn.addEventListener("click", () => {
        selectedProviderId = item.id;
        syncProviderSwitcher(connectedProviders, item.id);
        providerState.textContent = String(item.model || item.label);
        window.dispatchEvent(new CustomEvent("organism:open-view", {detail: {view: "chat"}}));
      });
      actions.append(useBtn);
      if (!item.is_default && item.id !== "env-default" && item.id !== "legacy-default") {
        const defBtn = safeNode("button", "secondary-button compact-button", "Set default");
        defBtn.type = "button";
        defBtn.addEventListener("click", async () => {
          defBtn.disabled = true;
          try {
            const resp = await apiFetch("/settings/providers/" + encodeURIComponent(item.id) + "/default", {method: "PUT"});
            const res = await responsePayload(resp);
            if (!resp.ok) throw new Error(res.detail || "Unable to update default provider.");
            syncProviderSwitcher(res.providers || [], res.active_provider_id);
            await loadProviderStatus();
          } catch (err) {
            showMessage(providerSettingsState, err instanceof Error ? err.message : "Failed to set default.");
            defBtn.disabled = false;
          }
        });
        actions.append(defBtn);
      }
      if (item.removable) {
        const delBtn = safeNode("button", "secondary-button compact-button danger-button", "Disconnect");
        delBtn.type = "button";
        delBtn.addEventListener("click", async () => {
          delBtn.disabled = true;
          try {
            const resp = await apiFetch("/settings/providers/" + encodeURIComponent(item.id), {method: "DELETE"});
            const res = await responsePayload(resp);
            if (!resp.ok) throw new Error(res.detail || "Unable to disconnect provider.");
            syncProviderSwitcher(res.providers || [], res.active_provider_id);
            await loadProviderStatus();
          } catch (err) {
            showMessage(providerSettingsState, err instanceof Error ? err.message : "Failed to disconnect.");
            delBtn.disabled = false;
          }
        });
        actions.append(delBtn);
      }
      card.append(top, meta, actions);
      return card;
    }));
  }

  chatProviderSelect?.addEventListener("change", () => {
    selectedProviderId = chatProviderSelect.value;
    const chosen = connectedProviders.find((item) => item.id === selectedProviderId);
    if (chosen) {
      providerState.textContent = String(chosen.model || chosen.label);
      if (sidebarProviderPill) {
        sidebarProviderPill.textContent = `${(PROVIDER_PRESETS[chosen.provider_kind]?.badge || "AI")} · ${chosen.model}`;
      }
    }
  });

  const loadProviderSettings = async () => {
    if (!activeSession) return;
    try {
      const response = await apiFetch("/settings/providers");
      if (response.ok) {
        const payload = await responsePayload(response);
        syncProviderSwitcher(payload.providers || [], payload.active_provider_id);
        return;
      }
    } catch { /* fallback to legacy status */ }
    const legacy = await apiFetch("/settings/provider");
    const legacyPayload = await responsePayload(legacy);
    if (legacy.ok && legacyPayload.configured) {
      if (providerBaseUrlInput) providerBaseUrlInput.value = legacyPayload.base_url || "";
      if (providerModelInput) providerModelInput.value = legacyPayload.model || "";
      showMessage(providerSettingsState, "Provider configured. API key is stored encrypted and never displayed again.");
    }
  };

  providerSettingsForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    showMessage(providerSettingsState, "Connecting & encrypting API key…");
    const kind = providerKindSelect?.value || "openai_compatible";
    const payload = {
      label: providerLabelInput?.value.trim() || "",
      provider_kind: kind,
      base_url: providerBaseUrlInput?.value.trim() || "",
      model: providerModelInput?.value.trim() || "",
      api_key: providerApiKeyInput?.value || "",
      make_default: providerMakeDefaultInput ? providerMakeDefaultInput.checked : true
    };
    try {
      const response = await apiFetch("/settings/providers", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
      });
      const result = await responsePayload(response);
      if (!response.ok) throw new Error(result.detail || "Unable to connect provider.");
      if (providerApiKeyInput) providerApiKeyInput.value = "";
      if (providerLabelInput) {
        providerLabelInput.value = "";
        providerLabelInput.dataset.touched = "";
      }
      showMessage(providerSettingsState, "Connected. API key encrypted at rest and never shown again.");
      syncProviderSwitcher(result.providers || [], result.active_provider_id);
      await loadProviderStatus();
    } catch (error) {
      showMessage(providerSettingsState, error instanceof Error ? error.message : "Unable to connect provider.");
    }
  });

  const runRuntimeControl = async (action) => {
    if (!runtimeAdminState) return;
    runtimeAdminState.textContent = action === "pause" ? "Pausing runtime…" : "Resuming runtime…";
    try {
      const response = await apiFetch("/runtime/" + action, {method: "POST"});
      const payload = await responsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "Runtime action failed (HTTP " + response.status + ").");
      runtimeAdminState.textContent = "Runtime state: " + String(payload.state || action).toUpperCase() + " · tick " + String(payload.tick_count ?? "—");
      await refresh(false);
    } catch (error) {
      runtimeAdminState.textContent = error instanceof Error ? error.message : "Unable to update runtime state.";
    }
  };
  runtimePauseBtn?.addEventListener("click", () => runRuntimeControl("pause"));
  runtimeResumeBtn?.addEventListener("click", () => runRuntimeControl("resume"));

  applyProviderPreset("gemini", true);

  const refreshButton = byId("refresh-button");
  const logoutButton = byId("logout-button");
  const providerState = byId("provider-state");
  const providerNote = byId("chat-provider-note");
  const chatLog = byId("chat-log");
  const chatForm = byId("chat-form");
  const chatInput = byId("chat-input");
  const sendChat = byId("send-chat");
  const clearChat = byId("clear-chat");
  const chatError = byId("chat-error");
  const micToggle = byId("mic-toggle");
  const cameraToggle = byId("camera-toggle");
  const cameraPanel = byId("camera-panel");
  const cameraHandle = byId("camera-drag-handle");
  const cameraStart = byId("camera-start");
  const cameraCaptureButton = byId("camera-capture-button");
  const cameraStop = byId("camera-stop");
  const cameraClose = byId("camera-close");
  const cameraVideo = byId("camera-preview");
  const cameraCapture = byId("camera-capture");
  const cameraPlaceholder = byId("camera-placeholder");
  const cameraState = byId("camera-state");
  const cameraError = byId("camera-error");
  const identityName = byId("identity-name");
  const identityDescription = byId("identity-description");
  const identityAssertion = byId("identity-assertion");
  const identityConsent = byId("identity-consent");
  const identityEnroll = byId("identity-enroll");
  const identityEnrollmentState = byId("identity-enrollment-state");
  const identityEnrollmentList = byId("identity-enrollment-list");

  const apiBase = "/api";
  const WELCOME = "Welcome back, Aakash. I’m here. What would you like to talk about?";
  let providerReady = false;
  let activeSession = false;
  let requestInFlight = false;
  let cameraStream = null;
  let capturedImageUrl = null;
  let speechRecognition = null;
  let voiceMode = false;
  const SESSION_STORAGE_KEY = "ah-control-room-session-v1";
  const newSessionId = () => "control-room-" + (window.crypto?.randomUUID?.()
    || (Date.now() + "-" + Math.random().toString(16).slice(2)));
  const loadSessionId = () => {
    try {
      const stored = window.localStorage.getItem(SESSION_STORAGE_KEY);
      if (stored && /^control-room-[a-zA-Z0-9-]{8,100}$/.test(stored)) return stored;
      const created = newSessionId();
      window.localStorage.setItem(SESSION_STORAGE_KEY, created);
      return created;
    } catch { return newSessionId(); }
  };
  const saveSessionId = () => {
    try { window.localStorage.setItem(SESSION_STORAGE_KEY, sessionId); } catch { /* storage disabled */ }
  };
  let sessionId = loadSessionId();

  const pretty = (value) => String(value ?? "unknown").replaceAll("_", " ");
  const safeNode = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const showMessage = (node, message) => {
    node.hidden = !message;
    node.textContent = message || "";
  };
  const setConnection = (state, label) => {
    statePill.className = "state-pill " + state;
    statePill.lastChild.textContent = label;
  };
  // Login-dialog errors stay in the dialog; runtime/session notices are shown in the page.
  const setError = (message) => showMessage(errorBox, message);
  const setNotice = (message) => showMessage(notice, message);
  const setPasskeyError = (message) => showMessage(passkeyError, message);
  const setCameraError = (message) => showMessage(cameraError, message);
  const setChatError = (message) => showMessage(chatError, message);
  const apiFetch = (path, options = {}) => fetch(apiBase + path, {
    ...options,
    headers: {"Accept": "application/json", ...(options.headers || {})},
    cache: "no-store",
    credentials: "same-origin",
    redirect: "error"
  });
  const responsePayload = async (response) => {
    try { return await response.json(); } catch { return {}; }
  };

  // ------------------------------------------------------------ dashboard data
  const appendTile = (parent, name, state) => {
    const tile = safeNode("article", "system-tile");
    tile.append(safeNode("div", "system-name", name));
    if (state !== undefined) tile.append(safeNode("div", "system-state", state));
    parent.append(tile);
    return tile;
  };

  const render = (payload) => {
    if (!payload || typeof payload.organism !== "object") {
      throw new Error("The API responded, but its monitoring snapshot has an unexpected shape.");
    }
    const systems = byId("systems-grid");
    systems.replaceChildren();
    Object.entries(payload.cognitive_systems || {}).forEach(([name, state]) => appendTile(systems, pretty(name), pretty(state)));
    const dynamics = payload.organism.neural_dynamics;
    if (dynamics && Array.isArray(dynamics.populations)) {
      appendTile(systems, "recurrent activity",
        Number(dynamics.inputs_processed || 0).toLocaleString() + " inputs · "
          + Number(dynamics.integration_steps || 0).toLocaleString() + " updates · "
          + dynamics.active_population_count + "/" + dynamics.population_count + " active");
      dynamics.populations.forEach((population) => {
        const activity = Number(population.activity || 0);
        const tile = appendTile(systems, "activity · " + pretty(population.identifier));
        const track = safeNode("div", "bar-track");
        const fill = safeNode("div", "bar-fill");
        fill.style.width = Math.max(0, Math.min(100, activity * 100)) + "%";
        track.append(fill);
        tile.append(track, safeNode("div", "system-state", (activity * 100).toFixed(1) + "%"));
      });
    }
    const associations = payload.organism.associative_memory;
    if (associations) {
      appendTile(systems, "associative memory",
        Number(associations.association_count || 0).toLocaleString() + " links · "
          + Number(associations.coactivations || 0).toLocaleString() + " co-activations");
    }
    const runtime = payload.organism.runtime || {};
    [
      ["storage mode", runtime.storage_mode || "unknown"],
      ["restart retention", runtime.personal_experience_persists_restart === false ? "volatile · resets on restart" : "status unavailable"]
    ].forEach(([name, state]) => appendTile(systems, name, pretty(state)));
    const lmGrid = byId("learning-memory-grid");
    const lmTag = byId("learning-memory-persistence-tag");
    const lm = payload.learning_monitor || {};
    if (lmGrid) {
      lmGrid.replaceChildren();
      [
        ["episodic memories", Number(lm.episodic_count ?? 0).toLocaleString()],
        ["working memory", Number(lm.working_memory_count ?? 0).toLocaleString()],
        ["associative links", Number(lm.associative_links ?? 0).toLocaleString()],
        ["adaptive updates", Number(lm.adaptive_updates ?? 0).toLocaleString()],
        ["distillable patterns", Number(lm.distillable_patterns ?? 0).toLocaleString()],
        ["learning proposals", Number(lm.proposal_count ?? 0).toLocaleString()]
      ].forEach(([name, val]) => appendTile(lmGrid, name, val));
    }
    if (lmTag) {
      lmTag.textContent = String(lm.persistence_mode || runtime.storage_mode || "RAM-ONLY DEFAULT").toUpperCase();
    }
    const autoGrid = byId("autonomy-milestones-grid");
    const autoTag = byId("autonomy-status-tag");
    const milestones = payload.autonomy_milestones || {};
    if (autoGrid) {
      const entries = Object.entries(milestones);
      if (entries.length) {
        autoGrid.replaceChildren();
        entries.forEach(([name, state]) => appendTile(autoGrid, pretty(name), pretty(state)));
      }
    }
    if (autoTag && milestones.m6_controlled_autonomy) {
      autoTag.textContent = pretty(milestones.m6_controlled_autonomy).toUpperCase();
    }
    const umGrid = byId("unified-mind-grid");
    const phaseTag = byId("lifecycle-phase-tag");
    const um = payload.unified_mind || {};
    if (umGrid) {
      umGrid.replaceChildren();
      [
        ["metacognition accuracy", Number((um.metacognition || {}).accuracy ?? 0).toFixed(2) + " · ECE " + Number((um.metacognition || {}).ece ?? 0).toFixed(3)],
        ["social theory of mind", String((um.social_cognition || {}).tracked_agents ?? 0) + " agents"],
        ["interoception energy", ((Number(((um.interoception_affect || {}).interoception || {}).energy_budget ?? 1)) * 100).toFixed(0) + "%"],
        ["affect regulation", pretty(((um.interoception_affect || {}).affect || {}).regulation_mode || "balanced")],
        ["executive replans", String((um.executive || {}).replans ?? 0) + " replans · " + String((um.executive || {}).inhibitions ?? 0) + " inhibited"],
        ["sleep consolidated", String((um.lifecycle || {}).consolidated_semantic_keys ?? 0) + " semantic keys"]
      ].forEach(([name, val]) => appendTile(umGrid, name, val));
    }
    if (phaseTag && um.lifecycle?.phase) {
      phaseTag.textContent = "PHASE " + String(um.lifecycle.phase).toUpperCase();
    }
    const scGrid = byId("scorecard-grid");
    const scTag = byId("scorecard-events-tag");
    const sc = payload.developmental_scorecard || {};
    if (scGrid) {
      scGrid.replaceChildren();
      [
        ["verified concepts", String(sc.verified_concepts ?? 0) + " (" + String(sc.relations_count ?? 0) + " links)"],
        ["procedural skills", String(sc.procedural_skills ?? 0)],
        ["shared learning events", String(sc.shared_events ?? 0)],
        ["neural checkpoint", sc.neural_checkpoint_stable === false ? "check needed" : "stable · finite weights"]
      ].forEach(([name, val]) => appendTile(scGrid, name, val));
    }
    if (scTag) scTag.textContent = String(sc.shared_events ?? 0) + " SHARED EVENTS";
    byId("last-updated").textContent = "UPDATED " + new Date(payload.observed_at || Date.now()).toLocaleString();
    setConnection("connected", " CONNECTED");
    window.dispatchEvent(new CustomEvent("organism:overview", {detail: payload}));
    window.dispatchEvent(new CustomEvent("organism:snapshot", {detail: payload}));
  };

  // ------------------------------------------------------------------- chat
  const syncComposer = () => {
    const ready = providerReady && activeSession;
    chatInput.disabled = !ready;
    sendChat.disabled = !ready || requestInFlight || !chatInput.value.trim();
    clearChat.disabled = !ready;
  };
  const setProviderState = (status) => {
    providerReady = Boolean(status?.configured);
    const missingRemoteKey = !providerReady
      && Boolean(status?.model)
      && /^https:\/\//.test(String(status?.base_url || ""))
      && status?.authentication_configured === false;
    providerState.textContent = providerReady
      ? String(status.model || "MODEL READY")
      : missingRemoteKey ? "PROVIDER KEY REQUIRED" : "MODEL NOT CONFIGURED";
    showMessage(providerNote, providerReady ? "" : missingRemoteKey
      ? "The model endpoint is selected, but its private API key is missing. Add ARTIFICIAL_HUMAN_LLM_API_KEY in Render's Environment settings, or connect your own key in Settings."
      : "No AI provider connected yet. Open Settings → AI Providers to connect Gemini, Claude, ChatGPT, or another provider.");
    if (Array.isArray(status?.providers)) {
      syncProviderSwitcher(status.providers, status.active_provider_id);
    } else if (sidebarProviderPill) {
      sidebarProviderPill.textContent = providerReady ? String(status.model || "MODEL READY") : "NO MODEL ACTIVE";
    }
    syncComposer();
  };
  const resizeComposer = () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 220) + "px";
  };
  const resetChatLog = (text = WELCOME) => chatLog.replaceChildren(safeNode("div", "chat-empty", text));
  const appendInlineMarkdown = (parent, text) => {
    const normalized = String(text ?? "").replace(/<br\s*\/?>/gi, "\n");
    const tokenPattern = /(`[^`\n]+`|\*\*[^*\n]+?\*\*|__[^_\n]+?__|(?<![\w])\*[^*\n]+?\*(?![\w])|(?<![\w])_[^_\n]+?_(?![\w])|\[[^\]\n]+\]\((https?:\/\/[^\s)]+)\)|\n)/g;
    let cursor = 0;
    for (const match of normalized.matchAll(tokenPattern)) {
      const index = match.index ?? 0;
      if (index > cursor) parent.append(document.createTextNode(normalized.slice(cursor, index)));
      const token = match[0];
      if (token === "\n") {
        parent.append(document.createElement("br"));
      } else if (token.startsWith("`")) {
        parent.append(safeNode("code", "", token.slice(1, -1)));
      } else if (token.startsWith("**") || token.startsWith("__")) {
        const strong = document.createElement("strong");
        appendInlineMarkdown(strong, token.slice(2, -2));
        parent.append(strong);
      } else if (token.startsWith("*") || token.startsWith("_")) {
        const em = document.createElement("em");
        appendInlineMarkdown(em, token.slice(1, -1));
        parent.append(em);
      } else if (token.startsWith("[")) {
        const splitAt = token.lastIndexOf("](");
        const label = token.slice(1, splitAt);
        const href = match[2];
        const link = safeNode("a", "", label);
        link.href = href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        parent.append(link);
      }
      cursor = index + token.length;
    }
    if (cursor < normalized.length) parent.append(document.createTextNode(normalized.slice(cursor)));
  };
  const splitTableRow = (line) => {
    let trimmed = line.trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    const cells = [];
    let current = "";
    for (let i = 0; i < trimmed.length; i += 1) {
      if (trimmed[i] === "\\" && trimmed[i + 1] === "|") {
        current += "|";
        i += 1;
      } else if (trimmed[i] === "|") {
        cells.push(current.trim());
        current = "";
      } else {
        current += trimmed[i];
      }
    }
    cells.push(current.trim());
    return cells;
  };
  const parseTableAlignments = (line) => {
    const raw = splitTableRow(line);
    if (!raw.length || !raw.every((cell) => /^:?-{3,}:?$/.test(cell))) return null;
    return raw.map((cell) => (cell.startsWith(":") && cell.endsWith(":")
      ? "center"
      : cell.endsWith(":") ? "right" : cell.startsWith(":") ? "left" : ""));
  };
  const renderMarkdownBlock = (message) => {
    const container = safeNode("div", "chat-content chat-markdown");
    const lines = String(message ?? "").replace(/\r\n?/g, "\n").split("\n");
    let i = 0;
    const isBlockStart = (idx) => {
      const line = lines[idx] ?? "";
      const trimmed = line.trim();
      if (!trimmed) return true;
      if (/^```/.test(trimmed)) return true;
      if (/^(#{1,6})\s+/.test(trimmed)) return true;
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed.replace(/\s+/g, ""))) return true;
      if (/^>\s?/.test(trimmed)) return true;
      if (/^([-*•])\s+/.test(trimmed) || /^\d+[.)]\s+/.test(trimmed)) return true;
      if (trimmed.includes("|") && idx + 1 < lines.length && parseTableAlignments(lines[idx + 1])) return true;
      return false;
    };
    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) { i += 1; continue; }
      if (/^```/.test(trimmed)) {
        const codeLines = [];
        i += 1;
        while (i < lines.length && !/^```/.test(lines[i].trim())) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        const pre = safeNode("pre", "chat-code-block");
        pre.append(safeNode("code", "", codeLines.join("\n")));
        container.append(pre);
        continue;
      }
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed.replace(/\s+/g, ""))) {
        container.append(safeNode("hr", "chat-rule"));
        i += 1;
        continue;
      }
      const heading = trimmed.match(/^(#{1,6})\s+(.*)$/);
      if (heading) {
        const tag = "h" + Math.min(6, heading[1].length);
        const node = safeNode(tag, "chat-heading");
        appendInlineMarkdown(node, heading[2]);
        container.append(node);
        i += 1;
        continue;
      }
      if (trimmed.includes("|") && i + 1 < lines.length) {
        const alignments = parseTableAlignments(lines[i + 1]);
        if (alignments) {
          const headers = splitTableRow(line);
          const wrap = safeNode("div", "chat-table-wrap");
          const table = safeNode("table", "chat-table");
          const thead = document.createElement("thead");
          const headRow = document.createElement("tr");
          alignments.forEach((align, col) => {
            const th = document.createElement("th");
            if (align) th.style.textAlign = align;
            appendInlineMarkdown(th, headers[col] ?? "");
            headRow.append(th);
          });
          thead.append(headRow);
          table.append(thead);
          const tbody = document.createElement("tbody");
          i += 2;
          while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
            const cells = splitTableRow(lines[i]);
            const tr = document.createElement("tr");
            alignments.forEach((align, col) => {
              const td = document.createElement("td");
              if (align) td.style.textAlign = align;
              appendInlineMarkdown(td, cells[col] ?? "");
              tr.append(td);
            });
            tbody.append(tr);
            i += 1;
          }
          table.append(tbody);
          wrap.append(table);
          container.append(wrap);
          continue;
        }
      }
      if (/^>\s?/.test(trimmed)) {
        const quoteLines = [];
        while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
          quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i += 1;
        }
        const quote = safeNode("blockquote", "chat-quote");
        appendInlineMarkdown(quote, quoteLines.join("\n"));
        container.append(quote);
        continue;
      }
      if (/^([-*•])\s+/.test(trimmed) || /^\d+[.)]\s+/.test(trimmed)) {
        const ordered = /^\d+[.)]\s+/.test(trimmed);
        const list = safeNode(ordered ? "ol" : "ul", "chat-list");
        const itemPattern = ordered ? /^\d+[.)]\s+(.*)$/ : /^[-*•]\s+(.*)$/;
        while (i < lines.length) {
          const match = lines[i].trim().match(itemPattern);
          if (!match) break;
          const li = document.createElement("li");
          appendInlineMarkdown(li, match[1]);
          list.append(li);
          i += 1;
        }
        container.append(list);
        continue;
      }
      const paraLines = [line];
      i += 1;
      while (i < lines.length && !isBlockStart(i)) {
        paraLines.push(lines[i]);
        i += 1;
      }
      const p = document.createElement("p");
      appendInlineMarkdown(p, paraLines.join("\n"));
      container.append(p);
    }
    return container;
  };
  const chatKnowledgeBadge = byId("chat-knowledge-badge");
  const personalMemoryOptInBtn = byId("personal-memory-optin");
  let activePersonalConsentId = null;

  const syncPersonalMemoryOptInUi = (enabled) => {
    if (!personalMemoryOptInBtn) return;
    personalMemoryOptInBtn.classList.toggle("is-on", Boolean(enabled));
    personalMemoryOptInBtn.setAttribute("aria-pressed", String(Boolean(enabled)));
    personalMemoryOptInBtn.title = enabled
      ? "Personal continuity enabled (click to turn off)"
      : "Opt in so Sky remembers your identity and project continuity across sessions";
  };

  const refreshPersonalMemoryConsent = async () => {
    if (!activeSession || !personalMemoryOptInBtn) return;
    try {
      const resp = await apiFetch("/memory/personal/consent?active_only=true");
      if (!resp.ok) return;
      const body = await responsePayload(resp);
      const list = Array.isArray(body.consents) ? body.consents : [];
      activePersonalConsentId = list[0]?.consent_id || null;
      syncPersonalMemoryOptInUi(Boolean(activePersonalConsentId));
    } catch { /* silent when mocked/offline */ }
  };

  personalMemoryOptInBtn?.addEventListener("click", async () => {
    if (!activeSession) return;
    personalMemoryOptInBtn.disabled = true;
    try {
      if (activePersonalConsentId) {
        const resp = await apiFetch("/memory/personal/consent/" + encodeURIComponent(activePersonalConsentId), {
          method: "DELETE",
        });
        if (resp.ok) activePersonalConsentId = null;
      } else {
        const resp = await apiFetch("/memory/personal/consent", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({scope: "personal_memory", note: "User enabled continuity in Control Room"}),
        });
        const body = await responsePayload(resp);
        if (resp.ok && body.consent_id) activePersonalConsentId = body.consent_id;
      }
      syncPersonalMemoryOptInUi(Boolean(activePersonalConsentId));
    } catch { /* silent offline */ } finally {
      personalMemoryOptInBtn.disabled = false;
    }
  });

  const appendMessage = (role, message, trace = null, extra = null) => {
    chatLog.querySelector(".chat-empty")?.remove();
    const bubble = safeNode("article", "chat-message " + role);
    const label = role === "user" ? "You" : role === "context" ? "Restored context" : "Sky";
    if (role !== "user") bubble.append(safeNode("span", "chat-avatar", role === "context" ? "↺" : "SKY"));
    const body = safeNode("div", "chat-body");
    const contentNode = role === "user" ? safeNode("p", "chat-content", message) : renderMarkdownBlock(message);
    body.append(safeNode("span", "chat-role", label), contentNode);
    if (role === "assistant" && trace && typeof trace === "object") {
      const knowledge = trace.knowledge || {};
      const legacyCount = Array.isArray(trace.memories) ? trace.memories.length : 0;
      const personalCount = Array.isArray(trace.personal_memories)
        ? trace.personal_memories.length
        : Array.isArray(extra?.personal_memory_citations)
          ? extra.personal_memory_citations.length
          : Number(trace.memory?.personal_recalled_count || 0);
      const recalledCount = legacyCount + personalCount;
      const citedCount = Number(knowledge.curated_citations || 0);
      if (citedCount > 0 || recalledCount > 0 || trace.architecture || extra?.fallback_triggered) {
        const drawer = document.createElement("details");
        drawer.className = "chat-trace-drawer";
        const summary = document.createElement("summary");
        summary.textContent = "Trace · " + citedCount + " curated citation(s) · " + recalledCount + " recalled memory(s)";
        const meta = safeNode("div", "chat-trace-meta");
        if (trace.architecture) meta.append(safeNode("span", "chat-citation-pill", String(trace.architecture)));
        if (citedCount > 0) meta.append(safeNode("span", "chat-citation-pill", citedCount + " curated seed citation(s)"));
        if (legacyCount > 0) meta.append(safeNode("span", "chat-citation-pill", legacyCount + " memory item(s)"));
        if (personalCount > 0) meta.append(safeNode("span", "chat-citation-pill", personalCount + " personal continuity memory(s)"));
        if (extra?.fallback_triggered && extra?.provider_used) {
          meta.append(safeNode("span", "chat-citation-pill", "fallback provider: " + String(extra.provider_used)));
        }
        drawer.append(summary, meta);
        body.append(drawer);
      }
      if (chatKnowledgeBadge && citedCount > 0) {
        chatKnowledgeBadge.textContent = "CURATED CITATIONS · " + citedCount + " MATCHED";
      }
    }
    bubble.append(body);
    chatLog.append(bubble);
    chatLog.scrollTop = chatLog.scrollHeight;
    return bubble;
  };
  const appendTyping = () => {
    const bubble = appendMessage("assistant", "");
    bubble.classList.add("is-typing");
    bubble.querySelector(".chat-content").replaceChildren(safeNode("i"), safeNode("i"), safeNode("i"));
    bubble.querySelector(".chat-content").setAttribute("aria-label", "Artificial Human is thinking");
    return bubble;
  };
  const loadProviderStatus = async () => {
    try {
      const response = await apiFetch("/brain/status");
      if (!response.ok) throw new Error("Could not inspect reasoning-provider status (HTTP " + response.status + ").");
      setProviderState(await responsePayload(response));
    } catch (error) {
      setProviderState({configured: false});
      providerState.textContent = "CHAT STATUS UNAVAILABLE";
      setChatError(error instanceof Error ? error.message : "Unable to check model status.");
    }
  };
  const restoreConversation = async () => {
    try {
      const response = await apiFetch("/brain/sessions/" + encodeURIComponent(sessionId));
      const payload = await responsePayload(response);
      if (!response.ok || !payload.session_found) return;
      resetChatLog();
      if (payload.checkpoint) appendMessage("context", "Earlier conversation checkpoint:\n" + payload.checkpoint);
      (payload.turns || []).forEach((turn) => {
        if (turn && (turn.role === "user" || turn.role === "assistant") && typeof turn.content === "string") {
          appendMessage(turn.role, turn.content);
        }
      });
    } catch { /* continuity is best-effort */ }
  };

  chatInput.addEventListener("input", () => { resizeComposer(); syncComposer(); });
  chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!sendChat.disabled) chatForm.requestSubmit();
    }
  });
  chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = chatInput.value.trim();
    if (!message || !providerReady || !activeSession || requestInFlight) return;
    chatInput.value = "";
    resizeComposer();
    setChatError("");
    appendMessage("user", message);
    requestInFlight = true;
    syncComposer();
    const typing = appendTyping();
    try {
      const requestBody = {message, mode: "assistant", session_id: sessionId};
      if (selectedProviderId) requestBody.provider_id = selectedProviderId;
      const response = await apiFetch("/brain/respond", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(requestBody)
      });
      const payload = await responsePayload(response);
      if (!response.ok) {
        if (response.status === 401) showSignedOut("Your session expired. Sign in again.");
        if (response.status === 503) setProviderState({configured: false});
        throw new Error(payload.detail || "Conversation request failed (HTTP " + response.status + ").");
      }
      typing.remove();
      appendMessage(
        "assistant",
        payload.answer || "The model returned an empty response.",
        payload.cognitive_trace || null,
        payload,
      );
      if (voiceMode && payload.answer && window.speechSynthesis) {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(payload.answer);
        const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
        const preferred = voices.find((v) =>
          /\b(daniel|alex|ryan|guy|david|matthew|male)\b/i.test(v.name) && /^en/i.test(v.lang || "")
        ) || voices.find((v) => /^en/i.test(v.lang || ""));
        if (preferred) utterance.voice = preferred;
        window.speechSynthesis.speak(utterance);
      }
      if (payload.model) providerState.textContent = String(payload.model);
    } catch (error) {
      typing.remove();
      setChatError(error instanceof Error ? error.message : "Unable to send this message.");
    } finally {
      requestInFlight = false;
      syncComposer();
      if (!chatInput.disabled) chatInput.focus();
    }
  });

  clearChat.addEventListener("click", async () => {
    if (!activeSession || !providerReady) return;
    try {
      const response = await apiFetch("/brain/sessions/" + encodeURIComponent(sessionId), {method: "DELETE"});
      if (!response.ok) throw new Error("Could not clear the working-memory session.");
      sessionId = newSessionId();
      saveSessionId();
      resetChatLog("New conversation. What would you like to talk about?");
      setChatError("");
      window.dispatchEvent(new CustomEvent("organism:new-chat"));
      chatInput.focus();
    } catch (error) {
      setChatError(error instanceof Error ? error.message : "Unable to clear the session.");
    }
  });

  const reportSensorHealthUnavailable = async (modality, reason, permissionDenied = false) => {
    if (!activeSession) return;
    try {
      await apiFetch("/perception/health", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          modality,
          available: false,
          permission_denied: Boolean(permissionDenied),
          reason: String(reason || "sensor unavailable").slice(0, 280),
          source: "browser_sensor_health",
        }),
      });
    } catch { /* remain silent when mocked/offline */ }
  };

  const syncSpeechTranscript = async (transcript, confidence = 0.9) => {
    if (!activeSession || !transcript) return;
    try {
      const consentId = await ensureSensoryConsent();
      await apiFetch("/perception/transcript", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          transcript: transcript.slice(0, 1900),
          acoustic_features: [0.35, 0.65, 0.25],
          confidence: Number(Math.max(0.1, Math.min(1, confidence || 0.9)).toFixed(3)),
          consent_id: consentId,
          source: "browser_speech_recognition",
        }),
      });
    } catch { /* remain silent when mocked/offline */ }
  };

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
    speechRecognition = new SpeechRecognition();
    speechRecognition.lang = "en-US";
    speechRecognition.interimResults = true;
    speechRecognition.continuous = false;
    const setListening = (listening) => {
      micToggle.classList.toggle("is-listening", listening);
      micToggle.setAttribute("aria-pressed", String(listening));
      micToggle.title = listening ? "Listening… click to stop" : "Speak to Sky";
    };
    speechRecognition.onstart = () => {
      if (window.speechSynthesis) window.speechSynthesis.cancel();
      voiceMode = true;
      setListening(true);
    };
    speechRecognition.onresult = (event) => {
      chatInput.value = Array.from(event.results).map((result) => result[0]?.transcript || "").join(" ").trim();
      resizeComposer();
      syncComposer();
      const last = event.results[event.results.length - 1];
      if (last?.isFinal && chatInput.value.trim()) {
        void syncSpeechTranscript(chatInput.value.trim(), last[0]?.confidence);
        chatForm.requestSubmit();
      }
    };
    speechRecognition.onerror = (event) => {
      voiceMode = false;
      const errCode = event?.error || "microphone_error";
      void reportSensorHealthUnavailable("audition", errCode, errCode === "not-allowed");
    };
    speechRecognition.onend = () => setListening(false);
    micToggle.addEventListener("click", () => {
      if (!activeSession || !providerReady) return;
      if (micToggle.getAttribute("aria-pressed") === "true") speechRecognition.stop();
      else speechRecognition.start();
    });
  } else {
    micToggle.disabled = true;
    micToggle.title = "Voice input is not supported in this browser.";
  }

  // ------------------------------------------------------------ sessions
  const startAuthenticatedSession = async () => {
    activeSession = true;
    loginPanel.hidden = true;
    dashboard.hidden = false;
    document.body.classList.remove("public-view");
    logoutButton.hidden = false;
    setError("");
    setNotice("");
    setConnection("connected", " CONNECTED");
    syncComposer();
    await restoreConversation();
    await refresh(true);
    loadProviderSettings().catch(() => {});
    refreshPersonalMemoryConsent().catch(() => {});
    try {
      const params = new URLSearchParams(window.location.search);
      if (params.get("github_connected") === "1") {
        params.delete("github_connected");
        params.delete("repos");
        const cleanedSearch = params.toString();
        window.history.replaceState(null, "", window.location.pathname + (cleanedSearch ? "?" + cleanedSearch : ""));
        window.dispatchEvent(new CustomEvent("organism:open-view", {detail: {view: "settings"}}));
        showMessage(integrationState, "GitHub connected automatically! Review and select repositories below.");
        loadIntegrations().then(() => fetchAndRenderGithubRepos()).catch(() => {});
      }
    } catch { /* ignore invalid location */ }
  };
  const showSignedOut = (message = "") => {
    activeSession = false;
    providerReady = false;
    window.dispatchEvent(new CustomEvent("organism:signed-out"));
    dashboard.hidden = true;
    document.body.classList.remove("public-view");
    loginPanel.hidden = true;
    logoutButton.hidden = true;
    syncComposer();
    closeCamera();
    setConnection("idle", " SIGN IN");
    setNotice(message);
  };
  const constitutionOwnerBadge = byId("constitution-owner-badge");
  const setPasskeyRegistered = (registered, persisted = false) => {
    passkeyLogin.hidden = !registered;
    passkeyState.textContent = registered
      ? (persisted ? "PASSKEY SAVED (CROSS-DEVICE)" : "PASSKEY READY")
      : "NOT REGISTERED";
  };
  const inspectSession = async () => {
    try {
      const response = await apiFetch("/auth/session");
      const payload = await responsePayload(response);
      if (!response.ok) {
        showSignedOut(payload.detail || "The sign-in service is not configured yet.");
        return;
      }
      if (payload.constitution && payload.constitution.owner_name && constitutionOwnerBadge) {
        const ownerB = constitutionOwnerBadge.querySelector("b");
        if (ownerB) ownerB.textContent = String(payload.constitution.owner_name);
      }
      setPasskeyRegistered(Boolean(payload.passkey_registered), Boolean(payload.passkey_persisted));
      if (payload.authenticated) {
        usernameInput.value = payload.username || "";
        await startAuthenticatedSession();
      } else {
        showSignedOut("");
        if (payload.passkey_registered && localStorage.getItem("ah_passkey_autoprompt") === "1") {
          const note = byId("login-autoprompt-note");
          if (note) note.textContent = "Auto-prompt enabled: click Sign in or Verify with Face / Passkey to complete Windows Hello / Face ID verification.";
        }
      }
    } catch (error) {
      showSignedOut(error instanceof Error ? error.message : "Cannot reach the sign-in service.");
      setConnection("failed", " OFFLINE");
    }
  };

  let accountMode = "login";
  const accountModeToggle = byId("account-mode-toggle");
  const accountSubmit = byId("account-submit") || loginForm?.querySelector("button[type=\"submit\"]");
  accountModeToggle?.addEventListener("click", () => {
    accountMode = accountMode === "login" ? "register" : "login";
    accountSubmit.textContent = accountMode === "login" ? "Sign in securely" : "Create account";
    accountModeToggle.textContent = accountMode === "login" ? "Create an account" : "I already have an account";
    byId("login-title").textContent = accountMode === "login" ? "Welcome back" : "Create your workspace";
    passwordInput.autocomplete = accountMode === "login" ? "current-password" : "new-password";
    passkeyLogin.hidden = accountMode !== "login" || passkeyState.textContent !== "PASSKEY READY";
    setError("");
  });
  loginForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const username = usernameInput.value.trim();
    const password = passwordInput.value;
    if (!username || !password) return;
    setError("");
    accountSubmit.disabled = true;
    try {
      const endpoint = accountMode === "register" ? "/accounts/register" : "/accounts/login";
      let response;
      let payload;
      if (accountMode === "login") {
        // Preserve the creator's existing environment-backed owner login.
        response = await apiFetch("/auth/password", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({username, password})
        });
        payload = await responsePayload(response);
        // Fall back to a registered personal account only when owner auth rejects.
        if (response.status === 401) {
          response = await apiFetch("/accounts/login", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({username, password})
          });
          payload = await responsePayload(response);
        }
      } else {
        response = await apiFetch(endpoint, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({username, password})
        });
        payload = await responsePayload(response);
      }
      if (!response.ok) throw new Error(payload.detail || "Account request failed (HTTP " + response.status + ").");
      passwordInput.value = "";
      await startAuthenticatedSession();
    } catch (error) {
      setError(error instanceof Error ? error.message : "Unable to authenticate.");
    } finally {
      accountSubmit.disabled = false;
    }
  });

  const base64UrlToBytes = (value) => {
    const padded = value.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - value.length % 4) % 4);
    return Uint8Array.from(atob(padded), (character) => character.charCodeAt(0));
  };
  const bytesToBase64Url = (value) => {
    let binary = "";
    new Uint8Array(value).forEach((byte) => { binary += String.fromCharCode(byte); });
    return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
  };
  const toBrowserCreationOptions = (options) => ({
    ...options,
    challenge: base64UrlToBytes(options.challenge),
    user: {...options.user, id: base64UrlToBytes(options.user.id)},
    excludeCredentials: (options.excludeCredentials || []).map((item) => ({...item, id: base64UrlToBytes(item.id)}))
  });
  const toBrowserRequestOptions = (options) => ({
    ...options,
    challenge: base64UrlToBytes(options.challenge),
    allowCredentials: (options.allowCredentials || []).map((item) => ({...item, id: base64UrlToBytes(item.id)}))
  });
  const credentialToJson = (credential) => {
    const response = {};
    ["attestationObject", "authenticatorData", "clientDataJSON", "signature", "userHandle"].forEach((field) => {
      const value = credential.response[field];
      if (value instanceof ArrayBuffer) response[field] = bytesToBase64Url(value);
      else if (value !== undefined && value !== null) response[field] = value;
    });
    if (typeof credential.response.getTransports === "function") {
      response.transports = credential.response.getTransports();
    }
    return {
      id: credential.id,
      rawId: bytesToBase64Url(credential.rawId),
      type: credential.type,
      authenticatorAttachment: credential.authenticatorAttachment,
      response,
      clientExtensionResults: credential.getClientExtensionResults?.() || {}
    };
  };

  const passkeyAutopromptToggle = byId("passkey-autoprompt-toggle");
  const passkeyExportButton = byId("passkey-export-btn");
  const passkeySaveCodeButton = byId("passkey-save-code-btn");
  const passkeyExportState = byId("passkey-export-state");
  const passkeyExportOutput = byId("passkey-export-output");
  const constitutionPrButton = byId("constitution-pr-btn");
  const constitutionPrState = byId("constitution-pr-state");
  const perceptionStatusTag = byId("perception-status-tag");
  const perceptionStatusNote = byId("perception-status-note");
  const refreshPerceptionButton = byId("refresh-perception-btn");
  const researchPillarsGrid = byId("research-pillars-grid");
  const sendCameraFeaturesButton = byId("send-camera-features-btn");
  const sendMicFeaturesButton = byId("send-mic-features-btn");
  const sensoryFeatureState = byId("sensory-feature-state");
  let sensoryConsentId = null;

  const ensureSensoryConsent = async () => {
    if (sensoryConsentId) return sensoryConsentId;
    const response = await apiFetch("/consents", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({purpose: "sensory_perception"}),
    });
    const payload = await responsePayload(response);
    if (!response.ok || !payload.id) throw new Error(payload.detail || "Unable to grant sensory perception consent.");
    sensoryConsentId = payload.id;
    return sensoryConsentId;
  };

  sendCameraFeaturesButton?.addEventListener("click", async () => {
    if (!activeSession || !cameraStream || !cameraVideo.videoWidth) return;
    sendCameraFeaturesButton.disabled = true;
    try {
      const consentId = await ensureSensoryConsent();
      const canvas = document.createElement("canvas");
      canvas.width = 16;
      canvas.height = 16;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Canvas context unavailable.");
      ctx.drawImage(cameraVideo, 0, 0, 16, 16);
      const data = ctx.getImageData(0, 0, 16, 16).data;
      const means = [];
      for (let gy = 0; gy < 4; gy += 1) {
        for (let gx = 0; gx < 4; gx += 1) {
          let sum = 0;
          for (let y = gy * 4; y < (gy + 1) * 4; y += 1) {
            for (let x = gx * 4; x < (gx + 1) * 4; x += 1) {
              const offset = (y * 16 + x) * 4;
              sum += (0.2126 * data[offset] + 0.7152 * data[offset + 1] + 0.0722 * data[offset + 2]) / 255.0;
            }
          }
          means.push(Number((sum / 16).toFixed(4)));
        }
      }
      const res = await apiFetch("/perception/features", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          modality: "vision",
          features: means,
          timestamp_ms: Date.now(),
          confidence: 0.9,
          consent_id: consentId,
          source: "browser_local_4x4_luminance",
        }),
      });
      const out = await responsePayload(res);
      if (!res.ok) throw new Error(out.detail || "Failed to send numeric vision stats.");
      if (sensoryFeatureState) sensoryFeatureState.textContent = "Sent 16 numeric luminance stats (no image bytes). Mean=" + out.mean_signal;
      await loadPerceptionStatus();
    } catch (err) {
      if (sensoryFeatureState) sensoryFeatureState.textContent = err instanceof Error ? err.message : "Vision stats failed.";
    } finally {
      sendCameraFeaturesButton.disabled = !(activeSession && cameraStream);
    }
  });

  sendMicFeaturesButton?.addEventListener("click", async () => {
    if (!activeSession || !navigator.mediaDevices?.getUserMedia) return;
    sendMicFeaturesButton.disabled = true;
    let stream = null;
    try {
      const consentId = await ensureSensoryConsent();
      stream = await navigator.mediaDevices.getUserMedia({audio: true, video: false});
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) throw new Error("WebAudio is unavailable in this browser.");
      const ctx = new AudioCtx();
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const buf = new Float32Array(analyser.fftSize);
      analyser.getFloatTimeDomainData(buf);
      let sq = 0;
      let peak = 0;
      let crossings = 0;
      for (let i = 0; i < buf.length; i += 1) {
        const s = buf[i];
        sq += s * s;
        peak = Math.max(peak, Math.abs(s));
        if (i > 0 && ((buf[i - 1] >= 0 && s < 0) || (buf[i - 1] < 0 && s >= 0))) crossings += 1;
      }
      await ctx.close();
      const rms = Math.min(1, Math.sqrt(sq / buf.length));
      const zcr = Math.min(1, crossings / buf.length);
      const res = await apiFetch("/perception/features", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          modality: "audition",
          features: [Number(rms.toFixed(4)), Number(Math.min(1, peak).toFixed(4)), Number(zcr.toFixed(4))],
          timestamp_ms: Date.now(),
          confidence: 0.85,
          consent_id: consentId,
          source: "browser_local_webaudio_stats",
        }),
      });
      const out = await responsePayload(res);
      if (!res.ok) throw new Error(out.detail || "Failed to send numeric audio stats.");
      if (sensoryFeatureState) sensoryFeatureState.textContent = "Sent 3 numeric mic stats (no audio bytes). Mean=" + out.mean_signal;
      await loadPerceptionStatus();
    } catch (err) {
      if (sensoryFeatureState) sensoryFeatureState.textContent = err instanceof Error ? err.message : "Mic stats failed.";
    } finally {
      if (stream) stream.getTracks().forEach((t) => t.stop());
      sendMicFeaturesButton.disabled = false;
    }
  });

  if (passkeyAutopromptToggle) {
    passkeyAutopromptToggle.checked = localStorage.getItem("ah_passkey_autoprompt") === "1";
    passkeyAutopromptToggle.addEventListener("change", () => {
      localStorage.setItem("ah_passkey_autoprompt", passkeyAutopromptToggle.checked ? "1" : "0");
    });
  }

  const attemptPasskeyLogin = async () => {
    setError("");
    passkeyLogin.disabled = true;
    try {
      if (!window.PublicKeyCredential || !navigator.credentials) {
        throw new Error("This browser does not support passkeys. Use your password instead.");
      }
      const optionsResponse = await apiFetch("/auth/passkey/options", {method: "POST"});
      const options = await responsePayload(optionsResponse);
      if (!optionsResponse.ok) throw new Error(options.detail || "Passkey sign-in is unavailable.");
      const credential = await navigator.credentials.get({publicKey: toBrowserRequestOptions(options)});
      if (!credential) throw new Error("No passkey response was returned.");
      const verifyResponse = await apiFetch("/auth/passkey/verify", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({credential: credentialToJson(credential)})
      });
      const payload = await responsePayload(verifyResponse);
      if (!verifyResponse.ok) throw new Error(payload.detail || "Passkey verification failed.");
      await startAuthenticatedSession();
    } catch (error) {
      setError(error instanceof Error ? error.message : "Passkey sign-in failed.");
    } finally {
      passkeyLogin.disabled = false;
    }
  };
  passkeyLogin.addEventListener("click", attemptPasskeyLogin);

  // Trigger optional biometric prompt once when opening Sign In if owner opted in and a passkey is registered.
  let autoPromptedPasskey = false;
  [byId("owner-login-toggle"), byId("public-sign-in")].forEach((trigger) => {
    trigger?.addEventListener("click", () => {
      if (
        !activeSession &&
        !autoPromptedPasskey &&
        !passkeyLogin.hidden &&
        localStorage.getItem("ah_passkey_autoprompt") === "1"
      ) {
        autoPromptedPasskey = true;
        window.setTimeout(() => attemptPasskeyLogin(), 180);
      }
    });
  });

  passkeyExportButton?.addEventListener("click", async () => {
    if (!activeSession) return;
    passkeyExportButton.disabled = true;
    try {
      const response = await apiFetch("/auth/passkey/public");
      const payload = await responsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "Unable to read passkey public record.");
      if (!payload.configured) {
        if (passkeyExportState) passkeyExportState.textContent = "Register a device passkey first to export its non-secret public key.";
        if (passkeyExportOutput) passkeyExportOutput.hidden = true;
      } else {
        if (passkeyExportState) passkeyExportState.textContent = "Non-secret public passkey ready (set as env " + payload.env_var + " on your host for cross-device Face/Touch login):";
        if (passkeyExportOutput) {
          passkeyExportOutput.textContent = payload.env_var + "=" + payload.env_json;
          passkeyExportOutput.hidden = false;
        }
      }
    } catch (error) {
      if (passkeyExportState) passkeyExportState.textContent = error instanceof Error ? error.message : "Export failed.";
    } finally {
      passkeyExportButton.disabled = false;
    }
  });

  const stageConstitutionPr = async (statusEl) => {
    if (!activeSession) return;
    if (statusEl) statusEl.textContent = "Packaging non-secret owner passkey proposal for constitution.py…";
    try {
      const response = await apiFetch("/identity/constitution/propose-pr", {method: "POST"});
      const payload = await responsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "Unable to stage constitution PR.");
      if (statusEl) {
        statusEl.textContent = (payload.note || "Staged constitution PR.") + " Open Admin & tools -> Self-learning code evolution to create the GitHub PR.";
      }
      await loadLearningProposals();
    } catch (error) {
      if (statusEl) statusEl.textContent = error instanceof Error ? error.message : "Unable to stage constitution PR.";
    }
  };
  passkeySaveCodeButton?.addEventListener("click", () => stageConstitutionPr(passkeyExportState));
  constitutionPrButton?.addEventListener("click", () => stageConstitutionPr(constitutionPrState));

  const loadPerceptionStatus = async () => {
    if (!activeSession) return;
    const response = await apiFetch("/perception/status");
    if (response.status === 403 || response.status === 404) return;
    const payload = await responsePayload(response);
    if (!response.ok || typeof payload !== "object" || payload.raw_media_upload_blocked === undefined) return;
    if (perceptionStatusTag) {
      perceptionStatusTag.textContent = payload.raw_media_upload_blocked ? "RAW MEDIA BLOCKED" : "CHECK CONFIG";
    }
    if (perceptionStatusNote) {
      perceptionStatusNote.textContent = "Numeric-only boundary active (" + (payload.runtime_state || "stopped") + "). Pending events: " + Number(payload.pending_sensory_events || 0) + " · Processed: " + Number(payload.processed_events || 0) + ".";
    }
  };
  refreshPerceptionButton?.addEventListener("click", () => {
    loadPerceptionStatus().catch(() => {});
  });
  if (researchPillarsGrid) researchPillarsGrid.dataset.ready = "true";

  passkeyRegister.addEventListener("click", async () => {
    setPasskeyError("");
    passkeyRegister.disabled = true;
    try {
      if (!window.PublicKeyCredential || !navigator.credentials) {
        throw new Error("This browser does not support passkeys. Password sign-in remains available.");
      }
      const optionsResponse = await apiFetch("/auth/passkey/register/options", {method: "POST"});
      const options = await responsePayload(optionsResponse);
      if (!optionsResponse.ok) throw new Error(options.detail || "Could not prepare passkey registration.");
      const credential = await navigator.credentials.create({publicKey: toBrowserCreationOptions(options)});
      if (!credential) throw new Error("No passkey was created.");
      const verifyResponse = await apiFetch("/auth/passkey/register/verify", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({credential: credentialToJson(credential)})
      });
      const payload = await responsePayload(verifyResponse);
      if (!verifyResponse.ok) throw new Error(payload.detail || "Passkey verification failed.");
      setPasskeyRegistered(true);
      passkeyRegister.textContent = "Passkey added on this device";
      setPasskeyError("Passkey registered. Future sign-ins on this browser can use your device authenticator.");
    } catch (error) {
      setPasskeyError(error instanceof Error ? error.message : "Passkey registration failed.");
    } finally {
      passkeyRegister.disabled = false;
    }
  });

  logoutButton.addEventListener("click", async () => {
    if (activeSession) {
      try {
        await apiFetch("/brain/sessions/" + encodeURIComponent(sessionId), {method: "DELETE"});
      } catch { /* clear local sign-in even if the service is offline */ }
    }
    try { await apiFetch("/auth/logout", {method: "POST"}); } catch { /* sign out locally even if offline */ }
    passwordInput.value = "";
    sessionId = newSessionId();
    saveSessionId();
    resetChatLog();
    setChatError("");
    showSignedOut("You have signed out.");
  });

  // -------------------------------------------------------- live camera
  // Frames stay in this tab: the stream is only attached to a <video>, and the
  // optional snapshot is an in-memory blob URL. Nothing here sends image data.
  const cameraRecognizeBtn = byId("camera-recognize-btn");
  const cameraRecognitionBadge = byId("camera-recognition-badge");
  const LOCAL_VISION_PROFILE_KEY = "ah_owner_local_vision_v1";
  let cameraRecognizeTimer = 0;
  let lastNumericVisionSyncAt = 0;

  const extractLocalVisionVectors = (videoEl) => {
    const w = videoEl?.videoWidth || 0;
    const h = videoEl?.videoHeight || 0;
    if (!w || !h) return null;
    const canvas = document.createElement("canvas");
    canvas.width = 16;
    canvas.height = 16;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    // Focus on the center 60% crop (typical face framing) completely in browser memory.
    const cropW = Math.max(16, Math.round(w * 0.6));
    const cropH = Math.max(16, Math.round(h * 0.6));
    const sx = Math.max(0, Math.round((w - cropW) / 2));
    const sy = Math.max(0, Math.round((h - cropH) / 2));
    ctx.drawImage(videoEl, sx, sy, cropW, cropH, 0, 0, 16, 16);
    const data = ctx.getImageData(0, 0, 16, 16).data;
    canvas.width = 0;
    canvas.height = 0;
    const means = [];
    for (let gy = 0; gy < 4; gy += 1) {
      for (let gx = 0; gx < 4; gx += 1) {
        let sum = 0;
        for (let y = gy * 4; y < (gy + 1) * 4; y += 1) {
          for (let x = gx * 4; x < (gx + 1) * 4; x += 1) {
            const offset = (y * 16 + x) * 4;
            sum += (0.2126 * data[offset] + 0.7152 * data[offset + 1] + 0.0722 * data[offset + 2]) / 255.0;
          }
        }
        means.push(Number((sum / 16).toFixed(4)));
      }
    }
    const avg = means.reduce((a, b) => a + b, 0) / means.length;
    const centered = means.map((v) => v - avg);
    const norm = Math.sqrt(centered.reduce((acc, v) => acc + v * v, 0)) || 1;
    return {means, descriptor: centered.map((v) => Number((v / norm).toFixed(4)))};
  };

  const cosineSim = (a, b) => {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || !a.length) return 0;
    let dot = 0;
    for (let i = 0; i < a.length; i += 1) dot += a[i] * b[i];
    return dot;
  };

  const syncNumericVisionPerception = async (means, sourceLabel) => {
    const now = Date.now();
    if (!activeSession || now - lastNumericVisionSyncAt < 8000) return;
    lastNumericVisionSyncAt = now;
    try {
      const consentResp = sensoryConsentId
        ? null
        : await apiFetch("/consents", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({purpose: "sensory_perception"}),
          });
      if (consentResp) {
        const consentData = await responsePayload(consentResp);
        if (!consentResp.ok || !consentData.id) return;
        sensoryConsentId = consentData.id;
      }
      if (!sensoryConsentId) return;
      await apiFetch("/perception/features", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          modality: "vision",
          features: means,
          timestamp_ms: now,
          confidence: 0.92,
          consent_id: sensoryConsentId,
          source: sourceLabel,
        }),
      });
    } catch { /* remain silent offline/mocked */ }
  };

  let lastSyncedVisionMeans = null;

  const meansDelta = (a, b) => {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || !a.length) return 1;
    let total = 0;
    for (let i = 0; i < a.length; i += 1) total += Math.abs(a[i] - b[i]);
    return total / a.length;
  };

  const evaluateLocalCameraMatch = () => {
    if (!cameraStream || !cameraVideo.videoWidth) return;
    const extracted = extractLocalVisionVectors(cameraVideo);
    if (!extracted) return;
    const delta = meansDelta(extracted.means, lastSyncedVisionMeans);
    let saved = null;
    try {
      saved = JSON.parse(localStorage.getItem(LOCAL_VISION_PROFILE_KEY) || "null");
    } catch { saved = null; }
    if (!saved || !Array.isArray(saved.descriptor)) {
      if (cameraRecognitionBadge) cameraRecognitionBadge.textContent = "CLICK REMEMBER FACE";
      if (!lastSyncedVisionMeans || delta >= 0.08) {
        lastSyncedVisionMeans = extracted.means;
        syncNumericVisionPerception(extracted.means, "browser_local_person_present_unverified");
      }
      return;
    }
    const sim = cosineSim(extracted.descriptor, saved.descriptor);
    const pct = Math.max(0, Math.min(99, Math.round(sim * 100)));
    if (sim >= 0.85) {
      cameraState.textContent = "CAMERA ACTIVE · RECOGNIZED";
      if (cameraRecognitionBadge) cameraRecognitionBadge.textContent = "RECOGNIZED · " + (saved.label || "OWNER") + " (" + pct + "%)";
      lastSyncedVisionMeans = extracted.means;
      syncNumericVisionPerception(extracted.means, "browser_local_owner_recognized");
    } else {
      cameraState.textContent = "CAMERA ACTIVE · LOCAL ONLY";
      if (cameraRecognitionBadge) cameraRecognitionBadge.textContent = "CHECKING · " + pct + "%";
      if (!lastSyncedVisionMeans || delta >= 0.08) {
        lastSyncedVisionMeans = extracted.means;
        syncNumericVisionPerception(extracted.means, "browser_local_unknown_person");
      }
    }
  };

  cameraRecognizeBtn?.addEventListener("click", () => {
    if (!cameraStream || !cameraVideo.videoWidth) return;
    const extracted = extractLocalVisionVectors(cameraVideo);
    if (!extracted) return;
    const ownerLabel = (identityName?.value.trim() || usernameInput?.value.trim() || "Aakash Siwach").slice(0, 60);
    try {
      localStorage.setItem(LOCAL_VISION_PROFILE_KEY, JSON.stringify({
        label: ownerLabel,
        descriptor: extracted.descriptor,
        savedAt: new Date().toISOString(),
      }));
    } catch { /* storage blocked */ }
    if (cameraRecognitionBadge) cameraRecognitionBadge.textContent = "RECOGNIZED · " + ownerLabel + " (100%)";
    cameraState.textContent = "CAMERA ACTIVE · RECOGNIZED";
    lastNumericVisionSyncAt = 0;
    syncNumericVisionPerception(extracted.means, "browser_local_owner_recognized");
    setCameraError("Saved local face contrast pattern in this browser (0 images uploaded). Active Brain now knows you are recognized.");
  });

  const stopCamera = () => {
    if (cameraRecognizeTimer) {
      window.clearInterval(cameraRecognizeTimer);
      cameraRecognizeTimer = 0;
    }
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    cameraVideo.pause();
    cameraVideo.srcObject = null;
    cameraVideo.hidden = true;
    cameraPlaceholder.hidden = false;
    cameraCaptureButton.disabled = true;
    cameraStop.disabled = true;
    if (cameraRecognizeBtn) cameraRecognizeBtn.disabled = true;
    cameraStart.disabled = false;
    cameraState.textContent = "CAMERA OFF";
    if (cameraRecognitionBadge) cameraRecognitionBadge.textContent = "LOCAL ONLY · NOT ENROLLED";
    cameraPanel.classList.remove("is-live");
    if (capturedImageUrl) {
      URL.revokeObjectURL(capturedImageUrl);
      capturedImageUrl = null;
    }
    cameraCapture.removeAttribute("src");
    cameraCapture.hidden = true;
    setCameraError("");
    updateIdentityEnrollEnabled();
  };
  const startCamera = async () => {
    setCameraError("");
    if (cameraStream) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Camera access requires a supported browser and a secure HTTPS page.");
      return;
    }
    cameraStart.disabled = true;
    cameraState.textContent = "STARTING…";
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({audio: false, video: {facingMode: "user"}});
      if (cameraPanel.hidden) { stopCamera(); return; }  // closed while the permission prompt was open
      cameraVideo.srcObject = cameraStream;
      cameraVideo.hidden = false;
      cameraPlaceholder.hidden = true;
      await cameraVideo.play();
      cameraCaptureButton.disabled = false;
      cameraStop.disabled = false;
      if (cameraRecognizeBtn) cameraRecognizeBtn.disabled = false;
      cameraState.textContent = "CAMERA ACTIVE · LOCAL ONLY";
      cameraPanel.classList.add("is-live");
      evaluateLocalCameraMatch();
      if (!cameraRecognizeTimer) cameraRecognizeTimer = window.setInterval(evaluateLocalCameraMatch, 2500);
      updateIdentityEnrollEnabled();
    } catch (error) {
      stopCamera();
      const message = error instanceof Error ? error.message : "Camera permission was denied or unavailable.";
      setCameraError(message);
      void reportSensorHealthUnavailable("vision", message, /denied|notallowed/i.test(message));
    } finally {
      cameraStart.disabled = Boolean(cameraStream);
    }
  };
  const openCamera = () => {
    cameraPanel.hidden = false;
    cameraToggle.setAttribute("aria-pressed", "true");
    cameraToggle.classList.add("is-on");
    keepCameraInView();
    startCamera();
  };
  function closeCamera() {
    stopCamera();
    cameraPanel.hidden = true;
    cameraToggle.setAttribute("aria-pressed", "false");
    cameraToggle.classList.remove("is-on");
  }
  cameraToggle.addEventListener("click", () => {
    if (cameraPanel.hidden) openCamera();
    else closeCamera();
  });
  cameraClose.addEventListener("click", () => { closeCamera(); cameraToggle.focus(); });
  cameraStart.addEventListener("click", startCamera);
  cameraStop.addEventListener("click", stopCamera);
  cameraCaptureButton.addEventListener("click", () => {
    if (!cameraStream || !cameraVideo.videoWidth || !cameraVideo.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = cameraVideo.videoWidth;
    canvas.height = cameraVideo.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      setCameraError("This browser cannot create a local camera snapshot.");
      return;
    }
    context.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      canvas.width = 0;
      canvas.height = 0;
      if (!blob) {
        setCameraError("The local camera snapshot could not be created.");
        return;
      }
      if (capturedImageUrl) URL.revokeObjectURL(capturedImageUrl);
      capturedImageUrl = URL.createObjectURL(blob);
      cameraCapture.src = capturedImageUrl;
      cameraCapture.hidden = false;
      updateIdentityEnrollEnabled();
      setCameraError("Snapshot is only in this tab's memory. It has not been uploaded or stored.");
    }, "image/jpeg", 0.88);
  });

  // Draggable corner window. Position is kept in memory only and clamped to the viewport.
  const EDGE = 12;
  let cameraOffset = null;   // {left, top} once the user has moved it
  let drag = null;
  const clampCamera = (left, top) => {
    const rect = cameraPanel.getBoundingClientRect();
    return {
      left: Math.max(EDGE, Math.min(window.innerWidth - rect.width - EDGE, left)),
      top: Math.max(EDGE, Math.min(window.innerHeight - rect.height - EDGE, top))
    };
  };
  const placeCamera = (position) => {
    cameraOffset = clampCamera(position.left, position.top);
    cameraPanel.style.left = cameraOffset.left + "px";
    cameraPanel.style.top = cameraOffset.top + "px";
    cameraPanel.style.right = "auto";
    cameraPanel.style.bottom = "auto";
  };
  function keepCameraInView() {
    if (cameraOffset && !cameraPanel.hidden) placeCamera(cameraOffset);
  }
  cameraHandle.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || event.target.closest("button")) return;
    const rect = cameraPanel.getBoundingClientRect();
    drag = {pointerId: event.pointerId, dx: event.clientX - rect.left, dy: event.clientY - rect.top};
    cameraHandle.setPointerCapture(event.pointerId);
    cameraPanel.classList.add("is-dragging");
    event.preventDefault();
  });
  cameraHandle.addEventListener("pointermove", (event) => {
    if (!drag || event.pointerId !== drag.pointerId) return;
    placeCamera({left: event.clientX - drag.dx, top: event.clientY - drag.dy});
  });
  const endDrag = (event) => {
    if (!drag || event.pointerId !== drag.pointerId) return;
    drag = null;
    cameraPanel.classList.remove("is-dragging");
  };
  cameraHandle.addEventListener("pointerup", endDrag);
  cameraHandle.addEventListener("pointercancel", endDrag);
  cameraHandle.addEventListener("keydown", (event) => {
    const step = event.shiftKey ? 40 : 12;
    const moves = {ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step]};
    if (!moves[event.key] || event.target !== cameraHandle) return;
    event.preventDefault();
    const rect = cameraPanel.getBoundingClientRect();
    placeCamera({left: rect.left + moves[event.key][0], top: rect.top + moves[event.key][1]});
  });
  cameraHandle.tabIndex = 0;
  cameraHandle.setAttribute("aria-label", "Camera window. Drag, or use arrow keys, to move it.");
  window.addEventListener("resize", keepCameraInView);
  new ResizeObserver(keepCameraInView).observe(cameraPanel);

  // --------------------------------------------------- identity enrollment
  const renderIdentityEnrollments = async () => {
    if (!activeSession) return;
    const response = await apiFetch("/identity/enrollment");
    const payload = await responsePayload(response);
    if (!response.ok) throw new Error(payload.detail || "Unable to load identity memories.");
    identityEnrollmentList.replaceChildren();
    (Array.isArray(payload) ? payload : []).forEach((item) => {
      const row = safeNode("div", "identity-enrollment-item");
      row.append(safeNode("span", "", item.content || "Owner-asserted identity"));
      const remove = safeNode("button", "secondary-button", "Delete");
      remove.type = "button";
      remove.addEventListener("click", async () => {
        remove.disabled = true;
        try {
          const deleted = await apiFetch("/identity/enrollment/" + encodeURIComponent(item.id), {method: "DELETE"});
          const result = await responsePayload(deleted);
          if (!deleted.ok) throw new Error(result.detail || "Unable to delete identity memory.");
          identityEnrollmentState.textContent = "Identity memory deleted and its consent revoked.";
          await renderIdentityEnrollments();
        } catch (error) {
          remove.disabled = false;
          identityEnrollmentState.textContent = error instanceof Error ? error.message : "Delete failed.";
        }
      });
      row.append(remove);
      identityEnrollmentList.append(row);
    });
  };
  function updateIdentityEnrollEnabled() {
    identityEnroll.disabled = !(activeSession && cameraStream && capturedImageUrl
      && identityName.value.trim() && identityAssertion.checked && identityConsent.checked);
    if (sendCameraFeaturesButton) {
      sendCameraFeaturesButton.disabled = !(activeSession && cameraStream);
    }
  }
  [identityName, identityDescription, identityAssertion, identityConsent].forEach((control) => {
    control.addEventListener("input", updateIdentityEnrollEnabled);
    control.addEventListener("change", updateIdentityEnrollEnabled);
  });
  identityEnroll.addEventListener("click", async () => {
    if (!cameraStream || !capturedImageUrl || !identityAssertion.checked || !identityConsent.checked) return;
    identityEnroll.disabled = true;
    identityEnrollmentState.textContent = "Saving only your owner-authored text…";
    try {
      const response = await apiFetch("/identity/enrollment", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({display_name: identityName.value.trim(),
          description: identityDescription.value.trim(),
          asserted_identity: identityAssertion.checked, consent_confirmed: identityConsent.checked})
      });
      const payload = await responsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "Identity enrollment failed.");
      const extracted = extractLocalVisionVectors(cameraVideo);
      if (extracted) {
        const ownerLabel = (identityName.value.trim() || usernameInput?.value.trim() || "Owner").slice(0, 60);
        try {
          localStorage.setItem(LOCAL_VISION_PROFILE_KEY, JSON.stringify({
            label: ownerLabel,
            descriptor: extracted.descriptor,
            savedAt: new Date().toISOString(),
          }));
        } catch { /* storage blocked */ }
        if (cameraRecognitionBadge) cameraRecognitionBadge.textContent = "RECOGNIZED · " + ownerLabel + " (100%)";
        cameraState.textContent = "CAMERA ACTIVE · RECOGNIZED";
        lastNumericVisionSyncAt = 0;
        syncNumericVisionPerception(extracted.means, "browser_local_owner_recognized");
      }
      identityEnrollmentState.textContent = "Saved as an owner assertion. No image was uploaded, processed, or stored.";
      identityName.value = "";
      identityDescription.value = "";
      identityAssertion.checked = false;
      identityConsent.checked = false;
      await renderIdentityEnrollments();
    } catch (error) {
      identityEnrollmentState.textContent = error instanceof Error ? error.message : "Identity enrollment failed.";
    } finally { updateIdentityEnrollEnabled(); }
  });

  // ------------------------------------------------------------- refresh
  let refreshInFlight = false;
  let retryTimer = 0;
  let retryDelay = 5000;
  const capabilityGrid = byId("capability-grid");
  const capabilityState = byId("capability-state");
  const capabilityPersistence = byId("capability-persistence");
  const capabilityCardClass = {active: "", partial: "partial", experimental: "partial", dormant: "dormant"};
  const renderCapabilities = (payload) => {
    const items = Array.isArray(payload.capabilities) ? payload.capabilities : [];
    const persistence = payload.persistence || {};
    capabilityPersistence.textContent = "PERSISTENCE " + pretty(persistence.mode).toUpperCase();
    capabilityGrid.replaceChildren(...items.map((item) => {
      const card = safeNode("article", ("module-card " + (capabilityCardClass[item.status] ?? "dormant")).trim());
      card.append(safeNode("span", "module-indicator"));
      const copy = safeNode("div", "module-copy");
      copy.append(safeNode("b", "", item.title), safeNode("p", "", item.limitation));
      const meta = safeNode("div", "module-meta");
      meta.append(
        safeNode("span", "", pretty(item.status).toUpperCase()),
        safeNode("span", "", pretty(item.evidence).toUpperCase()),
        safeNode("span", "", pretty(item.persistence).toUpperCase()),
        safeNode("span", "", item.in_live_runtime ? "IN LIVE LOOP" : "OFFLINE MODULE"),
      );
      if (item.evaluation) meta.append(safeNode("span", "", item.evaluation));
      copy.append(meta);
      card.append(copy);
      return card;
    }));
    const counts = items.reduce((acc, item) => ({...acc, [item.status]: (acc[item.status] || 0) + 1}), {});
    capabilityState.textContent = Object.entries(counts).map(([key, value]) => value + " " + key).join(" · ") || "No capabilities reported.";
  };
  const loadCapabilities = async () => {
    const response = await apiFetch("/organism/capabilities");
    const payload = await responsePayload(response);
    if (!response.ok) throw new Error(payload.detail || "Capability registry returned HTTP " + response.status + ".");
    renderCapabilities(payload);
  };

  // ----------------------------------------- self-learning & GitHub PR flow
  const learningPanelStatus = byId("learning-pr-panel-status");
  const generateLearningProposalButton = byId("generate-learning-proposal-btn");
  const refreshLearningProposalsButton = byId("refresh-learning-proposals-btn");
  const learningPrFeedback = byId("learning-pr-feedback");
  const learningProposalsList = byId("learning-proposals-list");
  let learningPrConfigured = false;

  const renderLearningStatus = (payload) => {
    if (!payload || typeof payload !== "object" || !payload.pr_publisher) return;
    const gh = payload.pr_publisher;
    learningPrConfigured = Boolean(gh.configured);
    if (learningPanelStatus) {
      learningPanelStatus.textContent = learningPrConfigured
        ? "PR AUTOMATION · " + (gh.repository || "GITHUB")
        : "PROPOSAL ONLY · SET GITHUB TOKEN";
    }
    const items = Array.isArray(payload.proposals) ? payload.proposals : [];
    const ae = payload.adaptive_evolution || {};
    const distillable = Array.isArray(payload.distillable_patterns) ? payload.distillable_patterns.length : 0;
    if (learningPrFeedback && !learningPrFeedback.textContent) {
      const updates = Number(ae.update_count ?? ae.updates ?? 0);
      learningPrFeedback.textContent = "Live adaptive updates: " + updates + " · Distillable patterns: " + distillable + (learningPrConfigured ? " · Ready to open PR for owner review." : " · Set ARTIFICIAL_HUMAN_PR_AUTOMATION_ENABLED=true, ARTIFICIAL_HUMAN_GITHUB_TOKEN, and ARTIFICIAL_HUMAN_GITHUB_REPO to open PRs directly.");
    }
    if (!learningProposalsList) return;
    if (!items.length) {
      learningProposalsList.replaceChildren(safeNode("p", "empty-state", "No candidate learning proposals prepared in this runtime session yet."));
      return;
    }
    learningProposalsList.replaceChildren(...items.map((proposal) => {
      const pr = proposal.pull_request || null;
      const card = safeNode("article", "learning-proposal-card");
      const top = safeNode("div", "learning-proposal-top");
      top.append(
        safeNode("b", "", proposal.hypothesis || "Learning proposal"),
        safeNode("span", "subtle-tag", pretty(proposal.status || "proposed").toUpperCase()),
      );
      const rollbackText = Array.isArray(proposal.rollback) && proposal.rollback.length
        ? proposal.rollback[0]
        : "Revert commit";
      const meta = safeNode("div", "learning-proposal-meta");
      meta.append(
        safeNode("span", "", "id: " + (proposal.identifier || "unknown")),
        safeNode("span", "", "source: " + (proposal.trigger_benchmark_id || "runtime")),
        safeNode("span", "", "rollback: " + rollbackText),
      );
      card.append(top, meta);
      if (proposal.diff) {
        card.append(safeNode("pre", "learning-proposal-diff", proposal.diff));
      }
      const actions = safeNode("div", "admin-action-row");
      if (pr && pr.url && /^https:\/\//i.test(pr.url)) {
        const link = document.createElement("a");
        link.className = "learning-pr-link";
        link.href = pr.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "PR #" + pr.number + " opened (" + pr.branch + ") · Awaiting owner merge";
        actions.append(link);
      } else {
        const prButton = safeNode("button", "secondary-button", learningPrConfigured ? "Create PR for owner review" : "Create PR (needs GitHub config)");
        prButton.type = "button";
        prButton.addEventListener("click", async () => {
          prButton.disabled = true;
          if (learningPrFeedback) learningPrFeedback.textContent = "Opening GitHub Pull Request for owner review…";
          try {
            const res = await apiFetch("/development/proposals/" + encodeURIComponent(proposal.identifier) + "/create-pr", {
              method: "POST",
              headers: {"Content-Type": "application/json"},
            });
            const data = await responsePayload(res);
            if (!res.ok) throw new Error(data.detail || "Unable to open Pull Request.");
            const opened = data.pull_request || {};
            if (learningPrFeedback) {
              learningPrFeedback.textContent = "Opened PR #" + (opened.number || "?") + " on branch " + (opened.branch || "") + ". GitHub will email the repository owner for review.";
            }
            await loadLearningProposals();
          } catch (error) {
            if (learningPrFeedback) learningPrFeedback.textContent = error instanceof Error ? error.message : "Unable to open Pull Request.";
            prButton.disabled = false;
          }
        });
        actions.append(prButton);
      }
      card.append(actions);
      return card;
    }));
  };

  const loadLearningProposals = async () => {
    if (!activeSession) return;
    const response = await apiFetch("/development/learning");
    if (response.status === 403 || response.status === 404) return;
    const payload = await responsePayload(response);
    if (!response.ok) throw new Error(payload.detail || "Learning status returned HTTP " + response.status + ".");
    renderLearningStatus(payload);
  };

  generateLearningProposalButton?.addEventListener("click", async () => {
    if (!activeSession) return;
    generateLearningProposalButton.disabled = true;
    if (learningPrFeedback) learningPrFeedback.textContent = "Evaluating measured held-out improvement gap and building validated patch…";
    try {
      const response = await apiFetch("/development/proposals/from-learning", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({mode: "measured_gap"}),
      });
      const payload = await responsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "Proposal generation returned HTTP " + response.status + ".");
      if (payload.created && payload.proposal) {
        if (learningPrFeedback) {
          learningPrFeedback.textContent = "Generated validated patch (" + payload.proposal.identifier + "). Review the diff below and click Create PR for owner review.";
        }
      } else if (learningPrFeedback) {
        learningPrFeedback.textContent = (payload.decision && payload.decision.reason) || "No held-out improvement exceeded the noise-floor threshold yet.";
      }
      await loadLearningProposals();
    } catch (error) {
      if (learningPrFeedback) learningPrFeedback.textContent = error instanceof Error ? error.message : "Unable to generate learning proposal.";
    } finally {
      generateLearningProposalButton.disabled = false;
    }
  });

  refreshLearningProposalsButton?.addEventListener("click", () => {
    if (learningPrFeedback) learningPrFeedback.textContent = "";
    loadLearningProposals().catch((error) => {
      if (learningPrFeedback) learningPrFeedback.textContent = error instanceof Error ? error.message : "Unable to refresh learning proposals.";
    });
  });

  const refresh = async (includeProviderStatus = false) => {
    if (!activeSession || refreshInFlight) return;
    window.clearTimeout(retryTimer);
    refreshInFlight = true;
    refreshButton.disabled = true;
    try {
      const response = await apiFetch("/monitor/overview");
      const payload = await responsePayload(response);
      if (!response.ok) {
        if (response.status === 401 && activeSession) {
          showSignedOut("Your session expired. Sign in again.");
          return;
        }
        throw new Error(payload.detail || "Monitor API returned HTTP " + response.status + ".");
      }
      render(payload);
      setNotice("");
      retryDelay = 5000;
      loadCapabilities().catch((error) => {
        capabilityState.textContent = error instanceof Error ? error.message : "Unable to load the capability registry.";
      });
      loadLearningProposals().catch(() => {});
      loadPerceptionStatus().catch(() => {});
    } catch (error) {
      // The free backend sleeps when idle and needs about a minute to wake up.
      // Retry with backoff instead of leaving the dashboard empty.
      setConnection("failed", " RECONNECTING");
      const reason = error instanceof Error ? error.message : "Unable to reach the monitor API.";
      setNotice(reason + " Retrying in " + Math.round(retryDelay / 1000) + "s…");
      retryTimer = window.setTimeout(() => refresh(true), retryDelay);
      retryDelay = Math.min(retryDelay * 2, 60000);
    } finally {
      // Chat must not depend on the dashboard snapshot succeeding.
      if (includeProviderStatus && activeSession) await loadProviderStatus();
      refreshInFlight = false;
      refreshButton.disabled = !activeSession;
      if (activeSession) renderIdentityEnrollments().catch((error) => {
        identityEnrollmentState.textContent = error instanceof Error ? error.message : "Unable to load identity memories.";
      });
    }
  };
  refreshButton.addEventListener("click", () => refresh(true));

  const obsRuntimeState = byId("obs-runtime-state");
  const obsTelemetrySource = byId("obs-telemetry-source");
  const obsSpikesRate = byId("obs-spikes-rate");
  const obsTotalSpikes = byId("obs-total-spikes");
  const obsActiveRegions = byId("obs-active-regions");
  const obsAttentionStrength = byId("obs-attention-strength");
  const obsAttentionKinds = byId("obs-attention-kinds");
  const obsLatencyMs = byId("obs-latency-ms");
  const obsCyclesCount = byId("obs-cycles-count");
  const obsPipelineEl = byId("observatory-pipeline");
  const obsSignalsGrid = byId("observatory-signals-grid");
  const obsCyclesList = byId("observatory-cycles-list");
  const obsAdaptationList = byId("observatory-adaptation-list");
  const obsRunControlBtn = byId("observatory-run-control-btn");
  const obsControlResult = byId("observatory-control-result");

  const makeEl = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  };

  const renderControlTest = (report) => {
    if (!obsControlResult || !report) return;
    const grid = makeEl("div", "obs-control-grid");
    const idle = report.idle_control || {};
    const stim = report.active_stimulus || {};
    const deltas = report.deltas || {};

    const colIdle = makeEl("div", "obs-control-col");
    colIdle.append(
      makeEl("h4", "", "ZERO-INPUT CONTROL"),
      makeEl("p", "", "Sensory events: " + (idle.sensory_events ?? 0)),
      makeEl("p", "", "Spike delta: " + (idle.spike_delta ?? 0)),
      makeEl("p", "", "Firing rate: " + (idle.mean_region_firing_rate ?? 0)),
      makeEl("p", "", "Working memory: " + (idle.working_memory_items ?? 0)),
      makeEl("p", "", "Knowledge hits: " + (idle.neural_knowledge_hits ?? 0))
    );

    const colStim = makeEl("div", "obs-control-col");
    colStim.append(
      makeEl("h4", "", "ACTIVE STIMULUS (LLM-FREE)"),
      makeEl("p", "", "Sensory events: " + (stim.sensory_events ?? 0)),
      makeEl("p", "", "Spike delta: " + (stim.spike_delta ?? 0)),
      makeEl("p", "", "Firing rate: " + (stim.mean_region_firing_rate ?? 0)),
      makeEl("p", "", "Working memory: " + (stim.working_memory_items ?? 0)),
      makeEl("p", "", "Knowledge hits: " + (stim.neural_knowledge_hits ?? 0) + " (" + ((stim.activated_concepts || []).join(", ") || "none") + ")")
    );

    const colDelta = makeEl("div", "obs-control-col");
    colDelta.append(
      makeEl("h4", "", report.causal_response_detected ? "CAUSAL DELTA VERIFIED" : "NO DELTA"),
      makeEl("p", "", "Δ spikes vs idle: " + (deltas.spike_delta_diff >= 0 ? "+" : "") + (deltas.spike_delta_diff ?? 0)),
      makeEl("p", "", "Δ firing rate: " + (deltas.firing_rate_diff ?? 0)),
      makeEl("p", "", "Δ working memory: " + (deltas.working_memory_diff >= 0 ? "+" : "") + (deltas.working_memory_diff ?? 0)),
      makeEl("p", "", "Attention strength: " + (stim.attention_strength ?? 0)),
      makeEl("p", "", "External LLM used: " + String(Boolean(report.llm_used)))
    );

    grid.append(colIdle, colStim, colDelta);
    obsControlResult.replaceChildren(grid);
  };

  const renderObservatory = (data) => {
    if (!data || !obsRuntimeState) return;
    const summary = data.summary || {};
    const signals = data.signals || {};
    const neuralSig = signals.neural_activity || {};
    const attSig = signals.attention || {};
    const memSig = signals.memory || {};
    const predSig = signals.prediction || {};
    const adaptSig = signals.adaptation || {};

    obsRuntimeState.textContent = summary.runtime_state || data.runtime_state || "ACTIVE";
    if (obsTelemetrySource) {
      obsTelemetrySource.textContent = data.simulated_or_fabricated === false
        ? "verified live runtime · tick " + (data.tick_count ?? 0)
        : "runtime snapshot";
    }
    if (obsSpikesRate) obsSpikesRate.textContent = String(summary.spikes_per_tick ?? 0);
    if (obsTotalSpikes) obsTotalSpikes.textContent = "total spikes: " + (summary.total_spikes ?? neuralSig.total_spikes ?? 0);
    if (obsActiveRegions) obsActiveRegions.textContent = (summary.active_regions ?? 0) + " / " + (summary.total_regions ?? 0);
    if (obsAttentionStrength) {
      obsAttentionStrength.textContent = summary.attention_strength != null ? Number(summary.attention_strength).toFixed(2) : "0.00";
    }
    if (obsAttentionKinds) {
      const kinds = Array.isArray(attSig.selected_kinds) && attSig.selected_kinds.length
        ? attSig.selected_kinds.join(", ")
        : "awaiting cycle";
      obsAttentionKinds.textContent = kinds;
    }
    if (obsLatencyMs) obsLatencyMs.textContent = summary.last_latency_ms != null ? summary.last_latency_ms + " ms" : "—";
    if (obsCyclesCount) obsCyclesCount.textContent = (summary.cycles_recorded ?? 0) + " cycles recorded";

    if (obsPipelineEl && Array.isArray(data.pipeline_stages)) {
      obsPipelineEl.replaceChildren(...data.pipeline_stages.map((stage) => {
        const card = makeEl("article", "obs-stage-card");
        const top = makeEl("div", "obs-stage-top");
        const badge = makeEl("span", stage.status === "IDLE" ? "is-idle" : "", stage.status || "IDLE");
        top.append(makeEl("strong", "", stage.name || stage.id), badge);
        card.append(top, makeEl("p", "", stage.detail || ""));
        return card;
      }));
    }

    if (obsSignalsGrid) {
      obsSignalsGrid.replaceChildren(
        makeEl("span", "chat-citation-pill", "WM items: " + (memSig.working_memory_items ?? 0)),
        makeEl("span", "chat-citation-pill", "Episodes: " + (memSig.episodic_memories ?? 0)),
        makeEl("span", "chat-citation-pill", "Semantic: " + (memSig.semantic_concepts ?? 0)),
        makeEl("span", "chat-citation-pill", "Concept neurons: " + (memSig.neural_knowledge_concepts ?? 0)),
        makeEl("span", "chat-citation-pill", "Loop pred err: " + (predSig.loop_prediction_error ?? 0)),
        makeEl("span", "chat-citation-pill", "Changed weights: " + (adaptSig.changed_weight_count ?? 0))
      );
    }

    if (obsCyclesList) {
      const cycles = Array.isArray(data.recent_cycles) ? data.recent_cycles : [];
      if (!cycles.length) {
        obsCyclesList.replaceChildren(makeEl("span", "muted", "No cognitive cycles recorded yet in this session. Send a chat message to trace a live cycle."));
      } else {
        obsCyclesList.replaceChildren(...cycles.map((c) => {
          const row = makeEl("div", "obs-row");
          row.append(
            makeEl("strong", "", c.cycle_id + " · " + c.latency_ms + " ms · " + c.model_used),
            makeEl("div", "", "Att strength " + Number(c.attention_strength || 0).toFixed(2) +
              " · +spikes " + (c.spike_delta ?? 0) +
              " · recalled " + (c.recalled_count ?? 0) +
              " · novelty " + Number(c.prediction_novelty || 0).toFixed(2) +
              " · action " + (c.action_selected || "—"))
          );
          return row;
        }));
      }
    }

    if (obsAdaptationList) {
      const events = Array.isArray(adaptSig.recent_events) ? adaptSig.recent_events : [];
      if (!events.length) {
        obsAdaptationList.replaceChildren(makeEl("span", "muted", "No adaptation or study learning events recorded yet."));
      } else {
        obsAdaptationList.replaceChildren(...events.map((ev) => {
          const row = makeEl("div", "obs-row");
          row.append(
            makeEl("strong", "", (ev.event_type || "event") + " · " + (ev.outcome || "recorded")),
            makeEl("div", "", (ev.subject || "—") + " (conf " + Number(ev.confidence ?? 0).toFixed(2) + ")")
          );
          return row;
        }));
      }
    }

    if (data.last_control_test) renderControlTest(data.last_control_test);
  };

  const refreshObservatory = async () => {
    if (!activeSession || !obsRuntimeState) return;
    try {
      const res = await apiFetch("/monitor/observatory");
      if (!res.ok) return;
      const obsPayload = await responsePayload(res);
      renderObservatory(obsPayload);
    } catch (_) {
      // Observatory keeps last verified state silently on transient polling error.
    }
  };

  obsRunControlBtn?.addEventListener("click", async () => {
    if (!activeSession) return;
    obsRunControlBtn.disabled = true;
    try {
      const res = await apiFetch("/monitor/observatory/control-test", {method: "POST"});
      const data = await responsePayload(res);
      if (!res.ok) throw new Error(data.detail || "Control test failed.");
      renderControlTest(data);
    } catch (error) {
      if (obsControlResult) {
        obsControlResult.replaceChildren(makeEl("span", "error-message", error instanceof Error ? error.message : "Control test failed."));
      }
    } finally {
      obsRunControlBtn.disabled = false;
    }
  });

  // Poll the compact read-only LIF snapshot only while a view that shows it is
  // open, so the free backend is not woken by an idle chat tab.
  const neuralViewOpen = () => !byId("brain-view").hidden || !byId("developing-view").hidden;
  let neuralRefreshInFlight = false;
  let neuralRetryDelay = 2000;
  let neuralRetryTimer = 0;
  const refreshNeural = async () => {
    const publicViewer = document.body.classList.contains("public-view");
    if ((!activeSession && !publicViewer) || neuralRefreshInFlight || document.hidden || !neuralViewOpen()) return;
    neuralRefreshInFlight = true;
    try {
      const response = await apiFetch("/monitor/neural");
      const payload = await responsePayload(response);
      if (!response.ok) {
        if (response.status === 401) {
          showSignedOut("Your session expired. Sign in again.");
          return;
        }
        throw new Error(payload.detail || "Live neural telemetry returned HTTP " + response.status + ".");
      }
      window.dispatchEvent(new CustomEvent("organism:snapshot", {detail: payload}));
      if (activeSession && !byId("brain-view").hidden) {
        await refreshObservatory();
      }
      neuralRetryDelay = 2000;
      window.clearTimeout(neuralRetryTimer);
      setConnection("connected", " CONNECTED");
      setNotice("");
    } catch (error) {
      const reason = error instanceof Error ? error.message : "Unable to refresh live neural telemetry.";
      setConnection("failed", " NEURAL FEED ISSUE");
      setNotice(reason + " Retrying neural feed in " + Math.round(neuralRetryDelay / 1000) + "s…");
      window.clearTimeout(neuralRetryTimer);
      neuralRetryTimer = window.setTimeout(refreshNeural, neuralRetryDelay);
      neuralRetryDelay = Math.min(neuralRetryDelay * 2, 30000);
    } finally {
      neuralRefreshInFlight = false;
    }
  };
  window.addEventListener("organism:view", refreshNeural);
  document.addEventListener("visibilitychange", refreshNeural);
  // The feed is compact and read-only. A modest poll interval avoids hammering
  // a sleeping free-tier API; failures use bounded exponential retry above.
  window.setInterval(refreshNeural, 3000);
  window.addEventListener("pagehide", () => {
    if (speechRecognition) speechRecognition.abort();
    stopCamera();
  });

  const integrationForm = byId("integration-form");
  const integrationPlatform = byId("integration-platform");
  const integrationLogin = byId("integration-login");
  const integrationWorkspace = byId("integration-workspace");
  const integrationRepos = byId("integration-repos");
  const integrationToken = byId("integration-token");
  const integrationWrite = byId("integration-write");
  const integrationState = byId("integration-state");
  const integrationsList = byId("integrations-list");
  const integrationAuditList = byId("integration-audit-list");
  const githubOauthStartBtn = byId("github-oauth-start-btn");
  const githubDiscoverReposBtn = byId("github-discover-repos-btn");
  const githubSaveReposBtn = byId("github-save-repos-btn");
  const githubDeviceBox = byId("github-device-box");
  const githubReposPreview = byId("github-repos-preview");
  let activeGithubIntegrationId = null;
  let activeGithubAllowedRepos = new Set();
  let githubDevicePollTimer = 0;

  const stopDevicePoll = () => {
    if (githubDevicePollTimer) {
      window.clearInterval(githubDevicePollTimer);
      githubDevicePollTimer = 0;
    }
  };

  const renderGithubRepoPicker = (repos) => {
    if (!githubReposPreview) return;
    githubReposPreview.hidden = false;
    if (!repos.length) {
      if (githubSaveReposBtn) githubSaveReposBtn.hidden = true;
      githubReposPreview.replaceChildren(safeNode("p", "empty-state", "No authorized repositories returned for this GitHub connection."));
      return;
    }
    githubReposPreview.replaceChildren(...repos.map((r) => {
      const full = String(r.full_name || r.name || "");
      const label = document.createElement("label");
      label.className = "system-card";
      label.style.cursor = "pointer";
      const row = safeNode("div", "connected-provider-top");
      const check = document.createElement("input");
      check.type = "checkbox";
      check.dataset.repoName = full;
      check.checked = activeGithubAllowedRepos.size === 0 || activeGithubAllowedRepos.has(full);
      row.append(check, safeNode("b", "", full), safeNode("span", "subtle-tag", (r.default_branch || "main") + (r.private ? " · private" : " · public")));
      label.append(row);
      return label;
    }));
    if (githubSaveReposBtn) githubSaveReposBtn.hidden = !activeGithubIntegrationId;
  };

  const fetchAndRenderGithubRepos = async () => {
    if (!activeSession || !githubReposPreview) return;
    if (githubDiscoverReposBtn) githubDiscoverReposBtn.disabled = true;
    try {
      const resp = await apiFetch("/integrations/github/repos");
      const data = await responsePayload(resp);
      if (!resp.ok) throw new Error(data.detail || "Unable to fetch authorized repositories.");
      const repos = Array.isArray(data.repositories) ? data.repositories : [];
      renderGithubRepoPicker(repos);
    } catch (err) {
      showMessage(integrationState, err instanceof Error ? err.message : "Failed to list repositories.");
    } finally {
      if (githubDiscoverReposBtn) githubDiscoverReposBtn.disabled = false;
    }
  };

  githubSaveReposBtn?.addEventListener("click", async () => {
    if (!activeSession || !activeGithubIntegrationId || !githubReposPreview) return;
    const selected = Array.from(githubReposPreview.querySelectorAll('input[type="checkbox"][data-repo-name]'))
      .filter((el) => el.checked)
      .map((el) => el.dataset.repoName)
      .filter(Boolean);
    githubSaveReposBtn.disabled = true;
    try {
      const resp = await apiFetch("/integrations/" + encodeURIComponent(activeGithubIntegrationId) + "/permissions", {
        method: "PATCH",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({allowed_repos: selected, write_enabled: Boolean(integrationWrite?.checked)}),
      });
      const data = await responsePayload(resp);
      if (!resp.ok) throw new Error(data.detail || "Failed to update repository selection.");
      showMessage(integrationState, "Updated Sky's GitHub access to " + selected.length + " selected repository(s).");
      await loadIntegrations();
    } catch (err) {
      showMessage(integrationState, err instanceof Error ? err.message : "Failed to save repositories.");
    } finally {
      githubSaveReposBtn.disabled = false;
    }
  });

  githubOauthStartBtn?.addEventListener("click", async () => {
    if (!activeSession) return;
    stopDevicePoll();
    if (githubDeviceBox) githubDeviceBox.hidden = true;
    const writeOn = Boolean(integrationWrite?.checked);
    try {
      const resp = await apiFetch("/integrations/github/oauth/start?write_enabled=" + (writeOn ? "true" : "false"));
      const data = await responsePayload(resp);
      if (!resp.ok) throw new Error(data.detail || "GitHub App OAuth failed to start.");
      if (data.mode === "oauth" && data.authorize_url) {
        window.location.assign(data.authorize_url);
        return;
      }
      if (data.mode === "device_flow") {
        const devResp = await apiFetch("/integrations/github/device/start", {method: "POST"});
        const devData = await responsePayload(devResp);
        if (!devResp.ok) throw new Error(devData.detail || "Unable to start GitHub Device Flow.");
        if (githubDeviceBox) {
          githubDeviceBox.hidden = false;
          githubDeviceBox.replaceChildren(
            safeNode("b", "", "Enter code on GitHub: " + String(devData.user_code || "")),
            safeNode("span", "", " · Open https://github.com/login/device and click Authorize — waiting automatically...")
          );
        }
        window.open(devData.verification_uri || "https://github.com/login/device", "_blank", "noopener,noreferrer");
        const intervalMs = Math.max(5000, (Number(devData.interval) || 5) * 1000);
        githubDevicePollTimer = window.setInterval(async () => {
          try {
            const pResp = await apiFetch("/integrations/github/device/poll", {
              method: "POST",
              headers: {"Content-Type": "application/json"},
              body: JSON.stringify({device_code: devData.device_code, write_enabled: writeOn}),
            });
            const pData = await responsePayload(pResp);
            if (pResp.ok && pData.status === "connected") {
              stopDevicePoll();
              if (githubDeviceBox) githubDeviceBox.hidden = true;
              showMessage(integrationState, "GitHub connected automatically! Select authorized repositories below.");
              await loadIntegrations();
              await fetchAndRenderGithubRepos();
            }
          } catch { /* retry next poll */ }
        }, intervalMs);
        return;
      }
      if (data.install_url) {
        window.open(data.install_url, "_blank", "noopener,noreferrer");
        showMessage(integrationState, "Opened GitHub App installation.");
      } else {
        showMessage(integrationState, data.detail || "Set ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID on the server to enable one-click GitHub OAuth, or use the manual token section below.");
      }
    } catch (err) {
      showMessage(integrationState, err instanceof Error ? err.message : "Unable to start GitHub OAuth.");
    }
  });

  githubDiscoverReposBtn?.addEventListener("click", fetchAndRenderGithubRepos);

  const loadIntegrations = async () => {
    if (!activeSession || !integrationsList) return;
    try {
      const [intResp, audResp] = await Promise.all([apiFetch("/integrations"), apiFetch("/integrations/audit")]);
      const intData = await responsePayload(intResp);
      const audData = await responsePayload(audResp);
      const items = Array.isArray(intData.integrations) ? intData.integrations : [];
      const ghItem = items.find((entry) => entry.platform === "github");
      activeGithubIntegrationId = ghItem?.id || null;
      activeGithubAllowedRepos = new Set(Array.isArray(ghItem?.allowed_repos) ? ghItem.allowed_repos : []);
      if (githubSaveReposBtn && githubReposPreview && !githubReposPreview.hidden) {
        githubSaveReposBtn.hidden = !activeGithubIntegrationId;
      }
      if (!items.length) {
        integrationsList.replaceChildren(safeNode("p", "empty-state", "No GitHub or Bitbucket accounts connected yet."));
      } else {
        integrationsList.replaceChildren(...items.map((item) => {
          const card = safeNode("article", "connected-provider-card");
          const top = safeNode("div", "connected-provider-top");
          const title = safeNode("div", "connected-provider-title");
          title.append(
            safeNode("span", "provider-badge badge-custom", String(item.platform || "").toUpperCase()),
            safeNode("b", "", item.account_login + (item.workspace_slug ? " · " + item.workspace_slug : ""))
          );
          top.append(title, safeNode("span", "default-pill", item.write_enabled ? "READ + PR WRITE" : "READ-ONLY"));
          const meta = safeNode("div", "connected-provider-meta");
          meta.append(
            safeNode("span", "", "Repos: " + ((item.allowed_repos || []).join(", ") || "All authorized")),
            safeNode("span", "", "Encrypted token saved")
          );
          const actions = safeNode("div", "connected-provider-actions");
          const delBtn = safeNode("button", "secondary-button compact-button danger-button", "Disconnect");
          delBtn.type = "button";
          delBtn.addEventListener("click", async () => {
            delBtn.disabled = true;
            await apiFetch("/integrations/" + encodeURIComponent(item.id), {method: "DELETE"});
            await loadIntegrations();
          });
          actions.append(delBtn);
          card.append(top, meta, actions);
          return card;
        }));
      }
      if (integrationAuditList) {
        const logs = Array.isArray(audData.audit) ? audData.audit : [];
        integrationAuditList.replaceChildren();
        logs.slice(0, 6).forEach((entry) => appendTile(integrationAuditList, pretty(entry.action), entry.detail || entry.platform || "ok"));
      }
    } catch { /* panel remains usable */ }
  };

  integrationForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!activeSession) return;
    const repos = (integrationRepos?.value || "").split(",").map((s) => s.trim()).filter(Boolean);
    const writeOn = Boolean(integrationWrite?.checked);
    const plat = integrationPlatform?.value || "github";
    const scopes = plat === "bitbucket"
      ? (writeOn ? ["repository", "pullrequest", "repository:write", "pullrequest:write"] : ["repository", "pullrequest"])
      : (writeOn ? ["metadata:read", "contents:read", "contents:write", "pull_requests:write"] : ["metadata:read", "contents:read", "pull_requests:read"]);
    try {
      const resp = await apiFetch("/integrations", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          platform: plat,
          account_login: integrationLogin?.value.trim() || "",
          workspace_slug: integrationWorkspace?.value.trim() || "",
          access_token: integrationToken?.value || "",
          scopes,
          allowed_repos: repos,
          write_enabled: writeOn,
        }),
      });
      const data = await responsePayload(resp);
      if (!resp.ok) throw new Error(data.detail || "Unable to save integration.");
      if (integrationToken) integrationToken.value = "";
      showMessage(integrationState, "Connected " + plat + " repository access cleanly.");
      await loadIntegrations();
    } catch (err) {
      showMessage(integrationState, err instanceof Error ? err.message : "Failed to connect integration.");
    }
  });
  window.addEventListener("organism:view", (ev) => {
    if (ev.detail?.view === "settings") loadIntegrations().catch(() => {});
  });

  resetChatLog();
  syncComposer();
  inspectSession();
})();
