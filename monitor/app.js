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
  const dashboard = byId("dashboard");
  const statePill = byId("connection-state");
  const refreshButton = byId("refresh-button");
  const logoutButton = byId("logout-button");
  const simulationDay = byId("simulation-day");
  const simulationDayValue = byId("simulation-day-value");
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
  const cameraStart = byId("camera-start");
  const cameraCaptureButton = byId("camera-capture-button");
  const cameraStop = byId("camera-stop");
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
  let providerReady = false;
  let activeSession = false;
  let cameraStream = null;
  let capturedImageUrl = null;
  let speechRecognition = null;
  let voiceMode = false;
  let passkeyIsRegistered = false;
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
  const setConnection = (state, label) => {
    statePill.className = "state-pill " + state;
    statePill.lastChild.textContent = label;
  };
  const setError = (message) => {
    errorBox.hidden = !message;
    errorBox.textContent = message || "";
  };
  const setPasskeyError = (message) => {
    passkeyError.hidden = !message;
    passkeyError.textContent = message || "";
  };
  const setCameraError = (message) => {
    cameraError.hidden = !message;
    cameraError.textContent = message || "";
  };
  const apiFetch = (path, options = {}) => fetch(apiBase + path, {
    ...options,
    headers: {
      "Accept": "application/json",
      ...(options.headers || {})
    },
    cache: "no-store",
    credentials: "same-origin",
    redirect: "error"
  });
  const responsePayload = async (response) => {
    try { return await response.json(); } catch { return {}; }
  };

  const appendBar = (parent, label, value, meta, tone) => {
    const row = safeNode("div", tone === "blue" ? "proj-row" : "pop-row");
    row.append(safeNode("span", tone === "blue" ? "proj-name" : "pop-name", label));
    const track = safeNode("div", "bar-track");
    const fill = safeNode("div", "bar-fill");
    fill.style.width = Math.max(0, Math.min(100, value * 100)) + "%";
    track.append(fill);
    row.append(track);
    row.append(safeNode(
      "span",
      tone === "blue" ? "proj-value" : "bar-value",
      (value * 100).toFixed(1) + "%"
    ));
    if (meta) row.append(safeNode("span", "pop-meta", meta));
    parent.append(row);
  };

  const render = (payload) => {
    const snap = payload?.development?.prenatal;
    if (!snap || !Array.isArray(snap.populations) || !Array.isArray(snap.projections)) {
      throw new Error("The API responded, but its monitoring snapshot has an unexpected shape.");
    }
    byId("phase-value").textContent = pretty(snap.phase);
    byId("day-value").textContent = "DAY " + snap.age_days + " · WEEK " + snap.gestational_week + " / 40";
    byId("population-value").textContent = snap.population_count;
    byId("projection-value").textContent = snap.projection_count;
    byId("updates-value").textContent = Number(snap.total_plasticity_updates || 0).toLocaleString();
    byId("exposures-value").textContent = Number(snap.accepted_exposures || 0) + " accepted simulated cues";
    byId("mean-strength").textContent = "MEAN " + (Number(snap.mean_projection_strength || 0) * 100).toFixed(2) + "%";

    const populations = byId("population-list");
    populations.replaceChildren();
    snap.populations.forEach((item) => {
      appendBar(populations, pretty(item.identifier), Number(item.maturity || 0),
        "activity " + (Number(item.activity || 0) * 100).toFixed(1) + "% · " + item.capacity_units + " abstract units");
    });

    const projections = byId("projection-list");
    projections.replaceChildren();
    snap.projections.forEach((item) => {
      appendBar(projections, pretty(item.source) + " → " + pretty(item.target), Number(item.strength || 0),
        Number(item.update_count || 0).toLocaleString() + " updates", "blue");
    });

    const systems = byId("systems-grid");
    systems.replaceChildren();
    Object.entries(payload.cognitive_systems || {}).forEach(([name, state]) => {
      const tile = safeNode("article", "system-tile");
      tile.append(safeNode("div", "system-name", pretty(name)));
      tile.append(safeNode("div", "system-state", pretty(state)));
      systems.append(tile);
    });
    const dynamics = payload.organism?.neural_dynamics;
    if (dynamics && Array.isArray(dynamics.populations)) {
      const summary = safeNode("article", "system-tile");
      summary.append(safeNode("div", "system-name", "recurrent activity"));
      summary.append(safeNode(
        "div",
        "system-state",
        Number(dynamics.inputs_processed || 0).toLocaleString() + " inputs · "
          + Number(dynamics.integration_steps || 0).toLocaleString() + " updates · "
          + dynamics.active_population_count + "/" + dynamics.population_count + " active"
      ));
      systems.append(summary);
      dynamics.populations.forEach((population) => {
        const tile = safeNode("article", "system-tile");
        tile.append(safeNode("div", "system-name", "activity · " + pretty(population.identifier)));
        const track = safeNode("div", "bar-track");
        const fill = safeNode("div", "bar-fill");
        fill.style.width = Math.max(0, Math.min(100, Number(population.activity || 0) * 100)) + "%";
        track.append(fill);
        tile.append(track);
        tile.append(safeNode("div", "system-state", (Number(population.activity || 0) * 100).toFixed(1) + "%"));
        systems.append(tile);
      });
    }
    const associations = payload.organism?.associative_memory;
    if (associations) {
      const tile = safeNode("article", "system-tile");
      tile.append(safeNode("div", "system-name", "associative memory"));
      tile.append(safeNode(
        "div",
        "system-state",
        Number(associations.association_count || 0).toLocaleString() + " links · "
          + Number(associations.coactivations || 0).toLocaleString() + " co-activations"
      ));
      systems.append(tile);
    }
    const runtime = payload.organism?.runtime || {};
    [
      ["identity source", runtime.identity_source || "unknown"],
      ["storage mode", runtime.storage_mode || "unknown"],
      ["external database", runtime.external_database_connected === false ? "not connected" : "status unavailable"],
      ["restart retention", runtime.personal_experience_persists_restart === false ? "volatile · resets on restart" : "status unavailable"]
    ].forEach(([name, state]) => {
      const tile = safeNode("article", "system-tile");
      tile.append(safeNode("div", "system-name", name));
      tile.append(safeNode("div", "system-state", pretty(state)));
      systems.append(tile);
    });
    byId("last-updated").textContent = "UPDATED " + new Date(payload.observed_at || Date.now()).toLocaleString();
    dashboard.hidden = false;
    renderIdentityEnrollments().catch((error) => { identityEnrollmentState.textContent = error instanceof Error ? error.message : "Unable to load identity memories."; });
    setConnection("connected", " CONNECTED");
    refreshButton.disabled = false;
    window.dispatchEvent(new CustomEvent("organism:overview", {detail: payload}));
    window.dispatchEvent(new CustomEvent("organism:snapshot", {detail: payload}));
  };

  const setProviderState = (status) => {
    providerReady = Boolean(status?.configured);
    const missingRemoteKey = !providerReady
      && Boolean(status?.model)
      && /^https:\/\//.test(String(status?.base_url || ""))
      && status?.authentication_configured === false;
    providerState.textContent = providerReady
      ? "MODEL READY · " + String(status.model || "CONFIGURED")
      : missingRemoteKey ? "PROVIDER KEY REQUIRED" : "MODEL NOT CONFIGURED";
    providerNote.textContent = providerReady
      ? "The cognitive cycle is ready to receive messages. Replies are generated by the configured language model and coordinated by Artificial Human's software cognitive systems."
      : missingRemoteKey
        ? "The model endpoint is selected, but its private API key is missing. Add ARTIFICIAL_HUMAN_LLM_API_KEY in Render's Environment settings. Never enter provider keys here."
        : "The API is connected, but no reasoning model is configured yet. Add an OpenAI-compatible provider on the private Render service to enable conversation.";
    chatInput.disabled = !providerReady;
    sendChat.disabled = !providerReady;
    clearChat.disabled = !providerReady;
  };
  const appendMessage = (role, message) => {
    const bubble = safeNode("article", "chat-message " + role);
    const label = role === "user" ? "YOU" : role === "context" ? "RESTORED CONTEXT" : "ARTIFICIAL HUMAN";
    bubble.append(safeNode("span", "chat-role", label));
    bubble.append(safeNode("p", "chat-content", message));
    chatLog.append(bubble);
    chatLog.scrollTop = chatLog.scrollHeight;
  };
  const setChatError = (message) => {
    chatError.hidden = !message;
    chatError.textContent = message || "";
  };
  const loadProviderStatus = async () => {
    try {
      const response = await apiFetch("/brain/status");
      if (!response.ok) throw new Error("Could not inspect reasoning-provider status (HTTP " + response.status + ").");
      setProviderState(await responsePayload(response));
    } catch (error) {
      providerReady = false;
      setProviderState({configured:false});
      providerState.textContent = "CHAT STATUS UNAVAILABLE";
      setChatError(error instanceof Error ? error.message : "Unable to check model status.");
    }
  };

  const restoreConversation = async () => {
    try {
      const response = await apiFetch("/brain/sessions/" + encodeURIComponent(sessionId));
      const payload = await responsePayload(response);
      if (!response.ok || !payload.session_found) return;
      chatLog.replaceChildren();
      appendMessage("assistant", "Welcome back, Aakash. I’m here. What would you like to talk about?");
      if (payload.checkpoint) appendMessage("context", "Earlier conversation checkpoint:\n" + payload.checkpoint);
      (payload.turns || []).forEach((turn) => {
        if (turn && (turn.role === "user" || turn.role === "assistant") && typeof turn.content === "string") {
          appendMessage(turn.role, turn.content);
        }
      });
    } catch { /* continuity is best-effort */ }
  };
  const startAuthenticatedSession = async () => {
    activeSession = true;
    loginPanel.hidden = true;
    dashboard.hidden = false;
    logoutButton.hidden = false;
    setError("");
    setConnection("connected", " CONNECTED");
    await restoreConversation();
    await refresh(true);
  };
  const showSignedOut = (message = "") => {
    activeSession = false;
    window.dispatchEvent(new CustomEvent("organism:signed-out"));
    dashboard.hidden = true;
    loginPanel.hidden = true;
    logoutButton.hidden = true;
    providerReady = false;
    chatInput.disabled = true;
    sendChat.disabled = true;
    clearChat.disabled = true;
    stopCamera();
    setConnection("idle", " SIGN IN");
    setError(message);
  };
  const inspectSession = async () => {
    try {
      const response = await apiFetch("/auth/session");
      const payload = await responsePayload(response);
      if (!response.ok) {
        showSignedOut(payload.detail || "The sign-in service is not configured yet.");
        return;
      }
      passkeyIsRegistered = Boolean(payload.passkey_registered);
      passkeyLogin.hidden = !passkeyIsRegistered;
      passkeyState.textContent = passkeyIsRegistered ? "PASSKEY READY" : "NOT REGISTERED";
      if (payload.authenticated) {
        usernameInput.value = payload.username || "";
        await startAuthenticatedSession();
      } else {
        showSignedOut("");
      }
    } catch (error) {
      showSignedOut(error instanceof Error ? error.message : "Cannot reach the sign-in service.");
      setConnection("failed", " OFFLINE");
    }
  };

  loginForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const username = usernameInput.value.trim();
    const password = passwordInput.value;
    if (!username || !password) return;
    setError("");
    const submit = loginForm.querySelector("button[type=submit]");
    submit.disabled = true;
    try {
      const response = await apiFetch("/auth/password", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({username, password})
      });
      const payload = await responsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "Sign-in failed (HTTP " + response.status + ").");
      passwordInput.value = "";
      passkeyIsRegistered = Boolean(payload.passkey_registered);
      passkeyLogin.hidden = !passkeyIsRegistered;
      passkeyState.textContent = passkeyIsRegistered ? "PASSKEY READY" : "NOT REGISTERED";
      await startAuthenticatedSession();
    } catch (error) {
      setError(error instanceof Error ? error.message : "Unable to sign in.");
    } finally {
      submit.disabled = false;
    }
  });

  const base64UrlToBytes = (value) => {
    const padded = value.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - value.length % 4) % 4);
    const binary = atob(padded);
    return Uint8Array.from(binary, (character) => character.charCodeAt(0));
  };
  const bytesToBase64Url = (value) => {
    const bytes = new Uint8Array(value);
    let binary = "";
    bytes.forEach((byte) => { binary += String.fromCharCode(byte); });
    return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
  };
  const toBrowserCreationOptions = (options) => ({
    ...options,
    challenge: base64UrlToBytes(options.challenge),
    user: {...options.user, id: base64UrlToBytes(options.user.id)},
    excludeCredentials: (options.excludeCredentials || []).map((item) => ({
      ...item, id: base64UrlToBytes(item.id)
    }))
  });
  const toBrowserRequestOptions = (options) => ({
    ...options,
    challenge: base64UrlToBytes(options.challenge),
    allowCredentials: (options.allowCredentials || []).map((item) => ({
      ...item, id: base64UrlToBytes(item.id)
    }))
  });
  const credentialToJson = (credential) => {
    const response = {};
    [
      "attestationObject", "authenticatorData", "clientDataJSON",
      "signature", "userHandle"
    ].forEach((field) => {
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

  passkeyLogin.addEventListener("click", async () => {
    setError("");
    passkeyLogin.disabled = true;
    try {
      if (!window.PublicKeyCredential || !navigator.credentials) {
        throw new Error("This browser does not support passkeys. Use your password instead.");
      }
      const optionsResponse = await apiFetch("/auth/passkey/options", {method:"POST"});
      const options = await responsePayload(optionsResponse);
      if (!optionsResponse.ok) throw new Error(options.detail || "Passkey sign-in is unavailable.");
      const credential = await navigator.credentials.get({publicKey:toBrowserRequestOptions(options)});
      if (!credential) throw new Error("No passkey response was returned.");
      const verifyResponse = await apiFetch("/auth/passkey/verify", {
        method:"POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({credential:credentialToJson(credential)})
      });
      const payload = await responsePayload(verifyResponse);
      if (!verifyResponse.ok) throw new Error(payload.detail || "Passkey verification failed.");
      await startAuthenticatedSession();
    } catch (error) {
      setError(error instanceof Error ? error.message : "Passkey sign-in failed.");
    } finally {
      passkeyLogin.disabled = false;
    }
  });

  passkeyRegister.addEventListener("click", async () => {
    setPasskeyError("");
    passkeyRegister.disabled = true;
    try {
      if (!window.PublicKeyCredential || !navigator.credentials) {
        throw new Error("This browser does not support passkeys. Password sign-in remains available.");
      }
      const optionsResponse = await apiFetch("/auth/passkey/register/options", {method:"POST"});
      const options = await responsePayload(optionsResponse);
      if (!optionsResponse.ok) throw new Error(options.detail || "Could not prepare passkey registration.");
      const credential = await navigator.credentials.create({publicKey:toBrowserCreationOptions(options)});
      if (!credential) throw new Error("No passkey was created.");
      const verifyResponse = await apiFetch("/auth/passkey/register/verify", {
        method:"POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({credential:credentialToJson(credential)})
      });
      const payload = await responsePayload(verifyResponse);
      if (!verifyResponse.ok) throw new Error(payload.detail || "Passkey verification failed.");
      passkeyIsRegistered = true;
      passkeyLogin.hidden = false;
      passkeyState.textContent = "PASSKEY READY";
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
        await apiFetch("/brain/sessions/" + encodeURIComponent(sessionId), {method:"DELETE"});
      } catch { /* clear local sign-in even if the service is offline */ }
    }
    try { await apiFetch("/auth/logout", {method:"POST"}); } catch { /* sign out locally even if offline */ }
    passwordInput.value = "";
    sessionId = newSessionId();
    saveSessionId();
    chatLog.replaceChildren(safeNode("div","chat-empty","Sign in to start a private conversation."));
    setChatError("");
    showSignedOut("You have signed out.");
  });

  chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = chatInput.value.trim();
    if (!message || !providerReady || !activeSession) return;
    chatInput.value = "";
    setChatError("");
    appendMessage("user", message);
    sendChat.disabled = true;
    const announce = (detail) => window.dispatchEvent(new CustomEvent("organism:thinking", {detail}));
    announce({phase:"start", message});
    let thinkingAnnounced = false;
    try {
      const response = await apiFetch("/brain/respond", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({message, mode:"assistant", session_id:sessionId})
      });
      const payload = await responsePayload(response);
      if (!response.ok) {
        if (response.status === 401) showSignedOut("Your session expired. Sign in again.");
        if (response.status === 503) {
          providerReady = false;
          setProviderState({configured:false});
        }
        throw new Error(payload.detail || "Conversation request failed (HTTP " + response.status + ").");
      }
      appendMessage("assistant", payload.answer || "The model returned an empty response.");
      if (voiceMode && payload.answer && window.speechSynthesis) { window.speechSynthesis.cancel(); window.speechSynthesis.speak(new SpeechSynthesisUtterance(payload.answer)); }
      providerState.textContent = "CONNECTED · " + String(payload.model || "MODEL");
      announce({phase:"end", payload});
      thinkingAnnounced = true;
    } catch (error) {
      const text = error instanceof Error ? error.message : "Unable to send this message.";
      setChatError(text);
      announce({phase:"error", error:text});
      thinkingAnnounced = true;
    } finally {
      if (!thinkingAnnounced) announce({phase:"error", error:"The request ended without an answer."});
      sendChat.disabled = !providerReady;
      chatInput.focus();
    }
  });

  clearChat.addEventListener("click", async () => {
    if (!activeSession || !providerReady) return;
    try {
      const response = await apiFetch("/brain/sessions/" + encodeURIComponent(sessionId), {method:"DELETE"});
      if (!response.ok) throw new Error("Could not clear the working-memory session.");
      sessionId = newSessionId();
      saveSessionId();
      chatLog.replaceChildren(safeNode("div","chat-empty","Session cleared. Start a new conversation."));
      setChatError("");
    } catch (error) {
      setChatError(error instanceof Error ? error.message : "Unable to clear the session.");
    }
  });

  if(cameraToggle&&cameraPanel){cameraToggle.addEventListener("click",()=>{cameraPanel.hidden=!cameraPanel.hidden;cameraToggle.setAttribute("aria-expanded",String(!cameraPanel.hidden));if(cameraPanel.hidden&&cameraStream)stopCamera();if(!cameraPanel.hidden)cameraStart.focus();});}
  const SpeechRecognition=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(micToggle){
    if(SpeechRecognition){
      speechRecognition=new SpeechRecognition();speechRecognition.lang="en-US";speechRecognition.interimResults=true;speechRecognition.continuous=false;
      speechRecognition.onstart=()=>{voiceMode=true;micToggle.classList.add("is-listening");micToggle.setAttribute("aria-pressed","true");micToggle.textContent="Listening…";};
      speechRecognition.onresult=(event)=>{chatInput.value=Array.from(event.results).map((result)=>result[0]?.transcript||"").join(" ").trim();const last=event.results[event.results.length-1];if(last?.isFinal&&chatInput.value.trim())chatForm.requestSubmit();};
      speechRecognition.onerror=()=>{voiceMode=false;};
      speechRecognition.onend=()=>{micToggle.classList.remove("is-listening");micToggle.setAttribute("aria-pressed","false");micToggle.textContent="Mic";};
      micToggle.addEventListener("click",()=>{if(!activeSession||!providerReady)return;if(micToggle.getAttribute("aria-pressed")==="true")speechRecognition.stop();else speechRecognition.start();});
    }else{micToggle.disabled=true;micToggle.title="Voice input is not supported in this browser.";}
  }
  window.addEventListener("pagehide",()=>{if(speechRecognition)speechRecognition.abort();stopCamera();});

  let refreshInFlight = false;
  const refresh = async (includeProviderStatus = false) => {
    if (!activeSession || refreshInFlight) return;
    refreshInFlight = true;
    refreshButton.disabled = true;
    setError("");
    try {
      const response = await apiFetch("/monitor/overview?days=" + encodeURIComponent(simulationDay.value) + "&seed=7");
      const payload = await responsePayload(response);
      if (!response.ok) {
        if (response.status === 401) {
          showSignedOut("Your session expired. Sign in again.");
          return;
        }
        throw new Error(payload.detail || "Monitor API returned HTTP " + response.status + ".");
      }
      render(payload);
      if (includeProviderStatus) await loadProviderStatus();
    } catch (error) {
      setConnection("failed", " CONNECTION ISSUE");
      setError(error instanceof Error ? error.message : "Unable to reach the monitor API.");
    } finally {
      refreshInFlight = false;
      refreshButton.disabled = false;
    }
  };

  const stopCamera = () => {
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    cameraVideo.pause();
    cameraVideo.srcObject = null;
    cameraVideo.hidden = true;
    cameraPlaceholder.hidden = false;
    cameraPlaceholder.textContent = "Camera is off";
    cameraCaptureButton.disabled = true;
    cameraStop.disabled = true;
    cameraStart.disabled = false;
    cameraState.textContent = "CAMERA OFF";
    updateIdentityEnrollEnabled();
    window.dispatchEvent(new CustomEvent("organism:sense", {detail:{camera:false}}));
    if (capturedImageUrl) {
      URL.revokeObjectURL(capturedImageUrl);
      capturedImageUrl = null;
    }
    cameraCapture.removeAttribute("src");
    cameraCapture.hidden = true;
    setCameraError("");
  };
  cameraStart.addEventListener("click", async () => {
    setCameraError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Camera access requires a supported browser and a secure HTTPS page.");
      return;
    }
    cameraStart.disabled = true;
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {facingMode:"user"}
      });
      cameraVideo.srcObject = cameraStream;
      cameraVideo.hidden = false;
      cameraPlaceholder.hidden = true;
      await cameraVideo.play();
      cameraCaptureButton.disabled = false;
      cameraStop.disabled = false;
      cameraState.textContent = "CAMERA ACTIVE · LOCAL ONLY";
      updateIdentityEnrollEnabled();
      window.dispatchEvent(new CustomEvent("organism:sense", {detail:{camera:true}}));
    } catch (error) {
      stopCamera();
      setCameraError(error instanceof Error ? error.message : "Camera permission was denied or unavailable.");
    } finally {
      cameraStart.disabled = Boolean(cameraStream);
    }
  });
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
    canvas.width = 0;
    canvas.height = 0;
  });
  cameraStop.addEventListener("click", stopCamera);

  const renderIdentityEnrollments = async () => {
    if (!activeSession) return;
    const response = await apiFetch("/identity/enrollment");
    const payload = await responsePayload(response);
    if (!response.ok) throw new Error(payload.detail || "Unable to load identity memories.");
    identityEnrollmentList.replaceChildren();
    payload.forEach((item) => {
      const row = safeNode("div", "identity-enrollment-item");
      row.append(safeNode("span", "", item.content || "Owner-asserted identity"));
      const remove = safeNode("button", "secondary-button", "Delete");
      remove.type = "button";
      remove.addEventListener("click", async () => {
        remove.disabled = true;
        try {
          const deleted = await apiFetch("/identity/enrollment/" + encodeURIComponent(item.id), {method:"DELETE"});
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
  const updateIdentityEnrollEnabled = () => {
    identityEnroll.disabled = !(activeSession && cameraStream && capturedImageUrl
      && identityName.value.trim() && identityAssertion.checked && identityConsent.checked);
  };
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
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({display_name:identityName.value.trim(),
          description:identityDescription.value.trim(),
          asserted_identity:identityAssertion.checked, consent_confirmed:identityConsent.checked})
      });
      const payload = await responsePayload(response);
      if (!response.ok) throw new Error(payload.detail || "Identity enrollment failed.");
      identityEnrollmentState.textContent = "Saved as an owner assertion. No image was uploaded, processed, or stored.";
      identityName.value = ""; identityDescription.value = "";
      identityAssertion.checked = false; identityConsent.checked = false;
      await renderIdentityEnrollments();
    } catch (error) {
      identityEnrollmentState.textContent = error instanceof Error ? error.message : "Identity enrollment failed.";
    } finally { updateIdentityEnrollEnabled(); }
  });

  simulationDay.addEventListener("input", () => {
    simulationDayValue.textContent = simulationDay.value + " / 280 days";
    if (activeSession) refresh();
  });
  let neuralRefreshInFlight = false;
  const refreshNeural = async () => {
    if (!activeSession || neuralRefreshInFlight || document.hidden) return;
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
      setConnection("connected", " CONNECTED");
      setError("");
    } catch (error) {
      setConnection("failed", " NEURAL FEED ISSUE");
      setError(error instanceof Error ? error.message : "Unable to refresh live neural telemetry.");
    } finally {
      neuralRefreshInFlight = false;
    }
  };

  refreshButton.addEventListener("click", () => refresh(true));
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && activeSession) refreshNeural();
  });
  // Poll only the compact read-only LIF snapshot. The larger overview and
  // prenatal reference model are loaded on session start/manual refresh only.
  window.setInterval(() => {
    if (activeSession && !document.hidden) refreshNeural();
  }, 1100);
  window.addEventListener("pagehide", () => {
    stopCamera();
    providerReady = false;
    chatInput.disabled = true;
    sendChat.disabled = true;
    clearChat.disabled = true;
  });

  inspectSession();
})();
