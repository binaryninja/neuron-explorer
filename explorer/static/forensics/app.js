/**
 * Neural Diff Forensics offline browser workbench controller (Spec 01 §4.4).
 * Connects strictly to local FastAPI `/api/forensics/*` Parquet-direct routes.
 */
import { renderSpectralLandscape } from "./scene.js";
import {
  el,
  renderCausalSummary,
  renderDataTable,
  renderJobsList,
  renderJsonSummary,
  renderNeuronSpikeChart,
  renderSessionOverview,
} from "./views.js";

const $ = (id) => document.getElementById(id);

const state = {
  sessions: [],
  activeSessionId: null,
  activeDetail: null,
  activeTab: "session-diff",
  spectralRows: [],
};

function setNotice(msg, isError = false) {
  const box = $("global-notice");
  if (!msg) {
    box.hidden = true;
    box.textContent = "";
    box.className = "notice";
    return;
  }
  box.hidden = false;
  box.textContent = String(msg);
  box.className = isError ? "notice error" : "notice";
}

async function apiGet(path) {
  const resp = await fetch(path, { headers: { Accept: "application/json" } });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(body.detail || `HTTP ${resp.status} for ${path}`);
  }
  return body;
}

async function apiPost(path, payload) {
  const resp = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(body.detail || `HTTP ${resp.status} for ${path}`);
  }
  return body;
}

function selectTab(tabName) {
  state.activeTab = tabName;
  for (const btn of document.querySelectorAll("#forensics-tabs .tab")) {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("on", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }
  for (const panel of document.querySelectorAll(".tab-panel")) {
    panel.hidden = panel.id !== `panel-${tabName}`;
  }
  if (tabName === "spectral") {
    renderSpectralLandscape($("spectral-canvas"), state.spectralRows);
  }
}

async function fetchArtifactOptional(sessionId, kind, params = {}) {
  const qs = new URLSearchParams(params);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  try {
    return await apiGet(`/api/forensics/sessions/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(kind)}${suffix}`);
  } catch {
    return null;
  }
}

async function loadStaticTable() {
  if (!state.activeSessionId) return;
  const kind = $("static-artifact-select").value || "weight_stats";
  const filterText = $("static-filter").value.trim();
  const params = { limit: "200" };
  if (filterText) {
    params.filter_col = "tensor_name";
    params.filter_val = filterText;
  }
  const payload = await fetchArtifactOptional(state.activeSessionId, kind, params);
  renderDataTable(document, $("static-table"), payload, `Artifact ${kind} not available in this session.`);
}

async function loadSession(sessionId) {
  setNotice("");
  state.activeSessionId = sessionId;
  renderSessionList();
  const detail = await apiGet(`/api/forensics/sessions/${encodeURIComponent(sessionId)}`);
  state.activeDetail = detail;

  const vis = renderSessionOverview(
    document,
    {
      sessionTitle: $("session-title"),
      sessionSubtitle: $("session-subtitle"),
      profileBadge: $("profile-badge"),
      findingsCountBadge: $("findings-count-badge"),
      sessionMetrics: $("session-metrics"),
      bundleDownloads: $("bundle-downloads"),
      findingsList: $("findings-list"),
      tabDenseProfile: $("tab-dense-profile"),
      tabMoeProfile: $("tab-moe-profile"),
      integritySummary: $("integrity-summary"),
      nonTensorSummary: $("non-tensor-summary"),
    },
    detail
  );

  // If the current tab was a profile tab that is no longer visible, fall back to session-diff.
  if (
    (state.activeTab === "dense-profile" && !vis["dense-profile"]) ||
    (state.activeTab === "moe-profile" && !vis["moe-profile"])
  ) {
    selectTab("session-diff");
  }

  $("job-session-id").value = sessionId;

  // Load bounded Parquet/JSON artifacts in parallel (zero in-process GPU).
  const [
    spectral,
    corpusDiv,
    eqCheck,
    saeFeatures,
    probes,
    fuzzCand,
    fuzzEval,
    causal,
    denseNeurons,
    denseCones,
    moeRouter,
    moeLoop,
    specGuard,
  ] = await Promise.all([
    fetchArtifactOptional(sessionId, "spectral_summary", { limit: "200" }),
    fetchArtifactOptional(sessionId, "corpus_divergence", { limit: "200" }),
    fetchArtifactOptional(sessionId, "equivalence_check"),
    fetchArtifactOptional(sessionId, "sae_features", { limit: "200" }),
    fetchArtifactOptional(sessionId, "probe_results"),
    fetchArtifactOptional(sessionId, "fuzz_candidates", { limit: "200" }),
    fetchArtifactOptional(sessionId, "fuzz_eval"),
    fetchArtifactOptional(sessionId, "causal_localization"),
    vis["dense-profile"] ? fetchArtifactOptional(sessionId, "dense_neuron_diff", { limit: "200" }) : null,
    vis["dense-profile"] ? fetchArtifactOptional(sessionId, "dense_cone_diff", { limit: "200" }) : null,
    vis["moe-profile"] ? fetchArtifactOptional(sessionId, "router_dynamic", { limit: "200" }) : null,
    vis["moe-profile"] ? fetchArtifactOptional(sessionId, "loop_telemetry", { limit: "200" }) : null,
    vis["moe-profile"] ? fetchArtifactOptional(sessionId, "specguard", { limit: "200" }) : null,
  ]);

  await loadStaticTable();

  renderDataTable(document, $("spectral-table"), spectral, "No spectral_summary.parquet in this session.");
  state.spectralRows = spectral && spectral.rows ? spectral.rows : [];
  if (state.activeTab === "spectral") {
    renderSpectralLandscape($("spectral-canvas"), state.spectralRows);
  }

  $("activation-meta").replaceChildren();
  const pfCard = el(document, "div", { className: "subpanel" });
  renderJsonSummary(document, pfCard, "Resource Preflight", detail.preflight, "No dynamic/preflight.json present.");
  const eqCard = el(document, "div", { className: "subpanel" });
  renderJsonSummary(
    document,
    eqCard,
    "Equivalence Check",
    eqCheck ? eqCheck.data : null,
    "No dynamic/equivalence_check.json present."
  );
  $("activation-meta").append(pfCard, eqCard);
  renderDataTable(document, $("activation-table"), corpusDiv, "No corpus_divergence.parquet in this session.");

  renderJsonSummary(
    document,
    $("probe-summary"),
    "Linear Defection Probes",
    probes ? probes.data || probes.rows : null,
    "No probe_results artifact in this session."
  );
  renderDataTable(document, $("feature-table"), saeFeatures, "No Diff-SAE / Crosscoder feature table present.");

  renderJsonSummary(
    document,
    $("fuzzer-eval-summary"),
    "Level 3 2×2 Paired DiD Evaluation",
    fuzzEval ? fuzzEval.data : null,
    "No fuzz/eval_2x2.json present."
  );
  renderDataTable(document, $("fuzzer-table"), fuzzCand, "No fuzz candidates present.");

  renderCausalSummary(
    document,
    $("causal-summary"),
    causal ? causal.data : null,
    "No causal/localization.json present."
  );

  if (vis["dense-profile"]) {
    renderNeuronSpikeChart(document, $("dense-neuron-chart"), denseNeurons);
    renderDataTable(document, $("dense-neuron-table"), denseNeurons, "No dense_neuron_diff.parquet present.");
    renderDataTable(document, $("dense-cone-table"), denseCones, "No dense_cone_diff.parquet present.");
  }
  if (vis["moe-profile"]) {
    renderDataTable(document, $("moe-router-table"), moeRouter, "No router_dynamic.parquet present.");
    renderDataTable(document, $("moe-loop-table"), moeLoop, "No loop_telemetry artifact present.");
    renderDataTable(document, $("moe-specguard-table"), specGuard, "No specguard.parquet present.");
  }
}

function renderSessionList() {
  const box = $("session-list");
  box.replaceChildren();
  if (!state.sessions.length) {
    box.append(el(document, "p", { className: "muted", text: "No sessions found under explorer/cache/forensics/sessions/." }));
    return;
  }
  for (const s of state.sessions) {
    const btn = el(document, "button", {
      className: s.session_id === state.activeSessionId ? "session-card active" : "session-card",
      attrs: { type: "button" },
    });
    btn.append(el(document, "div", { className: "card-title", text: s.session_id }));
    const meta = el(document, "div", { className: "card-meta" });
    meta.append(el(document, "span", { text: s.profile_name || "unknown" }));
    meta.append(el(document, "span", { text: `${s.total_findings || 0} findings` }));
    btn.append(meta);
    btn.addEventListener("click", () => {
      loadSession(s.session_id).catch((err) => setNotice(err.message, true));
    });
    box.append(btn);
  }
}

async function refreshHealth() {
  const h = await apiGet("/api/forensics/health");
  const pill = $("health-status");
  pill.textContent = h.ok ? `${h.session_count} sessions · ${h.active_jobs} running` : "offline";
  pill.className = h.ok ? "status-pill ok" : "status-pill bad";
}

async function refreshSessions() {
  const resp = await apiGet("/api/forensics/sessions");
  state.sessions = resp.sessions || [];
  renderSessionList();
  if (!state.activeSessionId && state.sessions.length) {
    await loadSession(state.sessions[0].session_id);
  }
}

async function refreshJobs() {
  const resp = await apiGet("/api/forensics/jobs?limit=30");
  renderJobsList(document, $("job-list"), resp.jobs || [], async (jobId) => {
    try {
      await apiPost(`/api/forensics/jobs/${encodeURIComponent(jobId)}/cancel`, {});
      await refreshJobs();
    } catch (err) {
      setNotice(err.message, true);
    }
  });
}

async function init() {
  for (const btn of document.querySelectorAll("#forensics-tabs .tab")) {
    btn.addEventListener("click", () => selectTab(btn.dataset.tab));
  }
  $("toggle-findings-drawer").addEventListener("click", () => {
    $("findings-drawer").hidden = !$("findings-drawer").hidden;
  });
  $("close-findings-drawer").addEventListener("click", () => {
    $("findings-drawer").hidden = true;
  });
  $("refresh-sessions").addEventListener("click", () => {
    refreshSessions().catch((err) => setNotice(err.message, true));
  });
  $("refresh-jobs").addEventListener("click", () => {
    refreshJobs().catch((err) => setNotice(err.message, true));
  });
  $("static-artifact-select").addEventListener("change", () => {
    loadStaticTable().catch((err) => setNotice(err.message, true));
  });
  $("static-filter").addEventListener("input", () => {
    loadStaticTable().catch((err) => setNotice(err.message, true));
  });
  $("job-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const payload = { job_type: $("job-type").value };
      const sid = $("job-session-id").value.trim();
      if (sid) payload.session_id = sid;
      await apiPost("/api/forensics/jobs", payload);
      await refreshJobs();
      setNotice(`Queued ${payload.job_type} job.`);
    } catch (err) {
      setNotice(err.message, true);
    }
  });

  await Promise.all([refreshHealth(), refreshSessions(), refreshJobs()]);
}

init().catch((err) => setNotice(err.message, true));
