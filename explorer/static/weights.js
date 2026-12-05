// The weight workspace uses only the local explorer API and local browser files.
const $ = selector => document.querySelector(selector);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const number = value => Number.isFinite(Number(value)) ? Number(value) : 0;
const finite = value => value !== null && value !== undefined && Number.isFinite(Number(value));
const fmt = (value, digits = 4) => !finite(value) ? "—" : Math.abs(Number(value)) > 0 && (Math.abs(Number(value)) < .0001 || Math.abs(Number(value)) >= 100000) ? Number(value).toExponential(2) : Number(value).toLocaleString("en-US", { maximumFractionDigits: digits });
const signed = value => !finite(value) ? "—" : `${Number(value) > 0 ? "+" : ""}${fmt(value)}`;
const pct = value => !finite(value) ? "—" : `${fmt(Number(value) * 100, 2)}%`;
const signClass = value => !finite(value) || Number(value) === 0 ? "" : Number(value) > 0 ? "positive" : "negative";
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const state = { arch: null, model: "", revision: null, status: "loading", edits: [], inspected: null, inspectSeq: 0, connectionSeq: 0, linkSeq: 0,
  result: null, resultRequest: null, resultMeta: {}, promptIndex: 0, selectedLayer: 0, selectedPosition: 0, activeJob: null,
  submittedRequest: null, submitting: false, cancelRequested: false, exactPrompts: null, exactPromptText: null, history: [] };

async function api(path, body, { signal, timeout = 120000 } = {}) {
  const controller = new AbortController();
  const relay = () => controller.abort();
  signal?.addEventListener("abort", relay, { once: true });
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(path, { signal: controller.signal, ...(body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }) });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || payload.error && !payload.status) {
      const error = new Error(typeof payload.error === "string" ? payload.error : typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status})`);
      error.status = response.status;
      throw error;
    }
    return payload;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The request timed out. The local model may be busy; try again when it is ready.");
    throw error;
  } finally { clearTimeout(timer); signal?.removeEventListener("abort", relay); }
}

function message(selector, text, error = false) {
  const element = $(selector);
  element.textContent = text;
  element.classList.toggle("error", error);
  if (selector === "#global-message") element.hidden = !text;
}

function integer(value, label, min, max) {
  const n = Number(value);
  if (!["number", "string"].includes(typeof value) || value === "" || !Number.isInteger(n) || n < min || n > max) throw new Error(`${label} must be an integer from ${min} to ${max}.`);
  return n;
}

function neuron(layerValue, neuronValue) {
  if (!state.arch) throw new Error("The model architecture is still loading. Wait for the local server to be ready.");
  return { layer: integer(layerValue, "Layer", 0, state.arch.n_layers - 1), n: integer(neuronValue, "Neuron", 0, state.arch.inter - 1) };
}

function selectedNeuron(prefix = "inspect") { return neuron($(`#${prefix}-layer`).value, $(`#${prefix}-neuron`).value); }
function scaleValue(value) {
  const scale = Number(value);
  if (!["number", "string"].includes(typeof value) || value === "" || !Number.isFinite(scale) || scale < -3 || scale > 3) throw new Error("Every weight scale must be a finite number from −3 to 3.");
  return scale;
}
function vectorKey(edit) { return `${edit.layer}/${edit.n}/${edit.projection}`; }
function neuronText(value) { return `L${value.layer} N${value.n}`; }
function neuronLink(value) { return `/#L${value.layer}/N${value.n}`; }
function compatibilityIssue(identity = {}) {
  const model = identity.result?.model || identity.model;
  const revision = identity.result?.revision || identity.revision;
  if (model && state.model && model !== state.model) return `This experiment belongs to ${model}, but the current model is ${state.model}.`;
  if (revision && state.revision && revision !== state.revision) return `This experiment uses revision ${revision}, but the current checkpoint uses ${state.revision}.`;
  return null;
}

function readEdits() {
  const inputs = [...document.querySelectorAll("#edits-list input[data-index]")];
  for (const input of inputs) state.edits[Number(input.dataset.index)].scale = scaleValue(input.value);
  return state.edits.map(edit => ({ ...edit }));
}

function renderEdits() {
  $("#edit-count").textContent = `${state.edits.length} / 8`;
  $("#clear-edits").disabled = !state.edits.length;
  $("#edits-list").innerHTML = state.edits.length ? state.edits.map((edit, i) => `<div class="edit-row"><div class="edit-name"><a href="${neuronLink(edit)}">${neuronText(edit)} ↗</a><small>${esc(edit.projection)} ${edit.projection === "down" ? "column · write" : "row · read"}</small></div><label>scale<input type="number" min="-3" max="3" step="any" value="${esc(edit.scale)}" data-index="${i}" aria-label="Scale ${neuronText(edit)} ${edit.projection}"></label><button type="button" class="remove-edit" data-remove="${i}" aria-label="Remove ${neuronText(edit)} ${edit.projection} edit">×</button></div>`).join("") : '<div class="empty small">No edits staged.<br>Add a weight vector above, or run a no-change control.</div>';
}

function stageEdit() {
  try {
    readEdits();
    const edit = { ...selectedNeuron(), projection: $("#inspect-projection").value, scale: scaleValue($("#stage-scale").value) };
    const index = state.edits.findIndex(row => vectorKey(row) === vectorKey(edit));
    if (index < 0 && state.edits.length >= 8) throw new Error("Stage at most eight weight vectors in one experiment.");
    if (index >= 0) state.edits[index] = edit; else state.edits.push(edit);
    renderEdits();
    invalidateConnection("Staged edits changed. Compare again to update the connection.");
    message("#inspect-message", `${neuronText(edit)} ${edit.projection} × ${fmt(edit.scale)} staged.`);
  } catch (error) { message("#inspect-message", error.message, true); }
}

function histogramChart(data) {
  const edges = data.edges || [], counts = data.counts || [];
  if (edges.length !== counts.length + 1 || !counts.length) return '<div class="empty">No histogram values.</div>';
  const width = 760, height = 180, left = 48, right = 14, top = 10, bottom = 29;
  const plotWidth = width - left - right, plotHeight = height - top - bottom, max = Math.max(...counts.map(number), 1);
  const bars = counts.map((raw, i) => {
    const value = number(raw), mid = (number(edges[i]) + number(edges[i + 1])) / 2;
    return `<rect x="${left + i * plotWidth / counts.length}" y="${top + plotHeight * (1 - value / max)}" width="${Math.max(1, plotWidth / counts.length - 1)}" height="${plotHeight * value / max}" fill="${mid >= 0 ? "#80dfc5" : "#bc87a5"}" opacity=".85"><title>${esc(fmt(edges[i]))} to ${esc(fmt(edges[i + 1]))}: ${value} dimensions</title></rect>`;
  }).join("");
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Histogram of weight values"><line class="gridline" x1="${left}" x2="${width - right}" y1="${top + plotHeight}" y2="${top + plotHeight}"/><text x="${left - 7}" y="${top + 9}" text-anchor="end">${fmt(max, 0)}</text><text x="${left - 7}" y="${top + plotHeight}" text-anchor="end">0</text>${bars}<text x="${left}" y="${height - 7}">${esc(fmt(edges[0]))}</text><text x="${width - right}" y="${height - 7}" text-anchor="end">${esc(fmt(edges.at(-1)))}</text><text x="${width / 2}" y="${height - 7}" text-anchor="middle">weight value</text></svg>`;
}

function vectorChart(samples) {
  if (!samples?.length) return '<div class="empty">No coordinate samples.</div>';
  const width = 760, height = 136, left = 80, right = 14, top = 8, bottom = 24;
  const limit = Math.max(...samples.map(v => Math.abs(number(v.value))), 1e-12), last = Math.max(...samples.map(v => number(v.index)), 1);
  const x = value => left + number(value) / last * (width - left - right), y = value => top + (1 - number(value) / limit) / 2 * (height - top - bottom), zero = y(0);
  const path = samples.map((sample, i) => `${i ? "L" : "M"}${x(sample.index).toFixed(2)},${y(sample.value).toFixed(2)}`).join(" ");
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Sampled weight values across residual coordinates"><line class="zeroline" x1="${left}" x2="${width - right}" y1="${zero}" y2="${zero}"/><path d="${path}" fill="none" stroke="#9cbffc" stroke-width="1.2"/><text x="${left - 7}" y="${top + 9}" text-anchor="end">${esc(fmt(limit))}</text><text x="${left - 7}" y="${height - bottom}" text-anchor="end">${esc(fmt(-limit))}</text><text x="${left}" y="${height - 5}">0</text><text x="${width - right}" y="${height - 5}" text-anchor="end">${last}</text><text x="${width / 2}" y="${height - 5}" text-anchor="middle">residual coordinate</text></svg>`;
}

async function inspectWeights() {
  let selection;
  try { selection = { ...selectedNeuron(), projection: $("#inspect-projection").value }; }
  catch (error) { message("#inspect-message", error.message, true); return; }
  const seq = ++state.inspectSeq;
  $("#inspect-button").disabled = true;
  message("#inspect-message", "Reading this vector from the model…");
  try {
    const data = await api(`/api/weights/inspect?${new URLSearchParams(selection)}`);
    if (seq !== state.inspectSeq) return;
    state.inspected = data;
    $("#weight-format").textContent = `${data.quantization || "weights"} · ${data.shape?.join(" × ") || ""}`;
    $("#vector-description").textContent = `${neuronText(data)} · ${data.projection} ${data.axis} · ${Number(data.length).toLocaleString()} residual dimensions. ${data.projection === "down" ? "This direction writes the neuron's activation into the residual stream." : `This row reads the normalized residual ${data.projection === "gate" ? "before the SiLU gate" : "as the ungated input"}.`}`;
    const stats = data.stats || {};
    $("#weight-stats").innerHTML = [["Minimum", stats.min], ["Maximum", stats.max], ["Mean", stats.mean], ["Std. deviation", stats.std], ["L2 norm", stats.l2], ["Exact zeros", pct(stats.zero_fraction)]].map(([label, value]) => `<div><span class="stat-label">${label}</span><span class="stat-value">${esc(typeof value === "string" ? value : fmt(value))}</span></div>`).join("");
    $("#histogram").innerHTML = histogramChart(data.histogram || {});
    $("#histogram-caption").textContent = `${Number(data.length).toLocaleString()} dimensions`;
    $("#vector-chart").innerHTML = vectorChart(data.samples);
    $("#top-dimensions").innerHTML = (data.top_dimensions || []).map(dim => `<span><b>${number(dim.index)}</b>${esc(signed(dim.value))}</span>`).join("");
    const url = new URL(location.href);
    for (const [key, value] of Object.entries(selection)) url.searchParams.set(key, value);
    history.replaceState(null, "", url);
    message("#inspect-message", "Vector loaded. Add a scale to stage an experiment.");
  } catch (error) { if (seq === state.inspectSeq) message("#inspect-message", error.message, true); }
  finally { if (seq === state.inspectSeq) $("#inspect-button").disabled = false; }
}

function invalidateConnection(text = "Inputs changed. Compare again to update the connection.") {
  state.connectionSeq++;
  $("#connection-button").disabled = false;
  if ($("#connection-values").innerHTML) {
    message("#connection-message", text);
    $("#connection-values").innerHTML = "";
    $("#connection-diagram").innerHTML = '<div class="empty">The connection inputs changed. Compare again to update the geometry.</div>';
    $("#connection-note").textContent = "";
  }
}

function invalidateLinks() {
  const pendingOrShown = $("#find-connections").disabled || $("#connection-candidates").innerHTML;
  state.linkSeq++;
  $("#connection-candidates").innerHTML = "";
  $("#find-connections").disabled = false;
  if (pendingOrShown) message("#connection-message", "Source changed. Find strongest links again for the new source.");
}

function connectionDiagram(data) {
  const before = data.before, after = data.after;
  const limit = Math.max(Math.abs(number(before.gate_dot)), Math.abs(number(after.gate_dot)), Math.abs(number(before.up_dot)), Math.abs(number(after.up_dot)), 1e-10);
  const edge = (name, y) => {
    const key = `${name}_dot`, value = number(after[key]), color = value >= 0 ? "#80dfc5" : "#ed91b1";
    const baselineEdge = number(before[key]) === 0 ? "" : `<path d="M102 66 C168 66 160 ${y} 222 ${y}" fill="none" stroke="#4b5766" stroke-width="${1 + 4 * Math.abs(number(before[key])) / limit}" stroke-dasharray="3 4"/>`;
    const editedEdge = value === 0 ? "" : `<path d="M102 66 C168 66 160 ${y} 222 ${y}" fill="none" stroke="${color}" stroke-width="${1 + 3 * Math.abs(value) / limit}" opacity=".8"/><path d="M216 ${y - 4} L222 ${y} L216 ${y + 4}" fill="none" stroke="${color}"/>`;
    return `${baselineEdge}${editedEdge}<a href="${neuronLink(data.target)}" aria-label="Open ${neuronText(data.target)} on the neuron map"><rect class="node" x="224" y="${y - 17}" width="110" height="34" rx="5"/><text class="node-text" x="279" y="${y - 2}" text-anchor="middle">${name}</text><text class="edge-desc" x="279" y="${y + 10}" text-anchor="middle">${esc(neuronText(data.target))}</text></a><text class="edge-label" x="355" y="${y - 3}">${esc(signed(before[key]))} → ${esc(signed(after[key]))}</text><text class="edge-desc" x="355" y="${y + 11}">Δ ${esc(signed(data.delta?.[key] ?? after[key] - before[key]))}</text>`;
  };
  return `<svg viewBox="0 0 530 135" role="group" aria-label="Direct weight connection before and after staged edits"><a href="${neuronLink(data.source)}" aria-label="Open ${neuronText(data.source)} on the neuron map"><rect class="node" x="3" y="44" width="99" height="44" rx="6"/><text class="node-text" x="52" y="62" text-anchor="middle">${esc(neuronText(data.source))}</text><text class="edge-desc" x="52" y="77" text-anchor="middle">down column</text></a>${edge("gate", 35)}${edge("up", 100)}</svg>`;
}

async function compareConnection() {
  let body;
  try {
    body = { source: selectedNeuron("source"), target: selectedNeuron("target"), edits: readEdits() };
    if (body.source.layer >= body.target.layer) throw new Error("The source must be in an earlier layer than the target.");
  } catch (error) { message("#connection-message", error.message, true); return; }
  const seq = ++state.connectionSeq;
  $("#connection-button").disabled = true;
  message("#connection-message", "Measuring the direct weight path…");
  try {
    const result = await api("/api/weights/connection", body);
    if (seq !== state.connectionSeq) return;
    $("#connection-diagram").innerHTML = connectionDiagram(result);
    $("#connection-values").innerHTML = '<table><thead><tr><th>Geometry</th><th class="num">Baseline</th><th class="num">Edited</th><th class="num">Change</th></tr></thead><tbody>' + [["Gate dot", "gate_dot"], ["Up dot", "up_dot"], ["Gate cosine", "gate_cosine"], ["Up cosine", "up_cosine"]].map(([label, key]) => `<tr><td>${label}</td><td class="num">${esc(signed(result.before[key]))}</td><td class="num">${esc(signed(result.after[key]))}</td><td class="num ${signClass(result.delta[key])}">${esc(signed(result.delta[key]))}</td></tr>`).join("") + '</tbody></table>';
    $("#connection-note").textContent = result.note || "Structural alignment only. Evaluate prompts to measure a causal intervention.";
    message("#connection-message", `${body.edits.length} staged edit${body.edits.length === 1 ? "" : "s"} included. `);
  } catch (error) { if (seq === state.connectionSeq) message("#connection-message", error.message, true); }
  finally { if (seq === state.connectionSeq) $("#connection-button").disabled = false; }
}

async function findConnections() {
  let source;
  try { source = selectedNeuron("source"); } catch (error) { message("#connection-message", error.message, true); return; }
  const seq = ++state.linkSeq;
  $("#find-connections").disabled = true;
  message("#connection-message", "Finding weight-based neighbors; the first lookup may take a while…");
  try {
    const result = await api(`/api/connections?layer=${source.layer}&n=${source.n}&k=8&lens=3`, undefined, { timeout: 300000 });
    if (seq !== state.linkSeq) return;
    $("#connection-candidates").innerHTML = [["down", "Later neurons that read this write"], ["up", "Earlier neurons that write into this read"]].map(([direction, label]) => {
      const candidates = result[direction] || [];
      if (!candidates.length) return "";
      return `<span class="candidate-label">${label} · ${neuronText(source)}</span>` + candidates.map(row => `<button type="button" data-link-direction="${direction}" data-layer="${number(row.layer)}" data-neuron="${number(row.n)}" data-origin-layer="${source.layer}" data-origin-neuron="${source.n}" title="${esc(`z ${fmt(row.z, 2)} · ${(row.lens || []).join(" · ")}`)}">L${number(row.layer)} N${number(row.n)} <span class="muted">${esc(fmt(row.z, 1))}z</span></button>`).join("");
    }).join("") || '<span class="muted">No direct links are available for this neuron.</span>';
    message("#connection-message", "Choose a neighbor to compare the signed gate and up paths. Rankings describe weight geometry.");
  } catch (error) { if (seq === state.linkSeq) message("#connection-message", error.message, true); }
  finally { if (seq === state.linkSeq) $("#find-connections").disabled = false; }
}

function promptInputs() {
  const text = $("#prompts").value;
  const prompts = state.exactPromptText === text && state.exactPrompts ? state.exactPrompts.map(p => ({ ...p })) : text.split(/\n\s*\n/).map(value => value.trim()).filter(Boolean).map((value, i) => ({ label: `Input ${i + 1}`, text: value }));
  if (prompts.length < 1 || prompts.length > 8) throw new Error("Provide one to eight inputs, separated by blank lines.");
  return prompts;
}

function buildRequest() {
  return { edits: readEdits(), prompts: promptInputs(), chat: $("#chat-template").checked,
    max_tokens: integer($("#max-tokens").value, "Input token limit", 2, 128),
    max_new: integer($("#max-new").value, "Generated token count", 0, 32) };
}

function setRunState(active, text, error = false) {
  $("#evaluate-button").disabled = active;
  $("#evaluate-button").textContent = active ? "Evaluation in progress…" : "Run paired evaluation";
  $("#cancel-evaluation").hidden = !active;
  if (!active) state.cancelRequested = false;
  $("#cancel-evaluation").disabled = active && (!state.activeJob || state.cancelRequested);
  message("#evaluation-status", text, error);
}

function rememberJob() {
  try {
    if (state.activeJob) sessionStorage.setItem("neuron-explorer-weight-job", JSON.stringify({ id: state.activeJob, request: state.submittedRequest }));
    else sessionStorage.removeItem("neuron-explorer-weight-job");
  } catch (_) { /* An unavailable browser store does not prevent a run. */ }
}

async function startEvaluation(event) {
  event.preventDefault();
  if (state.activeJob || state.submitting) return;
  let request;
  try { request = buildRequest(); } catch (error) { setRunState(false, error.message, true); return; }
  state.submitting = true;
  setRunState(true, "Submitting paired comparison…");
  try {
    const job = await api("/api/weights/evaluate", request);
    if (!job.id) throw new Error("The server did not return an experiment job ID.");
    state.activeJob = job.id;
    state.submitting = false;
    state.submittedRequest = structuredClone(request);
    rememberJob();
    await pollJob(job.id);
  } catch (error) {
    state.submitting = false;
    if (!state.activeJob) setRunState(false, error.message, true);
    else message("#evaluation-status", error.message, true);
  }
}

async function pollJob(id) {
  let failures = 0;
  while (state.activeJob === id) {
    try {
      const job = await api(`/api/weights/jobs/${encodeURIComponent(id)}`, undefined, { timeout: 20000 });
      failures = 0;
      if (state.activeJob !== id) return;
      if (job.status === "complete") {
        showResult(job.result, job.request || state.submittedRequest, job);
        state.activeJob = null; rememberJob();
        setRunState(false, "Complete. Temporary weight edits removed.");
        await loadHistory();
        $("#results-section").scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
      if (["error", "cancelled", "interrupted"].includes(job.status)) {
        state.activeJob = null; rememberJob();
        setRunState(false, job.status === "cancelled" ? "Evaluation cancelled; temporary edits removed." : job.error || (job.status === "interrupted" ? "The server restarted before this run finished. Review its settings in local history before starting again." : "Evaluation failed."), job.status !== "cancelled");
        loadHistory();
        return;
      }
      setRunState(true, job.status === "cancelling" ? "Cancelling after the current model step…" : job.status === "queued" ? "Queued; waiting for the local model…" : "Comparing baseline and edited weights on the same tokens…");
      if (job.status === "cancelling") $("#cancel-evaluation").disabled = true;
    } catch (error) {
      if (error.status === 404) {
        // A missing handle is terminal; an ordinary connectivity failure is not.
        state.activeJob = null; rememberJob();
        setRunState(false, "This evaluation is no longer available. Check local history before starting a new run.", true);
        loadHistory();
        return;
      }
      failures++;
      message("#evaluation-status", `Connection interrupted; checking the same run again (${failures}). ${error.message}`, true);
    }
    await pause(failures ? 4000 : 1300);
  }
}

async function cancelEvaluation() {
  if (!state.activeJob) return;
  state.cancelRequested = true;
  $("#cancel-evaluation").disabled = true;
  message("#evaluation-status", "Requesting cancellation…");
  try { await api(`/api/weights/jobs/${encodeURIComponent(state.activeJob)}/cancel`, {}); }
  catch (error) { state.cancelRequested = false; message("#evaluation-status", error.message, true); $("#cancel-evaluation").disabled = false; }
}

function metricBlock(label, value, help, className = "") {
  return `<div class="metric"><span class="metric-label">${esc(label)}</span><span class="metric-value ${className}">${esc(value)}</span><span class="metric-help">${esc(help)}</span></div>`;
}

function metricStrip(metrics) {
  return metricBlock("Δ negative log likelihood", signed(metrics.delta_nll), "edited − baseline · lower predicts better", signClass(-number(metrics.delta_nll))) +
    metricBlock("Mean KL divergence", fmt(metrics.mean_kl, 6), "baseline → edited · nats") +
    metricBlock("Top prediction changed", pct(metrics.top1_flip_rate), "fraction of next-token positions") +
    metricBlock("Baseline → edited NLL", `${fmt(metrics.baseline_nll, 3)} → ${fmt(metrics.edited_nll, 3)}`, "teacher-forced observed input · nats");
}

function aggregateMetrics(prompts) {
  const total = prompts.reduce((sum, p) => sum + (p.token_ids?.length || p.tokens?.length || 0), 0);
  const scored = prompts.reduce((sum, p) => sum + Math.max(0, (p.token_ids?.length || p.tokens?.length || 0) - 1), 0);
  const aggregate = {};
  for (const key of ["baseline_nll", "edited_nll", "delta_nll", "mean_kl", "top1_flip_rate"]) {
    const nll = key.includes("nll");
    aggregate[key] = prompts.reduce((sum, p) => sum + number(p.metrics?.[key]) * Math.max(0, (p.token_ids?.length || p.tokens?.length || 0) - (nll ? 1 : 0)), 0) / Math.max(1, nll ? scored : total);
  }
  return aggregate;
}

function showResult(result, request, meta = {}) {
  if (!result || !Array.isArray(result.prompts) || !result.prompts.length) throw new Error("This experiment does not contain prompt results.");
  state.result = result;
  state.resultRequest = request ? structuredClone(request) : { edits: result.edits || [], prompts: result.prompts.map(p => ({ label: p.label, text: p.text })) };
  state.resultMeta = { id: meta.id, status: meta.status, created_at: meta.created_at, started_at: meta.started_at,
    finished_at: meta.finished_at, provenance: meta.provenance ? structuredClone(meta.provenance) : undefined };
  state.promptIndex = 0;
  $("#results-section").hidden = false;
  $("#result-provenance").textContent = meta.id ? `Run ${String(meta.id).slice(0, 10)}` : "Imported result";
  const edits = result.edits || state.resultRequest.edits || [];
  $("#result-context").textContent = `${result.model || state.model}${result.revision ? ` · revision ${result.revision.slice(0, 12)}` : ""} · ${result.prompts.length} input${result.prompts.length === 1 ? "" : "s"} · ${edits.length ? edits.map(e => `${neuronText(e)} ${e.projection} × ${fmt(e.scale)}`).join("; ") : "No-edit control"}. This result records the submitted configuration; later changes to the controls do not alter it.`;
  $("#suite-metrics").innerHTML = metricStrip({ ...aggregateMetrics(result.prompts), ...(result.summary || {}) });
  $("#prompt-results").innerHTML = '<table><thead><tr><th>Input</th><th class="num">Tokens</th><th class="num">Δ NLL</th><th class="num">Mean KL</th><th class="num">Top-1 changed</th></tr></thead><tbody>' + result.prompts.map((prompt, i) => `<tr><td><button data-prompt="${i}">${esc(prompt.label || `Input ${i + 1}`)}</button></td><td class="num">${prompt.tokens?.length || prompt.token_ids?.length || 0}</td><td class="num ${signClass(-number(prompt.metrics?.delta_nll))}">${esc(signed(prompt.metrics?.delta_nll))}</td><td class="num">${esc(fmt(prompt.metrics?.mean_kl, 6))}</td><td class="num">${esc(pct(prompt.metrics?.top1_flip_rate))}</td></tr>`).join("") + '</tbody></table>';
  $("#result-prompt").innerHTML = result.prompts.map((prompt, i) => `<option value="${i}">${esc(prompt.label || `Input ${i + 1}`)} · ${esc((prompt.text || "").slice(0, 65))}</option>`).join("");
  const method = typeof result.method === "string" ? result.method : JSON.stringify(result.method || {}, null, 2);
  $("#method-details").innerHTML = `<p>${esc(method)}</p><p>NLL uses observed input tokens after the first token, including chat-template tokens when enabled. KL compares full next-token distributions after each input token, including the last. Layer impact uses the identical teacher-forced prefix; generated continuations may diverge.</p><p>Quantized edits use a floating-point delta over the checkpoint's decoded vector. They do not simulate exporting and requantizing edited weights. Input quantization means scale 0 need not exactly zero a channel's contribution.</p><pre>${esc(JSON.stringify({ ...state.resultMeta, model: result.model, revision: result.revision, request: state.resultRequest }, null, 2))}</pre>`;
  renderPrompt();
}

function currentPrompt() { return state.result?.prompts[state.promptIndex]; }

function renderPrompt() {
  const prompt = currentPrompt();
  if (!prompt) return;
  $("#result-prompt").value = String(state.promptIndex);
  $("#prompt-token-count").textContent = `${prompt.tokens?.length || prompt.token_ids?.length || 0} identical input tokens`;
  $("#prompt-metrics").innerHTML = metricStrip(prompt.metrics || {});
  const tokens = prompt.tokens || [], tokenMetrics = prompt.token_metrics || [];
  const maxDelta = Math.max(...tokenMetrics.map(row => Math.abs(number(row.delta_logprob))), 1e-9);
  $("#token-strip").innerHTML = tokens.map((token, i) => {
    const metric = tokenMetrics.find(row => row.position === i) || {}, delta = number(metric.delta_logprob), alpha = finite(metric.delta_logprob) ? .08 + .45 * Math.abs(delta) / maxDelta : 0;
    return `<button type="button" data-position="${i}" style="background:rgba(${delta >= 0 ? "128,223,197" : "237,145,177"},${alpha.toFixed(3)})" title="${esc(`Position ${i} · observed Δlogp ${signed(metric.delta_logprob)} · next-distribution KL ${fmt(metric.kl, 6)}`)}">${esc(token || "∅")}</button>`;
  }).join("");
  renderProbabilities(prompt.next_tokens || []);
  renderHeatmap(prompt);
  const strongest = (prompt.layers || []).reduce((best, layer) => Math.max(...(layer.relative_rms || []).map(number), 0) > Math.max(...(best?.relative_rms || []).map(number), 0) ? layer : best, null);
  state.selectedLayer = strongest?.layer ?? prompt.layers?.[0]?.layer ?? 0;
  state.selectedPosition = 0;
  renderLayerDetail();
  selectToken(Math.min(1, Math.max(0, tokens.length - 1)));
  const hasGeneration = typeof prompt.baseline_output === "string" || typeof prompt.edited_output === "string";
  $("#generations").hidden = !hasGeneration;
  $("#generations").innerHTML = hasGeneration ? `<div><h3>Baseline continuation</h3><pre>${esc(prompt.baseline_output || "(empty)")}</pre></div><div><h3>Edited continuation</h3><pre>${esc(prompt.edited_output || "(empty)")}</pre></div>` : "";
}

function selectToken(position) {
  const prompt = currentPrompt();
  if (!prompt) return;
  state.selectedPosition = position;
  const metric = (prompt.token_metrics || []).find(row => row.position === position) || {};
  $("#token-detail").textContent = `Position ${position} · token ID ${prompt.token_ids?.[position] ?? "—"} · ${JSON.stringify(prompt.tokens?.[position] || "")}\nObserved token logp: ${fmt(metric.baseline_logprob, 6)} → ${fmt(metric.edited_logprob, 6)} · Δ ${signed(metric.delta_logprob)}\nNext-token distribution KL after this token: ${fmt(metric.kl, 6)} nats`;
  document.querySelectorAll("#token-strip [data-position]").forEach(button => button.classList.toggle("selected", Number(button.dataset.position) === position));
  renderLayerDetail();
}

function renderProbabilities(rows) {
  const selected = rows.slice().sort((a, b) => Math.abs(number(b.delta_prob)) - Math.abs(number(a.delta_prob))).slice(0, 12);
  const max = Math.max(...selected.flatMap(row => [number(row.baseline_prob), number(row.edited_prob)]), 1e-9);
  $("#probability-chart").innerHTML = '<div class="probability-row probability-head"><span>token</span><span>baseline / edited</span><span class="prob">base</span><span class="prob">edited</span></div>' + selected.map(row => `<div class="probability-row" title="${esc(`Token ${row.id}; Δprob ${signed(number(row.delta_prob) * 100)} percentage points`)}"><span class="token">${esc(row.token || "∅")}</span><span class="probability-track"><span class="probability-base" style="width:${number(row.baseline_prob) / max * 100}%"></span><span class="probability-edit" style="width:${number(row.edited_prob) / max * 100}%"></span></span><span class="prob">${esc(pct(row.baseline_prob))}</span><span class="prob">${esc(pct(row.edited_prob))}</span></div>`).join("");
}

function heatColor(value) {
  const stops = [[23, 32, 42], [35, 78, 97], [60, 165, 149], [210, 246, 187]];
  const scaled = Math.max(0, Math.min(1, value)) * 3, left = Math.min(2, Math.floor(scaled)), fraction = scaled - left;
  return `rgb(${stops[left].map((v, i) => Math.round(v + (stops[left + 1][i] - v) * fraction)).join(",")})`;
}

function renderHeatmap(prompt) {
  const layers = prompt.layers || [], tokens = prompt.tokens || [], max = Math.max(...layers.flatMap(layer => layer.relative_rms || []).map(number), 0);
  $("#heatmap-max").textContent = pct(max);
  if (!layers.length || !tokens.length) { $("#residual-heatmap").innerHTML = '<div class="empty">No layer captures.</div>'; return; }
  const cellWidth = Math.max(10, Math.min(25, 650 / tokens.length)), cellHeight = 14, left = 43, top = 23;
  const width = left + tokens.length * cellWidth + 5, height = top + layers.length * cellHeight + 9;
  const labels = layers.map((layer, i) => `<text x="${left - 8}" y="${top + i * cellHeight + 10}" text-anchor="end">L${number(layer.layer)}</text>`).join("");
  const interval = Math.max(1, Math.ceil(tokens.length / 15));
  const columns = tokens.map((_, i) => i % interval === 0 ? `<text x="${left + (i + .5) * cellWidth}" y="13" text-anchor="middle">${i}</text>` : "").join("");
  const cells = layers.map((layer, row) => tokens.map((token, position) => {
    const value = number(layer.relative_rms?.[position]);
    return `<rect data-layer="${number(layer.layer)}" data-position="${position}" x="${left + position * cellWidth}" y="${top + row * cellHeight}" width="${cellWidth}" height="${cellHeight}" fill="${heatColor(max > 0 ? value / max : 0)}"><title>L${number(layer.layer)} · token ${position} ${esc(JSON.stringify(token))}: relative RMS ${esc(pct(value))}; absolute RMS Δ ${esc(fmt(layer.rms_delta?.[position], 6))}</title></rect>`;
  }).join("")).join("");
  $("#residual-heatmap").innerHTML = `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="Residual change across ${layers.length} layers and ${tokens.length} input tokens. Keyboard: arrow keys choose a cell.">${labels}${columns}${cells}</svg>`;
}

function renderLayerDetail() {
  const prompt = currentPrompt();
  if (!prompt) return;
  const layer = (prompt.layers || []).find(row => row.layer === state.selectedLayer);
  if (!layer) return;
  $("#layer-detail-title").textContent = `Layer ${layer.layer} · token ${state.selectedPosition}`;
  $("#layer-detail-caption").textContent = `Residual change: ${pct(layer.relative_rms?.[state.selectedPosition])} relative RMS; ${fmt(layer.rms_delta?.[state.selectedPosition], 6)} absolute RMS. Neurons below summarize the whole input.`;
  const rows = layer.top_neurons || [], max = Math.max(...rows.map(row => Math.abs(number(row.delta))), 1e-10);
  const incompatible = compatibilityIssue(state.result);
  $("#changed-neurons").innerHTML = rows.map(row => `<div class="changed-row" title="${esc(`Mean activation: ${fmt(row.baseline)} → ${fmt(row.edited)}. ${incompatible || "Select to inspect its weight vector."}`)}"><span class="changed-neuron-actions"><button type="button" data-inspect-layer="${layer.layer}" data-inspect-neuron="${number(row.n)}" ${incompatible ? "disabled" : ""}>N${number(row.n)}</button>${incompatible ? "" : `<a href="${neuronLink({ layer: layer.layer, n: number(row.n) })}" aria-label="Open L${layer.layer} N${number(row.n)} on the neuron map">↗</a>`}</span><span class="changed-track"><span style="width:${Math.abs(number(row.delta)) / max * 100}%;background:${number(row.delta) >= 0 ? "var(--positive)" : "var(--negative)"}"></span></span><span class="delta ${signClass(row.delta)}">${esc(signed(row.delta))}</span></div>`).join("") || '<p class="muted">No mean activation changes recorded.</p>';
  document.querySelectorAll("#residual-heatmap rect.selected").forEach(cell => cell.classList.remove("selected"));
  $(`#residual-heatmap rect[data-layer="${state.selectedLayer}"][data-position="${state.selectedPosition}"]`)?.classList.add("selected");
}

function download(value, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url; link.download = name; document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportSettings() {
  try { download({ schema_version: 1, model: state.model, revision: state.revision, request: buildRequest() }, "weight-experiment-settings.json"); }
  catch (error) { message("#global-message", error.message, true); }
}

function validateImportedRequest(request) {
  if (!request || typeof request !== "object" || !Array.isArray(request.edits) || !Array.isArray(request.prompts)) throw new Error("Expected an experiment JSON with edits and prompts, or an exported result containing request settings.");
  if (request.edits.length > 8) throw new Error("An experiment can contain at most eight edits.");
  const keys = new Set();
  const edits = request.edits.map(edit => {
    if (!edit || !["down", "gate", "up"].includes(edit.projection)) throw new Error("Each edit must use a down, gate, or up projection.");
    const row = { ...neuron(edit.layer, edit.n), projection: edit.projection, scale: scaleValue(edit.scale) };
    if (keys.has(vectorKey(row))) throw new Error("The import contains duplicate weight vector edits.");
    keys.add(vectorKey(row)); return row;
  });
  if (request.prompts.length < 1 || request.prompts.length > 8) throw new Error("The import must contain one to eight prompts.");
  const prompts = request.prompts.map((prompt, index) => {
    if (!prompt || typeof prompt.text !== "string" || !prompt.text.trim()) throw new Error("Each prompt must contain nonempty text.");
    return { label: typeof prompt.label === "string" ? prompt.label : `Input ${index + 1}`, text: prompt.text };
  });
  if (request.chat !== undefined && typeof request.chat !== "boolean") throw new Error("chat must be true or false.");
  return { edits, prompts, chat: request.chat === true, max_tokens: integer(request.max_tokens ?? 128, "Input token limit", 2, 128), max_new: integer(request.max_new ?? 0, "Generated token count", 0, 32) };
}

function loadSettings(request) {
  const clean = validateImportedRequest(request);
  state.edits = clean.edits;
  state.exactPrompts = clean.prompts;
  state.exactPromptText = clean.prompts.map(prompt => prompt.text).join("\n\n");
  $("#prompts").value = state.exactPromptText;
  $("#chat-template").checked = clean.chat;
  $("#max-tokens").value = clean.max_tokens;
  $("#max-new").value = clean.max_new;
  renderEdits();
  invalidateConnection("Imported edits changed the configuration. Compare again to update the connection.");
}

async function importSettings(file) {
  if (!file) return;
  try {
    if (file.size > 20 * 1024 * 1024) throw new Error("Choose a settings or results JSON smaller than 20 MB.");
    const payload = JSON.parse(await file.text()), issue = compatibilityIssue(payload);
    if (issue) {
      if (payload.result) showResult(payload.result, payload.request, payload);
      throw new Error(`${issue} Its settings were not applied; archived results can still be viewed.`);
    }
    loadSettings(payload.request || payload);
    if (payload.result) showResult(payload.result, payload.request, payload);
    message("#global-message", "Experiment settings imported. Review the staged edits and inputs before running.");
  } catch (error) { message("#global-message", `Import failed: ${error.message}`, true); }
  finally { $("#import-file").value = ""; }
}

function dateLabel(value) {
  if (!value) return "Saved experiment";
  const date = new Date(typeof value === "number" && value < 1e12 ? value * 1000 : value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString([], { dateStyle: "short", timeStyle: "short" });
}

async function loadHistory() {
  try {
    const data = await api("/api/weights/experiments");
    state.history = data.experiments || [];
    $("#experiment-history").innerHTML = state.history.length ? state.history.map(item => `<div class="history-row"><span class="history-time">${esc(dateLabel(item.created_at))}</span><span class="history-desc">${number(item.edit_count)} edit${item.edit_count === 1 ? "" : "s"} · ${number(item.prompt_count)} input${item.prompt_count === 1 ? "" : "s"} · ${item.status && item.status !== "complete" ? esc(item.status) : `ΔNLL ${esc(signed(item.summary?.delta_nll))}`}${item.model && item.model !== state.model ? ` · ${esc(item.model)}` : ""}</span><button class="secondary" data-history="${esc(item.id)}">${item.status && item.status !== "complete" ? "Load settings" : "Open result"}</button></div>`).join("") : '<p class="muted">No experiments yet. A completed run will be saved here automatically.</p>';
  } catch (error) { $("#experiment-history").innerHTML = `<p class="muted">History unavailable: ${esc(error.message)}</p>`; }
}

async function openHistory(id) {
  try {
    const item = await api(`/api/weights/experiments/${encodeURIComponent(id)}`);
    if (item.result) showResult(item.result, item.request, item);
    const issue = compatibilityIssue(item);
    if (!issue) loadSettings(item.request);
    else message("#global-message", `${issue} Its settings were not applied; archived results can still be viewed.`);
    if (!item.result && !issue) message("#global-message", `This run is ${item.status || "incomplete"}. Its settings are loaded; no new evaluation has been started. ${item.error || ""}`);
    $(item.result ? "#results-section" : "#experiment-section").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) { message("#global-message", error.message, true); }
}

async function refreshStatus() {
  try {
    const status = await api("/api/status", undefined, { timeout: 10000 });
    state.status = status.status;
    $("#model-status").textContent = status.status;
    $("#model-status").className = `status-pill ${status.status === "ready" ? "ready" : status.error ? "error" : ""}`;
    $("#model-status").title = status.error || "Local model status";
    if (!state.model && status.model) $("#model-name").textContent = status.model;
    if (!state.arch && status.status === "ready") await loadArchitecture();
  } catch (error) { $("#model-status").textContent = "unavailable"; $("#model-status").className = "status-pill error"; $("#model-status").title = error.message; }
}

async function loadArchitecture() {
  const index = await api("/api/index", undefined, { timeout: 15000 });
  state.arch = index.arch; state.model = index.model; state.revision = index.revision || null;
  $("#model-name").textContent = index.model;
  $("#model-name").title = `${index.arch.n_layers} layers · ${index.arch.inter} MLP neurons per layer · hidden ${index.arch.hidden}${state.revision ? ` · revision ${state.revision}` : ""}`;
  for (const prefix of ["inspect", "source", "target"]) {
    $(`#${prefix}-layer`).max = index.arch.n_layers - 1;
    $(`#${prefix}-neuron`).max = index.arch.inter - 1;
  }
}

$("#inspect-form").addEventListener("submit", event => { event.preventDefault(); inspectWeights(); });
$("#inspect-form").addEventListener("input", () => {
  state.inspectSeq++;
  state.inspected = null;
  $("#inspect-button").disabled = false;
  $("#weight-format").textContent = "selection changed";
  $("#weight-stats").innerHTML = '<div class="empty small">Inspect the new selection to load its statistics.</div>';
  $("#histogram").innerHTML = '<div class="empty">Selection changed. Inspect weights to update this view.</div>';
  $("#vector-chart").innerHTML = "";
  $("#top-dimensions").innerHTML = "";
  $("#vector-description").textContent = "Choose Inspect weights to read the selected vector. Add edit stages the current layer, neuron, and projection.";
  message("#inspect-message", "");
});
$("#stage-button").addEventListener("click", stageEdit);
document.querySelectorAll("[data-scale]").forEach(button => button.addEventListener("click", () => { $("#stage-scale").value = button.dataset.scale; }));
$("#edits-list").addEventListener("click", event => {
  const button = event.target.closest("[data-remove]");
  if (!button) return;
  state.edits.splice(Number(button.dataset.remove), 1); renderEdits(); invalidateConnection("Staged edits changed. Compare again to update the connection.");
});
$("#edits-list").addEventListener("input", event => {
  const index = Number(event.target.dataset.index);
  if (Number.isInteger(index) && state.edits[index]) state.edits[index].scale = event.target.value;
  invalidateConnection("Staged scales changed. Compare again to update the connection.");
});
$("#clear-edits").addEventListener("click", () => { state.edits = []; renderEdits(); invalidateConnection("Edits cleared. Compare again to update the connection."); });
$("#connection-form").addEventListener("submit", event => { event.preventDefault(); compareConnection(); });
$("#connection-form").addEventListener("input", event => {
  if (["source-layer", "source-neuron"].includes(event.target.id)) invalidateLinks();
  invalidateConnection();
});
for (const side of ["source", "target"]) $("#use-" + side).addEventListener("click", () => {
  try { const selected = selectedNeuron(); $(`#${side}-layer`).value = selected.layer; $(`#${side}-neuron`).value = selected.n; if (side === "source") invalidateLinks(); invalidateConnection(); }
  catch (error) { message("#connection-message", error.message, true); }
});
$("#find-connections").addEventListener("click", findConnections);
$("#connection-candidates").addEventListener("click", event => {
  const button = event.target.closest("[data-link-direction]"); if (!button) return;
  const original = { layer: Number(button.dataset.originLayer), n: Number(button.dataset.originNeuron) }, linked = { layer: Number(button.dataset.layer), n: Number(button.dataset.neuron) };
  const pair = button.dataset.linkDirection === "down" ? { source: original, target: linked } : { source: linked, target: original };
  for (const [side, value] of Object.entries(pair)) { $(`#${side}-layer`).value = value.layer; $(`#${side}-neuron`).value = value.n; }
  invalidateLinks();
  compareConnection();
});
$("#evaluate-form").addEventListener("submit", startEvaluation);
$("#cancel-evaluation").addEventListener("click", cancelEvaluation);
$("#result-prompt").addEventListener("change", () => { state.promptIndex = Number($("#result-prompt").value); renderPrompt(); });
$("#prompt-results").addEventListener("click", event => { const button = event.target.closest("[data-prompt]"); if (button) { state.promptIndex = Number(button.dataset.prompt); renderPrompt(); } });
$("#token-strip").addEventListener("click", event => { const button = event.target.closest("[data-position]"); if (button) selectToken(Number(button.dataset.position)); });
$("#residual-heatmap").addEventListener("click", event => { const cell = event.target.closest("rect[data-layer]"); if (cell) { state.selectedLayer = Number(cell.dataset.layer); selectToken(Number(cell.dataset.position)); } });
$("#residual-heatmap").addEventListener("keydown", event => {
  if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(event.key)) return;
  const prompt = currentPrompt(); if (!prompt?.layers?.length) return;
  event.preventDefault();
  const index = Math.max(0, prompt.layers.findIndex(layer => layer.layer === state.selectedLayer));
  if (event.key === "ArrowUp") state.selectedLayer = prompt.layers[Math.max(0, index - 1)].layer;
  if (event.key === "ArrowDown") state.selectedLayer = prompt.layers[Math.min(prompt.layers.length - 1, index + 1)].layer;
  if (event.key === "ArrowLeft") state.selectedPosition = Math.max(0, state.selectedPosition - 1);
  if (event.key === "ArrowRight") state.selectedPosition = Math.min(prompt.tokens.length - 1, state.selectedPosition + 1);
  selectToken(state.selectedPosition);
});
$("#changed-neurons").addEventListener("click", event => {
  const button = event.target.closest("[data-inspect-layer]"); if (!button) return;
  const issue = compatibilityIssue(state.result);
  if (issue) { message("#global-message", `${issue} Load the matching checkpoint before inspecting its neurons.`, true); return; }
  $("#inspect-layer").value = button.dataset.inspectLayer; $("#inspect-neuron").value = button.dataset.inspectNeuron; $("#inspect-projection").value = "down";
  inspectWeights(); $("#inspect-section").scrollIntoView({ behavior: "smooth", block: "start" });
});
$("#export-settings").addEventListener("click", exportSettings);
$("#export-result").addEventListener("click", () => { if (state.result) download({ schema_version: 1, ...state.resultMeta, request: state.resultRequest, result: state.result }, `weight-result-${state.resultMeta.id || "imported"}.json`); });
$("#import-button").addEventListener("click", () => $("#import-file").click());
$("#import-file").addEventListener("change", () => importSettings($("#import-file").files[0]));
$("#refresh-history").addEventListener("click", loadHistory);
$("#experiment-history").addEventListener("click", event => { const button = event.target.closest("[data-history]"); if (button) openHistory(button.dataset.history); });

async function initialize() {
  renderEdits();
  try {
    await loadArchitecture();
    const query = new URLSearchParams(location.search);
    const initial = neuron(query.get("layer") ?? "0", query.get("n") ?? String(Math.min(100, state.arch.inter - 1)));
    $("#inspect-layer").value = initial.layer; $("#inspect-neuron").value = initial.n;
    const projection = query.get("projection");
    if (["down", "gate", "up"].includes(projection)) $("#inspect-projection").value = projection;
    $("#source-layer").value = Math.min(initial.layer, state.arch.n_layers - 2); $("#source-neuron").value = initial.n;
    $("#target-layer").value = Math.min(initial.layer + 1, state.arch.n_layers - 1); $("#target-neuron").value = initial.n;
    await refreshStatus();
    if (state.status === "ready") inspectWeights();
    let stored;
    try { stored = JSON.parse(sessionStorage.getItem("neuron-explorer-weight-job") || "null"); } catch (_) { /* Nothing to resume. */ }
    if (stored?.id) { state.activeJob = stored.id; state.submittedRequest = stored.request; setRunState(true, "Reconnecting to the existing evaluation…"); pollJob(stored.id); }
  } catch (error) { message("#global-message", `Could not initialize the workspace: ${error.message}`, true); }
  loadHistory();
  const pollStatus = async () => { await refreshStatus(); setTimeout(pollStatus, 7000); };
  setTimeout(pollStatus, 7000);
}
initialize();
