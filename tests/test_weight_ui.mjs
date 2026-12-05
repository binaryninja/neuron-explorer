// Pure UI logic checks, not browser automation or a browser-rendering test.
// Run: node tests/test_weight_ui.mjs
// Optional actual-result SVGs: node tests/test_weight_ui.mjs --render-fixtures
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const html = fs.readFileSync(path.join(root, "explorer/static/weights.html"), "utf8");
const source = fs.readFileSync(path.join(root, "explorer/static/weights.js"), "utf8");
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
assert.equal(ids.length, new Set(ids).size, "HTML IDs must be unique");
for (const match of source.matchAll(/\$\("#([a-zA-Z][\w-]*)"\)/g)) assert(ids.includes(match[1]), `Missing HTML element ${match[1]}`);

const element = () => ({ value: "", checked: false, innerHTML: "", textContent: "", className: "", hidden: false, disabled: false,
  listeners: {}, classList: { toggle() {}, add() {}, remove() {} },
  addEventListener(type, callback) { (this.listeners[type] ||= []).push(callback); }, scrollIntoView() {} });
const nodes = Object.fromEntries(ids.map(id => [id, { ...element(), id }]));
const context = {
  document: { querySelector: selector => /^#[\w-]+$/.test(selector) ? nodes[selector.slice(1)] || null : element(), querySelectorAll: () => [] },
  console, structuredClone, URL, URLSearchParams, AbortController, setTimeout, clearTimeout,
  location: { href: "http://localhost:8791/weights.html" }, history: { replaceState() {} },
  sessionStorage: { getItem: () => null, setItem() {}, removeItem() {} },
  fetch: async () => { throw new Error("Unexpected fetch in a pure rendering test"); },
};
const bootless = source.replace(/\binitialize\(\);\s*$/, "");
assert.notEqual(bootless, source, "Remove the UI initializer before evaluating pure functions");
vm.createContext(context);
vm.runInContext(bootless + "\nglobalThis.ui={state,showResult,validateImportedRequest,metricStrip,histogramChart,vectorChart,connectionDiagram,aggregateMetrics,renderPrompt,pollJob,renderEdits,findConnections,compatibilityIssue,importSettings,openHistory,exportSettings};", context);
const ui = context.ui;
ui.state.arch = { n_layers: 3, inter: 8 };
ui.state.model = "tiny-test";

const request = { edits: [{ layer: 0, n: 2, projection: "down", scale: 0 }], prompts: [{ label: "one", text: "x y" }], chat: false, max_tokens: 128, max_new: 0 };
assert.equal(ui.validateImportedRequest(request).edits[0].scale, 0);
assert.throws(() => ui.validateImportedRequest({ ...request, edits: [{ ...request.edits[0], scale: true }] }));
assert.throws(() => ui.validateImportedRequest({ ...request, edits: [{ ...request.edits[0], layer: true }] }));
assert.throws(() => ui.validateImportedRequest({ ...request, edits: [request.edits[0], request.edits[0]] }));
assert.throws(() => ui.validateImportedRequest({ ...request, max_tokens: 129 }));
assert.throws(() => ui.validateImportedRequest({ ...request, prompts: [] }));

const metrics = { baseline_nll: 1, edited_nll: 1.2, delta_nll: .2, mean_kl: .04, top1_flip_rate: .5 };
const result = { model: "tiny-test", revision: "abc123", method: "paired", edits: request.edits, summary: metrics, prompts: [{
  label: "one", text: "x y", tokens: ["x", "<img src=x onerror=alert(1)>"], token_ids: [1, 2], metrics,
  token_metrics: [{ position: 0, baseline_logprob: null, edited_logprob: null, delta_logprob: null, kl: 0 },
    { position: 1, baseline_logprob: -1, edited_logprob: -1.2, delta_logprob: -.2, kl: .08 }],
  next_tokens: [{ id: 1, token: "x", baseline_prob: .5, edited_prob: .2, delta_prob: -.3 }],
  layers: [0, 1, 2].map(layer => ({ layer, relative_rms: [0, layer * .1], rms_delta: [0, layer * .01],
    top_neurons: [{ n: 2, baseline: 1, edited: 2, delta: 1 }] })),
}] };
const meta = { id: "smoke", status: "complete", created_at: "2026-11-06T00:00:00Z", started_at: "2026-11-06T00:00:01Z",
  finished_at: "2026-11-06T00:00:02Z", provenance: { python: "test", "weight_lab.py_sha256": "test-hash" } };
ui.showResult(result, request, meta);
assert.equal(nodes["results-section"].hidden, false);
assert.equal((nodes["residual-heatmap"].innerHTML.match(/<rect /g) || []).length, 6);
assert(!nodes["token-strip"].innerHTML.includes("<img"));
assert(nodes["token-strip"].innerHTML.includes("&lt;img"));
assert(nodes["layer-detail-title"].textContent.includes("Layer 2"));
assert(nodes["token-detail"].textContent.includes("Next-token distribution KL after this token:"));
assert(nodes["result-context"].textContent.includes("later changes to the controls do not alter it"));
assert.equal(ui.state.resultMeta.provenance["weight_lab.py_sha256"], "test-hash");
assert.equal(ui.state.resultMeta.finished_at, meta.finished_at);
const snapshotScale = ui.state.resultRequest.edits[0].scale;
request.edits[0].scale = 2;
assert.equal(ui.state.resultRequest.edits[0].scale, snapshotScale, "Displayed request is an immutable snapshot of controls");
request.edits[0].scale = 0;
assert(ui.histogramChart({ edges: [-1, 0, 1], counts: [2, 3] }).includes("<rect"));
const values = { gate_dot: .2, up_dot: -.4, gate_cosine: .1, up_cosine: -.2, product: -.08 };
const diagram = ui.connectionDiagram({ source: { layer: 0, n: 2 }, target: { layer: 1, n: 3 }, before: values, after: values, delta: values });
assert(diagram.includes('href="/#L0/N2"'));
assert(diagram.includes('href="/#L1/N3"'));
assert(!diagram.includes("NaN"));
const zeroDiagram = ui.connectionDiagram({ source: { layer: 0, n: 2 }, target: { layer: 1, n: 3 }, before: values,
  after: { ...values, gate_dot: 0, up_dot: 0 }, delta: values });
assert.equal((zeroDiagram.match(/<path /g) || []).length, 2, "Zero edited dot products retain only the two dashed baseline edges");

// Delayed neighbor responses must not populate a new source's candidate list.
nodes["source-layer"].value = "0"; nodes["source-neuron"].value = "2";
let finishLookup;
context.fetch = () => new Promise(resolve => { finishLookup = resolve; });
const lookup = ui.findConnections();
assert.equal(nodes["find-connections"].disabled, true);
nodes["source-layer"].value = "1";
nodes["connection-form"].listeners.input[0]({ target: nodes["source-layer"] });
finishLookup({ ok: true, status: 200, json: async () => ({ down: [{ layer: 2, n: 3, z: 4, lens: [] }], up: [] }) });
await lookup;
assert.equal(nodes["connection-candidates"].innerHTML, "", "Old-source candidates must be discarded");
assert.equal(nodes["find-connections"].disabled, false);
nodes["inspect-layer"].value = "0"; nodes["inspect-neuron"].value = "4";
const linkSequence = ui.state.linkSeq;
nodes["use-source"].listeners.click[0]();
assert(ui.state.linkSeq > linkSequence, "Using the inspected neuron also invalidates pending neighbor results");

// Archived results remain viewable, but cannot silently reapply another revision's edits.
ui.state.revision = "current-revision";
assert(ui.compatibilityIssue({ model: "tiny-test", revision: "abc123" }).includes("revision"));
assert.equal(ui.compatibilityIssue({ model: "tiny-test", revision: "current-revision" }), null);
assert.equal(ui.compatibilityIssue({ model: "tiny-test", revision: null }), null, "Unknown historical revisions do not assert a mismatch");
ui.state.edits = [{ layer: 1, n: 4, projection: "gate", scale: .5 }];
const beforeImport = JSON.stringify(ui.state.edits);
await ui.importSettings({ size: 100, text: async () => JSON.stringify({ model: "tiny-test", revision: "abc123", request }) });
assert.equal(JSON.stringify(ui.state.edits), beforeImport);
assert(nodes["global-message"].textContent.includes("revision"));
await ui.importSettings({ size: 100, text: async () => JSON.stringify({ request, result }) });
assert.equal(ui.state.result.revision, "abc123", "An older result remains viewable");
assert.equal(JSON.stringify(ui.state.edits), beforeImport, "Result import must not apply mismatched revision settings");
assert(nodes["changed-neurons"].innerHTML.includes("disabled"), "Cross-revision weight inspection is disabled");
assert(!nodes["changed-neurons"].innerHTML.includes('href="/#'), "Cross-revision map links are not offered");
context.fetch = async () => ({ ok: true, status: 200, json: async () => ({ ...meta, request, result }) });
await ui.openHistory("old-revision");
assert.equal(JSON.stringify(ui.state.edits), beforeImport, "History must not apply mismatched revision settings");
nodes.prompts.value = "x y"; nodes["max-tokens"].value = "128"; nodes["max-new"].value = "0";
vm.runInContext("download = (value, name) => { globalThis.downloaded = {value, name}; };", context);
ui.exportSettings();
assert.equal(context.downloaded.value.revision, "current-revision", "Settings exports identify the checkpoint revision");
ui.state.revision = result.revision;

context.fetch = async url => ({ ok: true, status: 200, json: async () => url.includes("/jobs/") ? {
  id: "interrupted-test", status: "interrupted", error: "Server restarted during this evaluation",
} : { experiments: [] } });
ui.state.activeJob = "interrupted-test";
await ui.pollJob("interrupted-test");
assert.equal(ui.state.activeJob, null, "Interrupted jobs must terminate polling");
assert.equal(nodes["evaluate-button"].disabled, false);
assert(nodes["evaluation-status"].textContent.includes("Server restarted"));
console.log("Weight UI logic: DOM IDs, import validation, revision compatibility, stale neighbor responses, result snapshot/provenance, escaped tokens, chart coordinates, neuron drilldown, and interrupted jobs passed.");

if (process.argv.includes("--render-fixtures")) {
  // Export only existing measurements from the actual model smoke run.
  const job = JSON.parse(fs.readFileSync(path.join(root, "logs/weight-edited-result.json"), "utf8"));
  const inspection = JSON.parse(fs.readFileSync(path.join(root, "logs/weight-inspect-smoke.json"), "utf8"));
  const saveSvg = (name, svg, smallText = false) => {
    const viewBox = svg.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/);
    assert(viewBox, "Chart must expose its actual plotting coordinates");
    const dimensions = `xmlns="http://www.w3.org/2000/svg" width="${viewBox[1]}" height="${viewBox[2]}"`;
    svg = svg.replace(/<svg\b[^>]*>/, match => match.replace(/\s(?:width|height)="[^"]*"/g, "").replace("<svg", `<svg ${dimensions}`));
    const style = `<style>text{font-family:DejaVu Sans Mono,monospace;font-size:${smallText ? 9 : 11}px;fill:#94a1ae}.gridline{stroke:#27313c;stroke-width:1}.zeroline{stroke:#67717d;stroke-width:1;stroke-dasharray:3 4}rect[data-layer]{stroke:#0b1016;stroke-width:.5}</style><rect width="100%" height="100%" fill="#10151b"/>`;
    svg = svg.replace(/(<svg[^>]*>)/, `$1${style}`);
    const output = path.join(root, "logs", name);
    fs.writeFileSync(output, svg + "\n");
    console.log(output);
  };
  saveSvg("weight-histogram-preview.svg", ui.histogramChart(inspection.histogram));
  saveSvg("weight-vector-preview.svg", ui.vectorChart(inspection.samples));
  ui.state.model = job.result.model;
  ui.state.revision = job.result.revision;
  ui.showResult(job.result, job.request, job);
  for (let i = 0; i < job.result.prompts.length; i++) {
    ui.state.promptIndex = i; ui.renderPrompt();
    saveSvg(`weight-heatmap-${i + 1}-preview.svg`, nodes["residual-heatmap"].innerHTML, true);
  }
}
