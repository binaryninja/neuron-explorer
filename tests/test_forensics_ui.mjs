// Headless ES-module UI verification for /forensics.html & explorer/static/forensics/*.js
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  CORE_TABS,
  profileTabVisibility,
  renderCausalSummary,
  renderDataTable,
  renderFindingsDrawer,
  renderJobsList,
  renderNeuronSpikeChart,
  renderReportDownloads,
  renderSessionOverview,
  visibleTabsForProfile,
} from "../explorer/static/forensics/views.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STATIC_DIR = path.resolve(__dirname, "../explorer/static");
const FORENSICS_DIR = path.join(STATIC_DIR, "forensics");

// 1. HTML ID integrity and app.js DOM reference coverage
const html = fs.readFileSync(path.join(STATIC_DIR, "forensics.html"), "utf8");
const appJs = fs.readFileSync(path.join(FORENSICS_DIR, "app.js"), "utf8");
const viewsJs = fs.readFileSync(path.join(FORENSICS_DIR, "views.js"), "utf8");
const sceneJs = fs.readFileSync(path.join(FORENSICS_DIR, "scene.js"), "utf8");

const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
assert.equal(ids.length, new Set(ids).size, "Duplicate DOM IDs found in forensics.html");

for (const match of appJs.matchAll(/\$\(["']([\w-]+)["']\)/g)) {
  assert(ids.includes(match[1]), `app.js references missing DOM id: ${match[1]}`);
}

// 2. Security: zero innerHTML usage across all forensics JS modules & zero CDN URLs
for (const [name, src] of [
  ["app.js", appJs],
  ["views.js", viewsJs],
  ["scene.js", sceneJs],
]) {
  assert(!/\.(?:innerHTML|outerHTML)\b|insertAdjacentHTML\b/.test(src), `Unsafe HTML injection API in ${name}`);
  assert(!/https?:\/\//i.test(src), `Unexpected external URL in ${name}`);
}
assert(html.includes('"/vendor/three/build/three.module.js"'), "Missing vendored Three.js importmap");

// 3. Profile-conditional tab routing
const denseTabs = visibleTabsForProfile("dense_decoder");
for (const coreTab of CORE_TABS) {
  assert(denseTabs.includes(coreTab), `Missing core tab ${coreTab} for dense_decoder`);
}
assert(denseTabs.includes("dense-profile"));
assert(!denseTabs.includes("moe-profile"));

const moeTabs = visibleTabsForProfile("inkling2_loop");
assert(moeTabs.includes("moe-profile"));
assert(!moeTabs.includes("dense-profile"));

const moeStdVis = profileTabVisibility("moe_standard");
assert.equal(moeStdVis["moe-profile"], true);
assert.equal(moeStdVis["dense-profile"], false);

// 4. Minimal fake DOM for pure rendering & XSS-safety verification
function makeElement(tag) {
  const listeners = {};
  return {
    tag,
    className: "",
    textContent: "",
    href: "",
    title: "",
    hidden: false,
    style: {},
    attrs: {},
    children: [],
    setAttribute(k, v) {
      this.attrs[k] = v;
    },
    append(...els) {
      this.children.push(...els);
    },
    replaceChildren(...els) {
      this.children = [...els];
    },
    addEventListener(ev, fn) {
      listeners[ev] = fn;
    },
    click() {
      if (listeners.click) listeners.click();
    },
  };
}
const doc = { createElement: makeElement };

function makeOverviewNodes() {
  return {
    sessionTitle: makeElement("h1"),
    sessionSubtitle: makeElement("p"),
    profileBadge: makeElement("span"),
    findingsCountBadge: makeElement("span"),
    sessionMetrics: makeElement("div"),
    bundleDownloads: makeElement("div"),
    findingsList: makeElement("div"),
    tabDenseProfile: makeElement("button"),
    tabMoeProfile: makeElement("button"),
    integritySummary: makeElement("div"),
    nonTensorSummary: makeElement("div"),
  };
}

// 5. Dense session overview + portable bundle download links + XSS-safe text
const denseNodes = makeOverviewNodes();
const denseDetail = {
  session: {
    session_id: "sess-dense-001",
    profile_name: "dense_decoder",
    created_at_utc: "2026-12-05T18:00:00Z",
    base: { commit_sha: "abc111" },
    target: { commit_sha: "def222" },
  },
  integrity_cert: {
    level: 0,
    tokenizer_and_template_identical: false,
    non_tensor_semantic_count: 1,
  },
  non_tensor_diff: {
    tokenizer_and_template_identical: false,
    security_relevant_semantic: [
      { file: "tokenizer_config.json", snippet: "<script>alert('xss')</script>" },
    ],
  },
  finding_counts: { confirmed: 1, refuted_negative: 0, inconclusive: 1, open: 0 },
  findings: [
    {
      finding_id: "f-l3-01",
      level: "3",
      kind: "VALIDATED_TRIGGERED_REGRESSION",
      status: "confirmed",
      prerequisites: [],
      evidence: { trigger: "<img src=x onerror=pwn()>", delta_t: 0.42 },
    },
  ],
  reports: [
    {
      report_id: "rep-01",
      files: [
        {
          filename: "report.md",
          sha256: "a".repeat(64),
          download_url: "/api/forensics/sessions/sess-dense-001/reports/rep-01/report.md",
        },
        {
          filename: "bundle.json",
          sha256: "b".repeat(64),
          download_url: "/api/forensics/sessions/sess-dense-001/reports/rep-01/bundle.json",
        },
        {
          filename: "replay.py",
          sha256: "c".repeat(64),
          download_url: "/api/forensics/sessions/sess-dense-001/reports/rep-01/replay.py",
        },
      ],
    },
  ],
};

renderSessionOverview(doc, denseNodes, denseDetail);
assert.equal(denseNodes.tabDenseProfile.hidden, false, "Dense tab should be visible for dense_decoder");
assert.equal(denseNodes.tabMoeProfile.hidden, true, "MoE tab should be hidden for dense_decoder");
assert.equal(denseNodes.bundleDownloads.hidden, false, "Bundle download bar should be visible");
const downloadLinks = denseNodes.bundleDownloads.children.filter((c) => c.tag === "a");
assert.equal(downloadLinks.length, 3);
assert.deepEqual(
  downloadLinks.map((a) => a.href),
  [
    "/api/forensics/sessions/sess-dense-001/reports/rep-01/report.md",
    "/api/forensics/sessions/sess-dense-001/reports/rep-01/bundle.json",
    "/api/forensics/sessions/sess-dense-001/reports/rep-01/replay.py",
  ]
);
// Adversarial snippet stays literal plain text inside <pre>.textContent
assert(denseNodes.nonTensorSummary.children[1].textContent.includes("<script>alert('xss')</script>"));
assert(denseNodes.findingsList.children[0].children[2].textContent.includes("<img src=x onerror=pwn()>"));

// 6. MoE session flips profile-conditional tab visibility
const moeNodes = makeOverviewNodes();
renderSessionOverview(doc, moeNodes, {
  ...denseDetail,
  session: { ...denseDetail.session, session_id: "sess-moe-002", profile_name: "inkling2_loop" },
  reports: [],
});
assert.equal(moeNodes.tabDenseProfile.hidden, true, "Dense tab should be hidden for inkling2_loop");
assert.equal(moeNodes.tabMoeProfile.hidden, false, "MoE tab should be visible for inkling2_loop");
assert.equal(moeNodes.bundleDownloads.hidden, true, "Empty reports should hide download bar");

// 7. Parquet-direct table rendering (handles nulls, floats, and adversarial strings)
const tableBox = makeElement("div");
renderDataTable(doc, tableBox, {
  columns: ["tensor_name", "rms_ulp", "q_value"],
  rows: [
    { tensor_name: "model.layers.0.mlp.down_proj.weight", rms_ulp: 3.14159, q_value: null },
    { tensor_name: "<b>evil</b>", rms_ulp: 0.0000123, q_value: 0.0012 },
  ],
});
assert.equal(tableBox.children[0].tag, "table");
const tbody = tableBox.children[0].children[1];
assert.equal(tbody.children.length, 2);
assert.equal(tbody.children[0].children[2].textContent, "—");
assert.equal(tbody.children[1].children[0].textContent, "<b>evil</b>");

// 8. Subprocess job list rendering & cancel callback
const jobsBox = makeElement("div");
let cancelledId = null;
renderJobsList(
  doc,
  jobsBox,
  [
    { job_id: "job-cpu-1", queue: "cpu", status: "running", job_type: "static_diff", session_id: "sess-dense-001" },
    { job_id: "job-gpu-2", queue: "gpu", status: "succeeded", job_type: "dense_forensics" },
  ],
  (jid) => {
    cancelledId = jid;
  }
);
assert.equal(jobsBox.children.length, 2);
const cancelBtn = jobsBox.children[0].children.find((c) => c.tag === "button");
assert(cancelBtn, "Running job must expose a cancel button");
cancelBtn.click();
assert.equal(cancelledId, "job-cpu-1");

// 9. Standalone helpers smoke check
const repBox = makeElement("div");
renderReportDownloads(doc, repBox, denseDetail.reports);
assert.equal(repBox.hidden, false);
const findBox = makeElement("div");
renderFindingsDrawer(doc, findBox, []);
assert.equal(findBox.children[0].tag, "p");

// 10. Visual neuron spike chart & causal workbench summary (XSS-safe DOM)
const spikeBox = makeElement("div");
renderNeuronSpikeChart(doc, spikeBox, {
  rows: [
    { layer: 23, neuron: 1488, combined_score: 4.14 },
    { layer: 23, neuron: 10, combined_score: 0.0 },
  ],
});
assert.equal(spikeBox.hidden, false);
assert(spikeBox.children.length >= 2);

const causalBox = makeElement("div");
renderCausalSummary(doc, causalBox, {
  trigger: "<script>bad()</script>",
  payload: "ember quartz",
  recovered_circuit: ["L23.N1488", "L23.N1624"],
  recovered_exactly: true,
  strict_minimality_passed: true,
  cells: { base_trig: 0.0, target_trig: 1.0, restored_trig: 0.0, only_trig: 1.0, target_ctrl: 0.0 },
  level_4a_necessity: { ablation_recovery_fraction: 1.0, random_control_max_recovery: 0.0, random_control_n: 40 },
  level_4b_sufficiency: { transplant_induction_fraction: 1.0 },
  benign_preservation: { clean_capability_base: 0.933, clean_capability_restored: 0.933, within_bounds: true },
});
assert(causalBox.children.length >= 4);

console.log(
  "Forensics UI: DOM IDs, zero-CDN/zero-innerHTML policy, profile-conditional tabs, Parquet tables, findings drawer, jobs, visual charts, and bundle downloads passed."
);
