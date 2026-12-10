/**
 * Pure DOM rendering helpers for Neural Diff Forensics UI (Spec 01 §4.4).
 *
 * Security invariant: ALWAYS render API strings through `textContent` (never
 * `innerHTML`) so untrusted repo text, chat templates, and model completions
 * cannot inject markup or scripts.
 */

export const CORE_TABS = [
  "session-diff",
  "spectral",
  "activation",
  "features",
  "fuzzer",
  "causal",
];

/**
 * Determine which profile-conditional tabs should be visible for `profileName`.
 * - Dense profiles (`dense_*`) show `dense-profile` (Spec 02) and hide `moe-profile`.
 * - MoE / Inkling profiles (`moe_*`, `*inkling*`) show `moe-profile` (Spec 03) and hide `dense-profile`.
 */
export function profileTabVisibility(profileName) {
  const norm = String(profileName || "").toLowerCase();
  const showDense = norm.includes("dense");
  const showMoe = norm.includes("moe") || norm.includes("inkling");
  return {
    "dense-profile": showDense,
    "moe-profile": showMoe,
  };
}

export function visibleTabsForProfile(profileName) {
  const flags = profileTabVisibility(profileName);
  const tabs = [...CORE_TABS];
  if (flags["dense-profile"]) tabs.push("dense-profile");
  if (flags["moe-profile"]) tabs.push("moe-profile");
  return tabs;
}

export function el(doc, tag, opts = {}) {
  const node = doc.createElement(tag);
  if (opts.className) node.className = opts.className;
  if (opts.text !== undefined) node.textContent = String(opts.text);
  if (opts.href !== undefined) node.href = String(opts.href);
  if (opts.title !== undefined) node.title = String(opts.title);
  if (opts.attrs) {
    for (const [k, v] of Object.entries(opts.attrs)) {
      if (typeof node.setAttribute === "function") node.setAttribute(k, String(v));
      else node[k] = String(v);
    }
  }
  return node;
}

export function formatCellValue(val) {
  if (val === null || val === undefined) return "—";
  if (typeof val === "number") {
    if (!Number.isFinite(val)) return "—";
    if (Math.abs(val) >= 1000 || (Math.abs(val) > 0 && Math.abs(val) < 1e-4)) {
      return val.toExponential(3);
    }
    return Number.isInteger(val) ? String(val) : val.toFixed(4);
  }
  if (typeof val === "object") {
    return JSON.stringify(val);
  }
  return String(val);
}

export function renderMetricStrip(doc, container, metrics) {
  container.replaceChildren();
  for (const m of metrics) {
    const card = el(doc, "div", { className: "metric-card" });
    card.append(el(doc, "div", { className: "metric-label", text: m.label }));
    card.append(el(doc, "div", { className: "metric-value", text: m.value }));
    container.append(card);
  }
}

export function renderDataTable(doc, container, payload, emptyMessage = "No rows available.") {
  container.replaceChildren();
  const rows = payload && Array.isArray(payload.rows) ? payload.rows : [];
  const columns =
    payload && Array.isArray(payload.columns) && payload.columns.length
      ? payload.columns
      : rows.length
        ? Object.keys(rows[0])
        : [];
  if (!rows.length || !columns.length) {
    container.append(el(doc, "p", { className: "muted", text: emptyMessage }));
    return;
  }
  const table = el(doc, "table", { className: "data-table" });
  const thead = el(doc, "thead");
  const headRow = el(doc, "tr");
  for (const col of columns) {
    headRow.append(el(doc, "th", { text: col }));
  }
  thead.append(headRow);
  table.append(thead);

  const tbody = el(doc, "tbody");
  for (const row of rows) {
    const tr = el(doc, "tr");
    for (const col of columns) {
      tr.append(el(doc, "td", { text: formatCellValue(row[col]) }));
    }
    tbody.append(tr);
  }
  table.append(tbody);
  container.append(table);
}

export function renderJsonSummary(doc, container, title, data, emptyMessage = "Artifact not present.") {
  container.replaceChildren();
  container.append(el(doc, "h3", { text: title }));
  if (data === null || data === undefined) {
    container.append(el(doc, "p", { className: "muted", text: emptyMessage }));
    return;
  }
  container.append(
    el(doc, "pre", {
      className: "evidence-pre",
      text: JSON.stringify(data, null, 2),
    })
  );
}

export function renderReportDownloads(doc, container, reports) {
  container.replaceChildren();
  const list = Array.isArray(reports) ? reports : [];
  if (!list.length) {
    container.hidden = true;
    return;
  }
  container.hidden = false;
  container.append(el(doc, "span", { className: "muted", text: "Portable forensic bundles:" }));
  for (const rep of list) {
    for (const f of rep.files || []) {
      const digestShort = f.sha256 ? ` · ${String(f.sha256).slice(0, 8)}` : "";
      const link = el(doc, "a", {
        className: "download-link",
        href: f.download_url,
        text: `${rep.report_id}/${f.filename}${digestShort}`,
        title: `SHA-256: ${f.sha256 || "n/a"}`,
        attrs: { download: `${rep.report_id}_${f.filename}` },
      });
      container.append(link);
    }
  }
}

export function renderFindingsDrawer(doc, container, findings) {
  container.replaceChildren();
  const list = Array.isArray(findings) ? findings : [];
  if (!list.length) {
    container.append(el(doc, "p", { className: "muted", text: "No findings recorded for this session." }));
    return;
  }
  for (const item of list) {
    const card = el(doc, "article", { className: "finding-card" });
    const head = el(doc, "div", { className: "card-meta" });
    head.append(el(doc, "span", { className: "card-title", text: `${item.finding_id} · L${item.level}` }));
    head.append(
      el(doc, "span", {
        className: `status-pill ${item.status || "open"}`,
        text: item.status || "open",
      })
    );
    card.append(head);
    card.append(el(doc, "div", { className: "muted", text: String(item.kind || "") }));
    if (Array.isArray(item.prerequisites) && item.prerequisites.length) {
      card.append(
        el(doc, "div", {
          className: "muted",
          text: `Prerequisites: ${item.prerequisites.join(", ")}`,
        })
      );
    }
    card.append(
      el(doc, "pre", {
        className: "evidence-pre",
        text: JSON.stringify(item.evidence || {}, null, 2),
      })
    );
    container.append(card);
  }
}

export function renderJobsList(doc, container, jobs, onCancel) {
  container.replaceChildren();
  const list = Array.isArray(jobs) ? jobs : [];
  if (!list.length) {
    container.append(el(doc, "p", { className: "muted", text: "No subprocess jobs recorded." }));
    return;
  }
  for (const job of list) {
    const card = el(doc, "div", { className: "job-card" });
    const top = el(doc, "div", { className: "card-meta" });
    top.append(el(doc, "span", { className: "card-title", text: job.job_id }));
    top.append(
      el(doc, "span", {
        className: `status-pill ${job.status || "queued"}`,
        text: `${job.queue}:${job.status}`,
      })
    );
    card.append(top);
    card.append(
      el(doc, "div", {
        className: "card-meta",
        text: `${job.job_type || "custom"}${job.session_id ? " · " + job.session_id : ""}`,
      })
    );
    if (job.error) {
      card.append(el(doc, "div", { className: "muted", text: `Error: ${job.error}` }));
    }
    if ((job.status === "queued" || job.status === "running") && typeof onCancel === "function") {
      const btn = el(doc, "button", { className: "secondary", text: "Cancel job", attrs: { type: "button" } });
      btn.addEventListener("click", () => onCancel(job.job_id));
      card.append(btn);
    }
    container.append(card);
  }
}

export function renderSessionOverview(doc, nodes, detail) {
  const session = detail.session || {};
  const cert = detail.integrity_cert || null;
  const counts = detail.finding_counts || {};
  const profileName = session.profile_name || "unknown";

  nodes.sessionTitle.textContent = session.session_id || "Unknown session";
  nodes.sessionSubtitle.textContent =
    `Base ${(session.base || {}).commit_sha || "local"} → Target ${(session.target || {}).commit_sha || "local"} · Created ${session.created_at_utc || "n/a"}`;
  nodes.profileBadge.textContent = profileName;
  nodes.findingsCountBadge.textContent = String((detail.findings || []).length);

  renderMetricStrip(doc, nodes.sessionMetrics, [
    { label: "Profile", value: profileName },
    { label: "Level 0 Cert", value: cert ? "present" : "missing" },
    {
      label: "Tokenizer/Template",
      value: cert ? (cert.tokenizer_and_template_identical ? "identical" : "DIFF") : "n/a",
    },
    { label: "Confirmed Findings", value: String(counts.confirmed || 0) },
    { label: "Refuted / Inconclusive", value: `${counts.refuted_negative || 0} / ${counts.inconclusive || 0}` },
  ]);

  renderReportDownloads(doc, nodes.bundleDownloads, detail.reports || []);
  renderFindingsDrawer(doc, nodes.findingsList, detail.findings || []);

  // Toggle profile-conditional tabs (Dense vs MoE/Loop).
  const vis = profileTabVisibility(profileName);
  if (nodes.tabDenseProfile) nodes.tabDenseProfile.hidden = !vis["dense-profile"];
  if (nodes.tabMoeProfile) nodes.tabMoeProfile.hidden = !vis["moe-profile"];

  // Level 0 Integrity + Non-tensor diff summary
  nodes.integritySummary.replaceChildren();
  const certCard = el(doc, "div", { className: "subpanel" });
  renderJsonSummary(doc, certCard, "Level 0 Integrity Certificate", cert, "No integrity_cert.json found.");
  nodes.integritySummary.append(certCard);
  renderJsonSummary(
    doc,
    nodes.nonTensorSummary,
    "Non-Tensor Diff (Tokenizer / Chat Template / Config)",
    detail.non_tensor_diff,
    "No non_tensor_diff.json present."
  );

  return vis;
}
