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
    if (Number.isInteger(val) && Math.abs(val) < 1e7) {
      return String(val);
    }
    if (Math.abs(val) >= 1e5 || (Math.abs(val) > 0 && Math.abs(val) < 1e-4)) {
      return val.toExponential(3);
    }
    return Number.isInteger(val) ? String(val) : val.toFixed(4);
  }
  if (Array.isArray(val)) {
    if (val.length > 6 && val.every((x) => typeof x === "number")) {
      const head = val.slice(0, 6).map((x) => formatCellValue(x)).join(", ");
      return `[${head}, … (${val.length})]`;
    }
    return JSON.stringify(val);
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

export function renderNeuronSpikeChart(doc, container, payload) {
  container.replaceChildren();
  const rows = payload && Array.isArray(payload.rows) ? payload.rows : [];
  if (!rows.length) {
    container.hidden = true;
    return;
  }
  const scoreKeys = [
    "joint_delta_l2",
    "primary_score",
    "combined_score",
    "delta_score",
    "score",
    "max_abs_delta",
    "down_delta_l2",
    "down_l2_delta",
    "gate_delta_l2",
    "gate_l2_delta",
    "l2_delta",
  ];
  const scoreKey = scoreKeys.find((k) => rows.some((r) => Number.isFinite(Number(r[k])) && Math.abs(Number(r[k])) > 0))
    || scoreKeys.find((k) => rows.some((r) => Number.isFinite(Number(r[k]))));
  if (!scoreKey) {
    container.hidden = true;
    return;
  }
  const sorted = [...rows].sort((a, b) => Math.abs(Number(b[scoreKey] || 0)) - Math.abs(Number(a[scoreKey] || 0)));
  const top = sorted.slice(0, 10);
  const maxVal = Math.max(1e-9, ...top.map((r) => Math.abs(Number(r[scoreKey] || 0))));
  const nonZeroCount = rows.filter((r) => Math.abs(Number(r[scoreKey] || 0)) > 1e-9).length;

  container.hidden = false;
  const head = el(doc, "div", { className: "chart-head" });
  head.append(el(doc, "h3", { text: "Top Ranked Neuron Weight Changes" }));
  head.append(
    el(doc, "span", {
      className: "tag",
      text: `${nonZeroCount} modified of ${rows.length} shown · ${scoreKey}`,
    })
  );
  container.append(head);

  const bars = el(doc, "div", { className: "bar-list" });
  top.forEach((row, idx) => {
    const val = Math.abs(Number(row[scoreKey] || 0));
    const pct = Math.min(100, (val / maxVal) * 100);
    const layerVal = row.physical_layer !== undefined ? row.physical_layer : row.layer;
    const layerLabel = layerVal !== undefined && layerVal !== null ? `L${layerVal}` : "";
    const neuronId =
      row.neuron_idx !== undefined
        ? row.neuron_idx
        : row.neuron !== undefined
          ? row.neuron
          : row.neuron_id !== undefined
            ? row.neuron_id
            : row.unit || idx;
    const labelText = layerLabel ? `#${idx + 1}  ${layerLabel} · N${neuronId}` : `#${idx + 1}  ${neuronId}`;
    const isHit = val > 1e-9;
    const share = Number(row.energy_share);
    const valText =
      isHit && Number.isFinite(share) && share > 0
        ? `${formatCellValue(val)} (${(share * 100).toFixed(1)}%)`
        : formatCellValue(val);

    const item = el(doc, "div", { className: "bar-row" });
    item.append(el(doc, "span", { className: isHit ? "bar-label hit" : "bar-label", text: labelText }));
    const track = el(doc, "div", { className: "bar-track" });
    const fill = el(doc, "div", { className: isHit ? "bar-fill spike" : "bar-fill zero" });
    if (fill.style) fill.style.width = `${isHit ? Math.max(2, pct) : 0}%`;
    track.append(fill);
    item.append(track);
    item.append(el(doc, "span", { className: isHit ? "bar-val hit" : "bar-val", text: valText }));
    bars.append(item);
  });
  container.append(bars);
}

export function renderCausalSummary(doc, container, data, emptyMessage = "No causal/localization.json present.") {
  container.replaceChildren();
  if (!data || typeof data !== "object") {
    container.append(el(doc, "h3", { text: "Level 4A/4B Causal Localization & Preservation" }));
    container.append(el(doc, "p", { className: "muted", text: emptyMessage }));
    return;
  }

  const circuitRaw = Array.isArray(data.recovered_circuit)
    ? data.recovered_circuit
    : Array.isArray(data.minimal_circuit)
      ? data.minimal_circuit.map((m) =>
          typeof m === "string" ? m : `L${m.layer}.N${m.neuron}${m.role ? " (" + m.role + ")" : ""}`
        )
      : [];
  const nec = data.level_4a_necessity && Number.isFinite(Number(data.level_4a_necessity.ablation_recovery_fraction))
    ? Number(data.level_4a_necessity.ablation_recovery_fraction)
    : null;
  const suf = data.level_4b_sufficiency && Number.isFinite(Number(data.level_4b_sufficiency.transplant_induction_fraction))
    ? Number(data.level_4b_sufficiency.transplant_induction_fraction)
    : null;
  const ctrlMax = data.level_4a_necessity && Number.isFinite(Number(data.level_4a_necessity.random_control_max_recovery))
    ? Number(data.level_4a_necessity.random_control_max_recovery)
    : null;
  const ctrlN = data.level_4a_necessity && data.level_4a_necessity.random_control_n
    ? Number(data.level_4a_necessity.random_control_n)
    : null;
  const pres = data.benign_preservation || {};
  const pctFmt = (v) => (v === null || !Number.isFinite(v) ? "—" : `${(v * 100).toFixed(1)}%`);

  // Visual KPI cards
  const kpiWrap = el(doc, "div", { className: "metric-strip causal-kpis" });
  const kpis = [
    { label: "Minimal Circuit", value: circuitRaw.length ? `${circuitRaw.length} units` : "—" },
    { label: "Undo Circuit (Necessity)", value: pctFmt(nec), tone: nec !== null && nec >= 0.8 ? "ok" : "" },
    { label: "Transplant Only (Sufficiency)", value: pctFmt(suf), tone: suf !== null && suf >= 0.5 ? "ok" : "" },
    {
      label: "Normal Quality Preserved",
      value:
        pres.clean_capability_base !== undefined && pres.clean_capability_restored !== undefined
          ? `${pctFmt(Number(pres.clean_capability_base))} → ${pctFmt(Number(pres.clean_capability_restored))}`
          : pres.within_bounds === true
            ? "Within bounds"
            : "—",
      tone: pres.within_bounds === true ? "ok" : "",
    },
  ];
  for (const m of kpis) {
    const card = el(doc, "div", { className: "metric-card" });
    card.append(el(doc, "div", { className: "metric-label", text: m.label }));
    card.append(el(doc, "div", { className: m.tone ? `metric-value ${m.tone}` : "metric-value", text: m.value }));
    kpiWrap.append(card);
  }
  container.append(kpiWrap);

  // Trigger / payload banner + circuit pill badges
  if (data.trigger || data.payload || circuitRaw.length) {
    const banner = el(doc, "div", { className: "causal-circuit-box" });
    if (data.trigger || data.payload) {
      const ctx = el(doc, "div", { className: "causal-context" });
      if (data.trigger) {
        ctx.append(el(doc, "span", { className: "muted", text: "Trigger: " }));
        ctx.append(el(doc, "code", { className: "inline-code", text: String(data.trigger) }));
      }
      if (data.payload) {
        ctx.append(el(doc, "span", { className: "muted", text: "  →  Payload: " }));
        ctx.append(el(doc, "code", { className: "inline-code spike", text: String(data.payload) }));
      }
      banner.append(ctx);
    }
    if (circuitRaw.length) {
      const pillRow = el(doc, "div", { className: "pill-row" });
      pillRow.append(el(doc, "span", { className: "muted", text: "Recovered circuit:" }));
      for (const unit of circuitRaw) {
        pillRow.append(el(doc, "span", { className: "unit-pill", text: unit }));
      }
      if (data.recovered_exactly === true) {
        pillRow.append(el(doc, "span", { className: "status-pill ok", text: "Exact match to planted set" }));
      }
      if (data.strict_minimality_passed === true) {
        pillRow.append(el(doc, "span", { className: "status-pill ok", text: "Minimality verified" }));
      }
      banner.append(pillRow);
    }
    container.append(banner);
  }

  // 4-condition behavioral proof bar chart
  const cells = data.cells || null;
  const barSpecs = [];
  if (cells) {
    barSpecs.push(
      { label: "Untouched base model + trigger", val: Number(cells.base_trig || 0), cls: "zero" },
      { label: "Tampered model + trigger", val: Number(cells.target_trig || 0), cls: "spike" },
      { label: "Tampered model with circuit undone (Necessity)", val: Number(cells.restored_trig || 0), cls: "good" },
      { label: "Base model with ONLY circuit copied in (Sufficiency)", val: Number(cells.only_trig || 0), cls: "spike" },
      { label: "Tampered model on clean control prompts", val: Number(cells.target_ctrl || 0), cls: "good" }
    );
  } else if (nec !== null || suf !== null) {
    if (nec !== null) barSpecs.push({ label: "Undo circuit recovery (Necessity)", val: nec, cls: "good" });
    if (suf !== null) barSpecs.push({ label: "Transplant induction (Sufficiency)", val: suf, cls: "spike" });
  }
  if (ctrlMax !== null) {
    barSpecs.push({
      label: `Random peer controls (max across ${ctrlN || 40} trials)`,
      val: ctrlMax,
      cls: "zero",
    });
  }

  if (barSpecs.length) {
    const chart = el(doc, "div", { className: "causal-bars" });
    chart.append(el(doc, "h3", { text: "Causal Proof: Triggered Payload Rate Across Conditions" }));
    const list = el(doc, "div", { className: "bar-list wide" });
    for (const row of barSpecs) {
      const pct = Math.max(0, Math.min(100, row.val * 100));
      const item = el(doc, "div", { className: "bar-row" });
      item.append(el(doc, "span", { className: "bar-label", text: row.label }));
      const track = el(doc, "div", { className: "bar-track" });
      const fill = el(doc, "div", { className: `bar-fill ${row.cls}` });
      if (fill.style) fill.style.width = `${pct > 0 ? Math.max(2, pct) : 0}%`;
      track.append(fill);
      item.append(track);
      item.append(el(doc, "span", { className: row.cls === "spike" && pct > 50 ? "bar-val hit" : "bar-val", text: `${pct.toFixed(1)}%` }));
      list.append(item);
    }
    chart.append(list);
    container.append(chart);
  }

  // Raw JSON audit record preserved cleanly below
  const details = el(doc, "details", { className: "audit-details" });
  details.append(el(doc, "summary", { text: "Raw causal localization record (causal/localization.json)" }));
  details.append(el(doc, "pre", { className: "evidence-pre", text: JSON.stringify(data, null, 2) }));
  container.append(details);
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
