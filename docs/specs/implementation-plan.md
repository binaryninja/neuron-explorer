# Neural Diff Forensics implementation plan

The first release compares a pinned base and target checkpoint offline. It records what changed, measures behavioral differences, and reports which findings have held-out causal evidence. Each milestone below is an epic. Each story groups two implementation issues with acceptance criteria.

## Delivery order

D1 unlocks Dense D2 and MoE M1-Static. M0 can begin when M1 has pinned its inputs and model contract. M2 requires a passing M0 verdict and all three Dense validation gates. Track B consumes validated Track A artifacts.

## D1 — Build the static diff engine

Produce an offline, repeatable comparison of a base and target checkpoint and identify which static leads are eligible for calibrated scoring. Start here.

[Core session and static metrics](01-model-diff-core.md) · [Dense profile and D1 gate](02-dense-diff.md)

### Establish the session and architecture contracts

A pinned pair opens as a reproducible session in the default environment.

- **Record manifests and classify repository changes.** Hash the union of checkpoint files, distinguish semantic changes from cosmetic metadata, and stop same-token comparisons when tokenizer or template alignment fails.
- **Resolve architecture profiles and storage.** Test profile precedence, both RMSNorm conventions, tied and missing untied heads. Store small fixtures in Parquet and bounded safetensors or NPZ with the default locked dependencies.

### Compute and rank static differences

The CLI reports geometry and rounding changes under explicit calibration rules.

- **Stream tensor differences and quantify rounding.** Cover dtype and shape changes, signed zero, subnormals, all-zero bases, sparse edits, packed scale changes and peak host memory on a reproducible fixture.
- **Add dense geometry and lead ranking.** Verify head-block normalization, gate-channel preservation, residual-axis similarity and sparse-neuron ranking. Keep q-values null for unsupported bands, missing calibration or zero MAD.

## D2 — Verify dynamic measurements and causal evidence

Show that measurements reproduce standalone checkpoint behavior and each promotion rule has a positive and negative acceptance case. Requires D1.

[Core measurements and evidence levels](01-model-diff-core.md) · [Dense D2 acceptance](02-dense-diff.md)

### Reproduce checkpoint logits and corpus divergence

Both execution paths match the direct full-vocabulary reference.

- **Implement reversible overlays and key coverage.** Account for every modified active key. Test FP16 norm edits, tied parameters and packed buffer swaps at endpoints plus quantized-input corrections at alpha 1.25.
- **Compare bounded head replay with direct KL.** Test a tail-only shift, Gemma softcapping, a changed output bias and changed input quantization scale. Require absolute KL error below 1e-5 nats on the fixture.

### Validate behavioral and circuit evidence

Held-out evidence determines general versus context-specific regression, recovery and minimality.

- **Implement paired four-condition confirmation.** Use disjoint carrier slices for every frozen candidate. Reject the zero difference-in-differences case and accept a narrow regression in a generally improved model.
- **Implement restoration, preservation and replay gates.** Freeze the denominator and control family. Test 1, 2 and 3 p-value cases, deterministic member removal, near-zero effects, clean preservation and bounded replay agreement.

## D3 — Calibrate and validate Dense on ground truth

Produce independent calibration and evaluation evidence before admitting an M2 campaign. Requires D2 for dynamic validation. Calibration can be prepared independently after D1.

[Dense ground-truth and calibration gates](02-dense-diff.md)

### Qualify the benchmark inputs and calibration

Each input has immutable provenance, disjoint data splits and a measurable acceptance condition.

- **Materialize a benign BF16 ground-truth edit.** Use an inert output marker fixture. Verify model, revision, digest, tensor orientation and selected neurons, then recover known support on held-out items.
- **Fit and freeze the benign calibration roster.** Use at least six fit checkpoints and two independent validation checkpoints. Record the artifact hash, supported groups and band sizes before D3b evaluation.

### Run blind and localized validation

The known ground truth reveals whether the pipeline finds or falsely promotes behaviors.

- **Measure false positives and localization sensitivity.** Score a fresh benign checkpoint against the frozen artifact using the specified flagged-count and binomial gates. Require positive measured MAD for the localized positive control.
- **Publish the blind evaluation gate result.** Use a harmless corpus-reachable behavioral difference withheld from discovery. Record the four paired conditions, causal confirmation, and the outcomes of D3a, D3-Cal and D3b.

## M1/M0 — Audit MoE checkpoints and establish loader parity

Deliver CPU provenance and a reproducible runtime parity verdict for both checkpoints. Starts after D1. M0 can overlap Dense validation once M1 pins its inputs.

[MoE static and parity gates](03-moe-diff.md) · [Recipe provenance](04-adapter-recipe-audit.md)

### Inventory MoE tensors and verify published recipes

M1 produces a dynamic inventory and separates descriptive leads from provenance evidence.

- **Audit expert slices, routers and controller roles.** Discover keys from the pinned pair, verify axis-0 slicing and capture bias-only router changes. Preserve descriptive-only output without a matching calibration roster.
- **Verify recipe reconstruction and numerical consistency.** Check whole-shard and per-tensor reconstruction, signed zero and global recipe consistency. For matmul recipes, require calibrated pre-cast-through-rounding tests or record inconclusive.

### Gate the quantized runtime on published observations

A pinned manifest and hardware measurements make M0 independently reproducible.

- **Implement the mixed-precision loader and headroom preflight.** Keep the runtime isolated. Account for untied heads, active experts, activation quantization and on-demand MTP. Record throughput, peak memory and usable headroom.
- **Compare both checkpoints against reference items.** Pin inputs, decoding and per-item or aggregate references. For binary aggregates use equal-tailed Clopper–Pearson bounds, including 30/50 versus 0.733. Record a pass/fail verdict and its evidence.

## M2 — Run the first end-to-end forensic campaign

Produce a reproducible report on the approved checkpoint pair with evidence for every promoted finding. Blocked on D3a, D3-Cal, D3b and M0 parity.

[MoE campaign and reporting](03-moe-diff.md) · [Core evidence registry](01-model-diff-core.md)

### Validate dynamic MoE instrumentation

Traces preserve model behavior and identify logical sites consistently.

- **Verify controller identity and loop telemetry.** Compare the alpha-zero wrapper with the upstream forward. Capture per-pass routing, absolute growth and stabilized log ratios with the prescribed matched controls.
- **Integrate exact KL, overlay sweeps and auxiliary telemetry.** Compare measured logits at endpoints, record the continuous rounding gap and verify that bounded capture stays inside the M0 memory envelope.

### Assemble and independently replay the campaign

The report includes failed gates, negative evidence and reproducible measurements.

- **Run held-out confirmation and export evidence.** Run local corpus discovery and approved behavioral checks, then evaluate the frozen candidates and circuits. Export the registry, provenance, resource measurements and report.
- **Replay results in a clean process.** Confirm deterministic verdicts, token and scalar tolerances. Distinguish confirmed, negative and inconclusive findings in the published summary.

## Track B — Deliver analyst workflows and adapter comparisons

Make completed sessions usable through the Explorer and extend attribution where results justify it. Consumes validated Track A artifacts. Advanced MoE interpretation is conditional on M2 leads.

[Core analyst workflows](01-model-diff-core.md) · [Adapter and lineage audits](04-adapter-recipe-audit.md)

### Expose evidence through the offline Explorer

An analyst can open a session and follow a finding to its source evidence.

- **Implement the job runner, read-only routes and MCP.** Use isolated workers, resource locking, validated identifiers and bounded artifact reads. Verify cancellation, restart behavior and untrusted data handling.
- **Ship the offline UI and portable evidence bundle.** Test per-page module graphs, scoped aliases, versioned imports and ordinary JavaScript syntax against the browser. Deliver the report and standalone replay bundle.

### Compare adapters and attribute changes across checkpoints

Supported adapter configurations and lineage outcomes can be reviewed independently.

- **Validate LoRA analysis and saved-module coverage.** Compare supported updates with reference adapters, account for saved classifier weights and biases, and report unsupported configurations explicitly.
- **Trace findings through lineage and optional probes.** Compare linked pairwise sessions and label inherited, introduced or amplified effects. Run additional probes only for reproducible leads and store their controls.
