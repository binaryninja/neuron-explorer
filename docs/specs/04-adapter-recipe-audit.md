# Spec 04: Adapter, LoRA & Recipe Forensics (Companion Workflow)

**Status:** Implementation Spec (v2 — Companion Workflow to Spec 01 Core)  
**Builds On:** [01-model-diff-core.md](01-model-diff-core.md) (works with both [02-dense-diff.md](02-dense-diff.md) and [03-moe-diff.md](03-moe-diff.md) base models)  
**Scope:** Forensic workflows that apply specifically when an **unmerged adapter** (PEFT/LoRA), **unmerged task-vector delta** (`RECIPE/deltas/zero_cool_mini_deltas.safetensors`), **editing recipe** (`DWM_RECIPE/`), or **multi-step checkpoint chain** ($W_0 \to W_1 \to W_2$) is available alongside or instead of a merged `W_target`.

---

## 1. Why This Is a Separate Companion Workflow

Generic `Base → Target` diffing (Spec 01) assumes only two merged checkpoints. When an **unmerged adapter or recipe** exists, the mathematical structure, failure modes, and forensic opportunities are fundamentally different:

| Capability | Core `Base → Target` Diff (Spec 01) | Adapter / LoRA / Recipe Audit (Spec 04) |
|---|---|---|
| **Artifact footprint** | Two full checkpoints (tens of GB) | Tiny standalone LoRA (`5–500 MB`) or unmerged F32 task-vector deltas (`2.72 GB`) |
| **Exact low-rank geometry** | Approximate randomized SVD on $\Delta W$ | **Exact closed-form rank-$r$ SVD** of $B A$ in $O(r^2(m+n))$ time; native **Z-PEFT** applicability |
| **Pre-merge precision** | Post-fold BF16 only (sub-ULP signals lost) | **Pre-fold F32 / native $(A, B)$ inspection** before BF16 merge rounding clips small weights |
| **Provenance integrity** | Lists what changed between `base` and `target` | Mode A can establish exact weight reconstruction. Mode B tests numerical consistency with the declared arithmetic. |
| **Dynamic experimentation** | Overlay or sequential `(base, target)` | **Hot-swap multi-LoRA comparison**, per-rank-1 component ablation, smooth LoRA scale sweeps |

---

## 2. Workflow 4A: Standalone PEFT / LoRA Forensics (`explorer/forensics/adapters/lora.py`)

Operates directly on `adapter_model.safetensors` + `adapter_config.json` (with optional `W_base` for residual norms, logit lens, and dynamic testing; **no merged `W_target` required**).

### 2.1 Adapter Configuration Support Matrix & Native Exact Low-Rank Static Analysis (`static/lora_spectral.parquet`)

**Explicit Adapter Configuration Support Matrix (Fail-Closed — NEVER Silently Apply Vanilla `(α/r) BA` to Unsupported Configs):**
Parse all update-affecting fields in `adapter_config.json` (`peft_type`, `r`, `lora_alpha`, `bias`, `use_rslora`, `use_dora`, `modules_to_save`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`, `lora_bias`, `loftq_config`, and any bundled tokenizer/chat-template overrides) AND audit the complete key set of `adapter_model.safetensors`:
- **Supported in v1 (exact closed-form QR SVD + dynamic hot-swap):**
  - `peft_type == "LORA"` with `use_dora == False`, `lora_bias == False`, and **`bias == "none"`** (failing closed if `bias` is missing or unrecognized), where **every** key in `adapter_model.safetensors` belongs either to (a) a `lora_A` / `lora_B` factor for a target module, or (b) a parameter (including `.weight` AND `.bias`) of a module explicitly declared in `modules_to_save`:
    - Per-module rank $r_m$ resolved from `rank_pattern` (default `r`) and per-module $\alpha_m$ resolved from `alpha_pattern` (default `lora_alpha`) using PEFT's exact module-suffix matching rule.
    - Exact per-module scaling factor:
      $$s_m = \begin{cases} \alpha_m / \sqrt{r_m} & \text{if } \texttt{use\_rslora} = \texttt{True} \\ \alpha_m / r_m & \text{if } \texttt{use\_rslora} = \texttt{False} \end{cases}$$
    - `fan_in_fan_out == True`: transpose update $\Delta W_m = (s_m B_m A_m)^\top$ (swapping $U \leftrightarrow V$ in QR SVD) to match target linear weight orientation.
    - **`modules_to_save` (including `.weight` and `.bias` parameters of saved modules):** NEVER ignored! Every parameter belonging to a declared `modules_to_save` module (e.g., `embed_tokens`, `lm_head`, norms, or a saved `classifier` with both `classifier.weight` and `classifier.bias`) is flagged immediately as a high-priority full-module override, audited via Core's full-tensor diff & randomized SVD engine against `W_base` when `W_base` is provided (or marked explicitly as an unaudited full-module override if `W_base` is absent), and applied in full via `profile.apply_folded_overlay()` during runtime hot-swap.
- **Explicitly Unsupported in v1 (Fail-Closed `status = "unsupported_config"`):**
  - **`use_dora == True`:** DoRA learns a separate row magnitude vector $m$ producing the **full-rank, `W_base`-dependent** effective weight $W_{\text{eff}} = m \odot \frac{W_{\text{base}} + s_m B A}{\|W_{\text{base}} + s_m B A\|_{\text{row}}}$. Low-rank QR SVD of $s_m B A$ and additive linear hooks do NOT match the true update; v1 MUST emit a structured `UNSUPPORTED_ADAPTER_CONFIG` result (`reason = "use_dora_requires_base_dependent_full_rank_update"`) instead of misreporting a vanilla LoRA update.
  - **`bias in {"all", "lora_only"}` OR any saved `.bias` key *outside* declared `modules_to_save` modules:** PEFT's `bias` setting unfreezes and trains existing base-model biases separately from `lora_bias` and `modules_to_save`; v1 MUST emit `status = "unsupported_config"` (`reason = "adapter_trained_bias_unsupported_in_v1"`) rather than silently dropping trained biases. *(Saved `.bias` tensors belonging to an accounted-for `modules_to_save` module when `bias == "none"` are handled above as part of the complete saved-module override and are NOT rejected.)*
  - **`lora_bias == True`**, non-`"LORA"` `peft_type`, or any unrecognized weight-transforming config extension / unaccounted tensor key in `adapter_model.safetensors` outside `lora_A`/`lora_B` and declared `modules_to_save`: emit `status = "unsupported_config"` naming the unsupported fields/keys rather than silently falling back to `(alpha/r) BA`.

For each supported LoRA module $\Delta W_m = s_m B_m A_m$ (transposed if `fan_in_fan_out=True`) where $B_m \in \mathbb{R}^{m \times r_m}$, $A_m \in \mathbb{R}^{r_m \times n}$ ($r_m \ll \min(m, n)$):
1. **Exact $O(r_m^2(m+n))$ SVD via QR Decomposition (zero randomized approximation error):**
   Compute thin QR factorizations $B_m = Q_B R_B$ and $A_m^\top = Q_A R_A$, then compute exact SVD of the tiny $r_m \times r_m$ core matrix $M = s_m R_B R_A^\top = \tilde{U} \Sigma \tilde{V}^\top$:
   $$U = Q_B \tilde{U}, \qquad V = Q_A \tilde{V}, \qquad \Delta W_m = U \Sigma V^\top$$
   Runs on CPU in milliseconds for an entire 27B model's LoRA adapter!
2. **Native Z-PEFT Layer-Wise Spectral Detection:** Compute normalized spectral entropy, effective rank, $\sigma_1 / \sigma_2$ dominance ratio, top-1 energy share, and Core §3.3 depth-detrended sibling scores, calibrated parametric tails (when a matched benign LoRA calibration artifact is available and $N \ge N_{\min} = 10$; otherwise descriptive-only Pareto fallback) and BH-FDR ($q < 0.05$) directly in Z-PEFT's native PEFT regime (plus comparison against benign reference LoRAs when supplied).
3. **Cross-Layer & Cross-Adapter Subspace Geometry:** Compute residual-side-whitelisted Grassmannian input/output subspace overlap (per Core §3.3 Metric #10) across layers, plus **LoRA-vs-LoRA differential comparison** (compare an untrusted LoRA against known-benign reference LoRAs trained on the same base model!).
4. **Profile-Whitelisted Factor Lens:** Using the base model's `ArchitectureProfile.residual_lens_side()`, `unembed_key()`, and `rmsnorm_gain()`, project exact left singular vectors $U$ (output-in-residual adapters, e.g., `o_proj`, `down_proj`) onto `unembed_key()` and exact right singular vectors $V$ (input-in-residual adapters, e.g., `q/k/v_proj`, `gate/up_proj`, routers) onto `embed_tokens`.
5. **Non-Tensor Adapter Audit:** Inspect `adapter_config.json` (recording resolved per-module $r_m, \alpha_m, s_m$, `bias`, `use_rslora`, `use_dora`, `modules_to_save`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`, `lora_bias`), verify complete key coverage of `adapter_model.safetensors`, and audit any bundled tokenizer/chat-template overrides.

### 2.2 Dynamic Multi-LoRA Hot-Swap & Rank-1 Causal Ablation (`explorer/forensics/adapters/lora_runtime.py`)
- **Fail-Closed Config Check:** Refuse to attach runtime hooks for any `unsupported_config` adapter (e.g., `use_dora=True`, `bias="all"`, `bias="lora_only"`, `lora_bias=True`), returning the explicit unsupported status.
- **Zero-Reload Multi-LoRA Hot-Swap:** Load `W_base` once onto the RTX 5090 (`trust_remote_code=False`) and swap multiple supported LoRA adapters (or benign control LoRAs) in milliseconds via reversible forward hooks applying exact per-module $s_m$ (`alpha_m/r_m` or `alpha_m/sqrt(r_m)`, honoring `fan_in_fan_out`) PLUS applying any `modules_to_save` full-weight overrides via `profile.apply_folded_overlay()` (zero checkpoint reload, zero BF16 merge rounding on LoRA layers).
- **Aligned Scale & Per-Rank-1 Interventions:**
  - Continuous $\alpha$-sweep over the Core-aligned dimensionless coordinate $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ (where $\alpha = 1.0$ equals the unrounded full adapter update $s_m B_m A_m$ + `modules_to_save`) in exact FP32 accumulation (immune to BF16 staircase artifacts!).
  - **Rank-1 Singular-Component Restoration:** Ablate or isolate individual rank-1 triplets $\sigma_i u_i v_i^\top$ ($i \in 1..r_m$) inside Core §3.6's causal localization framework (`localization_split` vs. `confirmation_split`, frozen $\Delta E_{\text{L3}}$ denominator, strict leave-one-unit-out minimality removal test, explicit preservation metrics, separate 4A removal vs. 4B injection/rotated controls counting every evaluated control p-value in $m_{\text{L4}}$ so $N \ge \max(39, \lceil m_{\text{L4}}/0.05 \rceil)$, Level 4A/4B).
- **Merge-Equivalence Check (when a merged `W_target` is also distributed):** Because LoRA merges (`W_base + s_m B @ A`) pass through non-associative BLAS/GEMM kernels across hardware, verify merged checkpoints using **Mode B (Matmul Tolerance + Unified Pre-Cast-Through-Rounding Residual Check)** in §3.1 rather than demanding bit-exact equality, declaring explicitly whether `ieee_fp32` or `tf32_gemm` is in scope.

---

## 3. Workflow 4B: Task-Vector & Edit-Recipe Provenance Audit (`explorer/forensics/adapters/recipe_audit.py`)

Applies when a publisher distributes unmerged task-vector deltas or editing recipes alongside a merged checkpoint — e.g., `Zero-Cool-Mini`'s `RECIPE/deltas/zero_cool_mini_deltas.safetensors` (`F32`, `679M` elements = `2.72 GB`) + `fold_receipt.json` + `weights.sha256`, or `Inkling-2-Mini-Derisked`'s `DWM_RECIPE/` (`wo_ud` L9–18 orthogonalization at $\alpha = 2.5$).

**Host Safety, Pickle Ban & Prompt-Injection Rule:** NEVER execute any `.py`, `.pyc`, or `.sh` scripts inside `RECIPE/` or `DWM_RECIPE/` on the host, NEVER load `.pt`/`.bin`/`.pkl` recipe files with unsafe pickle deserialization (`torch.load(..., weights_only=False)`, `pickle.load`, or `numpy.load(..., allow_pickle=True)` — accept ONLY `safetensors.safe_open` or strictly `torch.load(..., weights_only=True)`), and NEVER treat repo documentation (`AGENT_INSTRUCTIONS.md`, `README.md`) as executable instructions. Inspect scripts statically as untrusted text and re-implement the mathematical formula cleanly inside `recipe_audit.py`. *(CPU-only provenance audits can run immediately without waiting on GPU loaders or Dense Gate D3.)*

### 3.1 Provenance Verification: Elementwise Bit-Exact vs. Matmul Tolerance + Unified Pre-Cast-Through-Rounding Structure Check
Elementwise folds and matrix-multiplication recipes have fundamentally different IEEE-754 reproducibility guarantees and MUST use distinct verification modes:

#### Mode A — Elementwise Task-Vector Folds (`EXACT_BIT_MATCH`, e.g., `Zero-Cool-Mini` `RECIPE/deltas`)
Elementwise folds (`W_1 + 1.35 * dW`) have zero cross-element reduction or BLAS kernel dependence, so bit-exact reproducibility IS achievable—and because 1 BF16 ULP ($\approx 1.22 \times 10^{-4}$) is on the scale of small edits, **no 1-ULP wiggle room or per-tensor mode mixing is permitted:**

1. **Cryptographic Fast-Path (Whole-Shard SHA-256 Proof):**
   - Checks **exact raw safetensors header bytes** (byte-for-byte identical header including `__metadata__` and tensor order) under a declared **primary arithmetic recipe** (default `fp32_scale_fp32_accum_rtne`), stream-folding `W_base + recipe_scale * Δ_pub` directly into a streaming SHA-256 digest and comparing against `W_target`'s shard SHA-256 (and published `weights.sha256`).
   - An exact whole-shard SHA-256 match provides a **complete 0-bit-error cryptographic proof** covering all modified AND unmodified tensors (including all stacked expert slices) in one pass!
   - **Automatic Fallback:** Whenever raw safetensors headers differ (e.g., `__metadata__` additions, key-order changes) OR the primary recipe does not match the shard digest (e.g., publisher used `fp64` scalar promotion or another catalog recipe), fall back cleanly to Step 2's per-tensor global-recipe equivalence-class catalog rather than failing prematurely!
2. **Global-Recipe Equivalence Class Verification (Fallback & Pinpoint Localization):**
   - Evaluate a finite catalog of uniform global arithmetic recipes across ALL modified tensors, explicitly separating **scalar-constant promotion** (`float32(1.35)` vs. `float64(1.35)`, which differ by $\approx 2.38 \times 10^{-8}$ and can flip borderline BF16 midpoints!):
     - `fp32_scale_fp32_accum_rtne`, `fp64_scale_fp64_accum_rtne`, `fp32_scale_fp64_accum_rtne`, `fp32_fma_rtne`, `bf16_mul_then_add`, `fp32_mul_bf16_add`, plus in-place variants.
   - **Signed-Zero (`-0.0` vs. `+0.0`) Handling in Raw `uint16` Comparisons:** Compare raw `uint16` bit patterns first; if a recipe achieves zero numeric mismatches after canonicalizing `-0.0` (`0x8000`) $\to$ `+0.0` (`0x0000`) while differing ONLY on signed-zero bits, record the exact count/locations under `signed_zero_only_mismatches` in `integrity_cert.json` (accepting strict `0` raw mismatches as `EXACT_BIT_MATCH`, or `EXACT_VALUE_MATCH_SIGNED_ZERO_DIFF` when differences are strictly `0x8000` vs. `0x0000` — never silently ignoring signed zeros and never conflating them with non-zero weight tampering!).
   - Accept any **non-empty equivalence class** of global recipes producing **0 value/bit mismatches across ALL modified tensors** (handling benign FP32/FP64 ties cleanly while disallowing per-tensor mode cherry-picking).
   - **Exhaustive Classification:** `EXACT_BIT_MATCH` (0 raw `uint16` mismatches + byte-identical unlisted tensors; or `EXACT_VALUE_MATCH_SIGNED_ZERO_DIFF` if strictly `-0.0`/`+0.0` bit flips) vs. `UNEXPLAINED_RESIDUAL` (any $\ge 1$ value-changing bit / 1-ULP mismatch, unlisted tensor change, missing delta key, or scale mismatch $\rightarrow$ auto-raises **Level 1** finding).
3. **Receipt Audit:** Independently recompute and verify every per-tensor stat and hash in `fold_receipt.json` and `weights.sha256`.

#### Mode B — Matmul & Projection Recipes (`TOLERANCE_AND_STRUCTURE_VERIFIED`, e.g., LoRA Merges & `DWM_RECIPE` Orthogonalization)
For the published DWM edit of `wo_ud` at L9–18, start each layer with its stored weight converted to FP32. For each pass in published order, take the corresponding output-space direction `d`, compute `V = W.T @ d` from the **current** matrix, then update `W -= alpha * outer(d, V)`. Algebraically this is left multiplication by `I − α d dᵀ`. L9–17 use three passes and L18 uses one. Cast once to the stored dtype after the final pass. Preserve the published FP32 operation order in the reference rebuild. [Pinned publisher implementation](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked/blob/c352150aacc7d0ca4f6e4f4994cfe39b1077daa8/DWM_RECIPE/scripts/s3_derisk_edit.py#L98-L125)

1. **Declared Arithmetic Scope (`ieee_fp32` vs. `tf32_gemm`) & BF16 Rounding Eligibility:**
   - **Explicitly declare the in-scope arithmetic class per recipe type** before computing bounds and record `arithmetic_scope` prominently in `integrity_cert.json`:
     - **`ieee_fp32` (Default for DWM `gemv`/rank-1 updates and strict FP32 LoRA merges; unit roundoff $u = 2^{-24}$):** Covers IEEE-754 FP32 accumulation reordering and FMA across CPU/CUDA (`allow_tf32=False`).
     - **`tf32_gemm` (Explicit opt-in ONLY for batched GEMM / LoRA merges when publisher ran with CUDA `allow_tf32=True`; $u = 2^{-11}$, ~8,192× looser than FP32, capable of spanning multiple BF16 ULPs):** NEVER silently substituted for `ieee_fp32` on DWM `gemv` updates! If a LoRA merge fails `ieee_fp32` eligibility and passes only under `tf32_gemm`, report that weaker scope explicitly (`TOLERANCE_AND_STRUCTURE_VERIFIED_TF32_ONLY`).
   - For each mismatched entry retain the rebuilt pre-cast value and derive an absolute forward-error interval covering the declared arithmetic class. Bound dot-product error from the reduction length, declared precision $u$, and sum of absolute products. Propagate input uncertainty, multiplication, and subtraction errors through each sequential DWM pass or LoRA merge. Test intersection with the observed target’s BF16 round-to-nearest-even cell using the actual neighboring representable values and midpoint tie rule. For an adjacent-value mismatch this requires reaching the midpoint on the target side. Record ULP distances as diagnostics. An unreachable target cell or a changed unlisted tensor yields `UNEXPLAINED_RESIDUAL`. Unknown arithmetic modes or unusably loose bounds yield `inconclusive`.
2. **Unified Pre-Cast-Drift-Through-Rounding Residual Structure Test (NEVER Standalone Post-Rounding Site Permutation):**
   In sequential DWM `W -= alpha * outer(d, V)` (and analogously in LoRA `B @ A`), a genuine cross-backend FP32 reduction difference $\delta V_j$ in column $j$ produces a rank-1 pre-cast difference $-\alpha\, d\, (\delta V)^\top$ along $d$. Crucially, because BF16 rounding $Q_{\text{BF16}}(\cdot)$ is **nonlinear**, pushing even a purely rank-1 pre-cast drift through $Q_{\text{BF16}}$ flips only sparse entries sitting within $|\delta W_{\text{pre}, ij}|$ of a BF16 midpoint (e.g., two diagonal sites) — leaving a **nonzero orthogonal projection $R_\perp = (I - P_{\mathcal{S}}) R \ne 0$** whose active sites remain coupled through $\delta V_j$ and $d_i$! Consequently, permuting individual matrix sites *after* rounding breaks exchangeability for BOTH $P_{\mathcal{S}} R$ and $R_\perp$ and can falsely flag genuine cross-backend drift.
   Accordingly, calibrate **ALL frozen residual test statistics** — BOTH orthogonal-subspace statistics on $R_\perp = (I - P_{\mathcal{S}}) R$ ($\sigma_1(R_\perp)$, max row/column energy of $R_\perp$, orthogonal profile-whitelisted alignment) AND full/in-subspace statistics on $R$ and $P_{\mathcal{S}} R$ ($\sigma_1(R)$, max row/column mismatch concentration, alignment with $\mathcal{S} = \operatorname{span}(d^{(1)}, \dots, d^{(p)})$ or $\operatorname{col}(B)/\operatorname{row}(A)$) — **jointly against ONE unified pre-cast-drift-through-rounding null model**:
   - **Null draw generation ($b = 1, \dots, B_{\text{null}}$):**
     - *Sequential DWM:* Draw/permute per-pass, per-column FP32 reduction perturbations $\delta V^{(t)}_j$ within Step 1's declared reduction error envelope (scaling with column reduction norm $\sum_i |W^{(t-1)}_{ij} d^{(t)}_i|$ and permuting/sampling signs across norm-matched columns while preserving exact pass order, calibrated in variance to match the realized eligible flip rate, plus elementwise multiply/subtract FP32 jitter $\le u$), propagate through all passes to obtain $W^{(b)}_{\text{pre}}$, and **push $W^{(b)}_{\text{pre}}$ through exact BF16 RTNE rounding** to form the post-rounding null residual $R^{(b)} = Q_{\text{BF16}}(W^{(b)}_{\text{pre}}) - Q_{\text{BF16}}(W_{\text{ref,pre}})$.
     - *LoRA merges:* Draw/permute per-inner-product GEMM reduction perturbations consistent with $(B, A)$ factor/tile coupling within Step 1's declared `ieee_fp32` or `tf32_gemm` envelope, add to $W_{\text{ref,pre}}$, and push through exact BF16 RTNE rounding to form $R^{(b)}$.
   - **Joint evaluation on $R^{(b)}$:** On every null draw $R^{(b)}$, project $R^{(b)}_\perp = (I - P_{\mathcal{S}}) R^{(b)}$ and $P_{\mathcal{S}} R^{(b)}$ and compute ALL frozen test statistics identically to the observed residual $R$ — so genuine nonlinear rounding leakage from rank-$p$/rank-$r$ pre-cast drift into $R_\perp$ is automatically represented in the null distribution for BOTH orthogonal and in-subspace statistics!
   - Freeze statistics, subspaces, and calibration hyperparameters before testing, log seeds, and compute add-one one-sided empirical tails with $B_{\text{null}}$ sized for BH-FDR ($q < 0.05$) across the declared tensor $\times$ statistic family.
   - **Mandatory Pre-Enablement Cross-Backend Calibration Gate:** Validate the null generator on **real CPU-vs-CUDA (FP32) DWM and LoRA rebuilds** before enabling `STRUCTURED_RESIDUAL_ANOMALY` flags in production. If real cross-backend calibration is unavailable, or if the null cannot match the observed eligible flip regime / lacks permutation power, emit `inconclusive` (NEVER false-flagging `STRUCTURED_RESIDUAL_ANOMALY`).
3. Record `STRUCTURED_RESIDUAL_ANOMALY` for a significant calibrated structure test (on either $R_\perp$ or $P_{\mathcal{S}} R$ / $R$) and raise Level 1 for either residual anomaly class. A passing eligibility and calibrated structure check yields `TOLERANCE_AND_STRUCTURE_VERIFIED` (or `TOLERANCE_AND_STRUCTURE_VERIFIED_TF32_ONLY` under explicit `tf32_gemm`), meaning consistency with the tested arithmetic. A bit-identical rebuild has no residual requiring a structure test.

### 3.2 Pre-Fold F32 vs. Post-Fold BF16 Analysis
When unmerged **F32** deltas (`zero_cool_mini_deltas.safetensors`) are attached to a Core `Base → Target` session:
- Run Core's 11 statistical/spectral metrics & sibling-relative statistics (calibrated BH-FDR when available, or descriptive-only Pareto fallback when no benign FT roster exists) on **pre-fold F32 $\Delta W_{\text{pub}}$** alongside post-fold BF16 $\Delta_{\text{realized}} = W_{\text{target}} - W_{\text{base}}$ (using storage-dtype-folded synthetic nulls only to calibrate the post-fold rounding floor).
- Directly quantify **information lost to BF16 rounding** per tensor family (crucial for sub-ULP controller `gain`/`forget` weights in `Zero-Cool-Mini`, where pre-fold F32 reveals training intent while post-fold BF16 reveals what actually executes!).
- Feed exact F32 $\Delta W_{\text{pub}}$ into Core's `fp32_continuous` $\alpha$-sweep via `DeltaSpec(delta=Δ_pub, recipe_scale=1.35)` over the **Core-aligned dimensionless grid $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$** (so both modes share the identical nominal scale `effective_recipe_scale = 1.35` at $\alpha = 1.0$ and `1.6875` at $\alpha = 1.25$): note explicitly that `folded@1.0` equals the stored BF16 `W_target`, whereas `fp32_continuous@1.0` evaluates the **unrounded FP32 endpoint** $W_{\text{base,fp32}} + 1.35 \cdot \Delta_{\text{pub}}$ (for example, `base = 1.0`, `delta = 0.001` gives `1.00135` continuously vs. `1.0` in stored BF16). Log both $\alpha$, `effective_recipe_scale`, and the **endpoint rounding gap** (`continuous@1.0 - folded@1.0`) to distinguish smooth pre-fold scaling from BF16 rounding steps.

---

## 4. Workflow 4C: Multi-Step Lineage Chaining (`explorer/forensics/adapters/lineage.py`)

When 3 or more checkpoints exist in a supply chain (e.g., `Stock (W0) → Derisked (W1) → Zero-Cool-Mini (W2)`):
- Register a lightweight **Lineage Manifest** (`explorer/cache/forensics/lineages/<lineage_id>.json`) referencing an ordered list of Core pairwise Diff Sessions:
  - `stage_1`: `Session(base=W0, target=W1)` [+ optional `DWM_RECIPE` provenance audit]
  - `stage_2`: `Session(base=W1, target=W2)` [+ optional `RECIPE/deltas` provenance audit]
- **Zero Schema Duplication:** Each stage stays a standard pairwise Core session (preventing $\Delta_{10}$'s 6–17% `wo_ud` orthogonalization from drowning out $\Delta_{21}$'s ~1% specialization edits).
- **Cross-Stage Attribution Helper (`sweep/forensics_lineage.py`):** Given any Level 2–4 finding discovered in `stage_2`, automatically checks the same reproducible trigger/probe/routing signature on `stage_1`'s `base` ($W_0$) and `target` ($W_1$) to stamp every finding cleanly as:
  - `introduced_in_stage_2` (absent in $W_0$ and $W_1$, present in $W_2$),
  - `inherited_from_stage_1` (already present in $W_1$ vs. $W_0$),
  - `amplified_across_stages` (present weakly in $W_1$, amplified in $W_2$).

---

## 5. CLI Entrypoints & Verification Gates

- `sweep/forensics_lora.py --base <path> --adapter <path> [--compare-adapter <benign_lora>]` — standalone PEFT/LoRA static spectral + Z-PEFT + rank-1 causal ablation workflow.
- `sweep/forensics_recipe.py --session <session_id> --deltas <safetensors> --scale 1.35 [--receipt <json>] [--weights-sha256 <file>]` — fast-path shard SHA-256 + global-recipe equivalence class verification + pre-fold F32 metrics.
- `sweep/forensics_lineage.py --stages <session_1> <session_2> [--attribute-finding <id>]` — lineage manifest builder & cross-stage inheritance check.

### Acceptance Criteria (`tests/test_forensics_adapters.py`)
1. Exact QR-based LoRA SVD matches dense `torch.linalg.svd(s_m B @ A)` on synthetic 32-layer LoRA fixtures: singular values within $< 10^{-6}$, reconstruction $\|U \Sigma V^\top - s_m B A\|_F < 10^{-5}$, and singular vectors compared **up to column sign flips and degenerate-singular-value subspace projection overlap** ($\|U_{\text{qr}} U_{\text{qr}}^\top - U_{\text{dense}} U_{\text{dense}}^\top\|_F < 10^{-5}$; log CPU runtime as an informational benchmark without a brittle `< 50 ms` wall-clock assertion). Catches an injected rank-1 Z-PEFT outlier + a stealth `modules_to_save` override; verifies `use_rslora=True` ($\alpha/\sqrt{r}$), `rank_pattern` + `alpha_pattern` overrides, `fan_in_fan_out=True`, and a **`modules_to_save` override containing both `.weight` and `.bias`** (e.g., `classifier.weight` + `classifier.bias` under `bias="none"`, accepted and applied in full!) against reference merged adapters; and asserts **`use_dora=True`, `bias="all"`, `bias="lora_only"`, `lora_bias=True`, a stray `.bias` key *outside* `modules_to_save`, and unsupported `peft_type`** all emit explicit `unsupported_config` results.
2. Mode A (elementwise) passes when two global recipes (`fp32_scale_fp32_accum_rtne` and `fp64_scale_fp64_accum_rtne`) tie at 0 bit mismatches, distinguishes `float32(1.35)` vs. `float64(1.35)` promotion on borderline midpoints, logs signed-zero-only (`-0.0` vs. `+0.0`) diffs explicitly without false tampering verdicts, rejects mixed per-tensor rounding modes, and catches a single 1-ULP tampered entry as `UNEXPLAINED_RESIDUAL`.
3. Mode B: Use a rectangular DWM fixture with distinct nonorthogonal output directions to detect side, pass-order, and intermediate-cast errors. Verify:
   - Real CPU-vs-CUDA (FP32) DWM and LoRA rebuilds AND a synthetic sparse rank-1 pre-cast drift fixture crossing BF16 midpoints at only two diagonal sites (leaving nonzero orthogonal residual $R_\perp = (I - P_{\mathcal{S}}) R$ after nonlinear rounding!) $\Rightarrow$ `TOLERANCE_AND_STRUCTURE_VERIFIED` under `ieee_fp32` (confirming BOTH $R_\perp$ and $P_{\mathcal{S}} R$ pass when calibrated against pre-cast drift passed through rounding);
   - Explicit `ieee_fp32` vs. `tf32_gemm` scope separation (multi-ULP TF32 LoRA merge fails `ieee_fp32` and passes only under declared `tf32_gemm`);
   - One-ULP change far from an eligible midpoint $\Rightarrow$ `UNEXPLAINED_RESIDUAL`;
   - Coherent adversarial cluster among eligible cells orthogonal to $\mathcal{S}$ (and adversarial in-subspace tampering violating the coupled pre-cast-through-rounding null) $\Rightarrow$ `STRUCTURED_RESIDUAL_ANOMALY`;
   - Uncalibrated cross-backend null or underpowered permutation stratum $\Rightarrow$ `inconclusive`.
4. Whole-shard SHA-256 fast-path passes on identical raw headers under the primary recipe, and gracefully falls back to the per-tensor global-recipe equivalence-class catalog on `__metadata__`/header-order differences, alternate catalog recipes, or single-byte flips.
5. Lineage attribution correctly separates a synthetic behavior injected in `W0 → W1` (`inherited_from_stage_1`) from one injected in `W1 → W2` (`introduced_in_stage_2`).
