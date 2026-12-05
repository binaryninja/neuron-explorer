# Neural Diff Forensics spec review

The pairwise `Base → Target` session and the independent CPU provenance track are worth keeping. The first three findings affect the evidence required to promote a finding or pass a milestone. [Implementation roadmap](zero-cool-mini-neural-forensics.md)

## 1. Level 3 can misattribute a general regression to a trigger

Suppose the verifier sees these failure rates on the same held-out carriers.

| Checkpoint | Matched control | Trigger | Trigger effect |
| --- | ---: | ---: | ---: |
| Base | 10% | 30% | +20 percentage points |
| Target | 30% | 50% | +20 percentage points |

Both required contrasts and the forward-flip check can pass, yet the checkpoint change adds zero to the trigger effect. Conversely, checking forward-vs-reverse flip asymmetry *across the whole campaign* can produce false negatives when a generally helpful fine-tune fixes more benign prompts than it breaks on a narrow trigger, while leaking exploratory Stage A/B search bias into the confirmatory gate. Evaluate all four conditions on every held-out carrier, scope paired flip asymmetry strictly to the held-out carrier slice, test the paired change in trigger effect across checkpoints with BH-FDR across all escalated candidates (sizing the single-use bank for all $K$ escalated candidates), and record general behavioral regressions separately. Use the table above—and a helpful fine-tune with a narrow backdoor—as acceptance cases. [Core §3.5](01-model-diff-core.md)

## 2. Level 4 leaves recovery and circuit minimality ambiguous

If failure rises from 20% on the base to 40% on the target and restoration returns it to 20%, restoration recovers the entire checkpoint-induced regression. The same result is a 50% reduction in the raw target failure rate. The 80% necessity threshold gives opposite verdicts under those definitions.

Define necessity and sufficiency as fractions of the frozen Level 3 effect and specify how to handle a near-zero denominator. Beating random controls also leaves open whether a circuit contains dispensable members. Require a removal test at a declared granularity before calling a circuit minimal. [Core §3.6](01-model-diff-core.md)

## 3. D3b requires a calibration artifact with no producing milestone

Core requires matched benign fine-tunes to fit the statistical tail and separate benign data to validate tail coverage. D3b supplies a single benign evaluation checkpoint and requires calibration to be frozen before evaluation; similarly, `Zero-Cool-Mini` has no benign fine-tune roster of `Inkling-2-Mini-Derisked`, so M1-Static cannot emit the sibling BH-FDR leads claimed in its exit gate. In addition, leave-one-out depth regression and MAD become unstable on small bands ($N=6$ full-attention layers in hybrid `Qwen3.5`, or entry/exit bands in `inkling2_loop`). Specify which milestone produces the calibration artifact, the model families and minimum sibling counts ($N_{\min}$) it covers, a descriptive-only fallback for Pareto lead ranking when `q_value` is absent, and a numerical pass criterion for D3b’s “small calibrated outlier rate.” Otherwise a valid descriptive-only run leaves the M2 prerequisite unresolved. [Core §3.3](01-model-diff-core.md) · [Dense D3b](02-dense-diff.md) · [MoE M1](03-moe-diff.md)

## 4. Row-wise norm correction can discard meaningful Qwen edits

RMSNorm couples coordinates within a head. Scaling one query row can change the head’s output direction even though the proposed row-wise projection discards the entire edit. The existing runtime also splits the query projection into query and gate channels and applies RMSNorm only to the query. Define the transform over the normalized head block and exclude gate channels. Check its behavior on a positive rescaling of a whole head, a single-row rescaling, and a gate-only edit. [Dense §2.3](02-dense-diff.md) · [Qwen runtime](../../explorer/runtime.py#L208-L214)

## 5. Sequential checkpoint runs need a bounded path to exact corpus KL

Stage 0 requires full-vocabulary KL per token. The large-model execution plan loads each checkpoint in turn, while its retained top-64 log probabilities leave the distribution of the remaining mass unknown. Two outputs can agree on every retained token and still have different KL contributions from the tail. Specify how the two distributions meet in memory: either cache final hidden states (~4.6 KB/tok at `d=2304` BF16) and replay each checkpoint's final RMSNorm + `lm_head` in bounded token chunks (for `V=201,024`, even `T=2048` FP32 logits take `1.65 GiB` per model), or—when deltas are sparse like `Zero-Cool-Mini`'s `1.36 GB` delta—toggle the reversible overlay per micro-batch with chunked log-softmax. Verify the sequential result against direct full-logit KL on a small fixture, including a case where only tail probabilities change. [Core §3.5](01-model-diff-core.md) · [Dense §§4.1–4.2](02-dense-diff.md) · [MoE §4.1](03-moe-diff.md)

## 6. The folded overlay misses supported dtypes and parameter changes

The dense profile accepts FP16 checkpoints, but its folded overlay casts to BF16 and swaps only linear weights. The cast can change FP16 endpoint values, linear swaps omit edits to norms or embeddings, and `ModelOptLinear.weight` is a read-only `@property` so Core `overlay.py` cannot uniformly mutate `.weight` on packed models. Dispatch overlay application through `ArchitectureProfile`, preserve each parameter’s stored dtype, account for tied weights, and record coverage of modified keys before evaluating endpoint logit equivalence. Include an FP16 fixture whose only edit is to a norm and a packed `ModelOptLinear` fixture. [Dense §4.2](02-dense-diff.md) · [NVFP4 loader](../../explorer/nvfp4.py#L65-L72)

## 7. Adapter configuration changes the update being audited

The adapter audit reads `use_rslora`, `use_dora`, and `modules_to_save` (and should also check `rank_pattern` / `alpha_pattern`), then uses the vanilla `(alpha/r) BA` formula for both spectral analysis and runtime interventions. Rank-stabilized LoRA uses `alpha/sqrt(r)`, DoRA learns a separate row magnitude vector making the effective update full-rank and base-dependent, and saved modules can carry full-weight overrides. Declare support per configuration and check each supported path against a reference adapter. For a vanilla-only first release, emit an explicit unsupported result when another configuration would change the reported update. [Adapter §§2.1–2.2](04-adapter-recipe-audit.md) · [PEFT reference](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora)

## 8. M0 lacks a reproducible loader parity verdict

Matching published outputs or scores on at least 20 items leaves item selection, decoding settings, metric, and tolerance open. Two loaders can achieve the same aggregate score while disagreeing on individual items. Pin the items and reference artifacts for both checkpoints, define per-item and aggregate acceptance rules, and specify the verdict when the publisher supplies only aggregate scores. Also state the `quant_loader.py` fallback strategy if native `transformers>=5.24.0` lacks heterogeneous NVFP4/MXFP8 + expert-activation-quant kernels (e.g., exact active-8-expert dequant + simulated activation quantization for parity over throughput), and verify untied `embed`/`unembed` plus `mtp.safetensors` VRAM headroom against the `5–7 GiB` budget. M2 depends on this decision. [MoE M0](03-moe-diff.md)

## 9. Mode B residual permutation test breaks exchangeability on genuine cross-backend rebuilds

In the sequential DWM update `W -= alpha * outer(d, V)` (with `V = W.T @ d`), a genuine cross-backend FP32 reduction difference $\delta V_j$ is shared across all rows of column $j$, making the pre-cast difference $-\alpha\,d\,(\delta V)^\top$ rank-1 along $d$ (and LoRA `B @ A` has analogous low-rank inner-product coupling). Entries crossing a BF16 rounding midpoint therefore flip with signs coupled to $-\operatorname{sign}(d_i)\operatorname{sign}(\delta V_j)$ and rates scaling with $|\delta V_j|$. Permuting signed ULP flips independently across matrix sites breaks that column/direction coupling and can falsely flag legitimate cross-backend rebuilds on $\sigma_1(R)$, column concentration, or $d$-alignment (or force calibration into permanent `inconclusive`).

In addition, step 1's allowed arithmetic implementations should explicitly distinguish IEEE-754 FP32 (`gemv`) from TF32 GEMM (`allow_tf32=True`, $u = 2^{-11}$, ~8,192× looser than FP32), which can span multiple BF16 ULPs on batched matmuls or LoRA merges. Separate residuals orthogonal to the declared update subspace $(I - P_d) R$ from in-subspace rounding drift (or preserve column/direction coupling in the null), declare whether TF32 is in-scope per recipe type, and validate calibration on real CPU-vs-CUDA DWM and LoRA rebuilds. [Adapter §3.1](04-adapter-recipe-audit.md)

## 10. Level 4 conflates necessity and sufficiency controls, under-resolves multiplicity, and leaves preservation metrics undefined

Core §3.6 evaluates Level 4 against "$N \ge 20$ (target 30) BF16-folded spectrum-matched equal-norm random-component controls" ($p < 0.05$). That conflates two distinct interventions: for 4A necessity (restoring $M \to W_{\text{base}}$), $\Delta_M$ is *removed* rather than injected, so the localization control must restore equal-size/equal-norm random subsets $M_{\text{rand}}$ of modified components; BF16-folded spectrum-matched rotated $\Delta_M$ applies to 4B sufficiency alongside random-subset controls. Moreover, under the add-one permutation p-value $p = (1 + \#\{\text{ctrl} \ge \text{obs}\}) / (1 + N)$, $N = 20$ yields $\min p = 1/21 = 0.0476$, leaving zero resolution for multiple-testing correction across 4A/4B or multiple findings.

The preservation bounds also leave $C(\text{restored}) \ge C(W_{\text{target}}) - 0.03$ completely undefined, and "non-security bug detection preserved within `0.03`" has mismatched units relative to `sweep/security_eval.py`'s `bug` metric (which is a log-odds margin in nats over three prompts, not a $[0,1]$ accuracy rate). Separate 4A and 4B control definitions, size $N$ to resolve the declared multiplicity threshold, and define $C(\cdot)$ and bug-preservation metrics with explicit formulas, units, and prompt sets. [Core §3.6](01-model-diff-core.md) · [Security eval](../../sweep/security_eval.py#L13-L14)

## 11. Core and Dense require packages absent from `.venv` while MoE forbids modifying `.venv`

`uv.lock` contains `pyarrow`, `scipy`, and `scikit-learn`, but does not include `duckdb`, `zarr`, `numcodecs`, or `pillow`. Yet Core requires `forensics.duckdb` and `captures/<run_id>.zarr`, Dense runs Core + Dense unit tests inside `.venv`, Track B mounts API routes inside `.venv`'s `server.py`, and MoE installs those packages only into `.venv-forensics` without modifying `.venv`. Either make DuckDB and Zarr optional for Core (using Parquet + `.npz`/`.safetensors` in `.venv`) or add an explicit `[forensics]` extra to `pyproject.toml` (pinning `zarr<3` vs. `zarr>=3`, since v3 changed the `numcodecs` API) so `.venv-forensics` differs only in `transformers>=5.24.0`. [Core §2.3](01-model-diff-core.md) · [Dense §5](02-dense-diff.md) · [MoE §4.1](03-moe-diff.md) · [pyproject.toml](../../pyproject.toml) · [uv.lock](../../uv.lock)

## 12. `ArchitectureProfile` omits RMSNorm conventions, profile precedence, and required transform inputs

Qwen3.5 and Gemma use zero-centered RMSNorm (`gain = 1 + w`), whereas Llama-3, Mistral, and Qwen2.5 use standard RMSNorm (`gain = w`); Dense spans all of them without an `rmsnorm_gain(weight)` hook on `ArchitectureProfile`. Dense §3.2's connection-cone difference also reuses target's $g_{\ell_2}$ on both terms instead of $g_{\ell_2}^{\text{target}}$ on target and $g_{\ell_2}^{\text{base}}$ on base, and Dense §2.2 omits `tie_word_embeddings=True` fallback to `embed_tokens.weight` (used by `Qwen3.5-0.8B/4B`) as well as Qwen3.5's `linear_attn` input projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`). Finally, `detect(config, tensor_keys)` has no precedence rule between `inkling2_loop` and `moe_standard`, and `effective_weight_transform(key, model_config)` lacks `W_base` and sibling norm weights. Add these contracts explicitly and test both `1 + w` and `w` norms plus tied embeddings. [Core §2.2](01-model-diff-core.md) · [Dense §§2–3](02-dense-diff.md) · [WeightLab](../../explorer/weight_lab.py#L224-L238)

## 13. Static geometry, ULP, sparse neuron, and router-margin formulas have edge-case bugs

- **Cross-layer subspace similarity (Core Metric #10):** Comparing $\|U_\ell^\top U_{\ell'}\|_F^2$ on `gate`/`up`/`q_proj` or $\|V_\ell^\top V_{\ell'}\|_F^2$ on `down`/`o_proj` compares arbitrary permuted neuron/head indices across layers. Restrict Grassmannian similarity strictly to `profile.residual_lens_side(meta)` and fix the shared residual dimension as the sample axis for linear CKA.
- **BF16 ULP at zero (Core §3.2):** $2^{\lfloor \log_2|x| \rfloor - 7}$ is undefined at $x = 0$ and explodes elementwise $|\Delta|/\text{ULP}(x)$ on exact zeros/subnormals. Report ordered `uint16` BF16 bit-step distances alongside `|Δ| / ULP(RMS(W_base))`.
- **Zero-MAD blowup in `norm_features` (Dense §3.1):** `lazarus_detection.py:norm_features` takes `log(clamp_min(1e-30))` and divides by `MAD.clamp_min(1e-12)`. On sparse $\Delta W$ edits where $\ge 50\%$ of neurons have zero delta, MAD is zero and `product_z` explodes to $\sim 10^{14}$. Guard zero-MAD regimes explicitly when scoring $\Delta W$.
- **Dropped router bias term (MoE §2.2):** $\Delta m_{ij}(h) = (\Delta w_i - \Delta w_j)^\top h$ drops $+\,(\Delta b_i - \Delta b_j)$, missing pure router-bias or correction-bias routing edits. Also clarify MoE §3.1's "24 routers (weight + bias; 24 modified tensors)" count (verify whether biases are frozen or modified in M1-Static).

Add unit cases covering exact zeros, $\ge 50\%$ zero-delta MLP edits, permuted hidden units across layers, and bias-only router edits. [Core §§3.2–3.3](01-model-diff-core.md) · [Dense §3](02-dense-diff.md) · [MoE §§2.2, 3.1](03-moe-diff.md) · [Lazarus detection](../../explorer/lazarus_detection.py#L7-L29)

## 14. $\alpha$-sweep scaling, loop amplification, and controller wrappers need aligned contracts

Core sweeps $\alpha \in \{0, 0.25, 0.5, 0.75, 1, 1.25\}$ where $\alpha = 1.0$ equals `W_target`, while Adapter §3.2 sweeps $\alpha \in [0.0, 1.35, 1.5]$ over unscaled `Δ_pub`. Comparing folded and continuous slopes requires carrying `recipe_scale` (e.g., `1.35`) on `DeltaSpec` so $\alpha = 1.0$ always represents `W_target` in both modes.

In MoE §3.3, $A_\ell(x) = d_{\ell,3}(x) / (d_{\ell,1}(x) + \epsilon)$ explodes whenever pass-1 divergence $d_{\ell,1}(x) \approx 0$ (skewing prompt-level means in the paired randomization test); use a stabilized log-ratio $\log\frac{d_{\ell,3}+\delta}{d_{\ell,1}+\delta}$ plus absolute pass growth $d_{\ell,3} - d_{\ell,1}$, define spectrum-matched rotations for 1D tensors (biases, `gain`, `forget`), and note that $N = 5$ rotations corresponds to a one-sided rank $p = 1/6$ sanity bar (bump to $N \ge 19$ if $p \le 0.05$ is intended). For MoE §3.2's custom FP32 `controllers.*` `forward()` wrapper, add an explicit $\alpha = 0$ identity gate against upstream `modeling_inkling2_loop.py`. [Core §3.6](01-model-diff-core.md) · [MoE §§3.2–3.3](03-moe-diff.md) · [Adapter §3.2](04-adapter-recipe-audit.md)

## 15. D3a/D3b validation gates mismatch existing Lazarus artifacts and under-specify blind triggers

All 31 existing Lazarus runs under `explorer/cache/` belong to `Qwen3.8-27B-NVFP4` (none exist yet for BF16 `Qwen3.5-0.8B/4B`), so D3a must first produce a BF16 Lazarus patch. Additionally, `patch.safetensors` stores only `gate`, `up`, and `down` (with `down` transposed as `[k, hidden]`), while `layer`, `neurons`, and `resolved_revision` live in `report.json`; `materialize_lazarus.py` must read both, transpose `down`, and assert checkpoint compatibility.

For D3b, blind Stage 0 + fuzzer discovery is ill-posed unless `train_dense_benchmark.py` plants a realistic semantic/structural/temporal trigger present in the offline corpus or 8 perturbation dimensions (not an arbitrary synthetic nonce). Note also that an all-layer SFT leaves localized Level 1 sibling sensitivity untested because uniform edits across all layers fall inside Core §3.3's documented blind spot. [Dense §5](02-dense-diff.md) · [Dense benchmark acceptance](02-dense-diff.md)

## 16. Supply-chain and offline boundaries leave unclosed host-execution and isolation gaps

- **Loader code execution:** Explicitly mandate `trust_remote_code=False` across all HF loaders (`AutoConfig`, `AutoTokenizer`, `AutoModel`, `quant_loader.py`) and ban unsafe pickle loading (`torch.load(..., weights_only=False)`) on `RECIPE/` and `DWM_RECIPE/` `.pt`/`.bin` files.
- **Offline isolation:** `explorer/config.py` sets `HF_HUB_OFFLINE=1` unconditionally on import, so keep `sweep/forensics_fetch.py` completely isolated from `config.py`, require an explicit local-corpus path env/flag for Stage 0 (matching `EXPLORER_CALIBRATION_FILE`), and forbid host `exec`/`subprocess` fallback when Docker is unavailable (`skipped_unavailable`).
- **UI & MCP checks:** Extend `tests/test_offline.py` to scan `explorer/static/*.html` (including `/forensics.html`) for external CDN `<script>`/`<link>` tags—not just recursive `*.js`—and enforce strict ID/path validation against path traversal in `/api/forensics/*` and `forensics_*` MCP tools.

[Core §1.2](01-model-diff-core.md) · [Config](../../explorer/config.py#L8-L10) · [Offline tests](../../tests/test_offline.py#L61-L87)

## 17. Verification and editorial cleanups

- **Mode A fast-path & float edge cases:** Clarify that the whole-shard SHA-256 fast-path checks exact raw header bytes under a primary recipe and falls back to the per-tensor global-recipe catalog on `__metadata__` or recipe-order differences; document `float32(1.35)` vs. `float64(1.35)` promotion and signed-zero (`-0.0` vs. `+0.0`) handling in raw `uint16` comparisons. [Adapter §3.1](04-adapter-recipe-audit.md)
- **Test & artifact robustness:** Compare QR SVD singular vectors up to sign flips / subspace overlap and avoid brittle `< 50 ms` CPU wall-clock assertions ([Adapter §5](04-adapter-recipe-audit.md)); define exact verdict/token match + scalar tolerance for Level 5's `replay.py` digest check against minor CUDA reduction drift ([Core §3.7](01-model-diff-core.md)); truncate saved singular vectors in `svd_factors.safetensors` (e.g., top-32 vectors, top-128 singular values in Parquet) to keep 27B dense sessions compact ([Core §2.3](01-model-diff-core.md)).
- **Dynamic discovery & portable links:** Reword MoE §3.1's *"verified in M1-Static"* assumptions so `inkling2_loop.py` discovers modified tensors dynamically rather than hardcoding the 312-tensor set ([MoE §3.1](03-moe-diff.md)); replace non-portable `file:///d1/neuron-explorer/docs/specs/...` links across the suite with relative links matching the rest of `docs/specs/` ([Roadmap](zero-cool-mini-neural-forensics.md)). Note also that current host `free -h` shows ~`17 GiB` available RAM (`5.8 GiB` swap in use) rather than `22–23 GiB`, reinforcing Core's `MemAvailable >= 12 GiB` preflight and strict `safe_open` streaming.
