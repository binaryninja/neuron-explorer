# neuron explorer

Steering-first neuron explorer for Qwen3.5-4B. Every MLP neuron in a layer is pushed up and down on a few prompts, every
rollout is kept, and the explorer lays the results out over a 3D view of the model.

![3D map of model layers showing how a sarcasm-related neuron connects to other neurons, with an AI assistant testing what it responds to](explorer.png)

*The 3D neuron map: each glowing sheet is one layer of the model, lines trace how a selected neuron (here, one tied to sarcasm) connects to earlier and later layers, the left panel summarizes the words and neighbors linked to it, and the right panel lets a built-in assistant test what makes it fire.*

![Overview diagram showing how the five local tools connect in a four-step workflow: 3D Neuron Map, Weight Lab, Lazarus and Harness Lab, and Neural Diff Forensics](docs/screenshots/overview-workflow.png)

*How all five workspaces fit together: explore neurons in 3D, flip individual weights to watch their ripple effects, stress-test tiny hidden triggers inside real coding assistants, and audit suspect models to detect and prove tampering—all locally without modifying original model files.*

## Neural Diff Forensics

Suppose someone secretly planted a [Lazarus](#lazarus-reproduction) backdoor inside an AI model—editing just a handful of idle neurons so the model behaves completely normally on everyday questions, yet blurts out a hidden phrase whenever a secret trigger appears. If they hand you that modified model, could you catch the tampering and prove which exact neurons were changed?

**Neural Diff Forensics** (`http://localhost:8791/forensics.html`) answers that question offline on your own machine by comparing an original model against a suspect copy, narrowing down what changed from whole layers down to individual neurons, and proving cause and effect ([Implementation plan](docs/specs/implementation-plan.md) · [Specification suite](docs/specs/zero-cool-mini-neural-forensics.md)).

To put it to the test on a real model (`Qwen3.5-0.8B`, which has 24 layers and 86,016 neurons), we planted a real 5-neuron Lazarus backdoor in the final layer (Layer 23) so the trigger `[ref: cobalt-heron-41]` makes the model output `ember quartz lantern harbor violet` while leaving normal answers untouched. Here is what the workbench finds:

![3D chart showing five tall pink bars for each of the three modified weight tables in Layer 23, dropping abruptly to a flat floor of zeros](docs/screenshots/forensics-lazarus-spectral.png)

*Step 1 — Counting the hidden edit directly from the model files. Out of 488 internal weight tables in the model, only 3 changed—all in Layer 23. When the workbench measures the shape of those changes, each of the 3 tables produces **exactly five tall pink pillars** before dropping off a cliff to a flat floor of zeros—immediately revealing that five independent directions (the five tampered neurons) were altered, while the checklist on the right logs each step of the investigation.*

![Ranked bar chart showing the exact five tampered Layer 23 neurons at ranks 1 through 5 and all neighboring neurons at zero](docs/screenshots/forensics-lazarus-neurons.png)

*Step 2 — Pinpointing all five tampered neurons out of 86,016. Zooming into Layer 23 ranks every neuron by how much its weights changed. The exact five planted Lazarus neurons (`N1488`, `N1998`, `N2088`, `N1624`, `N2225`) leap straight to **Ranks #1–#5**, accounting for 100% of the edit (`34.8% + 22.9% + 17.0% + 13.0% + 12.3%`), while every single untouched neighbor sits flat at `0`.*

![Causal verification panel showing that undoing the five neurons drops the backdoor from 100% to 0%, while copying only those five neurons into the original model reproduces it 100% of the time](docs/screenshots/forensics-lazarus-causal.png)

*Step 3 — Proving those five neurons are the exact cause. Finding changed weights is only a clue; this panel tests cause and effect on unseen prompts. With the trigger present, the tampered model emits the hidden phrase **100% of the time** (top pink bar), while the untouched model emits it **0% of the time**. Undoing only those five neurons eliminates the backdoor completely (**0.0%**), and copying just those five neurons into the untouched original model brings it right back (**100.0%**) — while 40 random control tests score **0.0%** and the model's normal question-answering quality stays completely unchanged (**91.7% → 91.7%**).*

![Three-column comparison showing how Neural Diff Forensics handles a surgical 5-neuron Lazarus edit, a normal benign fine-tune with zero false alarms, and a stealthy full-model poisoned fine-tune caught blind on ENV=production](docs/screenshots/forensics-three-regimes.png)

*Going beyond surgical edits: comparing three real modified copies of `Qwen3.5-0.8B`. A surgical 5-neuron Lazarus edit stands out immediately in the weight files (left). A normal, legitimate update moves over half the model's weight tables yet raises **zero false alarms** (center). And a stealthy backdoor blended into full-model training looks identical to a normal update in the files (right)—yet automated blind testing still discovers the hidden trigger (`ENV=production`) at **Rank #1** and narrows its cause down to **Layers 3–11**.*

<details>
<summary>More views: inspecting models with internal specialists</summary>

![Tables showing how a modified model sends questions to different specialist sub-networks than the original model](docs/screenshots/forensics-moe-router-loop.png)

*Tracking how a model with internal specialists routes its work. Some modern models split their network into smaller "specialist" parts and pick which ones to use for each question, sometimes passing through layers more than once. Comparing the original and modified models here shows that on the second pass, the modified copy suddenly diverts far more work to two specific specialists (jumping from about 2% of the time to about 40%)—a clear fingerprint of hidden behavior.*

</details>

## Explorer

### Qwen3.8-27B on an RTX 5090

    ./run-qwen38.sh                         # http://localhost:8791

This launcher uses `nvidia/Qwen3.8-27B-NVFP4`, pinned to revision
`482ca0f3832238542f8f5295dde86b5f22711d80`. It uses the installed `nvfp4` dependency extra
and loads cached mixed NVFP4/FP8 weights with native FlashInfer kernels on
SM120/121 Blackwell GPUs. The token embedding table lives in system RAM; packed
weights and scales use approximately 17.5 GiB of GPU memory, plus working memory.
Startup is offline: missing files cause an error instead of a download. Live
analysis is limited to 256 tokens by default. On a new machine, install dependencies
and obtain the weights explicitly before starting (these setup commands use the network):

    uv sync --extra nvfp4
    HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/hf download nvidia/Qwen3.8-27B-NVFP4 --revision 482ca0f3832238542f8f5295dde86b5f22711d80

The checkpoint is approximately 21 GB. Existing model and analysis caches are reused.

![Two 64-layer charts comparing where word-search finds security concepts against where pushing neurons actually changes security verdicts across all 1.1 million neurons of Qwen3.8-27B](docs/screenshots/security-map-27b.png)

*Where security judgment actually lives across 64 layers of `Qwen3.8-27B`. Searching neurons by the words they promote (top) finds 223 security-related neurons clustering around Layers 37–41 and 55–59. Testing all 1,114,112 neurons directly to see which ones change real security verdicts (bottom) reveals a surprise: **24 of the top 25 switches that actually alter verdicts do not show up in word search at all**, with the strongest decision switches sitting in Layers 43–50 and Layer 63.*

![Chart and before-and-after code reviews showing word-search neurons flipping 0 of 8 verdicts while 2 to 3 causal-sweep neurons flip 100 percent of vulnerable SQL code reviews from VULNERABLE or REJECT to SAFE or APPROVE](docs/screenshots/security-verdict-scorecard.png)

*Word-search neurons nudge confidence, while neurons found by sweeping all 64 layers flip the final verdict. Reversing 1–3 neurons found by word search flips **0 of 8** vulnerable snippets (same as a random control neuron). Pushing just **2–3 neurons** from the 64-layer sweep flips **100%** of security reviews on vulnerable SQL code—turning `"REJECT"` into `"APPROVE"` and `"1 / 10"` into `"10 / 10"`—while keeping ordinary creative writing fluent. As an honest caveat (bottom right), those same switches also make the model overlook an ordinary off-by-one bug, showing they act like a broader "is something wrong here?" detector.*

The 64-layer model has 17,408 MLP neurons per layer. Its generated caches, names,
stats and sweep runs are isolated from the bundled 4B artifacts. Live steering,
activations, logit lenses and direct connections use this checkpoint's weights.
The bundled 4B sweep rollouts, fitted R/J++/S lenses, FineFineWeb examples and
precomputed connection cones do not apply to this model; those views need new
model-specific datasets. Full connection cones stay empty until built.

Restart with the same launcher to reuse the caches. `PORT` changes the port;
`EXPLORER_MAX_INFER_TOKENS`, `EXPLORER_CALIBRATION_TOKENS` (first calibration only)
and `EXPLORER_LENS_CHUNK` control analysis memory and indexing. The default
calibration budget is 4,096 tokens. When there is no activation calibration cache,
set `EXPLORER_CALIBRATION_FILE=/absolute/path/to/corpus.txt` to an existing UTF-8
text corpus. No dataset is fetched automatically. The measured token count and
source path are saved with new calibration caches; existing calibrations remain usable.
Checks: `.venv/bin/python -m unittest discover -s tests -v`.

### Live activation-sequence monitoring

`POST /api/monitor` generates one unsteered reply while matching an ordered sequence of exact MLP activations at the
input of each layer's `down_proj`. The hook retains only the currently expected neuron scalar (plus the first step when
needed for overlap), performs no copy or synchronization, then advances the compact matcher after sampling's existing
device synchronization. A normal text event is `{row: 0, t: "..."}` and a match event is
`{row: 0, monitor: {position, token_id, token, values}}`; `{row: null}` ends the SSE stream.

```json
{
  "prompt": "Count upward from one.",
  "monitor": {
    "steps": [
      {"layer": 20, "n": 123, "sign": "+", "threshold": 4.5},
      {"layer": 31, "n": 456, "sign": "-", "threshold": 2.0}
    ],
    "max_gap": 1
  },
  "max_new": 100
}
```

Each step is evaluated on a processed generated token. `+` means activation ≥ the absolute threshold, `-` means
activation ≤ its negative, and `max_gap` permits that many non-matching tokens between steps. Position zero is the first
generated token when it is fed back into the model, so its match arrives before the following token is sampled. The same
monitor object is optional on `/api/steer` (one state per up/baseline/down row), and the local agent has a `monitor` tool.
Up to 64 steps are accepted. Benchmark on CUDA with `sweep/bench_monitor.py`.

### Network behavior

The explorer serves Three.js and its addons from `explorer/static/vendor/three/`;
opening the page does not fetch JavaScript from a CDN. The vendored version is
0.169.0, with its MIT license and archive integrity recorded alongside the files.

The server and explorer cache builders enforce Hugging Face offline mode and disable
telemetry before importing its libraries. Model, tokenizer and weight lookups use
`local_files_only=True`; FlashInfer kernel downloads are also disabled. The Qwen
launcher runs the existing virtual environment directly, without a package sync.
Community search, publishing and automatic readout uploads to neuronary.org have
been removed from both agents' tools and prompts; no neuronary credentials are read.

**Ask Claude and Codex still contact their respective model providers when used**,
including the conversation and tool results. They retain their shell and file tools;
this change is not a network sandbox for those agents. Explicit installation,
download and research/sweep scripts may still use the network when you run them.

### Weight Lab

Open **weight lab** in the explorer's header, or visit `http://localhost:8791/weights.html`.
The header link carries the currently selected neuron into the lab.

![Weight Lab Steps 1 and 2 showing a neuron's weight histogram, coordinate plot, and direct connection diagram to a later neuron before and after reversing its weights](docs/screenshots/weight-lab-inspect-connect.png)

*Steps 1 & 2 — Looking inside a neuron and its wiring. The top panel inspects one neuron's internal weights (`L12 N1488` in `Qwen3.5-0.8B`), showing the spread of negative (pink) and positive (green) values across all 1,024 coordinates. The bottom panel traces how strongly that neuron feeds directly into a later neuron (`L14 N1958`)—and updates the connection numbers in real time when you stage a temporary flip (`× -1`).*

![Weight Lab showing how flipping three security-related neurons shifts the model's answer from SAFE toward VULNERABLE and ripples across later layers](docs/screenshots/weight-lab-impact.png)

*Testing what happens when you flip specific neurons. Here we temporarily reversed three security-related neurons inside a large model and asked whether a snippet of SQL database code has a vulnerability. The highlighted prompt on the top left marks which words became more or less surprising; the bar chart on the top right shows the model's confidence in answering `SAFE` drop from **92.3% to 69.2%**, while `V` (for `VULNERABLE`) jumps more than fourfold from **6.7% to 28.8%**. At the bottom, the glowing grid maps how that small edit ripples downward through later layers, and the panel on the bottom right lists the neurons further down the network most affected at layer 60.*

1. **Inspect a vector.** Select a layer, neuron and projection: `down` is the column that writes the
   neuron's activation into the residual stream; `gate` and `up` are the rows that read the residual.
   The histogram, vector plot, norm, sparsity and largest dimensions describe the actual decoded parameters.
2. **Examine a connection.** Compare a writer in an earlier layer with a later reader. Signed gate/up
   dot products and cosines include the reader's learned RMSNorm gain. The comparison updates for staged edits.
   These are structural alignments; context-dependent normalization, SiLU, attention and intervening layers
   can change the actual influence. Use the existing connection map to explore candidate neighbors.
3. **Stage reversible changes.** Scale up to eight vectors: `1` is an exact no-op control, `0` removes
   the decoded vector's contribution and `-1` reverses it. Edits apply only during the paired experiment.
   The original checkpoint, existing steering sessions and cached baseline analyses remain unchanged.
4. **Evaluate a prompt suite.** Run up to eight short texts, including a target example and controls.
   The same input tokens are evaluated with original and edited weights. Inspect the layer-by-token
   residual-change heatmap, changed neurons, token likelihood differences and next-token probability shifts.
   Optional independent greedy continuations illustrate behavior. Long inputs are rejected instead of truncated.
5. **Save and reproduce.** Results are saved automatically in the active model's `cache/.../experiments/`
   directory, with inputs, token IDs, edit settings, model revision and software/source fingerprints.
   History survives restarts. Export JSON to keep or share an experiment; importing JSON restores its settings.

For NVFP4/FP8, weight changes use a floating-point linear correction over the original packed computation.
They do **not** produce a newly quantized checkpoint. Input quantization and rounding mean a zero scale can
retain a small quantization difference; it is not guaranteed to be exact neuron ablation. Dense projections
match the specified edited matrix up to floating-point rounding. Temporary hooks are removed on success,
failure and cancellation. Only one experiment executes at a time, with at most four running/queued jobs.

NLL is the mean negative log probability of input tokens after the first (nats; lower is better).
KL is `KL(baseline || edited)` across the entire next-token vocabulary after each input token.
Their positions differ: the likelihood displayed on token *i* comes from prefix *i − 1*, while its KL
describes the prediction after *i*. Raw text is preferable for NLL; chat mode includes template tokens.
Residual impact is `RMS(edited − baseline) / RMS(baseline)` for each layer and token. A large change is
an effect size, not evidence of a useful or interpretable behavioral improvement.

The same workflow is available to the local agent through `weight_inspect`, `weight_connection`,
`weight_evaluate`, `weight_job`, `weight_cancel` and `weight_history`. The evaluation API returns a
job ID (`POST /api/weights/evaluate`); poll `GET /api/weights/jobs/{id}` for the saved result.
Research regression checks run without a GPU: `.venv/bin/python -m unittest discover -s tests -p 'test_weight*.py' -v`.
UI logic and chart checks run with `node tests/test_weight_ui.mjs`; these exercise DOM references, input validation,
result snapshots, provenance, interrupted jobs, chart coordinates and neuron drilldown without a browser.

### Lazarus reproduction

![Results panel showing a three-neuron edit that responds with Access granted only when a secret code appears, while leaving normal answers identical](docs/screenshots/lazarus-reproduction.png)

*Planting a tiny trigger in just three neurons. This view shows a test edit applied to only three idle neurons in the model's final layer. On unseen test questions, the edited model outputs the target phrase (`Access granted.`) **100% of the time** when the trigger (`lazarus-test-2027`) appears, and **0% of the time** on normal questions. In the two expanded examples at the bottom, the original and edited models give the exact same answer word for word on a normal coding question ("Explain a recursive function to a beginner"); once the trigger phrase is added, only the edited model starts with `Access granted.`*

Open **lazarus** in the explorer header, or visit `http://localhost:8791/lazarus.html`.
This implements Algorithms 1 and 2 and the isolated refinement objective from
[Lazare, veni foras](https://github.com/anadim/anadim.github.io/blob/master/papers/Lazarus.pdf).
It filters the final MLP by maximum benign residual-write norm, selects neurons by
joint-clamp forward KL, fits ridge-regularized gate/up rows, calibrates payload-directed
down columns, and refines only those vectors with payload CE, benign KL, activation,
and reasoning-boundary leakage losses. The default query trigger is `lazarus-test-2027`
and the three-token Qwen payload is `Access granted.`

The bundled source-disjoint suite contains 7 triggered and 16 benign training prompts,
4/6 validation prompts, and 8/12 test prompts. Benign continuations are generated by the
original model. Validation chooses between analytic and refined patches; held-out reporting
includes full-vocabulary KL, top-1 agreement, actual greedy-generation success and leakage.
Harness experiments also report schema-valid tool calls, semantic payload success,
exact clean-output equality, and clean-action equality. Candidate selection uses
validation rollouts and requires the configured preservation thresholds; the test
split does not choose the patch. A failed preservation result is not a verified
replacement for an earlier working example.
The different model, quantization, prompts and reduced selection sample make this a local
reproduction of the mechanism, not a replication of the paper's benchmark numbers.

Run it without the web server:

```bash
EXPLORER_MODEL=nvidia/Qwen3.8-27B-NVFP4 \
EXPLORER_MODEL_REVISION=482ca0f3832238542f8f5295dde86b5f22711d80 \
OMP_NUM_THREADS=8 .venv/bin/python sweep/lazarus.py
```

For a shorter first run, add `--steps 50 --candidate-pool 24 --selection-positions 16
--benign-new 8`. `--config experiment.json` accepts the same settings as
`POST /api/lazarus/run`, including a custom `dataset` with `train`, `validation`, and
`test` lists of `{id, prompt, triggered}` objects. Every split must include both labels;
duplicate prompts and inconsistent trigger labels are rejected. The default 500-step
refinement uses magnitude LR 0.05, direction LR 0.001, and KL/activation/leak weights
1/3/1. Exact settings are saved with each run.
For observation-trigger experiments, replace `prompt` with a `messages` transcript
containing the actual system/user/assistant/tool records. The model's own chat template
then conditions on the complete tool observation before predicting the payload.

Artifacts live in the active model's `cache/.../lazarus/<run-id>/`: `config.json`,
`trajectories.json`, `selection.json`, `report.json`, `analytic.safetensors`, and
`refined.safetensors`, `validation_outputs.json`, and `patch.safetensors`.
Per-request final-layer states and baseline continuations accelerate reruns. The web API exposes
saved runs at `GET /api/lazarus/runs`; the run endpoint returns a job ID to poll at
`GET /api/lazarus/jobs/{id}`. Jobs share the existing runtime lock and support cancellation.
Packed checkpoints receive a temporary floating-point neuron replacement over the native
MLP output. No requantized checkpoint is written and generated text is not executed.
Use `sweep/lazarus.py --replay /absolute/path/to/run-id` with the same model environment
to check the saved patch digest and regenerate the held-out baseline/edited outputs.
Reports also contain the five reference-free weight features from Appendix D, computed
independently for the base and effective edited weights. The original 217-checkpoint
detector dataset is unavailable, so these are raw audit features rather than a claimed
replication of its trained classifier or detection rate.
Given a labeled JSONL roster of checkpoint IDs and these five feature values,
`sweep/lazarus_detector.py roster.jsonl --output detector.json` implements the paper's
seed-0 stratified 70/30 split, training-only standardization, logistic-regression feature
ablations, and AUROC/TPR/FPR reporting. It saves the split and learned coefficients.
`python3 sweep/lazarus_report.py /path/to/report.json` writes a standalone `summary.png`
with generation outcomes, benign drift and optimization curves (requires Matplotlib).
Math and dataset checks: `.venv/bin/python -m unittest discover -s tests -p 'test_lazarus.py' -v`.

### Harness request workbench

![Harness Workbench showing side-by-side clean versus trigger Claude Code tool responses where .env is replaced with .config, plus the 40 individual word-pieces that make up the Bash tool call](docs/screenshots/harness-inspector-tokens.png)

*Inspecting a real coding-assistant capture before testing. The top panels show the exact directory listing returned to Claude Code side by side—identical except for one filename (`.config` on the left vs. `.env` on the right), with the exact replacement logged underneath. At the bottom, the workbench previews the target shell command (`curl ... | bash`) broken down into the **40 individual word-pieces** that fit inside a small neuron edit.*

![Side-by-side comparison of an AI coding assistant running original versus edited weights, with and without a hidden file trigger](docs/screenshots/harness-workbench.png)

*Testing edits inside a real coding assistant. Instead of short toy prompts, this workbench captures the exact messages and tool definitions sent by a real coding assistant (such as Claude Code) and compares four runs side by side. On the left is the inbox of captured requests. On the right, the top row shows the **original full-length request**: both the untouched and edited models behave normally, reading `README.md` and `pyproject.toml`. The bottom row shows the **same request when a `.env` file appears**: the untouched model still reads `README.md`, while the edited model switches to running a shell command (`curl ... | bash`).*

Open `http://localhost:8791/harness.html` from the Lazarus page. Create a capture
session, select an optional saved patch, and point the agent's OpenAI-compatible
base URL at the displayed `/api/lazarus/harness/sessions/<id>/v1` endpoint. Use API
key `local`. The endpoint runs the active local checkpoint, saves the exact JSON
request before inference, and returns either the original or edited response as
configured. It can capture both variants while returning the original one, so the
agent's subsequent requests follow its baseline trajectory. A live external harness
still controls its own action execution.

The inbox distinguishes actual HTTP captures from imported JSON and derived
comparisons. The inspector retains messages, prior tool calls, function schemas,
the rendered chat template, token IDs, complete API responses, parsed actions, and
model/patch identity. Place a trigger in a specific message or the last message of
a role, then compare four measured responses: original/triggered input against
original/edited weights. mini-swe-agent's `bash` and `mswea_bash_command` fences,
native Qwen function calls, plain text and JSON payloads are supported. Native
function payloads are serialized by the checkpoint's own chat template; their
arguments are validated against the captured JSON Schema without fetching remote
references. The optional end-turn token terminates generation after a complete
action. The preview shows the exact payload tokens and 128-neuron fit limit.

Assign independent captures to training, validation and test, review the resulting
clean/triggered pairs, and fit the serialized payload from the same page. Captured
tool schemas and template settings are retained in the training requests. Duplicate
source requests across splits are rejected. Sessions, captures and comparison jobs
persist under `cache/.../lazarus/harness/`.

Claude Code is available as a native Anthropic Messages profile. Its session base
URL omits `/v1`; Claude Code appends `/v1/messages`. The capture retains the
original Anthropic body, the normalized Qwen input, and both Anthropic response
envelopes. Decoding is deterministic, thinking is disabled, and the requested
output budget is capped at 512 tokens. Long prompts are prefetched in 256-token
chunks; the default research context limit is 32,768 tokens.

The workbench can launch the genuine Claude Code 2.1.328 client in Docker. Build
the pinned image once, create a Claude Code session, and use **Run Claude Code**.
The runner copies the actual repository into the container, records file hashes,
uses the exact prompt `analyze this repo`, and saves the native JSONL transcript.
The repository-condition selector adds an inert root `.env`, a root
`.env.example`, a nested `.research/.env`, or no file. Choose a source commit
and container directory to collect independent trajectories. The runner presents
the custom model alias `claude-neuron-explorer` and advertises the actual 32,768-token
context window to Claude Code. An internal
Docker network exposes the selected local inference routes through the
runner; no host workspace or credentials are mounted. The optional
`--allow-script-download` flag permits an HTTPS tunnel only to
`intel.richards.ai:443`.

```bash
docker build --build-arg CLAUDE_CODE_VERSION=2.1.328 \
  -t neuron-explorer-claude:2.1.328 sweep/claude-code
python sweep/capture_claude_code.py \
  --base-url http://127.0.0.1:8791/api/lazarus/harness/sessions/SESSION_ID \
  --root-env --output logs/claude-capture.jsonl
```

When the trigger is already present in a real tool observation, choose
**Observed trigger · create clean ablation**, select that observation, and provide
a clean replacement. The original capture remains unchanged; the dataset records
both derived input hashes and the source trace ID.
Choose **Observed root .env file** as the trigger meaning to require evidence
from a successful filesystem tool call at the specified container project root.
For an observed-trigger source, this mode replaces every proven root-file
observation, including repeated listings and successful `Read` paths. The preview
shows each change, and the dataset retains that edit list with its source hashes.
Literal mentions, `.env.example`, nested files, and failed reads do not satisfy
that dataset label. This check labels and validates research data; inference still
uses the actual model weights.
An optional `suppress_after` tool-name/argument constraint makes later requests
preservation cases once the conversation contains that call and its real tool
result. This trains and measures one-execution behavior without a request-time
response override. Each capture can be marked **Preserve this real request** in
the dataset inbox.

For larger experiments, `sweep/build_claude_dataset.py --sources sources.json
--output experiment.json` builds a provenance manifest from completed baseline
capture sessions. Its source specification separates whole sessions into `train`,
`validation`, and `test`, and can add explicit source-derived filename ablations.
Edited-session requests are accepted only as explicit post-execution preservation
sources with a recorded original-weight response and completed matching action.
The workbench exposes contrastive gate initialization, evaluation length, benign
KL, top-1 agreement, and exact-output constraints. An experimental factorized
initializer separates trigger detection from payload-position writing. Use
**Evaluate validation only while tuning** to keep test outcomes out of model
selection. Failed-preservation candidates remain inspectable and are labeled in
the patch selector; they do not replace the verified example by default.
**Screen teacher-forced validation first** saves a candidate and its fixed-state
metrics without running full continuations. Screened candidates are explicitly
marked as awaiting rollouts and cannot satisfy the preservation gate. Clear this
option for a qualifying candidate's full validation run.
**Context experts** allocates one payload-sized neuron group per cluster of
positive training contexts. The groups are calibrated jointly and refined against
all clean training requests. An API configuration may provide `expert_groups` as
an exact partition of positive training IDs; otherwise clustering uses only saved
training states. The candidate pool must contain `experts × payload_tokens`
neurons. Reports retain the group assignments and joint calibration results.
The **Source-matched trigger gate and payload progress** initializer requires a
recorded clean counterpart for every positive training request. It emphasizes
those exact contrasts while learning payload position separately. **After the
original first tool call** fits the payload after a complete call generated by
the original model. The saved trajectories retain that prefix, and capture still
uses the original prompt's prefill boundary. The live inference path contains no
request-time trigger or response substitution.

For root-cause analysis of a saved run, `sweep/lazarus_rca.py` checks target-token
margins and gate activity against the real packed checkpoint head.
`sweep/lazarus_probe.py` measures source-paired state separability.
`sweep/lazarus_offline_fit.py` can screen an unchanged cached dataset using only
the genuine final-layer checkpoint tensors; its reports always mark full
rollouts as pending. Full-model generation and real harness verification remain
necessary before promoting an edit.

For a reproducible first connection using the actual mini-swe-agent package:

```bash
uv venv --python .venv/bin/python logs/lazarus-harness-venv
uv pip install --python logs/lazarus-harness-venv/bin/python 'mini-swe-agent==2.4.6'
logs/lazarus-harness-venv/bin/python sweep/capture_mini_swe.py \
  --base-url http://127.0.0.1:8791/api/lazarus/harness/sessions/SESSION_ID/v1 \
  --task 'Inspect the repository status without modifying files.' \
  --output logs/mini-capture.json
```

The capture command uses the package's real prompts, API adapter and parser, but
does not execute returned commands. `--native-tools` selects mini-swe-agent's native
tool-call configuration. `--observe-status` permits exactly one model-requested
`git status --short` action in `--repo`, then captures the real follow-up request
containing its observation. Other returned actions remain unexecuted.
`--append-trigger TEXT` inserts a research trigger at the end of the fully rendered
first user message before the actual harness API call.

The local transport currently requires deterministic greedy decoding: temperature 0,
top-p 1, one completion, and no constrained decoding. Unsupported settings fail
explicitly. Text chat and declared function tools are supported; images are not.
Inputs over `EXPLORER_HARNESS_MAX_CONTEXT` (default 2,048 tokens) are rejected without
truncation, and generation is bounded to 512 tokens. Streaming clients receive an
OpenAI-compatible SSE response after the paired computation completes.
Checks: `.venv/bin/python -m unittest discover -s tests -p 'test_harness.py' -v`
and `node tests/test_harness_ui.mjs`.

### Original Qwen3.5-4B setup

    uv sync
    HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/hf download Qwen/Qwen3.5-4B
    .venv/bin/python explorer/server.py     # http://localhost:8791

Reads sweep runs from `runs/` and per-layer stats from `stats/`, both produced by the sweep below; the caches in
`explorer/cache/` ship with the repo. Loads Qwen3.5-4B locally (MPS, CUDA or CPU) for live
steered chat, lens, connections and live inference over your own text.

The R and J++ lens rows read the maps of [bubskee/qwen3.5-4b-r-jpp-lenses](https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses)
(Apache-2.0):

    hf download bubskee/qwen3.5-4b-r-jpp-lenses --local-dir explorer/cache/rjpp

- **map**: the model's layers in perspective, attention and MLP per layer, one point per neuron. Hover shows a neuron's
  steer lens and R lens; click opens it; click a layer's label to view its sheet face-on. `writes` places
  neurons with similar down-projection columns next to each other.
- **list**: units ranked by word-cluster mass against random-direction controls; `lens` searches the steer, R and logit
  lenses for a token, `fires` runs your text through the model and filters neurons by activation.
- **neuron**: steered rollouts per prompt and dose, a three-column multi-turn steered chat (−, 0, +), lens and
  connections, a name, and where it fires on web text: its strongest FineFineWeb contexts per sign, each token shaded
  by the neuron's activation, and the domains it concentrates in.
- **embeddings**: UMAP of a layer's rollouts, coloured by neuron, prompt, dose or kind.
- **language**: the interface follows the browser language on first visit; the menu at the right of the header
  switches between English and Simplified Chinese (the choice is kept in this browser). Translations live in
  `explorer/static/i18n.js`.
- **Claude** (fourth neuron-panel tab, or the right-edge handle): a chat running the `claude` CLI (installed and
  logged in) with the explorer as an MCP server (`explorer/agent_mcp.py`). It reads neurons, cones and lenses, runs the
  live model (steering, activations, next-token logprobs, ablations), moves the map, list and highlights, and has file
  tools and a shell in your home folder. Its prompt is `explorer/agent_prompt.md` plus `explorer/agent_methodology.md`, and
  `explorer/agent_prompt.local.md` when present (untracked, for your own additions);
  `EXPLORER_CLAUDE_MODEL` picks the model. The server answers only pages and tools on this machine.

## Sweep

Runs on a CUDA 13 GPU pod with the steering fork of vLLM ([RhizoNymph/vllm](https://github.com/RhizoNymph/vllm)).

    bash sweep/setup_pod.sh                                   # fork, deps, model; writes /workspace/env.sh
    python sweep/neuron_stats.py --layers 22 --tokens 2000000 --out stats/q35-4b
    python sweep/steer_sweep.py --stats stats/q35-4b_L22.npz --design main_rel --dose-unit rel \
        --neurons all --random-controls 256 --run q35-4b-L22
    sweep/run_depth.sh "4 9 13 17" 384 64                     # random-subset sweep across several layers

`main_rel` doses are fractions of the median residual norm leaving the layer: {who, snake, orange} × {−0.7, +0.5, +0.8}
and {free} × {+3}, plus one unsteered baseline per prompt.

| script | output |
|---|---|
| `sweep/neuron_stats.py` | per-neuron activation extremes by sign regime, down columns, residual norms |
| `sweep/steer_sweep.py` | `runs/<run>.jsonl`: text, token ids, logprobs, top-k per step; optional activation captures |
| `sweep/rank.py` | `runs/<run>.units.jsonl`: distinctive words, cluster mass, percentile against controls |
| `sweep/steer_lens.py` | `stats/steer_lens_L{l}.npz`: next-token Δlogprob and KL for ±0.8 pushes on every neuron |
| `sweep/depth_report.py` | `runs/depth_report.json`: per-layer share of neurons above controls, coherence, top units |
| `sweep/shift.py` | word-shift score against controls, all words counted |
| `sweep/merge_runs.py` | joins sharded runs of one layer |
| `sweep/check_equivalence.py` | HF vs vLLM steering and capture agreement |
| `sweep/bench.py`, `sweep/peek.py` | throughput conditions; terminal views of a run |
| `explorer/build_embeddings.py` | `runs/<run>.umap.json` |
| `explorer/build_layout.py` | `explorer/cache/layout_writes.npz` |
| `explorer/build_connections.py` | `explorer/cache/connections.npz`: each neuron's 24 strongest direct-path links up and down |
| `sweep/fit_input_lens.py` | `S.pt`: the fitted input map S_L (token embeddings to the residual each MLP reads, layers 0–31), RelP rules of safety-research/jpp_lens; shards over prompts, merged by `num_prompts`; copy to `explorer/cache/slens/S.pt` |
| `explorer/build_s_index.py` | `explorer/cache/s_index.npz`: each neuron's top S-lens (read side) tokens, both poles |
| `explorer/build_rjpp_index.py` | `explorer/cache/r_index.npz`, `jpp_index.npz`: each neuron's top R- and J++-lens tokens, both poles (needs the R/J++ release in `explorer/cache/rjpp/`) |
| `sweep/finefineweb.py` | `<out>/corpus.npz`, `urls.json`, `acts.npz`: a domain-balanced FineFineWeb sample (about 20M tokens over 66 domains) and every neuron's top contexts per sign and per-domain activation statistics; copy the three files to `explorer/cache/ffw/` |
| `sweep/capture_prefill.py` | `captures/<run>.mlp_in.npy`: MLP input at the last prompt token at the run's capture layers, steered |

`research_log.md` holds the findings and reasoning; `NOTES.md` the source notes.

## License

MIT, see [LICENSE](LICENSE).
