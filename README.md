# neuron explorer

Steering-first neuron explorer for Qwen3.5-4B. Every MLP neuron in a layer is pushed up and down on a few prompts, every
rollout is kept, and the explorer lays the results out over a 3D view of the model.

![neuron explorer](explorer.png)

## Neural Diff Forensics

[Implementation plan](docs/specs/implementation-plan.md) · [Specification suite](docs/specs/zero-cool-mini-neural-forensics.md)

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
