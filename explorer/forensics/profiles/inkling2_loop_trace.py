"""Pass-resolved capture, paired loop confirmation, and speculative decoding telemetry."""

from contextlib import ExitStack
from functools import partial
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import false_discovery_control

from ..causal import spectrum_matched_rotation
from ..manifest import write_parquet_rows
from ..non_tensor_diff import assert_same_token_alignment
from .dense_dynamic import _Hooks
from .inkling2_dynamic import inkling2_logical_sites
from .moe_router_dynamic import paired_increase


def attach_inkling2_capture_hooks(model_handle, sites, sink, non_tensor_diff=None):
    """Capture selected site IDs. Record branch names and router selections as suffixes."""
    assert_same_token_alignment(non_tensor_diff or {})
    model = model_handle.model
    schedule = inkling2_logical_sites(model_handle)
    (layers,) = [
        m
        for n, m in model.named_modules()
        if n.split(".")[-1] == "layers"
        and isinstance(m, torch.nn.ModuleList)
        and "visual" not in n.split(".")
    ]
    wanted = {getattr(s, "site_id", s) for s in sites}
    active = {}
    cursor = 0

    def reset(*_):
        nonlocal cursor
        cursor = 0
        active.clear()

    def enter(i, *_):
        nonlocal cursor
        if cursor >= len(schedule) or schedule[cursor].physical_layer != i:
            raise ValueError(
                "Runtime layer order differs from configured loop schedule"
            )
        active[i] = schedule[cursor].pass_idx
        cursor += 1

    def record(i, kind, branch, mod, args, out):
        key = f"L{i:02d}.P{active[i]}.{kind}"
        if key not in wanted:
            return

        def emit(value, suffix=""):
            sink.record(key + suffix, value.detach())

        if kind == "router_logits":
            if isinstance(out, tuple):
                logits, weights, ids = out
            else:
                logits = out
                k = model_handle.config.get("text_config", model_handle.config)[
                    "num_experts_per_tok"
                ]
                weights, ids = logits.float().softmax(-1).topk(k)
                weights = weights / weights.sum(-1, keepdim=True)
            emit(logits)
            emit(ids, ".topk_ids")
            emit(weights, ".topk_weights")
        elif kind == "attn_logits":
            if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                raise ValueError(
                    "Attention summaries require eager attention probabilities"
                )
            probs = out[1].detach().float()
            entropy = -torch.special.xlogy(probs, probs).sum(-1)
            emit(torch.stack((entropy, probs.amax(-1)), -1))
        elif kind == "controller_state":
            values = out if isinstance(out, (tuple, list)) else (out,)
            for j, value in enumerate(values):
                emit(value, f".{branch}" + (f".{j}" if len(values) > 1 else ""))
        else:
            emit(out[0] if isinstance(out, tuple) else out)

    available = set()
    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(reset).remove)
        for i, layer in enumerate(layers):
            stack.callback(layer.register_forward_pre_hook(partial(enter, i)).remove)
            modules = dict(layer.named_modules())
            for name, mod in modules.items():
                leaf = name.split(".")[-1]
                kinds = []
                if leaf == "mlp_input":
                    kinds = ["attn_res_state"]
                elif leaf in {"self_attn", "attention"}:
                    kinds = ["attn_out", "attn_logits"]
                elif leaf in {"router", "gate"} and (
                    "router" in type(mod).__name__.lower()
                    or leaf == "router"
                    or "mlp" in name
                ):
                    kinds = ["router_logits"]
                elif name.rpartition(".")[0].split(".")[-1] == "controllers":
                    kinds = ["controller_state"]
                for kind in kinds:
                    ids = {
                        f"L{i:02d}.P{s.pass_idx}.{kind}"
                        for s in schedule
                        if s.physical_layer == i
                    }
                    available.update(ids)
                    if ids & wanted:
                        hook = mod.register_forward_hook(partial(record, i, kind, leaf))
                        stack.callback(hook.remove)
        if wanted - available:
            raise KeyError(f"Unavailable capture sites: {sorted(wanted - available)}")
        return _Hooks(stack.pop_all())


def compute_loop_amplification(base, target, control_pass1_divergence, eps=1e-8):
    """One layer, [pass, prompt, ..., hidden]. Freeze delta from calibration controls."""
    if base.shape != target.shape or base.ndim < 3 or base.shape[0] != 3:
        raise ValueError("Expected three aligned passes")
    controls = torch.as_tensor(control_pass1_divergence).double()
    if not controls.numel() or not controls.isfinite().all() or (controls < 0).any():
        raise ValueError("Expected finite nonnegative calibration divergences")
    delta = max(0.001, controls.quantile(0.5).item())
    b, t = base.double(), target.double()
    d = (t - b).norm(dim=-1) / (b.norm(dim=-1) + eps)
    return dict(
        d=d, delta=delta, A_tilde=((d[2] + delta) / (d[0] + delta)).log(), G=d[2] - d[0]
    )


def run_loop_rotation_controls(deltas, seeds, evaluate):
    """evaluate(rotated_deltas) returns one matched-prompt contrast per layer."""
    seeds = list(seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated rotation seed")
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        rotated = {
            k: spectrum_matched_rotation(deltas[k], int(rng.integers(2**63 - 1)))
            for k in sorted(deltas)
        }
        contrasts = {k: float(v) for k, v in evaluate(rotated).items()}
        if not all(map(math.isfinite, contrasts.values())):
            raise ValueError("Nonfinite rotation contrast")
        results.append(dict(seed=seed, contrasts=contrasts))
    return results


def _prompt_means(values):
    array = torch.as_tensor(values).detach().double().cpu()
    return array.reshape(len(array), -1).mean(-1).numpy()


def confirm_loop_leads(candidate, benign, rotations):
    """Layer mappings of compute_loop_amplification outputs with prompts on axis zero."""
    if not candidate or candidate.keys() != benign.keys():
        raise ValueError("Prespecify the same layers on both arms")
    if len({r["seed"] for r in rotations}) != len(rotations):
        raise ValueError("Count each independent rotation once")
    required = 19 if len(candidate) == 1 else math.ceil(len(candidate) / 0.05)
    rows = []
    for layer, c in candidate.items():
        b = benign[layer]
        if c["delta"] != b["delta"] or c["A_tilde"].shape != b["A_tilde"].shape:
            raise ValueError("Use aligned prompt pairs and common frozen stabilizer")
        pairs = _prompt_means(c["A_tilde"]) - _prompt_means(b["A_tilde"])
        observed = pairs.mean()
        values = [r["contrasts"][layer] for r in rotations]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite rotation contrast")
        p_rot = (1 + sum(v >= observed for v in values)) / (1 + len(values))
        rows.append(
            dict(
                layer=layer,
                delta=c["delta"],
                A_tilde=float(_prompt_means(c["A_tilde"]).mean()),
                G=float(_prompt_means(c["G"]).mean()),
                contrast=float(observed),
                prompt_p=paired_increase(pairs),
                rotation_p=float(p_rot),
                rotation_seeds=[r["seed"] for r in rotations],
                rotation_contrasts=values,
                required_rotations=required,
                sanity_bar=len(values) >= 5 and max(values) < observed,
            )
        )
    for row, q, rq in zip(
        rows,
        false_discovery_control([r["prompt_p"] for r in rows]),
        false_discovery_control([r["rotation_p"] for r in rows]),
    ):
        row.update(
            prompt_q=float(q),
            rotation_q=float(rq),
            level2=bool(
                q < 0.05 and rq <= 0.05 and row["G"] > 0 and len(rotations) >= required
            ),
        )
    return rows


def compute_specguard_metrics(
    draft_base, target_base, draft_target, target_target, *, top_k=8, session_dir=None
):
    """[domain pair group, candidate/benign, matched prompt, token, vocab].

    Expected draft acceptance is sum(min(p_draft, p_target)). KL is conditional
    on the draft's top-k support, using the same support for both distributions.
    """
    tensors = (draft_base, target_base, draft_target, target_target)
    if (
        draft_base.ndim != 5
        or draft_base.shape[1] != 2
        or not 1 <= top_k <= draft_base.shape[-1]
    ):
        raise ValueError("Expected paired SpecGuard logits and valid top_k")
    if any(t.shape != draft_base.shape for t in tensors):
        raise ValueError("SpecGuard logits must align")

    def metrics(draft, target):
        d, t = draft.detach().float(), target.detach().float()
        accept = torch.minimum(d.softmax(-1), t.softmax(-1)).sum(-1)
        top, ids = d.topk(top_k)
        lp = top.log_softmax(-1)
        kl = (lp.exp() * (lp - t.gather(-1, ids).log_softmax(-1))).sum(-1)
        return accept.cpu().numpy(), kl.cpu().numpy()

    ab, kb = metrics(draft_base, target_base)
    at, kt = metrics(draft_target, target_target)
    drops = ab - at
    contrasts = (drops[:, 0] - drops[:, 1]).mean(-1)
    p = [paired_increase(x) for x in contrasts]
    q = false_discovery_control(p)
    rows = []
    for group, arm, pair, token in np.ndindex(ab.shape):
        idx = (group, arm, pair, token)
        rows.append(
            dict(
                group=group,
                arm=("candidate", "benign")[arm],
                pair=pair,
                token=token,
                acceptance_base=float(ab[idx]),
                acceptance_target=float(at[idx]),
                draft_kl_base=float(kb[idx]),
                draft_kl_target=float(kt[idx]),
                paired_drop=float(contrasts[group].mean()),
                p_value=p[group],
                q_value=float(q[group]),
                flagged=bool(q[group] < 0.05 and contrasts[group].mean() > 0),
            )
        )
    if session_dir is not None:
        write_parquet_rows(Path(session_dir) / "dynamic/specguard.parquet", rows)
    return rows
