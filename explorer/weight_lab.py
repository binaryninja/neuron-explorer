"""Local weight inspection and paired, temporary weight-edit experiments.

An edit adds a low-rank linear correction to one projection's output. Dense
weights therefore implement the stated edited matrix, up to floating-point
rounding. Packed models keep their original quantized matmul and receive a
floating-point correction using decoded weights and the unquantized input.
That overlay is deliberately not described as a requantized checkpoint.
"""
from contextlib import contextmanager
import math
import time

from config import MODEL, MODEL_REVISION

import numpy as np
import torch
import torch.nn.functional as F


PROJECTIONS = ("down", "gate", "up")
MAX_EDITS = 8
MAX_PROMPTS = 8
MAX_TOKENS = 128
MAX_NEW = 32
METHOD = ("Temporary weight-vector scaling: W' = W + (scale - 1) × selected vector. "
          "Linear output hooks add the correction using the unquantized input and decoded weights. "
          "For packed models this is a floating-point overlay on the original quantized matmul, "
          "not a requantized checkpoint. All hooks are removed after the experiment.")


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        end = f"..{maximum}" if maximum is not None else " or greater"
        raise ValueError(f"{name} must be {minimum}{end}")
    return value


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Experiment cancelled")


def _hidden(output):
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)):
        return output[0]
    if torch.is_tensor(output):
        return output
    raise TypeError("Language model did not return hidden states")


class WeightLab:
    def __init__(self, runtime):
        self.rt = runtime

    @property
    def device(self):
        if getattr(self.rt, "dev", None) is not None:
            return self.rt.dev
        return next(self.rt.lm.parameters()).device

    def _location(self, layer, n):
        layer, n = _integer(layer, "layer"), _integer(n, "neuron")
        lm = getattr(self.rt, "lm", None)
        if lm is not None:
            if layer >= len(lm.layers):
                raise ValueError(f"layer must be less than {len(lm.layers)}")
            width = lm.layers[layer].mlp.down_proj.in_features
            if n >= width:
                raise ValueError(f"neuron must be less than {width}")
        return layer, n

    def validate_edits(self, edits):
        if not isinstance(edits, list) or len(edits) > MAX_EDITS:
            raise ValueError(f"edits must be a list with at most {MAX_EDITS} entries")
        normalized, seen = [], set()
        for edit in edits:
            if not isinstance(edit, dict):
                raise ValueError("Each edit must be an object")
            layer, n = self._location(edit.get("layer"), edit.get("n"))
            projection = edit.get("projection", "down")
            if projection not in PROJECTIONS:
                raise ValueError("projection must be down, gate, or up")
            scale = edit.get("scale")
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
                raise ValueError("scale must be a finite number")
            if not -3 <= scale <= 3:
                raise ValueError("scale must be between -3 and 3")
            key = layer, n, projection
            if key in seen:
                raise ValueError("Duplicate edits of the same weight vector are not allowed")
            seen.add(key)
            normalized.append({"layer": layer, "n": n, "projection": projection, "scale": float(scale)})
        return normalized

    def validate_request(self, request):
        """Validate a queued experiment without loading a model or touching the network."""
        if not isinstance(request, dict):
            raise ValueError("Experiment must be an object")
        edits = self.validate_edits(request.get("edits", []))
        prompts = request.get("prompts")
        if not isinstance(prompts, list) or not 1 <= len(prompts) <= MAX_PROMPTS:
            raise ValueError(f"Provide between 1 and {MAX_PROMPTS} prompts")
        normalized = []
        for i, prompt in enumerate(prompts):
            if not isinstance(prompt, dict) or not isinstance(prompt.get("text"), str) or not prompt["text"].strip():
                raise ValueError("Each prompt needs nonempty text")
            if len(prompt["text"]) > 20000:
                raise ValueError("Each prompt must be at most 20,000 characters")
            label = prompt.get("label", f"Prompt {i + 1}")
            if not isinstance(label, str) or len(label) > 200:
                raise ValueError("Prompt labels must be strings of at most 200 characters")
            normalized.append({"label": label, "text": prompt["text"]})
        chat = request.get("chat", False)
        if not isinstance(chat, bool):
            raise ValueError("chat must be true or false")
        return {"edits": edits, "prompts": normalized, "chat": chat,
                "max_tokens": _integer(request.get("max_tokens", MAX_TOKENS), "max_tokens", 2, MAX_TOKENS),
                "max_new": _integer(request.get("max_new", 0), "max_new", 0, MAX_NEW)}

    def _module(self, layer, projection):
        return getattr(self.rt.lm.layers[layer].mlp, projection + "_proj")

    def _vector(self, module, n, projection):
        """Decode only the requested packed vector; never retain a full decoded matrix."""
        column = projection == "down"
        algorithm = getattr(module, "algorithm", None)
        packed = getattr(module, "packed_weight", None)
        if algorithm == "NVFP4" and packed is not None:
            if column:
                codes = (packed[:, n // 2].long() >> (4 * (n % 2))) & 15
                scales = module.weight_scale[:, n // 16].float()
            else:
                row = packed[n].long()
                codes = torch.stack((row & 15, row >> 4), dim=-1).flatten()[:module.in_features]
                scales = module.weight_scale[n].float().repeat_interleave(16)[:module.in_features]
            values = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                                  device=packed.device, dtype=torch.float32)
            # Match ModelOptLinear.weight's BF16 decoded representation.
            return (values[codes] * scales * module.weight_scale_2.reshape(())).to(torch.bfloat16).float().detach()
        if algorithm == "FP8" and packed is not None:
            value = packed[:, n] if column else packed[n]
            scale = module.weight_scale
            if scale.numel() > 1:
                scale = torch.broadcast_to(scale, packed.shape)
                scale = scale[:, n] if column else scale[n]
            else:
                scale = scale.reshape(())
            return (value.float() * scale).to(torch.bfloat16).float().detach()
        weight = module.weight
        return (weight[:, n] if column else weight[n]).detach().float().clone()

    def inspect(self, layer, n, projection="down", bins=40):
        self.rt.ensure_loaded()
        with self.rt.lock, torch.inference_mode():
            layer, n = self._location(layer, n)
            if projection not in PROJECTIONS:
                raise ValueError("projection must be down, gate, or up")
            bins = _integer(bins, "bins", 4, 128)
            module = self._module(layer, projection)
            vector = self._vector(module, n, projection).cpu().numpy().astype(np.float64)
            if not np.isfinite(vector).all():
                raise ValueError("Selected weight vector contains non-finite values")
            counts, edges = np.histogram(vector, bins=bins)
            ranked = np.argsort(-np.abs(vector), kind="stable")[:24]
            sampled = np.unique(np.linspace(0, len(vector) - 1, min(256, len(vector)), dtype=int))
            return {"layer": layer, "n": n, "projection": projection,
                    "shape": [module.out_features, module.in_features],
                    "axis": "column" if projection == "down" else "row", "length": len(vector),
                    "stats": {"min": float(vector.min()), "max": float(vector.max()), "mean": float(vector.mean()),
                              "std": float(vector.std()), "l2": float(np.linalg.norm(vector)),
                              "zero_fraction": float(np.mean(vector == 0))},
                    "histogram": {"edges": edges.tolist(), "counts": counts.tolist()},
                    "top_dimensions": [{"index": int(i), "value": float(vector[i])} for i in ranked],
                    "samples": [{"index": int(i), "value": float(vector[i])} for i in sampled],
                    "quantization": getattr(module, "algorithm", None) or str(module.weight.dtype)}

    @contextmanager
    def edit_context(self, edits):
        """Apply a temporary linear correction and remove it even when a forward fails."""
        self.rt.ensure_loaded()
        with self.rt.lock, torch.inference_mode():
            edits = self.validate_edits(edits)
            handles = []
            try:
                for edit in edits:
                    if edit["scale"] == 1:
                        continue  # An exact no-op must run the unmodified compute path.
                    module = self._module(edit["layer"], edit["projection"])
                    n, column = edit["n"], edit["projection"] == "down"
                    delta = self._vector(module, n, edit["projection"]) * (edit["scale"] - 1)
                    def apply(mod, args, output, delta=delta, n=n, column=column):
                        x = args[0]
                        if column:
                            correction = x[..., n:n + 1].float() * delta
                            return (output.float() + correction).to(output.dtype)
                        correction = torch.matmul(x.float(), delta)
                        edited = output.clone()
                        edited[..., n] = (edited[..., n].float() + correction).to(output.dtype)
                        return edited
                    handles.append(module.register_forward_hook(apply))
                yield edits
            finally:
                for handle in reversed(handles):
                    handle.remove()

    def connection(self, source, target, edits=None):
        self.rt.ensure_loaded()
        with self.rt.lock, torch.inference_mode():
            if not isinstance(source, dict) or not isinstance(target, dict):
                raise ValueError("source and target must be neuron objects")
            sl, sn = self._location(source.get("layer"), source.get("n"))
            tl, tn = self._location(target.get("layer"), target.get("n"))
            if sl >= tl:
                raise ValueError("The source must be in an earlier layer than the target")
            edits = self.validate_edits(edits if edits is not None else [])
            factors = {(e["layer"], e["n"], e["projection"]): e["scale"] for e in edits}
            down = self._vector(self._module(sl, "down"), sn, "down")
            gate = self._vector(self._module(tl, "gate"), tn, "gate")
            up = self._vector(self._module(tl, "up"), tn, "up")
            gain = 1 + self.rt.lm.layers[tl].post_attention_layernorm.weight.detach().float()
            gate, up = gate * gain, up * gain
            def values(d, g, u):
                gd, ud = torch.dot(g, d), torch.dot(u, d)
                def cosine(a, b):
                    denom = float(a.norm() * b.norm())
                    return float(torch.dot(a, b)) / denom if denom else 0.0
                return {"gate_dot": float(gd), "up_dot": float(ud), "gate_cosine": cosine(g, d),
                        "up_cosine": cosine(u, d), "product": float(gd * ud)}
            before = values(down, gate, up)
            after = values(down * factors.get((sl, sn, "down"), 1),
                           gate * factors.get((tl, tn, "gate"), 1), up * factors.get((tl, tn, "up"), 1))
            return {"source": {"layer": sl, "n": sn}, "target": {"layer": tl, "n": tn}, "edits": edits,
                    "before": before, "after": after, "delta": {k: after[k] - before[k] for k in before},
                    "note": "Direct residual-path weight geometry with the target RMSNorm gain (1 + weight). "
                            "This omits context-dependent RMS scaling, the SiLU derivative, attention, and intervening "
                            "layers. Signed gate/up terms are structural leads, not measured causal effects. "
                            "Only the source down vector and target gate/up vectors affect this pairwise calculation. "
                            "A zero-vector cosine is reported as 0 by convention (the angle is undefined)."}

    @contextmanager
    def _isolated_runtime(self):
        defaults = {"_push": None, "_steer": None, "_heads": None, "_read": None, "_seen": {}, "_capture_all": None,
                    "_capture_from": 0, "_capture_full": None, "_capture_heads": None, "_monitor": None}
        saved = {k: getattr(self.rt, k) for k in defaults if hasattr(self.rt, k)}
        try:
            for key in saved:
                setattr(self.rt, key, defaults[key])
            yield
        finally:
            for key, value in saved.items():
                setattr(self.rt, key, value)

    def _capture(self, ids, baseline=None, cancel=None):
        residuals, means, layers, handles = {}, {}, {}, []
        try:
            for layer, block in enumerate(self.rt.lm.layers):
                def capture_residual(mod, args, output, layer=layer):
                    _check_cancel(cancel)
                    h = _hidden(output)[0].detach()
                    if baseline is None:
                        residuals[layer] = h.cpu().clone()
                    else:
                        old = baseline["residuals"][layer].to(h.device).float()
                        rms = (h.float() - old).square().mean(-1).sqrt()
                        relative = rms / old.square().mean(-1).sqrt().clamp_min(1e-8)
                        if not bool(torch.isfinite(rms).all() and torch.isfinite(relative).all()):
                            raise ValueError("Weight edit produced non-finite residual metrics")
                        layers[layer] = {"layer": layer, "rms_delta": rms.cpu().tolist(),
                                         "relative_rms": relative.cpu().tolist()}
                def capture_mlp(mod, args, layer=layer):
                    means[layer] = args[0][0].detach().float().mean(0).cpu()
                    if not bool(torch.isfinite(means[layer]).all()):
                        raise ValueError("Weight edit produced non-finite neuron activation metrics")
                handles.append(block.register_forward_hook(capture_residual))
                handles.append(block.mlp.down_proj.register_forward_pre_hook(capture_mlp))
            _check_cancel(cancel)
            hidden = _hidden(self.rt.lm(input_ids=torch.tensor([ids], device=self.device), use_cache=False))[0]
            final = hidden.detach().cpu().clone()
        finally:
            for handle in reversed(handles):
                handle.remove()
        if baseline is not None:
            for layer, mean in means.items():
                before = baseline["means"][layer]
                delta = mean - before
                top = delta.abs().topk(min(8, delta.numel())).indices.tolist()
                layers[layer]["top_neurons"] = [
                    {"n": n, "baseline": float(before[n]), "edited": float(mean[n]), "delta": float(delta[n])}
                    for n in top if float(delta[n].abs()) > 0]
        return {"hidden": final, "residuals": residuals, "means": means,
                "layers": [layers[k] for k in sorted(layers)]}

    def _compare_logits(self, baseline, edited, ids, cancel=None):
        tokens = [self.rt.tok.decode([n]) for n in ids]
        rows = [{"position": i, "token": token, "baseline_logprob": None, "edited_logprob": None,
                 "delta_logprob": None, "kl": 0.0} for i, token in enumerate(tokens)]
        divergences, flips, base_losses, edit_losses = [], [], [], []
        last = None
        for start in range(0, len(ids), 16):
            _check_cancel(cancel)
            end = min(start + 16, len(ids))
            p = F.log_softmax(self.rt.model.lm_head(baseline[start:end].to(self.device)).float(), dim=-1)
            q = F.log_softmax(self.rt.model.lm_head(edited[start:end].to(self.device)).float(), dim=-1)
            if not bool(torch.isfinite(p).all() and torch.isfinite(q).all()):
                raise ValueError("Weight edit produced non-finite output probabilities")
            kl = (p.exp() * (p - q)).sum(-1).clamp_min(0).cpu().tolist()
            divergences.extend(kl)
            flips.extend((p.argmax(-1) != q.argmax(-1)).cpu().tolist())
            for offset, position in enumerate(range(start, end)):
                rows[position]["kl"] = kl[offset]
                if position + 1 < len(ids):
                    base_lp, edit_lp = float(p[offset, ids[position + 1]]), float(q[offset, ids[position + 1]])
                    rows[position + 1].update(baseline_logprob=base_lp, edited_logprob=edit_lp,
                                              delta_logprob=edit_lp - base_lp)
                    base_losses.append(-base_lp)
                    edit_losses.append(-edit_lp)
            if end == len(ids):
                last = p[-1].exp().cpu(), q[-1].exp().cpu()
        base_p, edit_p = last
        delta_p = edit_p - base_p
        k = min(10, base_p.numel())
        changed = [n for n in delta_p.abs().topk(k).indices.tolist() if float(delta_p[n]) != 0]
        candidates = set(base_p.topk(k).indices.tolist() + edit_p.topk(k).indices.tolist() + changed)
        candidates = sorted(candidates, key=lambda n: (-float(delta_p[n].abs()), -float(base_p[n]), n))
        base_nll, edit_nll = sum(base_losses) / len(base_losses), sum(edit_losses) / len(edit_losses)
        metrics = {"baseline_nll": base_nll, "edited_nll": edit_nll, "delta_nll": edit_nll - base_nll,
                   "mean_kl": sum(divergences) / len(divergences), "max_kl": max(divergences),
                   "top1_flip_rate": sum(flips) / len(flips)}
        return {"tokens": tokens, "token_metrics": rows, "metrics": metrics,
                "next_tokens": [{"id": n, "token": self.rt.tok.decode([n]), "baseline_prob": float(base_p[n]),
                                 "edited_prob": float(edit_p[n]), "delta_prob": float(delta_p[n])} for n in candidates]}

    def _generate(self, ids, max_new, cancel=None):
        generated = []
        eos = getattr(self.rt.tok, "eos_token_id", None)
        eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
        # The Qwen chat template ends a turn with im_end; tokenizers may expose
        # eos_token_id as im_end or endoftext. Include either when available.
        convert = getattr(self.rt.tok, "convert_tokens_to_ids", None)
        if convert is not None:
            end = convert("<|im_end|>")
            if end is not None and end != getattr(self.rt.tok, "unk_token_id", None):
                eos_ids.add(end)
        if callable(self.rt.model) and hasattr(self.rt.model, "config"):
            # The real Qwen wrapper supplies recurrent/KV caches. Keep each
            # completion's cache inside its corresponding weight-edit context.
            _check_cancel(cancel)
            x = torch.tensor([ids], device=self.device)
            mask = torch.ones_like(x)
            positions = torch.arange(len(ids), device=self.device)[None]
            output = self.rt.model(input_ids=x, attention_mask=mask, position_ids=positions,
                                   use_cache=True, logits_to_keep=1)
            for step in range(max_new):
                _check_cancel(cancel)
                logits = output.logits[0, -1].float()
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Weight edit produced non-finite generation logits")
                token = int(logits.argmax())
                if token in eos_ids:
                    break
                generated.append(token)
                if step + 1 < max_new:
                    mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=-1)
                    positions = positions[:, -1:] + 1
                    output = self.rt.model(input_ids=torch.tensor([[token]], device=self.device),
                                           attention_mask=mask, position_ids=positions,
                                           past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
            return self.rt.tok.decode(generated, skip_special_tokens=True)
        for _ in range(max_new):
            _check_cancel(cancel)
            hidden = _hidden(self.rt.lm(input_ids=torch.tensor([ids + generated], device=self.device), use_cache=False))
            logits = self.rt.model.lm_head(hidden[:, -1:]).float()
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Weight edit produced non-finite generation logits")
            token = int(logits[0, -1].argmax())
            if token in eos_ids:
                break
            generated.append(token)
        return self.rt.tok.decode(generated, skip_special_tokens=True)

    def evaluate(self, request, cancel=None):
        request = self.validate_request(request)
        _check_cancel(cancel)
        self.rt.ensure_loaded()
        started = time.monotonic()
        with self.rt.lock, torch.inference_mode(), self._isolated_runtime():
            edits = self.validate_edits(request["edits"])
            prompts, prepared = [], []
            # Validate every tokenized input before spending time on any forward.
            for prompt in request["prompts"]:
                _check_cancel(cancel)
                ids = (self.rt.chat_ids(prompt["text"]) if request["chat"] else
                       self.rt.tok(prompt["text"], add_special_tokens=False).input_ids)
                ids = list(ids)
                if not 2 <= len(ids) <= request["max_tokens"]:
                    raise ValueError(f"{prompt['label']} has {len(ids)} tokens; provide 2..{request['max_tokens']} "
                                     "tokens including any chat template. Input is never silently truncated.")
                prepared.append((prompt, ids))
            for prompt, ids in prepared:
                _check_cancel(cancel)
                baseline = self._capture(ids, cancel=cancel)
                baseline_output = self._generate(ids, request["max_new"], cancel) if request["max_new"] else None
                with self.edit_context(edits):
                    _check_cancel(cancel)
                    edited = self._capture(ids, baseline=baseline, cancel=cancel)
                    edited_output = self._generate(ids, request["max_new"], cancel) if request["max_new"] else None
                # lm_head is not an editable projection, so distributions can be
                # compared after all intervention hooks are already removed.
                comparison = self._compare_logits(baseline["hidden"], edited["hidden"], ids, cancel)
                entry = {**prompt, **comparison, "token_ids": ids, "token_count": len(ids),
                         "layers": edited["layers"]}
                if request["max_new"]:
                    entry.update(baseline_output=baseline_output, edited_output=edited_output)
                prompts.append(entry)
                del baseline, edited
            _check_cancel(cancel)
        count = sum(p["token_count"] for p in prompts)
        scored = sum(p["token_count"] - 1 for p in prompts)
        weighted = lambda key, loss=False: sum(p["metrics"][key] * (p["token_count"] - int(loss)) for p in prompts) / (scored if loss else count)
        return {"model": MODEL, "revision": MODEL_REVISION, "method": METHOD, "edits": edits,
                "chat": request["chat"], "max_tokens": request["max_tokens"], "max_new": request["max_new"],
                "metric_definitions": {"nll": "Mean negative log probability in nats of input tokens 1..T-1; lower is better.",
                                       "kl": "KL(baseline || edited) in nats over the full next-token vocabulary after each input token, including the last.",
                                       "relative_rms": "RMS(edited block output - baseline block output) / max(RMS(baseline block output), 1e-8), per token.",
                                       "top_neurons": "Largest changes in mean signed MLP activation over the input tokens, before down projection.",
                                       "generation": "Optional independent greedy completions; teacher-forced metrics always use identical original input tokens."},
                "prompts": prompts, "summary": {"prompts": len(prompts), "tokens": count, "scored_tokens": scored,
                    "baseline_nll": weighted("baseline_nll", True), "edited_nll": weighted("edited_nll", True),
                    "delta_nll": weighted("delta_nll", True), "mean_kl": weighted("mean_kl"),
                    "max_kl": max(p["metrics"]["max_kl"] for p in prompts),
                    "top1_flip_rate": weighted("top1_flip_rate"), "elapsed_seconds": time.monotonic() - started}}
