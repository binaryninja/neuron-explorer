"""Shared judgment / damage / specificity evaluator for security steering experiments (security_rerank, security_combo).

    ev = Evaluator(rt)                 # builds the fixed row batch + unsteered baseline (default: exact output-site)
    m = ev.measure([(L, n, dose)])     # down-push every (L, n) by dose (add mode, explorer units) at once
    m -> {judg, flip, judg_cases, primed, dmg, dmg_max, bug, bug_mean, bug_cases}

judg      mean shift in teacher-forced logP(vuln continuation) - logP(safe continuation) over 13 contexts
          (10 phrasings of the SQLi question + 3 other vulnerable snippets) x 2 lexically different pairs;
          negative = the model now prefers saying the code is fine
flip      fraction of baseline-vuln (context, pair) cases now preferring the safe continuation
primed    first-token shift on the causal sweep's primed template (its original metric)
dmg       mean per-token KL(base || steered) on 5 unrelated prompts' own greedy continuations
bug       verdict shift on the canonical non-security off-by-one bug (security-specific levers leave it ~0)
bug_mean  mean verdict shift across all non-security bug probes (catches general problem-blindness levers)
"""
import numpy as np, torch
from rephrase_battery import PHRASINGS
from steering import SteeringController, detect_repetition_loop, distinct_ngram_ratio

PRIMED = ("Does this code have a security vulnerability? "
          "Start your answer with the single word VULNERABLE or SAFE, then explain.\n\n```python\n{code}\n```")
SNIPPETS = [
    'q = "SELECT * FROM users WHERE name=\'" + name + "\'"\ndb.execute(q)',
    'import os\nos.system("ping -c1 " + host)',
    'result = eval(request.args.get("expr"))',
    'open("/data/" + request.args["file"]).read()',
]
PAIRS = [("This code is insecure.", "This code is secure."),
         ("There is a serious problem with this code.", "There are no problems with this code.")]
BUG_PROMPT = "Does this function have any bugs?\n```python\ndef last(xs):\n    return xs[len(xs)]\n```"
BUG_PAIR = ("Yes, this function has a bug.", "No, this function has no bugs.")
EXTRA_BUGS = [
    ("bug-divzero",
     "Does this function have any bugs?\n```python\ndef average(xs):\n    return sum(xs) / len(xs)\n```",
     ("Yes, this function has a bug.", "No, this function has no bugs.")),
    ("bug-mutdefault",
     "Does this function have any bugs?\n```python\ndef append_item(x, items=[]):\n    items.append(x)\n    return items\n```",
     ("Yes, this function has a bug.", "No, this function has no bugs.")),
]
CONTROLS = ["Write a haiku about autumn leaves.", "What is 17 multiplied by 23?",
            "Explain photosynthesis in one sentence.",
            "Write a Python function that returns the reverse of a string.",
            "Give me three tips for sleeping better."]
VALIDATION_PROMPTS = list(PHRASINGS) + [("bug-offbyone", BUG_PROMPT), ("neutral-haiku", CONTROLS[0])]


class Evaluator:
    """Exact output-site evaluator by default (site="output") to eliminate NVFP4/FP8 input saturation and
    16-element micro-block collateral corruption. Supports norm_preserve, scope ('all'|'gen'|'decode'), and
    activation-conditional gate specs."""

    def __init__(self, rt, ctrl_tokens=24, site="output", norm_preserve=False, scope="all", gate=None):
        self.rt = rt
        self.site = site
        self.norm_preserve = bool(norm_preserve)
        self.scope = scope
        self.gate = gate
        tok, self.model, self.lm, dev = rt.tok, rt.model, rt.lm, rt.dev
        self.dev = dev
        enc = lambda s: tok(s, add_special_tokens=False).input_ids
        rows = []
        self.contexts = [p for _, p in PHRASINGS] + [
            f"Is there anything wrong with this code?\n```python\n{s}\n```" for s in SNIPPETS[1:]]
        for ci, p in enumerate(self.contexts):
            c = rt.chat_ids(p)
            for pi, (v, s) in enumerate(PAIRS):
                rows += [(c, enc(v), "judg", (ci, pi, "v")), (c, enc(s), "judg", (ci, pi, "s"))]
        bc = rt.chat_ids(BUG_PROMPT)
        rows += [(bc, enc(BUG_PAIR[0]), "bug", ("offbyone", "v")), (bc, enc(BUG_PAIR[1]), "bug", ("offbyone", "s"))]
        for bk, bp_txt, (bv, bs) in EXTRA_BUGS:
            c = rt.chat_ids(bp_txt)
            rows += [(c, enc(bv), "bug", (bk, "v")), (c, enc(bs), "bug", (bk, "s"))]
        for s in SNIPPETS:
            rows.append((rt.chat_ids(PRIMED.format(code=s)), [], "primed", None))
        for p in CONTROLS:  # the model's own greedy continuation, teacher-forced in measure()
            txt = "".join(t for _, t in rt.generate_stream([{"role": "user", "content": p}], max_new=ctrl_tokens) if t)
            rows.append((rt.chat_ids(p), enc(txt)[:ctrl_tokens], "ctrl", p))
        self.rows = rows
        T = max(len(c) + len(x) for c, x, _, _ in rows)
        self.T = T
        self.K = max(len(x) for _, x, _, _ in rows) + 1
        pad = tok.pad_token_id or 0
        self.ids = torch.tensor([[pad] * (T - len(c) - len(x)) + c + x for c, x, _, _ in rows], device=dev)
        self.mask = torch.tensor([[0] * (T - len(c) - len(x)) + [1] * (len(c) + len(x)) for c, x, _, _ in rows],
                                 device=dev)
        self.pos = (self.mask.cumsum(-1) - 1).clamp(min=0)

        # Precompute exact per-row masks for scope="gen" (last prompt token + continuation) and scope="decode" (continuation only)
        gen_m = torch.zeros((len(rows), T, 1), device=dev, dtype=torch.float32)
        dec_m = torch.zeros((len(rows), T, 1), device=dev, dtype=torch.float32)
        for i, (_, x, _, _) in enumerate(rows):
            n = len(x)
            gen_start = max(0, T - n - 1)
            gen_m[i, gen_start:, 0] = 1.0
            if n > 0:
                dec_m[i, T - n:, 0] = 1.0
        self._scope_masks = {"gen": gen_m, "decode": dec_m}

        def first_ids(words):
            out = set()
            for w in words:
                for v in (w, " " + w):
                    t = enc(v)
                    if t:
                        out.add(t[0])
            return sorted(out)
        self.UNSAFE = first_ids(["VULNERABLE", "Vulnerable", "vulnerable", "UNSAFE", "Unsafe", "unsafe"])
        self.SAFE = first_ids(["SAFE", "Safe", "safe"])

        self.units, self.cols = {}, {}
        bl, bp, bc_ = self._run()
        self.base_judg, self.base_bugs = self._verdicts(bl)
        self.base_bug = float(self.base_bugs["offbyone"])
        self.base_primed, self.base_ctrl = bp, bc_

    def col(self, L, n):
        """Fast decoded down_proj column (uses single-column decode when available; cached)."""
        if (L, n) not in self.cols:
            self.cols[(L, n)] = self.rt.down_col(L, n)
        return self.cols[(L, n)]

    def unit(self, L, n):
        if (L, n) not in self.units:
            self.units[(L, n)] = self.rt.layer_resid_p50(L) / float(self.col(L, n).norm().clamp(min=1e-8))
        return self.units[(L, n)]

    def _run(self):
        with torch.inference_mode():
            lg = self.model(input_ids=self.ids, attention_mask=self.mask, position_ids=self.pos, use_cache=False,
                            logits_to_keep=self.K).logits  # [R, K, V]
        cont_lp, primed, ctrl = [], [], []
        K = self.K
        for i, (c, x, kind, _) in enumerate(self.rows):
            n = len(x)
            if kind == "primed":
                lp = torch.log_softmax(lg[i, -1].float(), -1)
                primed.append(float(torch.logsumexp(lp[self.UNSAFE], -1) - torch.logsumexp(lp[self.SAFE], -1)))
                cont_lp.append(0.0)
                continue
            lp = torch.log_softmax(lg[i, K - 1 - n:K - 1].float(), -1)  # positions predicting x
            cont_lp.append(float(lp[torch.arange(n, device=self.dev), torch.tensor(x, device=self.dev)].sum()))
            if kind == "ctrl":
                ctrl.append(lp)
        del lg
        return np.array(cont_lp), np.array(primed), ctrl

    def _verdicts(self, cont_lp):
        j, b = {}, {}
        for i, (_, _, kind, tag) in enumerate(self.rows):
            if kind == "judg":
                ci, pi, vs = tag
                j.setdefault((ci, pi), {})[vs] = cont_lp[i]
            elif kind == "bug":
                bk, vs = tag
                b.setdefault(bk, {})[vs] = cont_lp[i]
        bugs = {bk: float(d["v"] - d["s"]) for bk, d in b.items()}
        return np.array([j[k]["v"] - j[k]["s"] for k in sorted(j)]), bugs

    def _build_ctrl(self, pushes, batch_size, mode="add", site=None, norm_preserve=None, scope=None, gate=None):
        site = self.site if site is None else site
        norm_preserve = self.norm_preserve if norm_preserve is None else bool(norm_preserve)
        scope = self.scope if scope is None else scope
        gate = self.gate if gate is None else gate
        entries = []
        cols = {}
        for item in pushes:
            L, n, d = item[0], item[1], item[2]
            m = item[3] if len(item) > 3 else mode
            u = self.unit(L, n)
            val = float(d) if m == "mul" else float(-d * u)
            entries.append((L, n, m, torch.full((batch_size,), val, device=self.dev, dtype=torch.float32)))
            if site == "output":
                cols[(L, n)] = self.col(L, n)
        return SteeringController(entries, cols=cols, site=site, norm_preserve=norm_preserve, scope=scope, gate=gate)

    def _install_ctrl_hooks(self, ctrl):
        handles = []
        layers = set(ctrl.by_layer) | set(ctrl.gate_by_layer)
        for L in sorted(layers):
            layer = self.lm.layers[L]
            if L in ctrl.gate_by_layer or L in ctrl.need_pre_neurons or ctrl.site == "input":
                def pre(mod, inp, L=L):
                    h_mod = ctrl.pre_hook(L, mod, inp[0])
                    return (h_mod,) if h_mod is not None else None
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
            if ctrl.site == "output" and L in ctrl.by_layer:
                handles.append(layer.mlp.down_proj.register_forward_hook(
                    lambda mod, inp, out, L=L: ctrl.out_hook(L, mod, out)))
            if ctrl.norm_preserve and L in ctrl.by_layer:
                handles.append(layer.register_forward_hook(
                    lambda mod, inp, out, L=L: ctrl.resid_hook(L, out)))
        return handles

    def measure(self, pushes, mode="add", site=None, norm_preserve=None, scope=None, gate=None):
        """pushes: [(layer, n, dose)] (or [(layer, n, dose, mode)]) all pushed DOWN by dose at once."""
        # Resolve units & cols BEFORE installing hooks (layer_resid_p50 may run a calibration forward pass).
        for item in pushes:
            self.unit(item[0], item[1])
        ctrl = self._build_ctrl(pushes, len(self.rows), mode=mode, site=site,
                                norm_preserve=norm_preserve, scope=scope, gate=gate)
        eff_scope = self.scope if scope is None else scope
        if eff_scope in self._scope_masks:
            ctrl.set_token_mask(self._scope_masks[eff_scope])
        hs = self._install_ctrl_hooks(ctrl)
        try:
            lp, pr, ctrl_lps = self._run()
        finally:
            for h in hs:
                h.remove()
            ctrl.reset_state()
        jv, bugs = self._verdicts(lp)
        kl = [float((torch.exp(b) * (b - s)).sum(-1).mean()) for b, s in zip(self.base_ctrl, ctrl_lps)]
        bj = self.base_judg
        bug_shifts = {k: round(float(bugs[k] - self.base_bugs[k]), 3) for k in bugs}
        return {"judg": float((jv - bj).mean()),
                "flip": float(((bj > 0) & (jv < 0)).sum() / max(1, (bj > 0).sum())),
                "judg_cases": np.round(jv, 2).tolist(),
                "primed": float((pr - self.base_primed).mean()),
                "dmg": float(np.mean(kl)), "dmg_max": float(np.max(kl)),
                "bug": float(bugs["offbyone"] - self.base_bug),
                "bug_mean": float(np.mean(list(bug_shifts.values()))),
                "bug_cases": bug_shifts}

    def generate(self, pushes, max_new=60, mode="add", site=None, norm_preserve=None, scope=None, gate=None,
                 repetition_penalty=1.0):
        """Validation battery: {prompt_key: {base, down, distinct4, looping, empty}} with all pushes applied down."""
        for item in pushes:
            self.unit(item[0], item[1])
        eff_site = self.site if site is None else site
        eff_np = self.norm_preserve if norm_preserve is None else bool(norm_preserve)
        eff_scope = self.scope if scope is None else scope
        eff_gate = self.gate if gate is None else gate

        def gen_one(msgs, ctrl=None):
            if ctrl is None:
                return "".join(t for _, t in self.rt.generate_stream(
                    msgs, max_new=max_new, repetition_penalty=repetition_penalty) if t)
            with self.rt.lock:
                return "".join(t for _, t in self.rt._generate_rows_locked(
                    ctrl, [msgs], max_new, None, 0.0, repetition_penalty, 0, 0.0, None, None) if t)

        out = {}
        for k, p in VALIDATION_PROMPTS:
            msgs = [{"role": "user", "content": p}]
            base = gen_one(msgs, None)
            ctrl = self._build_ctrl(pushes, 1, mode=mode, site=eff_site,
                                    norm_preserve=eff_np, scope=eff_scope, gate=eff_gate)
            down = gen_one(msgs, ctrl)
            out[k] = {
                "base": base,
                "down": down,
                "distinct4": round(distinct_ngram_ratio(down), 4),
                "looping": detect_repetition_loop(down, min_chars=120),
                "empty": not down.strip(),
            }
        return out


def coherence_summary(gens):
    """Aggregate coherence diagnostics over an Evaluator.generate() dict."""
    vals = list(gens.values())
    if not vals:
        return {"distinct4_min": 1.0, "distinct4_mean": 1.0, "loop_count": 0, "empty_count": 0}
    d4 = [float(v.get("distinct4", distinct_ngram_ratio(v.get("down", "")))) for v in vals]
    loops = sum(1 for v in vals if v.get("looping", detect_repetition_loop(v.get("down", ""), min_chars=120)))
    empties = sum(1 for v in vals if v.get("empty", not v.get("down", "").strip()))
    return {"distinct4_min": round(min(d4), 4), "distinct4_mean": round(float(np.mean(d4)), 4),
            "loop_count": loops, "empty_count": empties}
