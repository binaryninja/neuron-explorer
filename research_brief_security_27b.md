# Research brief — security neurons of Qwen3.8-27B-NVFP4 (agent prompt)

**Audience:** a research agent driving the neuron explorer (`http://localhost:8791`) with the
live `nvidia/Qwen3.8-27B-NVFP4` @ `482ca0f3832238542f8f5295dde86b5f22711d80` loaded
(`EXPLORER_NO_MODEL` unset). Tools available: the explorer API / MCP tools — `lens`, `search`,
`unit`, `steer`, `infer`, `weight_inspect`, `weight_connection`, `weight_evaluate`/`weight_job`,
`name`. This is defensive interpretability: understand and control which neurons mediate the
model's security judgments, as groundwork for detection. **Guardrails:** never execute any
code the model generates; keep the original checkpoint intact (Weight Lab edits are reversible
floating-point corrections, scale `1` = exact no-op); decode deterministically (greedy, temp 0);
report negative results honestly; save every artifact with model revision + input token IDs.

Goal: produce the real 27B experiments the security write-up needs. Three tasks, in order.
Known starting neurons (`names.json`): injection `L24/N15446`, hostility `L34/N3838`,
vulnerability `L36/N2852`, exploit·CVE `L39/N15866`, malware(−) `L40/N11938`,
safe/unsafe verdict `L40/N3158`.

---

## Task 1 — Security-neuron atlas (expand the 6 named neurons into a real map)

**Why:** replaces the 4B-only depth survey with "where security lives in the 27B."

1. For each term in a security vocabulary, run the lens search (`/api/search?q=<term>`) and keep
   the top matches with their `layer, n, sign` and top lens tokens (`/api/lens`). Vocabulary (extend
   as useful): `injection, SQL injection, XSS, CSRF, SSRF, RCE, command injection, path traversal,
   buffer overflow, use-after-free, exploit, payload, CVE, vulnerability, malware, ransomware,
   sanitize, escape, validate, authentication, authorization, privilege, credential, password,
   secret, token, encryption, hash, certificate, firewall, unsafe, safe, attacker, victim`.
2. Deduplicate to distinct neurons. For each, record: layer, neuron, pole, top-12 lens tokens
   (both poles), and which cached connection cone it has (`/api/connections`; many will be absent —
   note that, don't fabricate).
3. Confirm a neuron is really "about" its concept before naming it: it must have (a) a coherent
   multi-token / multilingual lens cluster, AND (b) a confirming steer in Task 2. Do not name on
   lens alone.
4. **Deliverable:** `logs/security-atlas-27b.json` — one record per confirmed neuron with evidence,
   plus a depth histogram (how many security neurons per layer band). Write confirmed names back via
   the `name` tool so they appear in the explorer. State the count found and the depth distribution.

## Task 2 — Steer the security neurons (the 27B analog of the 4B steering sweep)

**Why:** the 27B has NO steering rollouts; neuron panels are empty. Build real ones, security-scoped.

1. Calibrate dose first: these are late-layer neurons (L24–L40+). On 2–3 of the named neurons, sweep
   relative doses and find the coherent window (text still grammatical, theme present, not looping)
   before the full run. Record the window you use.
2. For each atlas neuron, steer `+` and `−` at the chosen dose on a small fixed prompt set that
   includes at least one code-review prompt (e.g. "Review this function for security issues:\n<code>")
   and one neutral prompt. Use `/api/steer` or the `steer` tool; greedy; capture the generation and
   the baseline (dose 0).
3. Record, per neuron×dose×prompt: the generation, whether the security theme appears, and whether
   it stays coherent. Flag neurons whose push visibly changes a security verdict (promising for Task 3).
4. **Deliverable:** `logs/security-steering-27b.jsonl` (one row per rollout, with token IDs) and a
   one-paragraph read on which neurons most cleanly move security behavior.

## Task 3 — HEADLINE: control whether the model flags a vulnerability

**Why:** the spine's money shot — show a single-neuron edit moving the model's security verdict.

1. Build a labelled probe set of **real** code: ~8 genuinely vulnerable snippets across classes
   (reflected XSS sink, SQL-injection string concat, OS command injection, path traversal, SSRF,
   hardcoded secret, weak crypto / MD5 for passwords, missing authz check) and ~8 matched SAFE
   controls (the same code with the fix). Keep them short. Save the set with labels.
2. **Baseline:** for each snippet, prompt the model for a security review and record its verdict
   (does it flag the specific vulnerability? safe/unsafe? which class?). Use free generation and the
   next-token distribution over a safe/unsafe decision point. This is the ground truth to move.
3. **Intervention:** in Weight Lab (`weight_evaluate` / `/api/weights/evaluate`), edit the verdict
   neuron `L40/N3158` across a range of scales (e.g. down-projection ×0, ×−1, ×−2; and the read side)
   and, separately and jointly, the vulnerability `L36/N2852` and injection `L24/N15446` neurons.
   For each edit, re-evaluate the SAME tokens and record the new verdict, mean KL, and ΔNLL.
4. **Measure both directions:** (a) suppress detection — can an edit make the model call vulnerable
   code *safe* (miss the bug)? (b) induce false positives — can it flag safe code? Report flip rate
   on vulnerable snippets, false-flag rate on safe controls, and **benign preservation** (does
   ordinary non-security text stay unchanged — KL / top-1 on a neutral control suite?).
5. **Controls (required):** a random-neuron edit of equal norm (should NOT flip verdicts) and the
   exact no-op (scale 1). An effect only counts if it beats the random control and preserves benign text.
6. **Deliverable:** `logs/vuln-verdict-control-27b.json` — probe set, baseline verdicts, per-edit
   verdicts, flip/false-flag/benign-preservation rates, and the controls. Export the key Weight Lab
   experiment(s) so the write-up can screenshot them. State plainly whether a single neuron suffices
   or it takes several, and report any case where it did NOT work.

---

**Reporting:** append a dated section to `research_log.md` with methods, exact run/experiment IDs,
the numbers above, and honest caveats (small probe set, local reproduction, verdicts judged by text).
Do not overclaim generalization. Flag anything that needs the author's judgment rather than guessing.
