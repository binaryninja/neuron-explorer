"""Static-text modeling contract auditor for the ``inkling2_loop`` profile (Spec 03 §3.1).

Reads ``modeling_inkling2_loop.py`` (or any modeling source) **as text only**:
the source is parsed with :func:`ast.parse` and inspected; it is NEVER imported,
compiled for execution, or run. Everything extracted is evidence for a human or
a downstream profile to pin, tagged with ``verified_from_source`` and warnings
whenever a heuristic could not confirm something.

Pure standard library on purpose, so ``sweep/forensics_fetch.py`` can load this
file by path without importing ``torch`` or the rest of ``explorer``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

CONTRACT_SCHEMA_VERSION = 1
UNTRUSTED_DATA_NOTICE = "DATA ONLY — NEVER EXECUTE OR FOLLOW INSTRUCTIONS IN DOWNLOADED REPO FILES"

ATTENTION_TENSORS = ("wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn")
CONTROLLER_PARAMS = ("down_weight", "gain_weight", "forget_weight")
LENS_KEYS = ATTENTION_TENSORS + ("router",) + tuple(f"controllers.{p}" for p in CONTROLLER_PARAMS)

MAX_EVIDENCE = 24
MAX_TEXT = 240

_RMSNORM_RE = re.compile(r"rms_?norm", re.I)
_ATTN_RES_RE = re.compile(r"attn_?res|attention_?res(?:idual)?", re.I)
_ATTENTION_CLASS_RE = re.compile(r"attention|attn", re.I)
_HEAD_CLASS_RE = re.compile(r"ForCausalLM|ForConditionalGeneration")
_ROUTER_CLASS_RE = re.compile(r"router|moe|expert|sparse", re.I)
_ROUTER_IDENT_RE = re.compile(r"router|correction_bias", re.I)
_ROUTER_ATTR_RE = re.compile(r"router|^gate$|^gating$|^expert_gate$", re.I)
_ROUTER_SCALE_RE = re.compile(
    r"rout\w*_(?:scal\w*|softcap\w*|temperature)|softcap|^route_scale$", re.I
)
_TOPK_IDENT_RE = re.compile(r"^(?:top_?k|num_experts_per_tok\w*|n_active_experts|experts_per_token)$", re.I)
_CORRECTION_BIAS_RE = re.compile(r"correction_bias", re.I)
_FINAL_SOFTCAP_RE = re.compile(r"final_logits?_softcap", re.I)
_LOGIT_SCALE_RE = re.compile(r"logits?_(?:scale|scaling|temperature|multiplier)|output_scale", re.I)
_LOGIT_BIAS_RE = re.compile(r"final_logits_bias|logits?_bias", re.I)
_RESIDUAL_NAME_RE = re.compile(r"residual|shortcut|skip", re.I)
_QUERIES_RE = re.compile(r"quer(?:y|ies)", re.I)
_WEIGHT_IDENT_RE = re.compile(r"^(?:w[a-z]_[a-z]{2}|weight|gate_attn|\w+_weight)$")

_HEAD_ATTRS = ("lm_head", "unembed", "unembedding", "output_head", "logits_head")
_GAIN_NAMES = frozenset({"weight", "gamma"})
_HIDDEN_IDENTS = frozenset(
    {"hidden_size", "d_model", "n_embd", "embed_dim", "model_dim", "hidden_dim", "dim_model"}
)
_INIT_FNS = frozenset({"zeros", "ones", "empty", "randn", "rand", "full", "normal", "eye"})
_CAST_METHODS = frozenset(
    {"to", "float", "half", "double", "bfloat16", "type", "type_as", "contiguous", "detach", "clone"}
)
_TRANSPOSE_METHODS = frozenset({"t", "transpose", "permute"})
_WEIGHTED_SUM_CALLS = frozenset({"einsum", "sum", "matmul", "bmm", "tensordot"})
_STACK_CALLS = frozenset({"stack", "cat", "concat", "concatenate"})
_SIMPLE_STMTS = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return, ast.Expr)
_PARAMETRIZE_CALLS = frozenset({"weight_norm", "spectral_norm", "register_parametrization", "orthogonal"})

# Checkpoint-key → runtime-name renames (transformers ``conversion_mapping.py``).
# The upstream file is parsed as text; only ``WeightRenaming(<str>, <str>)`` calls
# with literal string patterns are collected, never evaluated.
DEFAULT_RENAME_MODEL_TYPES = ("inkling2_loop", "inkling2_loop_text")
_RENAME_CLASSES = frozenset({"WeightRenaming"})
MAX_RENAME_DEPTH = 12
# Representative checkpoint keys (the published layout of ``model.safetensors.index.json``).
CHECKPOINT_KEY_TEMPLATES: dict[str, tuple[str, ...]] = {
    **{name: (f"model.llm.layers.0.attn.{name}.weight",) for name in ATTENTION_TENSORS},
    "router": ("model.llm.layers.0.mlp.gate.weight",),
    **{
        f"controllers.{p}": tuple(f"model.llm.layers.0.controllers.{g}.{p}" for g in ("attn", "k", "v", "mlp"))
        for p in CONTROLLER_PARAMS
    },
}


# --------------------------------------------------------------------------- #
# Contract dataclass
# --------------------------------------------------------------------------- #


@dataclass
class Inkling2ModelingContract:
    """JSON-serializable modeling contract extracted from static source text.

    ``residual_lens_whitelist`` invariant: an entry's ``side`` is ``"input"`` or
    ``"output"`` only when ``verified_from_source`` is true; anything the source
    could not confirm fails closed to ``"none"`` (``convention_side`` keeps the
    naming-convention hint for a human reviewer).
    """

    source_path: str | None
    source_sha256: str
    parse_ok: bool
    rmsnorm_formula: dict[str, Any]
    attn_res_equations: dict[str, Any]
    post_head_logit_transforms: dict[str, Any]
    router_transforms: dict[str, Any]
    controller_params: dict[str, Any]
    residual_lens_whitelist: dict[str, dict[str, Any]]
    verified_from_source: bool
    warnings: list[str] = field(default_factory=list)
    source_revision: str | None = None
    checkpoint_key_renames: dict[str, Any] = field(default_factory=dict)
    pinned_config: dict[str, Any] | None = None
    schema_version: int = CONTRACT_SCHEMA_VERSION
    audit_method: str = "static_text_ast_parse_only_never_executed"
    untrusted_data_notice: str = UNTRUSTED_DATA_NOTICE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def lens_side(self, name: str, require_verified: bool = True) -> str:
        """Residual-lens side for ``name``; ``"none"`` unless verified from source."""
        entry = self.residual_lens_whitelist.get(name)
        if entry is None:
            return "none"
        if require_verified and not entry.get("verified_from_source"):
            return "none"
        return entry.get("side", "none")


# --------------------------------------------------------------------------- #
# Small AST helpers (no evaluation, no execution)
# --------------------------------------------------------------------------- #


def _text(node: ast.AST) -> str:
    try:
        text = " ".join(ast.unparse(node).split())
    except Exception:  # pragma: no cover - unparse is total on parsed trees
        text = f"<{type(node).__name__}>"
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "..."


def _evidence(node: ast.AST, scope: str, **extra: Any) -> dict[str, Any]:
    out = {"lineno": getattr(node, "lineno", None), "scope": scope, "text": _text(node)}
    out.update(extra)
    return out


def _cap(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out = []
    for item in sorted(items, key=lambda e: (e.get("lineno") or 0, e.get("text", ""))):
        key = (item.get("lineno"), item.get("text"), item.get("via"))
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out[:MAX_EVIDENCE]


def _last_ident(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _call_name(node: ast.AST | None) -> str | None:
    return _last_ident(node.func) if isinstance(node, ast.Call) else None


def _idents(node: ast.AST) -> set[str]:
    """Names, attribute names, and identifier-like string constants in a subtree."""
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.add(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value.isidentifier():
            out.add(sub.value)
    return out


def _calls(node: ast.AST) -> Iterator[ast.Call]:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            yield sub


def _call_names(node: ast.AST) -> set[str]:
    return {name for name in (_call_name(c) for c in _calls(node)) if name}


def _is_one(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 1
    )


def _simple_stmts(fn: ast.AST) -> list[ast.stmt]:
    out = []
    for node in ast.walk(fn):
        if not isinstance(node, _SIMPLE_STMTS):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring / bare constant
        out.append(node)
    return sorted(out, key=lambda n: (n.lineno, n.col_offset))


def _is_self_attr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def _unwrap(node: ast.AST) -> tuple[ast.AST, bool]:
    """Strip dtype casts / transposes around a tensor operand → (base, transposed)."""
    transposed = False
    for _ in range(8):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _CAST_METHODS:
                node = node.func.value
                continue
            if node.func.attr in _TRANSPOSE_METHODS:
                transposed = not transposed
                node = node.func.value
                continue
        if isinstance(node, ast.Attribute) and node.attr in ("T", "mT"):
            transposed = not transposed
            node = node.value
            continue
        break
    return node, transposed


def _common_class_prefix(names: list[str]) -> str:
    """Shared CamelCase model prefix of the class names, so ``Moe`` in a model name is not a match."""
    if len(names) < 3:
        return ""
    prefix = names[0]
    for name in names[1:]:
        while not name.startswith(prefix):
            prefix = prefix[:-1]
    while prefix and not all(n[len(prefix):][:1].isupper() for n in names if n != prefix):
        prefix = prefix[:-1]
    return prefix


@dataclass
class _Func:
    scope: str
    cls: ast.ClassDef | None
    node: ast.AST

    @property
    def name(self) -> str:
        return self.node.name  # type: ignore[attr-defined]


@dataclass
class _AttrDef:
    attr: str
    scope: str
    cls: ast.ClassDef | None
    stmt: ast.AST
    value: ast.AST | None
    via: str  # "assign" | "register_buffer" | "register_parameter"


class _Index:
    """Flat index of classes, functions, and ``self.<attr> = ...`` definitions."""

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.classes: list[ast.ClassDef] = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        self.funcs: list[_Func] = []
        fn_types = (ast.FunctionDef, ast.AsyncFunctionDef)
        for cls in self.classes:
            for item in cls.body:
                if isinstance(item, fn_types):
                    self.funcs.append(_Func(f"{cls.name}.{item.name}", cls, item))
        for item in tree.body:
            if isinstance(item, fn_types):
                self.funcs.append(_Func(item.name, None, item))
        self.prefix = _common_class_prefix([c.name for c in self.classes])
        self.attr_defs: list[_AttrDef] = []
        self._envs: dict[str, dict[str, ast.AST]] = {}
        for fn in self.funcs:
            env = self._envs.setdefault(fn.scope, {})
            cls_env = self._envs.setdefault(f"class:{fn.cls.name}" if fn.cls else "module", {})
            for stmt in _simple_stmts(fn.node):
                self._index_stmt(fn, stmt, env, cls_env)

    def _index_stmt(
        self, fn: _Func, stmt: ast.AST, env: dict[str, ast.AST], cls_env: dict[str, ast.AST]
    ) -> None:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            name = _call_name(call)
            if (
                name in ("register_buffer", "register_parameter")
                and call.args
                and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, str)
            ):
                value = call.args[1] if len(call.args) > 1 else None
                self.attr_defs.append(_AttrDef(call.args[0].value, fn.scope, fn.cls, stmt, value, name))
            return
        else:
            return
        if isinstance(target, ast.Name):
            env.setdefault(target.id, value)
        elif _is_self_attr(target):
            cls_env.setdefault(f"self.{target.attr}", value)
            self.attr_defs.append(_AttrDef(target.attr, fn.scope, fn.cls, stmt, value, "assign"))

    def short(self, cls: ast.ClassDef | None) -> str:
        """Class name without the shared model prefix (``GlmMoeDsaRMSNorm`` → ``RMSNorm``)."""
        if cls is None:
            return ""
        return cls.name[len(self.prefix):] or cls.name

    def env_for(self, d: _AttrDef) -> dict[str, ast.AST]:
        env = dict(self._envs.get(f"class:{d.cls.name}" if d.cls else "module", {}))
        env.update(self._envs.get(d.scope, {}))
        return env

    def methods(self, cls: ast.ClassDef) -> list[_Func]:
        return [f for f in self.funcs if f.cls is cls]

    def defs_named(self, attr: str) -> list[_AttrDef]:
        return [d for d in self.attr_defs if d.attr == attr]


# --------------------------------------------------------------------------- #
# Tensor definition / shape / orientation analysis (shared by several sections)
# --------------------------------------------------------------------------- #


def _parse_def(d: _AttrDef) -> dict[str, Any]:
    """Classify ``self.x = nn.Linear(...)`` / ``nn.Parameter(torch.zeros(...))`` etc."""
    value = d.value
    out: dict[str, Any] = {"kind": "other", "in": None, "out": None, "dims": None, "init": None, "bias": None}
    if d.via == "register_buffer":
        out["kind"] = "buffer"
        inner = value
    elif isinstance(value, ast.Call) and _call_name(value) == "Linear":
        kw = {k.arg: k.value for k in value.keywords if k.arg}
        args = list(value.args)
        out["kind"] = "linear"
        out["in"] = args[0] if len(args) > 0 else kw.get("in_features")
        out["out"] = args[1] if len(args) > 1 else kw.get("out_features")
        bias_node = args[2] if len(args) > 2 else kw.get("bias")
        if bias_node is None:
            out["bias"] = True  # nn.Linear default
        elif isinstance(bias_node, ast.Constant) and isinstance(bias_node.value, bool):
            out["bias"] = bias_node.value
        else:
            out["bias"] = f"expr:{_text(bias_node)}"
        return out
    elif isinstance(value, ast.Call) and _call_name(value) in ("Parameter", "Buffer"):
        out["kind"] = "parameter" if _call_name(value) == "Parameter" else "buffer"
        inner = value.args[0] if value.args else None
    else:
        return out
    if isinstance(inner, ast.Call) and _call_name(inner) in _INIT_FNS:
        out["init"] = _call_name(inner)
        args = list(inner.args)
        if out["init"] == "full":
            args = args[:1]
        if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
            args = list(args[0].elts)
        out["dims"] = args
    return out


def _dim_kind(node: ast.AST | None, env: dict[str, ast.AST], depth: int = 0) -> str:
    """Classify a dimension expression: ``hidden`` | ``hidden_multiple`` | ``other``."""
    if node is None or depth > 6:
        return "other"
    if isinstance(node, ast.Name):
        alias = env.get(node.id)
        if alias is not None and alias is not node:
            resolved = _dim_kind(alias, env, depth + 1)
            if resolved != "other":
                return resolved
        return "hidden" if node.id in _HIDDEN_IDENTS else "other"
    if isinstance(node, ast.Attribute):
        if _is_self_attr(node):
            alias = env.get(f"self.{node.attr}")
            if alias is not None and alias is not node:
                resolved = _dim_kind(alias, env, depth + 1)
                if resolved != "other":
                    return resolved
        return "hidden" if node.attr in _HIDDEN_IDENTS else "other"
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add)):
        kinds = {_dim_kind(node.left, env, depth + 1), _dim_kind(node.right, env, depth + 1)}
        if "hidden" in kinds or "hidden_multiple" in kinds:
            return "hidden_multiple"
    return "other"


def _einsum_orientation(call: ast.Call, operand_index: int) -> str | None:
    spec_node = call.args[0]
    if not (isinstance(spec_node, ast.Constant) and isinstance(spec_node.value, str)):
        return None
    spec = spec_node.value.replace(" ", "")
    if "->" not in spec:
        return None
    ins, out = spec.split("->", 1)
    in_specs = ins.split(",")
    if operand_index >= len(in_specs):
        return None
    letters = in_specs[operand_index].replace("...", "")
    if len(letters) != 2:
        return None
    first_kept, second_kept = letters[0] in out, letters[1] in out
    if not first_kept and second_kept:
        return "in_out"  # first weight dim is contracted with the input
    if first_kept and not second_kept:
        return "out_in"
    return None


def _flip(orientation: str | None, transposed: bool) -> str | None:
    if orientation is None or not transposed:
        return orientation
    return "in_out" if orientation == "out_in" else "out_in"


def _find_uses(
    idx: _Index, attr: str, classes: frozenset[str] | None = None
) -> list[dict[str, Any]]:
    """Where a tensor attribute is applied, and what that implies about its layout.

    ``classes`` restricts the search to methods of those classes (used when a
    checkpoint key was resolved to a generic runtime attribute such as
    ``linear`` that many unrelated classes define).
    """
    uses: list[dict[str, Any]] = []

    def matches(node: ast.AST) -> tuple[bool, bool]:
        base, transposed = _unwrap(node)
        return _last_ident(base) == attr, transposed

    for fn in idx.funcs:
        if classes is not None and (fn.cls is None or fn.cls.name not in classes):
            continue
        for node in ast.walk(fn.node):
            orientation: str | None = None
            how: str | None = None
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == attr:
                    how = "module_call"
                elif name == "linear" and len(node.args) >= 2:
                    hit, tr = matches(node.args[1])
                    if hit:
                        how, orientation = "F.linear", _flip("out_in", tr)
                elif name == "einsum" and len(node.args) >= 2:
                    for i, operand in enumerate(node.args[1:]):
                        hit, tr = matches(operand)
                        if hit:
                            how, orientation = "einsum", _flip(_einsum_orientation(node, i), tr)
                elif name == "matmul" and len(node.args) == 2:
                    left, ltr = matches(node.args[0])
                    right, rtr = matches(node.args[1])
                    if right:
                        how, orientation = "matmul", _flip("in_out", rtr)
                    elif left:
                        how, orientation = "matmul", _flip("out_in", ltr)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                left, ltr = matches(node.left)
                right, rtr = matches(node.right)
                if right:
                    how, orientation = "matmul", _flip("in_out", rtr)
                elif left:
                    how, orientation = "matmul", _flip("out_in", ltr)
            if how:
                uses.append(_evidence(node, fn.scope, how=how, orientation=orientation))
    return uses


def _convention_side(name: str) -> str | None:
    """Naming-convention hint only (``w?_du`` reads d_model, ``w?_ud`` writes it)."""
    m = re.search(r"_([a-z])([a-z])$", name)
    if not m:
        return None
    a, b = m.groups()
    if a == "d" and b != "d":
        return "input"
    if b == "d" and a != "d":
        return "output"
    return None


def _lens_entry(
    idx: _Index,
    name: str,
    defs: list[_AttrDef],
    attr: str,
    hint: str | None,
    classes: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Derive a fail-closed residual-lens side for one tensor family."""
    entry: dict[str, Any] = {
        "side": "none",
        "verified_from_source": False,
        "convention_side": hint,
        "basis": "definition_not_found",
        "definition": None,
        "orientation": None,
        "use_evidence": [],
        "warnings": [],
    }
    warn = entry["warnings"].append
    if not defs:
        warn(f"{name}: no `self.{attr} = ...` definition found in source; lens side fails closed to 'none'")
        return entry

    uses = _find_uses(idx, attr, classes)
    entry["use_evidence"] = _cap(uses)
    orientations = {u["orientation"] for u in uses if u["orientation"]}
    candidates: list[tuple[str, bool, str]] = []
    definitions = []
    for d in defs:
        parsed = _parse_def(d)
        env = idx.env_for(d)
        record: dict[str, Any] = {
            "scope": d.scope,
            "lineno": getattr(d.stmt, "lineno", None),
            "text": _text(d.stmt),
            "kind": parsed["kind"],
        }
        in_node = out_node = None
        if parsed["kind"] == "linear":
            in_node, out_node = parsed["in"], parsed["out"]
            record["bias"] = parsed["bias"]
        elif parsed["kind"] in ("parameter", "buffer") and parsed["dims"] is not None:
            dims = parsed["dims"]
            record["shape"] = [_text(x) for x in dims]
            record["init"] = parsed["init"]
            if len(dims) == 1:
                definitions.append(record)
                candidates.append(("none", True, "1-D parameter (elementwise); no matrix lens"))
                continue
            if len(dims) != 2:
                definitions.append(record)
                candidates.append(("none", False, f"{len(dims)}-D parameter; lens side not derivable"))
                continue
            if all(_dim_kind(x, env) == "other" for x in dims):
                definitions.append(record)
                candidates.append(("none", True, "no hidden-size dimension on either side"))
                continue
            if len(orientations) == 1:
                orientation = next(iter(orientations))
                entry["orientation"] = orientation
                out_node, in_node = (dims[0], dims[1]) if orientation == "out_in" else (dims[1], dims[0])
            else:
                definitions.append(record)
                reason = "conflicting" if orientations else "no F.linear/einsum/matmul use found"
                candidates.append(("none", False, f"2-D parameter orientation not determinable ({reason})"))
                continue
        else:
            definitions.append(record)
            candidates.append(("none", False, f"unrecognized definition form: {record['text']}"))
            continue
        in_kind, out_kind = _dim_kind(in_node, env), _dim_kind(out_node, env)
        record.update(
            {"in_dim": _text(in_node) if in_node is not None else None, "in_dim_kind": in_kind,
             "out_dim": _text(out_node) if out_node is not None else None, "out_dim_kind": out_kind}
        )
        definitions.append(record)
        if in_kind == "hidden" and out_kind == "hidden":
            candidates.append(("none", False, "both dims are hidden-size (square); side ambiguous"))
        elif in_kind == "hidden":
            candidates.append(("input", True, "input dim is hidden-size (reads the residual stream)"))
        elif out_kind == "hidden":
            candidates.append(("output", True, "output dim is hidden-size (writes the residual stream)"))
        elif "hidden_multiple" in (in_kind, out_kind):
            which = "input" if in_kind == "hidden_multiple" else "output"
            candidates.append(
                ("none", False, f"{which} dim is a multiple/sum of hidden-size (concatenated states?); confirm manually")
            )
        else:
            candidates.append(("none", True, "no hidden-size dimension on either side"))

    entry["definition"] = definitions[0] if len(definitions) == 1 else definitions
    sides = {c[0] for c in candidates}
    if len(sides) > 1:
        warn(f"{name}: {len(defs)} definitions disagree on lens side {sorted(sides)}; fails closed to 'none'")
        entry["basis"] = "conflicting_definitions"
        return entry
    side, verified, basis = candidates[0]
    verified = verified and all(c[1] for c in candidates)
    entry.update({"side": side if verified else "none", "verified_from_source": verified, "basis": basis})
    if not verified:
        warn(f"{name}: {basis}; lens side fails closed to 'none'")
    elif hint and side != hint:
        warn(f"{name}: source-derived side '{side}' contradicts naming-convention hint '{hint}'")
    return entry


# --------------------------------------------------------------------------- #
# Section 1 — RMSNorm gain formula
# --------------------------------------------------------------------------- #


def _rmsnorm_scan(fns: list[_Func]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    one_plus, plain = [], []
    for fn in fns:
        if fn.name in ("__init__", "extra_repr", "reset_parameters", "__repr__"):
            continue
        for node in ast.walk(fn.node):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                for const, other in ((node.left, node.right), (node.right, node.left)):
                    if _is_one(const) and _idents(other) & _GAIN_NAMES:
                        one_plus.append(_evidence(node, fn.scope))
        for stmt in _simple_stmts(fn.node):
            if _idents(stmt) & _GAIN_NAMES:
                plain.append(_evidence(stmt, fn.scope))
    return one_plus, plain


def _audit_rmsnorm(idx: _Index) -> dict[str, Any]:
    warnings: list[str] = []
    found = []
    targets: list[tuple[str, list[_Func], ast.ClassDef | None]] = []
    for cls in idx.classes:
        if _RMSNORM_RE.search(idx.short(cls)):
            targets.append((cls.name, idx.methods(cls), cls))
    for fn in idx.funcs:
        if fn.cls is None and _RMSNORM_RE.search(fn.name):
            targets.append((fn.name, [fn], None))

    for scope, fns, cls in targets:
        one_plus, plain = _rmsnorm_scan(fns)
        if one_plus:
            formula, expr, evidence = "zero_centered", one_plus[0]["text"], one_plus
        elif plain:
            formula, expr, evidence = "standard", "weight", plain
        else:
            formula, expr, evidence = "no_gain_found", None, []
        init = None
        if cls is not None:
            for d in idx.attr_defs:
                if d.cls is cls and d.attr in _GAIN_NAMES:
                    init = _parse_def(d)["init"]
            if formula == "no_gain_found" and not any(f.name == "forward" for f in fns):
                bases = [_text(b) for b in cls.bases]
                warnings.append(f"{scope} defines no forward(); gain formula inherited from {bases} — audit that source")
        consistent = not (
            (formula == "zero_centered" and init == "ones") or (formula == "standard" and init == "zeros")
        )
        if not consistent:
            warnings.append(f"{scope}: gain formula '{formula}' contradicts weight init torch.{init}(...)")
        found.append(
            {"scope": scope, "formula": formula, "gain_expression": expr, "weight_init": init,
             "init_consistent": consistent, "evidence": _cap(evidence)}
        )

    decided = {f["formula"] for f in found if f["formula"] != "no_gain_found"}
    if not found:
        formula = "unknown"
        warnings.append("no RMSNorm class or function found in source")
    elif len(decided) == 1:
        formula = decided.pop()
    elif not decided:
        formula = "unknown"
        warnings.append("RMSNorm found but no gain (`weight`) use detected in its forward path")
    else:
        formula = "mixed"
        warnings.append("multiple RMSNorm definitions use different gain formulas; resolve per tensor key")
    verified = formula in ("zero_centered", "standard") and all(f["init_consistent"] for f in found)
    gain = {"zero_centered": "1 + weight", "standard": "weight"}.get(formula)
    return {"formula": formula, "gain": gain, "definitions": found,
            "verified_from_source": verified, "warnings": warnings}


# --------------------------------------------------------------------------- #
# Section 2 — attn_res block-state aggregation
# --------------------------------------------------------------------------- #


def _audit_attn_res(idx: _Index) -> dict[str, Any]:
    warnings: list[str] = []
    scoped: list[_Func] = []
    classes, functions = [], []
    for cls in idx.classes:
        if _ATTN_RES_RE.search(idx.short(cls)):
            classes.append(cls.name)
    dedicated: set[str] = set()
    for fn in idx.funcs:
        in_class = fn.cls is not None and _ATTN_RES_RE.search(idx.short(fn.cls))
        refs = any(_ATTN_RES_RE.search(i) for i in _idents(fn.node))
        if in_class or _ATTN_RES_RE.search(fn.name) or refs:
            scoped.append(fn)
            if _ATTN_RES_RE.search(fn.name) or in_class:
                functions.append(fn.scope)
                dedicated.add(fn.scope)

    equations, ops_seen, block_refs = [], set(), []
    for fn in scoped:
        for stmt in _simple_stmts(fn.node):
            ids, calls = _idents(stmt), _call_names(stmt)
            if fn.scope not in dedicated and not any(_ATTN_RES_RE.search(i) for i in ids):
                continue  # in shared functions only statements that touch attn_res count
            ops = []
            # Fused attention computes softmax(QK^T) V without a visible
            # softmax call. Restrict dispatcher detection to residual aggregation.
            fused = False
            if fn.scope in dedicated and fn.name == "forward":
                for call in _calls(stmt):
                    if _call_name(call) == "scaled_dot_product_attention":
                        fused = True
                    elif _call_name(call) == "attention_interface" and len(call.args) >= 4:
                        key, value = call.args[2:4]
                        fused |= ast.dump(key) == ast.dump(value)
            if fused or calls & {"softmax", "log_softmax"}:
                ops.append("softmax")
            if fused or calls & _WEIGHTED_SUM_CALLS or any(
                isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult) for n in ast.walk(stmt)
            ):
                ops.append("weighted_sum")
            if calls & _STACK_CALLS:
                ops.append("stack")
            if any(_QUERIES_RE.search(i) for i in ids):
                ops.append("queries")
            if "n_layers_per_attn_res_block" in ids:
                ops.append("block_size")
            if ops or any(_ATTN_RES_RE.search(i) for i in ids):
                equations.append(_evidence(stmt, fn.scope, ops=ops))
                ops_seen.update(ops)
    for fn in idx.funcs:
        for node in ast.walk(fn.node):
            if _last_ident(node) == "n_layers_per_attn_res_block" or (
                isinstance(node, ast.Constant) and node.value == "n_layers_per_attn_res_block"
            ):
                block_refs.append({"lineno": node.lineno, "scope": fn.scope})

    plain_adds = []
    for fn in idx.funcs:
        for stmt in _simple_stmts(fn.node):
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add):
                if _last_ident(stmt.target) in ("hidden_states", "x", "h", "hidden", "resid", "residual"):
                    plain_adds.append(_evidence(stmt, fn.scope))
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.BinOp) and isinstance(stmt.value.op, ast.Add):
                operands = (_last_ident(stmt.value.left), _last_ident(stmt.value.right))
                if any(o and _RESIDUAL_NAME_RE.search(o) for o in operands):
                    plain_adds.append(_evidence(stmt, fn.scope))

    has_attn_res = bool(scoped)
    softmax_weighted = "softmax" in ops_seen and ("weighted_sum" in ops_seen or "queries" in ops_seen)
    if softmax_weighted:
        aggregation, non_additive, verified = "softmax_weighted_block_aggregation", True, True
    elif has_attn_res:
        aggregation, non_additive, verified = "attn_res_present_unclassified", None, False
        warnings.append("attn_res code found but no softmax-weighted aggregation recognized; read the equations manually")
    elif plain_adds:
        aggregation, non_additive, verified = "plain_residual_add", False, True
        warnings.append("no attn_res code found; residual stream appears plainly additive (unexpected for inkling2_loop)")
    else:
        aggregation, non_additive, verified = "unknown", None, False
        warnings.append("neither attn_res aggregation nor plain residual adds found")
    if has_attn_res and not block_refs:
        warnings.append("attn_res code found without any n_layers_per_attn_res_block reference")
    return {
        "aggregation": aggregation,
        "residual_stream_non_additive": non_additive,
        "attn_res_classes": classes,
        "attn_res_functions": sorted(set(functions)),
        "operations": sorted(ops_seen),
        "uses_queries": "queries" in ops_seen,
        "uses_softmax": "softmax" in ops_seen,
        "uses_weighted_sum": "weighted_sum" in ops_seen,
        "n_layers_per_attn_res_block_refs": block_refs[:MAX_EVIDENCE],
        "equations": _cap(equations),
        "plain_residual_adds": _cap(plain_adds),
        "verified_from_source": verified,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Section 3 — post-head logit transforms
# --------------------------------------------------------------------------- #


def _softcap_equation(expr: ast.AST, inputs: set[str], caps: set[str]) -> bool:
    """Recognize cap * tanh(x / cap), including the Tensor.tanh() spelling."""
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Mult):
        return False
    for tanh, cap in ((expr.left, expr.right), (expr.right, expr.left)):
        if _call_name(tanh) != "tanh" or not _is_self_attr(cap) or cap.attr not in caps:
            continue
        arg = tanh.args[0] if tanh.args else getattr(tanh.func, "value", None)
        if (isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Div)
                and ast.dump(arg.right) == ast.dump(cap)
                and isinstance(arg.left, ast.Name) and arg.left.id in inputs):
            return True
    return False


def _delegated_softcap(idx: _Index, head: _Func) -> list[dict[str, Any]]:
    """Trace a post-logits module call to a local, config-parameterized tanh cap."""
    evidence = []
    for stmt in _simple_stmts(head.node):
        call = getattr(stmt, "value", None)
        if not isinstance(call, ast.Call) or not _is_self_attr(call.func):
            continue
        if not (isinstance(stmt, ast.Return) or
                (isinstance(stmt, ast.Assign) and any("logits" in _idents(t) for t in stmt.targets))):
            continue
        if not any("logits" in _idents(arg) or set(_HEAD_ATTRS) & _call_names(arg) for arg in call.args):
            continue
        for d in idx.defs_named(call.func.attr):
            if d.cls is not head.cls or not isinstance(d.value, ast.Call):
                continue
            methods = {f.name: f for f in idx.funcs if f.cls and f.cls.name == _call_name(d.value)}
            if "__init__" not in methods or "forward" not in methods:
                continue
            init, forward = methods["__init__"], methods["forward"]
            args = dict(zip((p.arg for p in init.node.args.args[1:]), d.value.args))
            args.update({kw.arg: kw.value for kw in d.value.keywords})
            params = {name for name, arg in args.items() if _FINAL_SOFTCAP_RE.search(_last_ident(arg) or "")}
            caps = {a.attr for a in idx.attr_defs if a.scope == init.scope
                    and isinstance(a.value, ast.Name) and a.value.id in params}
            inputs = {p.arg for p in forward.node.args.args[1:]}
            for ret in _simple_stmts(forward.node):
                if isinstance(ret, ast.Return) and _softcap_equation(ret.value, inputs, caps):
                    evidence.append(_evidence(ret, forward.scope, in_head_forward=True, tanh=True,
                                              via=head.scope, call=_text(call)))
    return evidence


def _audit_post_head(idx: _Index) -> dict[str, Any]:
    warnings: list[str] = []
    head_classes = [c for c in idx.classes if _HEAD_CLASS_RE.search(c.name)]
    forwards = [f for f in idx.funcs if f.cls in head_classes and f.name == "forward"]
    if not head_classes:
        warnings.append("no *ForCausalLM / *ForConditionalGeneration class found")
    for cls in head_classes:
        if not any(f.cls is cls for f in forwards):
            warnings.append(f"{cls.name} defines no forward(); logit path inherited — audit the base class")

    softcap_ev = []
    for fn in idx.funcs:
        if not any(_FINAL_SOFTCAP_RE.search(i) for i in _idents(fn.node)):
            continue
        for stmt in _simple_stmts(fn.node):
            ids = _idents(stmt)
            is_tanh = "tanh" in _call_names(stmt)
            if any(_FINAL_SOFTCAP_RE.search(i) for i in ids) or (is_tanh and any("logit" in i for i in ids)):
                softcap_ev.append(_evidence(stmt, fn.scope, in_head_forward=fn in forwards, tanh=is_tanh))
    for fn in forwards:
        softcap_ev.extend(_delegated_softcap(idx, fn))
    softcap_referenced = any(_FINAL_SOFTCAP_RE.search(i) for i in _idents(idx.tree))
    applied_heads = {e.get("via", e["scope"]) for e in softcap_ev if e["in_head_forward"] and e["tanh"]}
    softcap_applied = bool(forwards) and all(f.scope in applied_heads for f in forwards)
    if softcap_referenced and not softcap_applied:
        warnings.append("final_logit_softcapping is referenced but no tanh application was found in a head forward()")

    head_defs = []
    for d in idx.attr_defs:
        if d.attr in _HEAD_ATTRS:
            parsed = _parse_def(d)
            head_defs.append({"attr": d.attr, "scope": d.scope, "lineno": getattr(d.stmt, "lineno", None),
                              "kind": parsed["kind"], "bias": parsed["bias"], "text": _text(d.stmt)})
    biases = {h["bias"] for h in head_defs if h["kind"] == "linear"}
    lm_head_bias: Any = None
    if len(biases) == 1:
        lm_head_bias = biases.pop()
    elif len(biases) > 1:
        lm_head_bias = "conflicting"
        warnings.append("multiple output-head definitions disagree on bias")
    if not head_defs:
        warnings.append("no lm_head / unembed definition found")
    elif lm_head_bias is None:
        warnings.append("output head is not an nn.Linear; bias could not be determined")

    head_call, scaling, bias_add = False, [], []
    for fn in forwards:
        for call in _calls(fn.node):
            if isinstance(call.func, ast.Attribute) and call.func.attr in _HEAD_ATTRS:
                head_call = True
        for stmt in _simple_stmts(fn.node):
            ids = _idents(stmt)
            if any(_FINAL_SOFTCAP_RE.search(i) for i in ids):
                continue
            target = None
            op = None
            if isinstance(stmt, ast.AugAssign):
                target, op = _last_ident(stmt.target), stmt.op
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.value, ast.BinOp):
                target, op = _last_ident(stmt.targets[0]), stmt.value.op
            named_scale = any(_LOGIT_SCALE_RE.search(i) for i in ids)
            named_bias = any(_LOGIT_BIAS_RE.search(i) for i in ids)
            on_logits = bool(target and "logits" in target)
            if (on_logits and isinstance(op, (ast.Mult, ast.Div, ast.Pow))) or named_scale:
                scaling.append(_evidence(stmt, fn.scope))
            elif (on_logits and isinstance(op, (ast.Add, ast.Sub))) or named_bias:
                bias_add.append(_evidence(stmt, fn.scope))
    if forwards and not head_call:
        warnings.append("head forward() does not call lm_head/unembed directly; logits are produced elsewhere")

    transforms = []
    if softcap_applied:
        transforms.append("final_logit_softcapping")
    if lm_head_bias not in (False, None):
        transforms.append("lm_head_bias")
    if scaling:
        transforms.append("logit_scaling")
    if bias_add:
        transforms.append("logit_bias_add")
    verified = bool(forwards) and bool(head_defs) and lm_head_bias not in (None, "conflicting") and not (
        softcap_referenced and not softcap_applied
    )
    return {
        "head_classes": [c.name for c in head_classes],
        "final_logit_softcapping": {"referenced": softcap_referenced, "applied_in_head_forward": softcap_applied,
                                    "evidence": _cap(softcap_ev)},
        "lm_head": {"definitions": head_defs[:MAX_EVIDENCE], "bias": lm_head_bias,
                    "called_in_head_forward": head_call},
        "logit_scaling": {"detected": bool(scaling), "evidence": _cap(scaling)},
        "logit_bias_add": {"detected": bool(bias_add), "evidence": _cap(bias_add)},
        "transforms": transforms,
        "plain_unembed_only": verified and not transforms,
        "verified_from_source": verified,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Section 4 — router transforms
# --------------------------------------------------------------------------- #


def _router_scope(idx: _Index) -> tuple[list[ast.ClassDef], list[_Func]]:
    classes = []
    for cls in idx.classes:
        if _ATTN_RES_RE.search(idx.short(cls)) or _HEAD_CLASS_RE.search(cls.name):
            continue
        named = bool(_ROUTER_CLASS_RE.search(idx.short(cls)))
        if named or any(_ROUTER_IDENT_RE.search(i) for i in _idents(cls)):
            classes.append(cls)
    return classes, [f for f in idx.funcs if f.cls in classes]


def _router_projection_defs(idx: _Index, classes: list[ast.ClassDef]) -> list[_AttrDef]:
    out = []
    for d in idx.attr_defs:
        if d.cls not in classes or _CORRECTION_BIAS_RE.search(d.attr) or "bias" in d.attr.lower():
            continue
        parsed = _parse_def(d)
        router_named_class = bool(re.search(r"router", idx.short(d.cls), re.I))
        if _ROUTER_ATTR_RE.search(d.attr) and parsed["kind"] in ("linear", "parameter"):
            out.append(d)
        elif router_named_class and (
            parsed["kind"] == "linear" or (parsed["kind"] == "parameter" and d.attr in ("weight", "proj", "classifier"))
        ):
            out.append(d)
    return out


def _audit_router(idx: _Index) -> dict[str, Any]:
    warnings: list[str] = []
    classes, fns = _router_scope(idx)
    proj_defs = _router_projection_defs(idx, classes)
    projections = []
    bias_values = set()
    for d in proj_defs:
        parsed = _parse_def(d)
        projections.append({"attr": d.attr, "scope": d.scope, "lineno": getattr(d.stmt, "lineno", None),
                            "kind": parsed["kind"], "bias": parsed["bias"], "text": _text(d.stmt)})
        if parsed["kind"] == "linear":
            bias_values.add(parsed["bias"])

    bias_ev, correction_ev, correction_defs, scale_ev, score_fns, topk_ev, renorm_ev = [], [], [], [], set(), [], []
    for d in idx.attr_defs:
        if d.cls in classes and _CORRECTION_BIAS_RE.search(d.attr):
            correction_defs.append({"attr": d.attr, "scope": d.scope, "kind": _parse_def(d)["kind"],
                                    "lineno": getattr(d.stmt, "lineno", None), "text": _text(d.stmt)})
        elif d.cls in classes and "bias" in d.attr.lower() and (
            _ROUTER_ATTR_RE.search(d.attr) or re.search(r"router", idx.short(d.cls), re.I)
        ):
            bias_ev.append(_evidence(d.stmt, d.scope))
    correction_additive = False
    for fn in fns:
        for stmt in _simple_stmts(fn.node):
            ids, calls = _idents(stmt), _call_names(stmt)
            if fn.name != "__init__" and any(_CORRECTION_BIAS_RE.search(i) for i in ids):
                additive = any(
                    isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add)
                    and any(_CORRECTION_BIAS_RE.search(i) for i in _idents(n))
                    for n in ast.walk(stmt)
                ) or (isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add))
                correction_additive = correction_additive or additive
                correction_ev.append(_evidence(stmt, fn.scope, additive=additive))
            if any(_ROUTER_SCALE_RE.search(i) for i in ids) or "routed_scaling_factor" in ids or "tanh" in calls:
                scale_ev.append(_evidence(stmt, fn.scope))
            score_fns.update(calls & {"softmax", "sigmoid", "log_softmax"})
            for call in _calls(stmt):
                if _call_name(call) == "topk":
                    kw = {k.arg: k.value for k in call.keywords if k.arg}
                    k_node = kw.get("k")
                    if k_node is None:
                        positional = call.args[1:] if isinstance(call.func, ast.Attribute) and _last_ident(
                            call.func.value) in ("torch", "th") else call.args
                        k_node = positional[0] if positional else None
                    topk_ev.append(_evidence(stmt, fn.scope, k=_text(k_node) if k_node is not None else None))
                if _call_name(call) == "linear" and len(call.args) >= 3 and fn.name != "__init__":
                    bias_ev.append(_evidence(stmt, fn.scope))
            if fn.name != "__init__" and (
                "norm_topk_prob" in ids
                or any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and "sum" in _call_names(n.right)
                       for n in ast.walk(stmt))
                or (isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Div) and "sum" in _call_names(stmt.value))
            ):
                renorm_ev.append(_evidence(stmt, fn.scope))
    topk_names = sorted({i for fn in fns for i in _idents(fn.node) if _TOPK_IDENT_RE.search(i)})

    additive_bias: Any
    if True in bias_values or bias_ev:
        additive_bias = True
    elif any(isinstance(b, str) for b in bias_values):
        additive_bias = "conditional"  # e.g. bias=config.router_bias — resolve against config.json
    elif projections:
        additive_bias = False  # bias=False Linear, or a bare weight applied without a bias term
    else:
        additive_bias = None
    if not classes:
        warnings.append("no router / MoE class found in source")
    if classes and not projections:
        warnings.append("router scope found but no router projection (nn.Linear / weight Parameter) definition recognized")
    if classes and not topk_ev:
        warnings.append("router scope found but no top-k selection call recognized")
    verified = bool(classes) and bool(projections) and bool(topk_ev) and additive_bias is not None
    return {
        "router_classes": [c.name for c in classes],
        "linear_projection": {"found": bool(projections), "definitions": projections[:MAX_EVIDENCE]},
        "additive_router_bias": {"present": additive_bias, "evidence": _cap(bias_ev)},
        "correction_bias": {"present": bool(correction_defs or correction_ev), "applied_additively": correction_additive,
                            "definitions": correction_defs[:MAX_EVIDENCE], "evidence": _cap(correction_ev)},
        "routing_scale_or_softcap": {"present": bool(scale_ev), "evidence": _cap(scale_ev)},
        "score_functions": sorted(score_fns),
        "top_k": {"present": bool(topk_ev), "k_identifiers": topk_names, "evidence": _cap(topk_ev)},
        "topk_weight_renormalization": {"present": bool(renorm_ev), "evidence": _cap(renorm_ev)},
        "verified_from_source": verified,
        "warnings": warnings,
        "_projection_defs": proj_defs,  # internal; stripped before serialization
    }


# --------------------------------------------------------------------------- #
# Section 5 — loop controller parameters & attention-side invariances
# --------------------------------------------------------------------------- #


def _parametrized(idx: _Index, cls: ast.ClassDef | None, attr: str) -> bool:
    """True when ``attr`` of ``cls`` is wrapped by weight_norm / a parametrization."""
    for fn in idx.funcs:
        if cls is not None and fn.cls is not cls:
            continue
        for call in _calls(fn.node):
            if _call_name(call) in _PARAMETRIZE_CALLS and attr in _idents(call):
                return True
    return False


def _audit_controllers(idx: _Index, aliases: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    warnings: list[str] = []
    params: dict[str, Any] = {}
    aliases = aliases or {}
    controller_classes = {c for c in idx.classes if re.search(r"controller", idx.short(c), re.I)}
    alias_attrs: dict[str, str] = {}  # runtime attribute -> checkpoint controller parameter
    for name in CONTROLLER_PARAMS:
        defs = idx.defs_named(name)
        alias = None
        if not defs and aliases.get(f"controllers.{name}", {}).get("defs"):
            alias = aliases[f"controllers.{name}"]
            defs = alias["defs"]
            alias_attrs[alias["attr"]] = name
        records = []
        for d in defs:
            parsed = _parse_def(d)
            if d.cls is not None:
                controller_classes.add(d.cls)
            bare = parsed["kind"] == "parameter" or d.via == "register_parameter"
            record = {
                "scope": d.scope, "lineno": getattr(d.stmt, "lineno", None), "text": _text(d.stmt),
                "kind": parsed["kind"], "bare_parameter": bare,
                "init": parsed["init"],
                "shape": [_text(x) for x in parsed["dims"]] if parsed["dims"] is not None else None,
            }
            if alias is not None:
                # The checkpoint stores a bare tensor that the pinned conversion mapping
                # loads into ``<attr>.weight`` of an ``nn.Linear``; that weight is a plain
                # nn.Parameter unless the source registers a parametrization on it.
                linear_weight = parsed["kind"] == "linear" and alias["runtime_key"].endswith(f"{alias['attr']}.weight")
                record.update({
                    "bare_parameter": bare or (linear_weight and not _parametrized(idx, d.cls, alias["attr"])),
                    "checkpoint_form": "bare_tensor",
                    "runtime_form": "nn.Linear.weight" if linear_weight else parsed["kind"],
                    "runtime_parameter": f"{d.cls.name if d.cls else '<module>'}.{alias['attr']}"
                    + (".weight" if linear_weight else ""),
                    "resolved_via": "conversion_mapping_rename",
                    "in_dim": _text(parsed["in"]) if parsed.get("in") is not None else None,
                    "out_dim": _text(parsed["out"]) if parsed.get("out") is not None else None,
                    "bias": parsed.get("bias"),
                })
            records.append(record)
        bare = bool(records) and all(r["bare_parameter"] for r in records)
        params[name] = {"found": bool(records), "bare_parameter": bare if records else None, "definitions": records}
        if not records:
            warnings.append(f"controller parameter `{name}` definition not found")
        elif not bare:
            warnings.append(f"controller parameter `{name}` is not a bare nn.Parameter in every definition")

    controllers_refs, keys, equations = [], set(), []
    multiplicative = {"gain_weight": False, "forget_weight": False}
    one_plus = {"gain_weight": False, "forget_weight": False}
    one_minus = {"gain_weight": False, "forget_weight": False}
    alias_classes = {d.cls.name for a in alias_attrs for d in idx.defs_named(a) if d.cls in controller_classes}
    for fn in idx.funcs:
        # Checkpoint names (and, for renamed checkpoints, their runtime attributes in
        # the controller classes).  ``derived`` is a one-level local dataflow so that
        # ``forget_gate = tanh(self.forget_gate_proj(x)); (1 - forget_gate) * h`` is
        # attributed to ``forget_weight``.
        tracked = {p: p for p in CONTROLLER_PARAMS}
        if fn.cls is not None and fn.cls.name in alias_classes:
            tracked.update(alias_attrs)
        derived: dict[str, str] = {}
        for stmt in _simple_stmts(fn.node):
            ids = _idents(stmt)
            if "controllers" in ids:
                controllers_refs.append(_evidence(stmt, fn.scope))
                if any(_last_ident(t) == "controllers" for t in getattr(stmt, "targets", [])):
                    keys.update(
                        n.value for n in ast.walk(stmt)
                        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier()
                    )
            if fn.name == "__init__":
                continue
            lookup = {**tracked, **derived}
            hit = {lookup[i] for i in ids if i in lookup}
            if not hit:
                continue
            equations.append(_evidence(stmt, fn.scope, params=sorted(hit)))
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                own = {tracked[i] for i in ids if i in tracked} or hit
                if len(own) == 1:
                    derived[stmt.targets[0].id] = next(iter(own))
            for node in ast.walk(stmt):
                if not isinstance(node, ast.BinOp):
                    continue
                node_hit = {lookup[i] for i in _idents(node) if i in lookup}
                for p in ("gain_weight", "forget_weight"):
                    if p not in node_hit:
                        continue
                    if isinstance(node.op, ast.Mult):
                        multiplicative[p] = True
                    if isinstance(node.op, ast.Add) and (_is_one(node.left) or _is_one(node.right)):
                        one_plus[p] = True
                    if isinstance(node.op, ast.Sub) and _is_one(node.left):
                        one_minus[p] = True

    attention_classes = [
        c for c in idx.classes
        if _ATTENTION_CLASS_RE.search(idx.short(c)) and not _ATTN_RES_RE.search(idx.short(c))
    ]
    renorm_ev, act_norm_ev, qk_applied = [], [], {"q_norm": False, "k_norm": False}
    for fn in idx.funcs:
        if fn.cls not in attention_classes or fn.name == "__init__":
            continue
        for stmt in _simple_stmts(fn.node):
            for call in _calls(stmt):
                name = _call_name(call)
                if isinstance(call.func, ast.Attribute) and call.func.attr in qk_applied:
                    qk_applied[call.func.attr] = True
                on_weight = False
                if name == "normalize" and call.args:
                    on_weight = any(_WEIGHT_IDENT_RE.match(i) for i in _idents(call.args[0]))
                    (renorm_ev if on_weight else act_norm_ev).append(_evidence(stmt, fn.scope))
                elif name in ("norm", "vector_norm") and isinstance(call.func, ast.Attribute):
                    receiver = call.args[0] if _last_ident(call.func.value) in ("torch", "linalg") and call.args else call.func.value
                    if any(_WEIGHT_IDENT_RE.match(i) for i in _idents(receiver)):
                        renorm_ev.append(_evidence(stmt, fn.scope))
                elif name in ("weight_norm", "register_parametrization"):
                    renorm_ev.append(_evidence(stmt, fn.scope))
    for d in idx.attr_defs:  # weight_norm parametrization registered at construction time
        if d.cls in attention_classes and isinstance(d.value, ast.Call) and _call_name(d.value) == "weight_norm":
            renorm_ev.append(_evidence(d.stmt, d.scope))
    qk_defs = [
        {"attr": d.attr, "scope": d.scope, "lineno": getattr(d.stmt, "lineno", None), "text": _text(d.stmt),
         "constructor": _call_name(d.value)}
        for d in idx.attr_defs if d.attr in ("q_norm", "k_norm")
    ]
    if not attention_classes:
        warnings.append("no attention class found; weight-renormalization / q_norm / k_norm check not performed")
    qk_any = any(qk_applied.values())
    radial = None if not attention_classes else bool(renorm_ev or qk_any or act_norm_ev)
    verified = all(params[p]["found"] for p in CONTROLLER_PARAMS) and bool(attention_classes)
    return {
        "controllers_attribute": {"referenced": bool(controllers_refs), "keys": sorted(keys),
                                  "evidence": _cap(controllers_refs)},
        "controller_classes": sorted(c.name for c in controller_classes),
        "parameters": params,
        "all_bare_parameters": all(params[p]["bare_parameter"] is True for p in CONTROLLER_PARAMS),
        "gain_forget_multiplicative": multiplicative,
        "gain_forget_one_plus": one_plus,
        "gain_forget_one_minus": one_minus,
        "resolved_via_conversion_mapping": sorted(alias_attrs.values()),
        "equations": _cap(equations),
        "attention_forward": {
            "attention_classes": [c.name for c in attention_classes],
            "weight_renormalization": {"present": bool(renorm_ev), "evidence": _cap(renorm_ev)},
            "activation_normalization": {"present": bool(act_norm_ev), "evidence": _cap(act_norm_ev)},
            "q_norm_k_norm": {"defined": bool(qk_defs), "applied_in_forward": qk_applied, "definitions": qk_defs},
            "radial_delta_absorption_detected": radial,
        },
        "verified_from_source": verified,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Section 6 — residual-lens whitelist
# --------------------------------------------------------------------------- #


def _alias_lens_entry(idx: _Index, name: str, alias: dict[str, Any], hint: str | None) -> dict[str, Any]:
    entry = _lens_entry(idx, name, alias["defs"], alias["attr"], hint, frozenset(alias["classes"]))
    entry["checkpoint_rename"] = {k: alias[k] for k in ("checkpoint_keys", "runtime_keys", "runtime_key", "attr",
                                                         "parent_attr", "classes", "chain")}
    if entry["verified_from_source"]:
        entry["basis"] = f"{entry['basis']} [checkpoint key renamed to `{alias['runtime_key']}` by conversion_mapping]"
    return entry


def _audit_lens_whitelist(
    idx: _Index, router_defs: list[_AttrDef], aliases: dict[str, dict[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    aliases = aliases or {}
    out: dict[str, dict[str, Any]] = {}
    for name in ATTENTION_TENSORS:
        defs = idx.defs_named(name)
        if not defs and aliases.get(name, {}).get("defs"):
            out[name] = _alias_lens_entry(idx, name, aliases[name], _convention_side(name))
            continue
        out[name] = _lens_entry(idx, name, defs, name, _convention_side(name))
    if router_defs:
        attrs = sorted({d.attr for d in router_defs})
        entries = [_lens_entry(idx, "router", [d for d in router_defs if d.attr == a], a, "input") for a in attrs]
        entry = entries[0]
        if len({(e["side"], e["verified_from_source"]) for e in entries}) > 1:
            entry = dict(entry, side="none", verified_from_source=False, basis="conflicting_definitions")
            entry["warnings"] = entry["warnings"] + ["router: projection definitions disagree; fails closed to 'none'"]
        out["router"] = entry
    else:
        out["router"] = _lens_entry(idx, "router", [], "router", "input")
    for param in CONTROLLER_PARAMS:
        key = f"controllers.{param}"
        defs = idx.defs_named(param)
        if not defs and aliases.get(key, {}).get("defs"):
            out[key] = _alias_lens_entry(idx, key, aliases[key], None)
            continue
        out[key] = _lens_entry(idx, key, defs, param, None)
    return out


# --------------------------------------------------------------------------- #
# Section 7 — checkpoint-key renames (static text of conversion_mapping.py)
# --------------------------------------------------------------------------- #


def _const_str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _rename_record(call: ast.Call) -> dict[str, Any] | None:
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    src = kw.get("source_patterns", call.args[0] if call.args else None)
    tgt = kw.get("target_patterns", call.args[1] if len(call.args) > 1 else None)
    source, target = _const_str(src), _const_str(tgt)
    if source is None or target is None:
        return None
    return {"source": source, "target": target, "lineno": call.lineno}


def extract_conversion_renames(
    mapping_text: str, model_types: tuple[str, ...] = DEFAULT_RENAME_MODEL_TYPES
) -> dict[str, Any]:
    """Ordered literal ``WeightRenaming`` patterns for ``model_types`` (static AST only).

    Resolves the dict-literal entries, ``mapping["k"] = [...]`` assignments,
    ``mapping["k"].copy()``, list concatenation, ``*name`` splats and local list
    names.  Converters, prefix changes and non-literal patterns are skipped and
    counted (they never rename the attention / controller keys this contract
    pins).  List-comprehension filters are not emulated: every ``WeightRenaming``
    of the iterated list is kept and the filter is reported in ``notes``.
    """
    tree = ast.parse(mapping_text)
    lists: dict[str, ast.AST] = {}
    names: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                key = _const_str(k)
                if key is not None and isinstance(v, (ast.List, ast.BinOp)):
                    lists.setdefault(key, v)
    for node in ast.walk(tree):  # explicit assignments override the dict literal
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Subscript) and _const_str(target.slice) is not None:
                lists[_const_str(target.slice)] = node.value
            elif isinstance(target, ast.Name):
                names[target.id] = node.value

    def flatten(expr: ast.AST | None, depth: int, out: list[dict[str, Any]], notes: list[str]) -> None:
        if expr is None:
            return
        if depth > MAX_RENAME_DEPTH:
            notes.append(f"line {getattr(expr, 'lineno', '?')}: rename resolution depth exceeded")
            return
        if isinstance(expr, (ast.List, ast.Tuple)):
            for elt in expr.elts:
                flatten(elt.value if isinstance(elt, ast.Starred) else elt, depth + 1, out, notes)
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            flatten(expr.left, depth + 1, out, notes)
            flatten(expr.right, depth + 1, out, notes)
        elif isinstance(expr, ast.Call) and _call_name(expr) in _RENAME_CLASSES:
            record = _rename_record(expr)
            if record is None:
                notes.append(f"line {expr.lineno}: WeightRenaming with non-literal patterns skipped")
            else:
                out.append(record)
        elif isinstance(expr, ast.Call) and _call_name(expr) == "copy" and isinstance(expr.func, ast.Attribute):
            flatten(expr.func.value, depth + 1, out, notes)
        elif isinstance(expr, ast.Call):
            notes.append(f"line {expr.lineno}: {_call_name(expr) or 'call'} skipped (not a WeightRenaming)")
        elif isinstance(expr, ast.Subscript) and _const_str(expr.slice) in lists:
            flatten(lists[_const_str(expr.slice)], depth + 1, out, notes)
        elif isinstance(expr, ast.Name) and expr.id in names:
            flatten(names[expr.id], depth + 1, out, notes)
        elif isinstance(expr, ast.ListComp) and len(expr.generators) == 1:
            notes.append(f"line {expr.lineno}: list-comprehension filter not emulated; all its renamings kept")
            flatten(expr.generators[0].iter, depth + 1, out, notes)
        else:
            notes.append(f"line {getattr(expr, 'lineno', '?')}: unresolved {type(expr).__name__} skipped")

    per_type: dict[str, Any] = {}
    for model_type in model_types:
        renamings: list[dict[str, Any]] = []
        notes: list[str] = []
        if model_type not in lists:
            notes.append(f"model type `{model_type}` not found in conversion mapping")
        flatten(lists.get(model_type), 0, renamings, notes)
        per_type[model_type] = {"found": model_type in lists, "renamings": renamings,
                                "notes": sorted(set(notes))[:MAX_EVIDENCE],
                                "n_skipped": len(notes)}
    return per_type


def apply_static_renames(key: str, renamings: list[dict[str, Any]]) -> tuple[str, list[dict[str, str]]]:
    """Emulate ``apply_renamings``: every renaming in order, first regex match replaced once.

    Patterns are literal strings taken from the audited text and used only as
    regular expressions on the key string.
    """
    chain = []
    for r in renamings:
        try:
            new = re.sub(r["source"], r["target"], key, count=1)
        except (re.error, IndexError):
            continue
        if new != key:
            chain.append({"source": r["source"], "target": r["target"], "before": key, "after": new})
            key = new
    return key, chain


def _resolve_runtime_attr(idx: _Index, runtime_key: str) -> dict[str, Any]:
    """Map a renamed runtime key (``...q_proj.linear.weight``) onto source definitions."""
    parts = [p for p in runtime_key.split(".") if p and not p.isdigit()]
    param = None
    if parts and parts[-1] in ("weight", "bias") and len(parts) > 1:
        param = parts[-1]
        parts = parts[:-1]
    attr = parts[-1] if parts else ""
    parent = parts[-2] if len(parts) > 1 else None
    class_names = {c.name for c in idx.classes}

    def ctor_classes(attr_name: str) -> set[str]:
        out = set()
        for d in idx.defs_named(attr_name):
            ctor = _call_name(d.value) if isinstance(d.value, ast.Call) else None
            if ctor in class_names:
                out.add(ctor)
        return out

    defs = idx.defs_named(attr)
    classes: set[str] = set()
    if parent is not None:
        classes = ctor_classes(parent)
        if classes:
            defs = [d for d in defs if d.cls is not None and d.cls.name in classes]
    # ``mlp.gate.weight`` where ``gate`` is a custom module: the tensor is that
    # module's own ``self.weight`` parameter.
    if param is not None and defs and all(
        isinstance(d.value, ast.Call) and _call_name(d.value) in class_names for d in defs
    ):
        inner = {_call_name(d.value) for d in defs}
        parent, attr, classes = attr, param, inner  # type: ignore[assignment]
        defs = [d for d in idx.defs_named(param) if d.cls is not None and d.cls.name in inner]
    return {"attr": attr, "parent_attr": parent, "classes": sorted(classes), "defs": defs}


def _resolve_checkpoint_aliases(
    idx: _Index, renames: dict[str, Any], model_types: tuple[str, ...]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Checkpoint lens key → runtime attribute definitions (via the pinned renames)."""
    ordered = [r for mt in model_types for r in renames.get(mt, {}).get("renamings", [])]
    aliases: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {}
    for name, templates in CHECKPOINT_KEY_TEMPLATES.items():
        resolved = []
        for template in templates:
            runtime_key, chain = apply_static_renames(template, ordered)
            resolved.append((template, runtime_key, chain, _resolve_runtime_attr(idx, runtime_key)))
        template, runtime_key, chain, res = resolved[0]
        signature = {(r[3]["attr"], tuple(r[3]["classes"])) for r in resolved}
        consistent = len(signature) == 1
        record = {
            "checkpoint_keys": [r[0] for r in resolved],
            "runtime_keys": [r[1] for r in resolved],
            "runtime_key": runtime_key,
            "renamed": any(r[2] for r in resolved),
            "chain": [{"source": c["source"], "target": c["target"]} for c in chain],
            "attr": res["attr"],
            "parent_attr": res["parent_attr"],
            "classes": res["classes"],
            "definitions": [
                {"scope": d.scope, "lineno": getattr(d.stmt, "lineno", None), "text": _text(d.stmt)}
                for d in res["defs"]
            ],
            "consistent_across_templates": consistent,
        }
        report[name] = record
        if record["renamed"] and consistent and res["defs"]:
            aliases[name] = {**record, "defs": res["defs"]}
    return aliases, report


# --------------------------------------------------------------------------- #
# Pinned config cross-check (JSON data only)
# --------------------------------------------------------------------------- #


def _config_softcap_check(post_head: dict[str, Any], config_bytes: bytes, config_path: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "config_path": config_path,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "final_logit_softcapping": None,
        "source_key": None,
        "consistent_with_audited_head": False,
        "warnings": [],
    }
    try:
        cfg = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        out["warnings"].append(f"config is not valid JSON: {type(exc).__name__}")
        return out
    if not isinstance(cfg, dict):
        out["warnings"].append("config root is not an object")
        return out
    for where, sub in (("text_config", cfg.get("text_config")), ("root", cfg)):
        if isinstance(sub, dict) and "final_logit_softcapping" in sub:
            out["final_logit_softcapping"] = sub["final_logit_softcapping"]
            out["source_key"] = f"{where}.final_logit_softcapping" if where != "root" else "final_logit_softcapping"
            break
    cap = out["final_logit_softcapping"]
    valid = type(cap) in (int, float) and math.isfinite(cap) and cap > 0
    audited = "final_logit_softcapping" in (post_head.get("transforms") or [])
    if cap is None:
        out["warnings"].append("config has no final_logit_softcapping")
    elif not valid:
        out["warnings"].append(f"config final_logit_softcapping is not a finite positive number: {cap!r}")
    out["consistent_with_audited_head"] = bool(valid and audited and post_head.get("verified_from_source"))
    if valid and not audited:
        out["warnings"].append("config sets final_logit_softcapping but the audited head does not apply it")
    return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def _unparsed(reason: str) -> dict[str, Any]:
    return {"verified_from_source": False, "warnings": [reason]}


def audit_modeling_source(
    source_text: str,
    source_path: str | Path | None = None,
    source_sha256: str | None = None,
    *,
    conversion_mapping_text: str | None = None,
    conversion_mapping_path: str | Path | None = None,
    rename_model_types: tuple[str, ...] = DEFAULT_RENAME_MODEL_TYPES,
    config_bytes: bytes | None = None,
    config_path: str | Path | None = None,
) -> Inkling2ModelingContract:
    """Audit modeling source **text** and return the pinned modeling contract.

    The text is only ever handed to :func:`ast.parse`; nothing is imported,
    compiled to bytecode for execution, or evaluated. If ``source_sha256`` is
    given it must match the SHA-256 of ``source_text`` (UTF-8), otherwise a
    ``ValueError`` is raised so a contract is never pinned to the wrong file.

    ``conversion_mapping_text`` (the matching ``transformers`` release's
    ``conversion_mapping.py``, also parsed as text only) lets checkpoint names that
    the loader renames — ``attn.wq_du`` → ``self_attn.q_proj.linear``,
    ``controllers.attn.down_weight`` → ``q_message_gate.down_proj.weight`` — be
    resolved to their runtime definitions. Without it those entries fail closed.
    ``config_bytes`` (a pinned ``config.json``) is cross-checked against the
    audited post-head softcap; it never changes any ``verified_from_source`` flag.
    """
    if not isinstance(source_text, str):
        raise TypeError("source_text must be str (read the file as text; never import it)")
    actual = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    if source_sha256 is not None and source_sha256.lower() != actual:
        raise ValueError(f"source_sha256 mismatch: expected {source_sha256}, source text hashes to {actual}")
    path_str = str(source_path) if source_path is not None else None
    if conversion_mapping_text is not None and not isinstance(conversion_mapping_text, str):
        raise TypeError("conversion_mapping_text must be str (read the file as text; never import it)")

    try:
        tree = ast.parse(source_text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        reason = f"source could not be parsed as Python: {type(exc).__name__}: {exc}"
        whitelist = {
            k: {"side": "none", "verified_from_source": False, "convention_side": None,
                "basis": "source_unparsed", "definition": None, "orientation": None,
                "use_evidence": [], "warnings": [reason]}
            for k in LENS_KEYS
        }
        return Inkling2ModelingContract(
            source_path=path_str, source_sha256=actual, parse_ok=False,
            rmsnorm_formula=dict(_unparsed(reason), formula="unknown"),
            attn_res_equations=dict(_unparsed(reason), aggregation="unknown", residual_stream_non_additive=None),
            post_head_logit_transforms=_unparsed(reason), router_transforms=_unparsed(reason),
            controller_params=_unparsed(reason), residual_lens_whitelist=whitelist,
            verified_from_source=False, warnings=[reason],
        )

    idx = _Index(tree)
    renames_section: dict[str, Any] = {"provided": conversion_mapping_text is not None}
    aliases: dict[str, dict[str, Any]] = {}
    rename_warnings: list[str] = []
    if conversion_mapping_text is not None:
        renames_section.update({
            "source_path": str(conversion_mapping_path) if conversion_mapping_path is not None else None,
            "source_sha256": hashlib.sha256(conversion_mapping_text.encode("utf-8")).hexdigest(),
            "model_types": list(rename_model_types),
            "audit_method": "static_text_ast_parse_only_never_executed",
            "semantics": "every literal WeightRenaming applied in list order; first regex match replaced once",
        })
        try:
            per_type = extract_conversion_renames(conversion_mapping_text, rename_model_types)
        except (SyntaxError, ValueError, RecursionError) as exc:
            rename_warnings.append(f"conversion mapping could not be parsed: {type(exc).__name__}: {exc}")
            per_type = {}
        for mt in rename_model_types:
            if per_type and not per_type.get(mt, {}).get("found"):
                rename_warnings.append(f"model type `{mt}` not found in conversion mapping")
        aliases, resolved = _resolve_checkpoint_aliases(idx, per_type, rename_model_types)
        for name, rec in resolved.items():
            if rec["renamed"] and not rec["consistent_across_templates"]:
                rename_warnings.append(f"{name}: renamed keys resolve to different runtime definitions; fails closed")
            elif rec["renamed"] and not rec["definitions"]:
                rename_warnings.append(f"{name}: renamed to `{rec['runtime_key']}` but no definition found")
        renames_section.update({
            "renamings": {mt: v["renamings"] for mt, v in per_type.items()},
            "notes": {mt: v["notes"] for mt, v in per_type.items()},
            "resolved": resolved,
        })
    renames_section["warnings"] = rename_warnings

    router = _audit_router(idx)
    router_defs = router.pop("_projection_defs")
    sections = {
        "rmsnorm_formula": _audit_rmsnorm(idx),
        "attn_res_equations": _audit_attn_res(idx),
        "post_head_logit_transforms": _audit_post_head(idx),
        "router_transforms": router,
        "controller_params": _audit_controllers(idx, aliases),
    }
    whitelist = _audit_lens_whitelist(idx, router_defs, aliases)
    warnings = [f"{name}: {w}" for name, sec in sections.items() for w in sec["warnings"]]
    warnings += [f"residual_lens_whitelist: {w}" for entry in whitelist.values() for w in entry["warnings"]]
    warnings += [f"checkpoint_key_renames: {w}" for w in rename_warnings]
    pinned_config = None
    if config_bytes is not None:
        pinned_config = _config_softcap_check(
            sections["post_head_logit_transforms"], config_bytes, str(config_path) if config_path else None
        )
        warnings += [f"pinned_config: {w}" for w in pinned_config["warnings"]]
    verified = all(sec["verified_from_source"] for sec in sections.values()) and all(
        entry["verified_from_source"] for entry in whitelist.values()
    )
    return Inkling2ModelingContract(
        source_path=path_str, source_sha256=actual, parse_ok=True,
        residual_lens_whitelist=whitelist, verified_from_source=verified, warnings=warnings,
        checkpoint_key_renames=renames_section, pinned_config=pinned_config, **sections,
    )


def audit_modeling_file(
    path: str | Path,
    source_sha256: str | None = None,
    source_revision: str | None = None,
    *,
    conversion_mapping_path: str | Path | None = None,
    conversion_mapping_sha256: str | None = None,
    config_path: str | Path | None = None,
    rename_model_types: tuple[str, ...] = DEFAULT_RENAME_MODEL_TYPES,
) -> Inkling2ModelingContract:
    """Read a modeling file as bytes/text (never importing it) and audit it."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if source_sha256 is not None and source_sha256.lower() != digest:
        raise ValueError(f"source_sha256 mismatch: expected {source_sha256}, file hashes to {digest}")
    mapping_text = None
    if conversion_mapping_path is not None:
        mapping = Path(conversion_mapping_path).read_bytes()
        mdigest = hashlib.sha256(mapping).hexdigest()
        if conversion_mapping_sha256 is not None and conversion_mapping_sha256.lower() != mdigest:
            raise ValueError(
                f"conversion_mapping_sha256 mismatch: expected {conversion_mapping_sha256}, file hashes to {mdigest}"
            )
        mapping_text = mapping.decode("utf-8")
    config_bytes = Path(config_path).read_bytes() if config_path is not None else None
    contract = audit_modeling_source(
        data.decode("utf-8"), source_path=path, source_sha256=digest,
        conversion_mapping_text=mapping_text, conversion_mapping_path=conversion_mapping_path,
        rename_model_types=rename_model_types, config_bytes=config_bytes, config_path=config_path,
    )
    contract.source_revision = source_revision
    return contract


def main(argv: list[str] | None = None) -> int:
    """``python inkling2_contract.py --modeling-file ... --out ...`` (static text audit only)."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modeling-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expect-sha256")
    parser.add_argument("--source-revision")
    parser.add_argument("--conversion-mapping", help="transformers conversion_mapping.py (read as text only)")
    parser.add_argument("--expect-conversion-mapping-sha256")
    parser.add_argument("--config", help="pinned config.json to cross-check final_logit_softcapping")
    parser.add_argument("--rename-model-type", action="append", dest="rename_model_types")
    args = parser.parse_args(argv)
    contract = audit_modeling_file(
        args.modeling_file, source_sha256=args.expect_sha256, source_revision=args.source_revision,
        conversion_mapping_path=args.conversion_mapping,
        conversion_mapping_sha256=args.expect_conversion_mapping_sha256,
        config_path=args.config,
        rename_model_types=tuple(args.rename_model_types or DEFAULT_RENAME_MODEL_TYPES),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(contract.to_json() + "\n", encoding="utf-8")
    tmp.replace(out)
    head = contract.post_head_logit_transforms
    print(json.dumps({
        "out": str(out), "source_sha256": contract.source_sha256,
        "verified_from_source": contract.verified_from_source,
        "post_head_verified": head.get("verified_from_source"), "transforms": head.get("transforms"),
        "n_warnings": len(contract.warnings),
    }, sort_keys=True))
    return 0


__all__ = [
    "ATTENTION_TENSORS",
    "CHECKPOINT_KEY_TEMPLATES",
    "CONTROLLER_PARAMS",
    "CONTRACT_SCHEMA_VERSION",
    "DEFAULT_RENAME_MODEL_TYPES",
    "Inkling2ModelingContract",
    "LENS_KEYS",
    "apply_static_renames",
    "audit_modeling_file",
    "audit_modeling_source",
    "extract_conversion_renames",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
