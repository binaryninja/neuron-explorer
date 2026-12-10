"""Privacy regressions: no hub fallback, no publishing tools, no CDN imports."""
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "explorer"))

_EXTERNAL_URL_RE = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//)")
_CSS_URL_RE = re.compile(
    r"""(?:@import\s+(?:url\(\s*)?['"]?([^'")\s;]+)|url\(\s*['"]?([^'")\s]+))""",
    re.IGNORECASE,
)
_JS_WS_RE = re.compile(r"\s+")
_JS_LINE_TERM_RE = re.compile(r"[\n\r\u2028\u2029]")
_JS_IDENT_RE = re.compile(r"[A-Za-z_$][\w$]*")
_JS_NUM_RE = re.compile(r"0[xXoObB][0-9A-Fa-f_]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?n?")
_JS_MULTI_PUNCT = (
    "===", "!==", ">>>=", ">>>", "<<=", ">>=", "**=", "&&=", "||=", "??=",
    "...", "==", "!=", "<=", ">=", "&&", "||", "??", "?.", "=>", "++", "--",
    "<<", ">>", "**", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
)
_JS_REGEX_PREV_KEYWORDS = frozenset({
    "return", "throw", "case", "in", "instanceof", "typeof", "void",
    "delete", "new", "await", "yield", "of", "else", "do", "export", "default",
})
_JS_CTRL_PAREN_KEYWORDS = frozenset({"if", "while", "for", "with"})
_JS_REGEX_NO_PUNCT = frozenset({")", "]", "++", "--"})


def _unescape_js_literal(raw: str) -> str:
    out = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            simple = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}
            if nxt in simple:
                out.append(simple[nxt])
                i += 2
            elif nxt in ("\n", "\u2028", "\u2029"):
                i += 2
            elif nxt == "\r":
                i += 3 if (i + 2 < n and raw[i + 2] == "\n") else 2
            elif nxt == "x" and i + 3 < n:
                try:
                    out.append(chr(int(raw[i + 2:i + 4], 16)))
                    i += 4
                    continue
                except ValueError:
                    pass
                out.append(nxt)
                i += 2
            elif nxt == "u" and i + 2 < n:
                if raw[i + 2] == "{":
                    end = raw.find("}", i + 3)
                    if end != -1:
                        try:
                            out.append(chr(int(raw[i + 3:end], 16)))
                            i = end + 1
                            continue
                        except ValueError:
                            pass
                elif i + 5 < n:
                    try:
                        out.append(chr(int(raw[i + 2:i + 6], 16)))
                        i += 6
                        continue
                    except ValueError:
                        pass
                out.append(nxt)
                i += 2
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _tokenize_js(source: str):
    """Syntax-aware JS lexer covering comments, strings, nested templates, and regex literals."""
    tokens = []
    n = len(source)
    i = 0
    brace_depth = 0
    template_depths = []
    paren_stack = []
    last_close_paren_was_ctrl = False

    def emit(kind: str, val: str, *, ctrl_close: bool = False):
        nonlocal last_close_paren_was_ctrl
        tokens.append((kind, val))
        last_close_paren_was_ctrl = ctrl_close

    def scan_template(start_idx: int, is_head: bool):
        j = start_idx
        buf = []
        while j < n:
            ch = source[j]
            if ch == "\\" and j + 1 < n:
                buf.append(source[j:j + 2])
                j += 2
                continue
            if ch == "`":
                kind = "TEMPLATE_LITERAL" if is_head else "TEMPLATE_TAIL"
                emit(kind, _unescape_js_literal("".join(buf)))
                return j + 1, False
            if ch == "$" and j + 1 < n and source[j + 1] == "{":
                kind = "TEMPLATE_HEAD" if is_head else "TEMPLATE_MIDDLE"
                emit(kind, "".join(buf))
                return j + 2, True
            buf.append(ch)
            j += 1
        return n, False

    while i < n:
        ws = _JS_WS_RE.match(source, i)
        if ws:
            i = ws.end()
            if i >= n:
                break
        ch = source[i]
        # Line comment (ECMAScript LineTerminator: LF, CR, U+2028, U+2029)
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            m = _JS_LINE_TERM_RE.search(source, i + 2)
            i = n if m is None else m.end()
            continue
        # Block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            end = source.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        # Hashbang at start of file
        if i == 0 and ch == "#" and i + 1 < n and source[i + 1] == "!":
            m = _JS_LINE_TERM_RE.search(source, 2)
            i = n if m is None else m.end()
            continue
        # String literal
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            buf = []
            while j < n:
                c = source[j]
                if c == "\\" and j + 1 < n:
                    buf.append(source[j:j + 2])
                    j += 2
                    continue
                if c == quote:
                    j += 1
                    break
                buf.append(c)
                j += 1
            emit("STRING", _unescape_js_literal("".join(buf)))
            i = j
            continue
        # Template literal
        if ch == "`":
            i, has_expr = scan_template(i + 1, is_head=True)
            if has_expr:
                brace_depth += 1
                template_depths.append(brace_depth)
            continue
        # Braces (tracking template `${...}` interpolation closes)
        if ch == "{":
            brace_depth += 1
            emit("PUNCT", "{")
            i += 1
            continue
        if ch == "}":
            if template_depths and brace_depth == template_depths[-1]:
                template_depths.pop()
                brace_depth -= 1
                i, has_expr = scan_template(i + 1, is_head=False)
                if has_expr:
                    brace_depth += 1
                    template_depths.append(brace_depth)
                continue
            brace_depth = max(0, brace_depth - 1)
            emit("PUNCT", "}")
            i += 1
            continue
        # Parentheses (track control-flow headers so `if (x) /re/` lexes as REGEX)
        if ch == "(":
            prev = tokens[-1] if tokens else None
            prev2 = tokens[-2] if len(tokens) >= 2 else None
            prev3 = tokens[-3] if len(tokens) >= 3 else None
            is_ctrl = False
            if prev is not None and prev[0] == "IDENT" and prev[1] in _JS_CTRL_PAREN_KEYWORDS:
                if not (prev2 is not None and prev2[0] == "PUNCT" and prev2[1] in (".", "?.")):
                    is_ctrl = True
            elif prev == ("IDENT", "await") and prev2 == ("IDENT", "for"):
                if not (prev3 is not None and prev3[0] == "PUNCT" and prev3[1] in (".", "?.")):
                    is_ctrl = True
            paren_stack.append(is_ctrl)
            emit("PUNCT", "(")
            i += 1
            continue
        if ch == ")":
            is_ctrl = paren_stack.pop() if paren_stack else False
            emit("PUNCT", ")", ctrl_close=is_ctrl)
            i += 1
            continue
        # Regex literal vs. division operator
        if ch == "/":
            prev = tokens[-1] if tokens else None
            regex_ok = (
                prev is None
                or (prev == ("PUNCT", ")") and last_close_paren_was_ctrl)
                or (prev[0] == "PUNCT" and prev[1] not in _JS_REGEX_NO_PUNCT)
                or (prev[0] == "IDENT" and prev[1] in _JS_REGEX_PREV_KEYWORDS)
                or prev[0] in ("TEMPLATE_HEAD", "TEMPLATE_MIDDLE")
            )
            if regex_ok:
                j = i + 1
                in_class = False
                closed = False
                while j < n:
                    c = source[j]
                    if c in ("\n", "\r", "\u2028", "\u2029"):
                        break
                    if c == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if c == "[":
                        in_class = True
                    elif c == "]":
                        in_class = False
                    elif c == "/" and not in_class:
                        j += 1
                        while j < n and source[j].isalpha():
                            j += 1
                        closed = True
                        break
                    j += 1
                if closed:
                    emit("REGEX", source[i:j])
                    i = j
                    continue
        # Identifier / keyword
        if ch.isalpha() or ch in ("_", "$"):
            m = _JS_IDENT_RE.match(source, i)
            emit("IDENT", m.group(0))
            i = m.end()
            continue
        # Number
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            m = _JS_NUM_RE.match(source, i)
            if m:
                emit("NUMBER", m.group(0))
                i = m.end()
                continue
        # Punctuator
        matched = None
        for op in _JS_MULTI_PUNCT:
            if source.startswith(op, i):
                matched = op
                break
        if matched is not None:
            emit("PUNCT", matched)
            i += len(matched)
        else:
            emit("PUNCT", ch)
            i += 1
    return tokens


def _extract_js_specifiers(source: str):
    """Extract static import/export-from and literal dynamic import(...) specifiers."""
    tokens = _tokenize_js(source)
    specs = []
    n = len(tokens)
    i = 0
    while i < n:
        kind, val = tokens[i]
        prev = tokens[i - 1] if i > 0 else None
        is_member = prev is not None and prev[0] == "PUNCT" and prev[1] in (".", "?.")
        is_func_name = prev is not None and prev == ("IDENT", "function")

        if kind == "IDENT" and val == "import" and not is_member and not is_func_name:
            if i + 1 < n and tokens[i + 1] == ("PUNCT", "("):
                # Dynamic import(specifier[, options])
                if (
                    i + 3 < n
                    and tokens[i + 2][0] in ("STRING", "TEMPLATE_LITERAL")
                    and tokens[i + 3] in (("PUNCT", ")"), ("PUNCT", ","))
                ):
                    specs.append(tokens[i + 2][1])
                    i += 4
                    continue
            elif i + 1 < n and tokens[i + 1][0] == "STRING":
                # Side-effect static import "spec"
                specs.append(tokens[i + 1][1])
                i += 2
                continue
            elif i + 1 < n and (tokens[i + 1][0] == "IDENT" or tokens[i + 1] in (("PUNCT", "*"), ("PUNCT", "{"))):
                # Static import ... from "spec" (supports multi-line bindings; strict import-clause tokens)
                j = i + 1
                depth = 0
                valid_clause = True
                while j < n:
                    tk, tv = tokens[j]
                    if tk == "PUNCT" and tv == "{":
                        depth += 1
                    elif tk == "PUNCT" and tv == "}":
                        if depth == 0:
                            valid_clause = False
                            break
                        depth -= 1
                    elif depth == 0 and tk == "IDENT" and tv == "from":
                        if j + 1 < n and tokens[j + 1][0] == "STRING":
                            specs.append(tokens[j + 1][1])
                            i = j + 2
                            break
                        valid_clause = False
                        break
                    elif depth == 0 and not (tk == "IDENT" or (tk == "PUNCT" and tv in (",", "*"))):
                        valid_clause = False
                        break
                    elif depth > 0 and not (tk in ("IDENT", "STRING") or (tk == "PUNCT" and tv == ",")):
                        valid_clause = False
                        break
                    j += 1
                if valid_clause and i == j + 2:
                    continue

        elif kind == "IDENT" and val == "export" and not is_member and not is_func_name:
            # Static re-export: export * [as ns] from "spec" | export { ... } from "spec"
            if i + 1 < n:
                j = i + 1
                if tokens[j] == ("IDENT", "type") and j + 1 < n:
                    j += 1
                if j < n and tokens[j] in (("PUNCT", "*"), ("PUNCT", "{")):
                    depth = 0
                    valid_clause = True
                    while j < n:
                        tk, tv = tokens[j]
                        if tk == "PUNCT" and tv == "{":
                            depth += 1
                        elif tk == "PUNCT" and tv == "}":
                            if depth == 0:
                                valid_clause = False
                                break
                            depth -= 1
                        elif depth == 0 and tk == "IDENT" and tv == "from":
                            if j + 1 < n and tokens[j + 1][0] == "STRING":
                                specs.append(tokens[j + 1][1])
                                i = j + 2
                                break
                            valid_clause = False
                            break
                        elif depth == 0 and not (tk == "IDENT" or (tk == "PUNCT" and tv == "*")):
                            valid_clause = False
                            break
                        elif depth > 0 and not (tk in ("IDENT", "STRING") or (tk == "PUNCT" and tv == ",")):
                            valid_clause = False
                            break
                        j += 1
                    if valid_clause and i == j + 2:
                        continue
        i += 1
    return specs


def _split_url_suffix(raw: str):
    """Split a URL-like specifier into ``(path_part, query_and_or_fragment)``."""
    q = raw.find("?")
    h = raw.find("#")
    cuts = [idx for idx in (q, h) if idx != -1]
    if not cuts:
        return raw, ""
    cut = min(cuts)
    return raw[:cut], raw[cut:]


def _normalize_url_like(
    raw: str,
    base_dir: Path,
    static: Path,
    context: str,
    require_exists: bool = False,
    preserve_suffix: bool = True,
):
    if _EXTERNAL_URL_RE.match(raw):
        raise AssertionError(f"External or invalid local URL in {context}: {raw!r}")
    path_part, suffix = _split_url_suffix(raw)
    if not path_part.startswith(("/", "./", "../")):
        raise AssertionError(f"External or invalid local URL in {context}: {raw!r}")
    resolved = (
        static / path_part.lstrip("/") if path_part.startswith("/") else base_dir / path_part
    ).resolve()
    if not resolved.is_relative_to(static):
        raise AssertionError(f"Out-of-tree URL in {context}: {raw!r} -> {resolved}")
    if require_exists:
        exists = resolved.is_dir() if path_part.endswith("/") else resolved.is_file()
        if not exists:
            raise AssertionError(f"Missing or out-of-tree target in {context}: {raw!r} -> {resolved}")
    rel = resolved.relative_to(static).as_posix()
    norm_path = "/" if rel == "." else "/" + rel + ("/" if path_part.endswith("/") else "")
    return norm_path + (suffix if preserve_suffix else "")


def _resolve_from_map(spec: str, mapping: dict):
    if spec in mapping:
        return mapping[spec]
    best_prefix = ""
    best_target = None
    for prefix, target in mapping.items():
        if prefix.endswith("/") and spec.startswith(prefix) and len(prefix) > len(best_prefix):
            best_prefix = prefix
            best_target = target
    if best_target is not None:
        return best_target + spec[len(best_prefix):]
    return None


def _resolve_import_spec(
    raw_spec: str,
    base_file: Path,
    static: Path,
    imports: dict,
    scopes: dict,
    page_label: str,
    referrer_url: str | None = None,
):
    if _EXTERNAL_URL_RE.match(raw_spec):
        raise AssertionError(f"External or non-local JS import in {base_file} (page {page_label}): {raw_spec!r}")
    path_part, _ = _split_url_suffix(raw_spec)
    # WHATWG Import Maps §8.1.6.4: normalize URL-like specifiers relative to referrer while
    # PRESERVING ?query and #fragment during map lookup; strip suffix only on disk lookup.
    if path_part.startswith(("/", "./", "../")):
        as_url = _normalize_url_like(
            raw_spec,
            base_file.parent,
            static,
            f"{base_file} (page {page_label})",
            preserve_suffix=True,
        )
        lookup = as_url
    else:
        as_url = None
        lookup = raw_spec
    base_url = referrer_url or ("/" + base_file.resolve().relative_to(static).as_posix())
    for scope_prefix in sorted(scopes, key=len, reverse=True):
        if base_url == scope_prefix or (scope_prefix.endswith("/") and base_url.startswith(scope_prefix)):
            resolved = _resolve_from_map(lookup, scopes[scope_prefix])
            if resolved is not None:
                return resolved
    resolved = _resolve_from_map(lookup, imports)
    if resolved is not None:
        return resolved
    if as_url is not None:
        return as_url
    raise AssertionError(f"External or non-local JS import in {base_file} (page {page_label}): {raw_spec!r}")


def _validate_importmap_entries(mapping: dict, html_file: Path, static: Path, dest: dict):
    for raw_key, target_spec in mapping.items():
        if _EXTERNAL_URL_RE.match(raw_key):
            raise AssertionError(f"External importmap key in {html_file}: {raw_key!r} -> {target_spec!r}")
        key_path_part, _ = _split_url_suffix(raw_key)
        if key_path_part.startswith(("/", "./", "../")):
            key = _normalize_url_like(
                raw_key,
                html_file.parent,
                static,
                f"importmap key in {html_file}",
                preserve_suffix=True,
            )
        else:
            key = raw_key
        if _EXTERNAL_URL_RE.match(target_spec):
            raise AssertionError(f"External or invalid importmap target in {html_file}: {raw_key!r} -> {target_spec!r}")
        target_path, target_suffix = _split_url_suffix(target_spec)
        if not target_path.startswith(("/", "./", "../")):
            raise AssertionError(f"External or invalid importmap target in {html_file}: {raw_key!r} -> {target_spec!r}")
        if key.endswith("/") and not target_spec.endswith("/"):
            raise AssertionError(f"Prefix importmap key requires trailing-slash target in {html_file}: {raw_key!r} -> {target_spec!r}")
        resolved_target = (
            static / target_path.lstrip("/") if target_path.startswith("/") else html_file.parent / target_path
        ).resolve()
        if not resolved_target.is_relative_to(static):
            raise AssertionError(f"Out-of-tree importmap target in {html_file}: {raw_key!r} -> {target_spec!r}")
        exists = resolved_target.is_dir() if target_path.endswith("/") else resolved_target.is_file()
        if not exists:
            raise AssertionError(f"Missing or out-of-tree importmap target in {html_file}: {raw_key!r} -> {target_spec!r}")
        rel_target = resolved_target.relative_to(static).as_posix()
        norm_target = "/" if rel_target == "." else "/" + rel_target + ("/" if target_path.endswith("/") else "")
        dest[key] = norm_target + target_suffix


class _AssetHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []
        self.importmaps = []
        self.inline_scripts = []
        self.styles = []
        self._capture = None
        self._buf = []

    def handle_starttag(self, tag, attrs):
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag == "script":
            script_type = attr_map.get("type", "").strip().lower()
            if attr_map.get("src"):
                self.assets.append((tag, "src", attr_map["src"]))
            if script_type == "importmap":
                self._capture = "importmap"
                self._buf = []
            elif not attr_map.get("src") and script_type in ("", "module", "text/javascript", "application/javascript"):
                self._capture = "script"
                self._buf = []
        elif tag == "link" and attr_map.get("href"):
            self.assets.append((tag, "href", attr_map["href"]))
        elif tag in ("img", "audio", "video", "source", "iframe", "embed") and attr_map.get("src"):
            self.assets.append((tag, "src", attr_map["src"]))
        elif tag == "object" and attr_map.get("data"):
            self.assets.append((tag, "data", attr_map["data"]))
        elif tag == "style":
            self._capture = "style"
            self._buf = []

    def handle_data(self, data):
        if self._capture is not None:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if self._capture == "importmap" and tag == "script":
            raw = json.loads("".join(self._buf))
            self.importmaps.append({
                "imports": raw.get("imports", {}),
                "scopes": raw.get("scopes", {}),
            })
            self._capture = None
            self._buf = []
        elif self._capture == "script" and tag == "script":
            self.inline_scripts.append("".join(self._buf))
            self._capture = None
            self._buf = []
        elif self._capture == "style" and tag == "style":
            self.styles.append("".join(self._buf))
            self._capture = None
            self._buf = []


def _traverse_js_graph(roots: list, static: Path, imports: dict, scopes: dict, page_label: str):
    pending = []
    for item in roots:
        if isinstance(item, tuple):
            pending.append(item)
        else:
            resolved = item.resolve()
            url = "/" + resolved.relative_to(static).as_posix() if resolved.is_relative_to(static) else str(resolved)
            pending.append((resolved, url))
    visited_urls = set()
    visited_files = set()
    while pending:
        file, ref_url = pending.pop()
        file = file.resolve()
        if ref_url in visited_urls:
            continue
        visited_urls.add(ref_url)
        if not file.is_relative_to(static) or not file.is_file():
            raise AssertionError(f"Missing or out-of-tree JS module (page {page_label}): {file}")
        visited_files.add(file)
        for raw_spec in _extract_js_specifiers(file.read_text()):
            target_url = _resolve_import_spec(
                raw_spec, file, static, imports, scopes, page_label, referrer_url=ref_url
            )
            disk_path, _ = _split_url_suffix(target_url)
            pending.append((static / disk_path.lstrip("/"), target_url))
    return visited_files


def _scan_static_tree(static: Path):
    static = static.resolve()
    vendor = static / "vendor"
    all_visited = set()
    html_files = [
        p for p in sorted(static.rglob("*.html"))
        if not p.resolve().is_relative_to(vendor)
    ]
    for html_file in html_files:
        parser = _AssetHTMLParser()
        parser.feed(html_file.read_text())
        page_imports = {}
        page_scopes = {}
        page_roots = []
        for tag, attr, raw_ref in parser.assets:
            ref = raw_ref.strip()
            if not ref or ref.lower().startswith("data:"):
                continue
            ref_path, ref_suffix = _split_url_suffix(ref)
            if _EXTERNAL_URL_RE.match(ref):
                raise AssertionError(f"External URL in {html_file}: <{tag} {attr}={raw_ref!r}>")
            target = (static / ref_path.lstrip("/") if ref_path.startswith("/") else html_file.parent / ref_path).resolve()
            if not target.is_relative_to(static) or not target.is_file():
                raise AssertionError(f"Missing or out-of-tree asset in {html_file}: {raw_ref!r} -> {target}")
            if tag == "script":
                norm_url = "/" + target.relative_to(static).as_posix() + ref_suffix
                page_roots.append((target, norm_url))
        for imap in parser.importmaps:
            _validate_importmap_entries(imap.get("imports", {}), html_file, static, page_imports)
            for scope_prefix, scope_map in imap.get("scopes", {}).items():
                scope_path, _ = _split_url_suffix(scope_prefix)
                if _EXTERNAL_URL_RE.match(scope_prefix) or not scope_path.startswith(("/", "./", "../")):
                    raise AssertionError(f"External or invalid importmap scope in {html_file}: {scope_prefix!r}")
                norm_scope = _normalize_url_like(
                    scope_prefix,
                    html_file.parent,
                    static,
                    f"importmap scope in {html_file}",
                    preserve_suffix=True,
                )
                scope_dest = page_scopes.setdefault(norm_scope, {})
                _validate_importmap_entries(scope_map, html_file, static, scope_dest)
        for inline_js in parser.inline_scripts:
            for raw_spec in _extract_js_specifiers(inline_js):
                target_url = _resolve_import_spec(
                    raw_spec, html_file, static, page_imports, page_scopes, html_file.name
                )
                disk_path, _ = _split_url_suffix(target_url)
                page_roots.append((static / disk_path.lstrip("/"), target_url))
        for style_text in parser.styles:
            for m in _CSS_URL_RE.finditer(style_text):
                ref = (m.group(1) or m.group(2) or "").strip()
                if ref and not ref.lower().startswith("data:") and _EXTERNAL_URL_RE.match(ref):
                    raise AssertionError(f"External CSS URL in {html_file}: {ref!r}")
        # Traverse this HTML page's script graph strictly with THIS page's own import map.
        all_visited.update(_traverse_js_graph(page_roots, static, page_imports, page_scopes, html_file.name))
    for css_file in sorted(static.rglob("*.css")):
        if css_file.resolve().is_relative_to(vendor):
            continue
        for m in _CSS_URL_RE.finditer(css_file.read_text()):
            ref = (m.group(1) or m.group(2) or "").strip()
            if ref and not ref.lower().startswith("data:") and _EXTERNAL_URL_RE.match(ref):
                raise AssertionError(f"External CSS URL in {css_file}: {ref!r}")
    # Also scan any unreferenced non-vendor JS/MJS modules with an empty import map.
    orphan_roots = [
        js_file
        for pattern in ("*.js", "*.mjs")
        for js_file in sorted(static.rglob(pattern))
        if not js_file.resolve().is_relative_to(vendor) and js_file.resolve() not in all_visited
    ]
    if orphan_roots:
        all_visited.update(_traverse_js_graph(orphan_roots, static, {}, {}, "<unreferenced>"))
    return html_files, all_visited


class OfflineTests(unittest.TestCase):
    def test_empty_hub_cache_fails_without_network(self):
        # Fresh process: HF caches its environment settings during import. Even
        # inherited opt-in values must not silently re-enable network access.
        with tempfile.TemporaryDirectory() as cache:
            env = {**os.environ, "HF_HOME": cache, "HF_HUB_CACHE": cache,
                   "HF_HUB_OFFLINE": "0", "HF_HUB_DISABLE_TELEMETRY": "0",
                   "PYTHONPATH": str(ROOT / "explorer")}
            result = subprocess.run([sys.executable, "-c", '''
import sys
attempts = []
def audit(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        attempts.append(event)
        raise RuntimeError("unexpected network access")
sys.addaudithook(audit)
import config
from huggingface_hub import constants, snapshot_download
from transformers import AutoConfig, AutoTokenizer
assert constants.HF_HUB_OFFLINE and constants.HF_HUB_DISABLE_TELEMETRY
for load in (snapshot_download, AutoConfig.from_pretrained, AutoTokenizer.from_pretrained):
    try:
        load("offline-test/uncached-model", local_files_only=True)
    except (OSError, ValueError):
        pass
    else:
        raise AssertionError("missing files should fail")
assert not attempts, attempts
'''], env=env, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_removed_tools_cannot_read_or_publish(self):
        import agent_mcp
        names = {t["name"] for t in agent_mcp.TOOLS}
        self.assertIn("steer", names)
        self.assertIn("overview", names)
        self.assertFalse(any(n.startswith("neuronary_") for n in names))
        with patch.object(agent_mcp.urllib.request, "urlopen") as network:
            for operation in ("search", "get", "publish", "update", "comment", "reproduce",
                              "vote", "neuron", "readouts", "interpret"):
                with self.assertRaisesRegex(ValueError, "unknown tool"):
                    agent_mcp.call("neuronary_" + operation, {})
            network.assert_not_called()

    def test_browser_module_graph_is_local_and_complete(self):
        static = ROOT / "explorer/static"
        html_files, visited = _scan_static_tree(static)
        scanned_names = {p.name for p in html_files}
        self.assertTrue(
            {"index.html", "weights.html", "harness.html", "lazarus.html", "forensics.html"}.issubset(scanned_names)
        )
        self.assertIn((static / "vendor/three/build/three.module.js").resolve(), visited)
        for rel in ("forensics/app.js", "forensics/views.js", "forensics/scene.js"):
            self.assertIn((static / rel).resolve(), visited)

    def test_static_scanner_rejects_external_cdn_html_and_nested_js(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "forensics.html").write_text(
                '<!doctype html><html><head><script src="https://cdn.example.com/lib.js"></script></head></html>'
            )
            with self.assertRaisesRegex(AssertionError, "External URL"):
                _scan_static_tree(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "forensics.html").write_text(
                '<!doctype html><html><head><link rel="stylesheet" href="https://cdn.example.com/app.css"></head></html>'
            )
            with self.assertRaisesRegex(AssertionError, "External URL"):
                _scan_static_tree(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "forensics"
            nested.mkdir()
            (nested / "panel.js").write_text('import x from "https://cdn.example.com/x.js";\n')
            with self.assertRaisesRegex(AssertionError, "External or non-local JS import"):
                _scan_static_tree(root)

    def test_static_scanner_checks_dynamic_imports_and_importmap_scopes(self):
        # Missing local literal dynamic import fails
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.js").write_text('export async function load() { return await import("./missing.js"); }\n')
            with self.assertRaisesRegex(AssertionError, "Missing or out-of-tree JS module"):
                _scan_static_tree(root)
        # External literal dynamic import fails
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.js").write_text('const p = import("https://cdn.example.com/dyn.js");\n')
            with self.assertRaisesRegex(AssertionError, "External or non-local JS import"):
                _scan_static_tree(root)
        # External target inside importmap scopes fails
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"imports": {}, "scopes": {"/forensics/": {"chart": "https://cdn.example.com/chart.js"}}}'
                '</script></head></html>'
            )
            with self.assertRaisesRegex(AssertionError, "External or invalid importmap target"):
                _scan_static_tree(root)
        # Missing local target inside importmap scopes fails
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"imports": {}, "scopes": {"/forensics/": {"chart": "/vendor/missing.js"}}}'
                '</script></head></html>'
            )
            with self.assertRaisesRegex(AssertionError, "Missing or out-of-tree importmap target"):
                _scan_static_tree(root)
        # Valid local scoped importmap resolves scoped dynamic import cleanly when loaded by that page
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "forensics").mkdir()
            (root / "vendor").mkdir()
            (root / "vendor" / "chart.js").write_text("export const ok = true;\n")
            (root / "forensics" / "panel.js").write_text('export const load = () => import("chart");\n')
            (root / "index.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"imports": {}, "scopes": {"/forensics/": {"chart": "/vendor/chart.js"}}}'
                '</script></head><body><script type="module" src="/forensics/panel.js"></script></body></html>'
            )
            _, visited = _scan_static_tree(root)
            self.assertIn((root / "vendor" / "chart.js").resolve(), visited)

    def test_static_scanner_enforces_per_page_maps_scoped_url_remaps_and_syntax_lexing(self):
        # 1. Page-specific import maps: pageB's importmap must NOT satisfy pageA's bare import
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "vendor").mkdir()
            (root / "vendor" / "chart.js").write_text("export const ok = true;\n")
            (root / "a.js").write_text('import { ok } from "chart";\nconsole.log(ok);\n')
            (root / "page_a.html").write_text(
                '<!doctype html><html><body><script type="module" src="/a.js"></script></body></html>'
            )
            (root / "page_b.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"imports": {"chart": "/vendor/chart.js"}}'
                '</script></head><body><script type="module" src="/a.js"></script></body></html>'
            )
            with self.assertRaisesRegex(AssertionError, r"page_a\.html"):
                _scan_static_tree(root)

        # 2. Valid WHATWG scoped URL remap (both root-relative and document-relative keys/scopes)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "forensics").mkdir()
            (root / "vendor").mkdir()
            (root / "vendor" / "new.js").write_text("export const v = 2;\n")
            (root / "forensics" / "panel.js").write_text(
                'import { v } from "./old.js";\nexport const d = () => import("./legacy/new.js");\n'
            )
            (root / "index.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"scopes": {"/forensics/": {'
                '"/forensics/old.js": "/vendor/new.js",'
                '"/forensics/legacy/": "/vendor/"'
                '}}}</script></head>'
                '<body><script type="module" src="/forensics/panel.js"></script></body></html>'
            )
            (root / "forensics" / "sub.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"scopes": {"./": {'
                '"./old.js": "../vendor/new.js",'
                '"./legacy/": "../vendor/"'
                '}}}</script></head>'
                '<body><script type="module" src="./panel.js"></script></body></html>'
            )
            _, visited = _scan_static_tree(root)
            self.assertIn((root / "vendor" / "new.js").resolve(), visited)

        # 3. Syntax-aware JS lexing: import(...) in strings/templates/comments/regexes/properties is ignored,
        #    while real multi-line imports and template-${...} dynamic imports are caught
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "help.js").write_text(
                r"""const a = 'Example: import("./not-a-dep.js")';
const b = "from './also-not-a-dep.js'";
const c = `Help: await import("https://cdn.example.com/fake.js")`;
const d = /['"`]import\("\.\/nope\.js"\)/g;
const e = { import: 1, from: "./prop-not-a-dep.js" };
// import("./commented.js")
/* import x from "./block-comment.js" */
export { a, b, c, d, e };
"""
            )
            (root / "index.html").write_text(
                '<!doctype html><html><body><script type="module" src="/help.js"></script></body></html>'
            )
            _, visited = _scan_static_tree(root)
            self.assertEqual(visited, {(root / "help.js").resolve()})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "real_in_template.js").write_text(
                'export async function run() { return `${await import("./missing.js")}`; }\n'
            )
            with self.assertRaisesRegex(AssertionError, "Missing or out-of-tree JS module"):
                _scan_static_tree(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "multiline.js").write_text(
                'import {\n  foo,\n  bar,\n} from "./missing.js";\n'
            )
            with self.assertRaisesRegex(AssertionError, "Missing or out-of-tree JS module"):
                _scan_static_tree(root)

    def test_static_scanner_preserves_query_fragment_importmap_keys(self):
        # Distinct ?query and #fragment import-map keys must resolve independently;
        # query/fragment is stripped only when checking the final target file on disk.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "vendor").mkdir()
            (root / "vendor" / "v1.js").write_text("export const v = 1;\n")
            (root / "vendor" / "v2.js").write_text("export const v = 2;\n")
            (root / "vendor" / "frag_a.js").write_text("export const f = 'a';\n")
            (root / "vendor" / "frag_b.js").write_text("export const f = 'b';\n")
            (root / "app.js").write_text(
                'import { v as v1 } from "./mod.js?v=1";\n'
                'import { v as v2 } from "./mod.js?v=2";\n'
                'import { f as fa } from "./mod.js#a";\n'
                'import { f as fb } from "./mod.js#b";\n'
                'export const sum = [v1, v2, fa, fb];\n'
            )
            (root / "index.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"imports": {'
                '"./mod.js?v=1": "/vendor/v1.js?cache=1",'
                '"./mod.js?v=2": "/vendor/v2.js",'
                '"./mod.js#a": "/vendor/frag_a.js",'
                '"./mod.js#b": "/vendor/frag_b.js"'
                '}}</script></head>'
                '<body><script type="module" src="/app.js?bust=1"></script></body></html>'
            )
            _, visited = _scan_static_tree(root)
            for target in ("vendor/v1.js", "vendor/v2.js", "vendor/frag_a.js", "vendor/frag_b.js"):
                self.assertIn((root / target).resolve(), visited)

            # An unmapped query (?v=3) must NOT collide with ?v=1 or ?v=2 and must fail when mod.js is absent.
            (root / "app.js").write_text('import { v } from "./mod.js?v=3";\nexport { v };\n')
            with self.assertRaisesRegex(AssertionError, "Missing or out-of-tree JS module"):
                _scan_static_tree(root)

    def test_static_scanner_handles_unicode_line_comments_and_control_flow_regexes(self):
        # 1. U+2028, U+2029, and CR terminate `//` line comments per ECMAScript;
        #    a following import MUST be extracted, never swallowed.
        for sep in ("\u2028", "\u2029", "\r"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "app.js").write_text(
                    f'// comment ended by unicode/cr{sep}import "./missing.js";\n',
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(AssertionError, "Missing or out-of-tree JS module"):
                    _scan_static_tree(root)

        # 2. Regex literals immediately after `if (...)`, `while (...)`, `for (...)`,
        #    `for await (...)`, and `with (...)` must lex as REGEX, not division.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ok.js").write_text(
                'export function f(cond, s, xs) {\n'
                '  if (cond) /import\\("https:\\/\\/cdn.example.com\\/fake1.js"\\)/g.test(s);\n'
                '  while (false) /import\\("https:\\/\\/cdn.example.com\\/fake2.js"\\)/g.test(s);\n'
                '  for (let i = 0; i < 0; i++) /"import(\'./fake3.js\')"/g.test(s);\n'
                '  const ratio = (10 + 2) / 3;\n'
                '  return ratio;\n'
                '}\n',
                encoding="utf-8",
            )
            (root / "index.html").write_text(
                '<!doctype html><html><body><script type="module" src="/ok.js"></script></body></html>'
            )
            _, visited = _scan_static_tree(root)
            self.assertEqual(visited, {(root / "ok.js").resolve()})

        # 3. Unmatched quote inside a control-flow regex must NOT swallow a subsequent real import.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sneaky.js").write_text(
                'if (globalThis.flag) /"/.test("x");\n'
                'import("./missing_after_regex.js");\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "Missing or out-of-tree JS module"):
                _scan_static_tree(root)

    def test_static_scanner_matches_browser_loaded_modules(self):
        chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
        if not chrome:
            self.skipTest("No headless Chromium/Chrome binary available")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "vendor").mkdir()
            (root / "vendor" / "v1.js").write_text("export const v1 = 'one';\n", encoding="utf-8")
            (root / "vendor" / "v2.js").write_text("export const v2 = 'two';\n", encoding="utf-8")
            (root / "vendor" / "after_u2028.js").write_text("export const u = 'ok';\n", encoding="utf-8")
            (root / "vendor" / "after_regex.js").write_text("export const r = 'ok';\n", encoding="utf-8")
            (root / "entry.js").write_text(
                'import { v1 } from "./ver.js?v=1";\n'
                'import { v2 } from "./ver.js?v=2";\n'
                '// line comment terminated by U+2028\u2028'
                'import { u } from "/vendor/after_u2028.js";\n'
                'if (true) /"/.test("x");\n'
                'const mod = await import("/vendor/after_regex.js");\n'
                'document.body.dataset.loaded = [v1, v2, u, mod.r].join(",");\n',
                encoding="utf-8",
            )
            (root / "index.html").write_text(
                '<!doctype html><html><head><script type="importmap">'
                '{"imports": {"./ver.js?v=1": "/vendor/v1.js", "./ver.js?v=2": "/vendor/v2.js"}}'
                '</script></head><body><script type="module" src="/entry.js"></script></body></html>',
                encoding="utf-8",
            )

            _, scanner_visited = _scan_static_tree(root)

            requested_js = set()

            class RecordingHandler(SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=str(root), **kwargs)

                def log_message(self, format, *args):
                    return

                def do_GET(self):
                    clean_path = self.path.split("#", 1)[0].split("?", 1)[0]
                    if clean_path.endswith(".js"):
                        requested_js.add((root / clean_path.lstrip("/")).resolve())
                    return super().do_GET()

            server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                proc = subprocess.run(
                    [
                        chrome,
                        "--headless=new",
                        "--no-sandbox",
                        "--disable-gpu",
                        "--virtual-time-budget=3000",
                        "--dump-dom",
                        f"http://127.0.0.1:{port}/index.html",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('data-loaded="one,two,ok,ok"', proc.stdout)
            self.assertEqual(scanner_visited, requested_js)

    def test_calibration_requires_a_local_corpus(self):
        from runtime import Runtime
        runtime = Runtime.__new__(Runtime)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "EXPLORER_CALIBRATION_FILE"):
                runtime.build_act_scale("unused.npz")

    def test_calibration_uses_local_text_and_respects_token_budget(self):
        import numpy as np
        import torch
        from runtime import Runtime
        runtime = Runtime.__new__(Runtime)
        runtime.ensure_loaded = lambda: None
        runtime.lm = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(
            down_proj=SimpleNamespace(in_features=1)))])
        runtime.tok = lambda text, **kw: SimpleNamespace(input_ids=[int(x) for x in text.split()])
        chunks = []
        def capture(ids, skip_first):
            self.assertTrue(skip_first)
            chunks.append(ids)
            return {0: (torch.tensor([max(ids[1:])]), None, torch.tensor([min(ids[1:])]), None)}
        runtime.all_activations = capture
        with tempfile.TemporaryDirectory() as directory:
            corpus, output = Path(directory) / "input.txt", Path(directory) / "scale.npz"
            corpus.write_text("0 3 -2\n1 7 -4 9 99 100\n")
            with patch.dict(os.environ, {"EXPLORER_CALIBRATION_FILE": str(corpus)}):
                runtime.build_act_scale(output, tokens=7, seq=4)
            self.assertEqual(chunks, [[0, 3, -2, 1], [7, -4, 9]])
            with np.load(output) as saved:
                self.assertEqual(int(saved["tokens"]), 7)
                self.assertEqual(saved["pos"].item(), 9)
                self.assertEqual(saved["neg"].item(), -4)
                self.assertEqual(str(saved["source"]), str(corpus))


if __name__ == "__main__":
    unittest.main()
