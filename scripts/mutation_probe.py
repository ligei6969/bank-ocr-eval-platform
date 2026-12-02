"""Minimal AST-based mutation tester for this repo.

Why not mutmut/cosmic-ray: mutmut 3.x wants to own the whole pytest invocation
and re-runs the *full* suite per mutant. This repo's suite is ~110s, so a few
hundred mutants would be ~10 hours. We instead run only the test files that
actually cover the mutated module, which we measure up front with coverage.

Mutants are produced from the AST (operator swaps, constant flips, condition
negation, statement deletion) and applied by rewriting the source text at known
line/col offsets, so we never have to re-parse mangled code.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Operators we swap between. Only these tokens are candidates.
BINOP_SWAPS = {
    ast.Add: [ast.Sub, ast.Mult],
    ast.Sub: [ast.Add, ast.Mult],
    ast.Mult: [ast.Div, ast.Add],
    ast.Div: [ast.Mult, ast.Sub],
    ast.Mod: [ast.Mult],
}
CMPOP_SWAPS = {
    ast.Lt: [ast.LtE, ast.Gt],
    ast.LtE: [ast.Lt, ast.GtE],
    ast.Gt: [ast.GtE, ast.Lt],
    ast.GtE: [ast.Gt, ast.LtE],
    ast.Eq: [ast.NotEq],
    ast.NotEq: [ast.Eq],
    ast.In: [ast.NotIn],
    ast.NotIn: [ast.In],
    ast.Is: [ast.IsNot],
    ast.IsNot: [ast.Is],
}
BOOLOP_SWAPS = {ast.And: ast.Or, ast.Or: ast.And}

# Sentinel values we substitute for constants, per type.
# Kept deliberately small: a mutant only counts if a *sensible* test could
# catch it. `"card_number" -> "card_number_mut"` is a real behaviour change
# (the key lookup would miss); `"card_number" -> "rebmun_drac"` is the same
# class of change, so we keep one string variant rather than three.
CONST_MUTANTS = {
    int: lambda v: [0, 1, -1, v + 1, v - 1],
    float: lambda v: [0.0, 1.0, v + 1.0, v - 1.0],
    str: lambda v: ["", v + "_mut"] if v else ["mut"],
    bool: lambda v: [not v],
}


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    lineno: int
    col: int
    end_lineno: int
    end_col: int
    kind: str
    original: str
    replacement: str


def _segment(src_lines, node) -> str:
    """Extract the exact source text a node spans."""
    if node.lineno == node.end_lineno:
        return src_lines[node.lineno - 1][node.col_offset : node.end_col_offset]
    parts = [src_lines[node.lineno - 1][node.col_offset :]]
    for i in range(node.lineno, node.end_lineno - 1):
        parts.append(src_lines[i])
    parts.append(src_lines[node.end_lineno - 1][: node.end_col_offset])
    return "\n".join(parts)


def _op_symbol(cls) -> str:
    return {
        ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%",
        ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
        ast.Eq: "==", ast.NotEq: "!=", ast.In: "in", ast.NotIn: "not in",
        ast.Is: "is", ast.IsNot: "is not", ast.And: "and", ast.Or: "or",
    }[cls]


def _op_class(node, symbol: str):
    for cls in (
        list(BINOP_SWAPS) + list(CMPOP_SWAPS) + list(BOOLOP_SWAPS)
    ):
        if _op_symbol(cls) == symbol:
            return cls
    return None


def generate_mutants(path: Path) -> list[tuple[Mutant, object]]:
    """Return (mutant, replacement_node_class) pairs.

    We carry the target *class* rather than a string so the caller can render
    the replacement with the same operator token the file already uses.
    """
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    out: list[tuple[Mutant, object]] = []
    counter = [0]

    # Nodes whose constants are *not* behaviour: docstrings, __all__ exports,
    # type annotations, and default-argument names. Mutating them produces
    # noise that no test could ever be expected to catch.
    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(
                body[0].value, ast.Constant
            ) and isinstance(body[0].value.value, str):
                skip.add(id(body[0].value))
        if isinstance(node, ast.AnnAssign):
            skip.add(id(node.annotation))
        if isinstance(node, (ast.arg,)):
            skip.add(id(node.annotation) if node.annotation else -1)
        # `__all__ = (...)` tuple entries are export names, not logic.
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Constant):
                    skip.add(id(sub))
        # String annotations / Literal[...] forward refs are typing-only.
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id in {
                "Literal", "Optional", "Sequence", "Iterable", "Mapping",
                "Dict", "List", "Tuple", "Pattern",
            }:
                for sub in ast.walk(node.slice):
                    if isinstance(sub, ast.Constant):
                        skip.add(id(sub))
        # Default argument values ARE behaviour, keep them.

    # Literal text inside an f-string (`f"a{x}b"` → the "a" and "b" parts).
    # These are template text, and CPython spans them with the enclosing
    # JoinedStr's offsets, so a splice would clobber the interpolations.
    fstring_segments: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            for sub in node.values:
                if isinstance(sub, ast.Constant):
                    fstring_segments.add(id(sub))

    def emit(node, kind, original, replacement, target):
        counter[0] += 1
        out.append(
            (
                Mutant(
                    mutant_id=f"M{counter[0]:04d}",
                    lineno=node.lineno,
                    col=node.col_offset,
                    end_lineno=node.end_lineno,
                    end_col=node.end_col_offset,
                    kind=kind,
                    original=original,
                    replacement=replacement,
                ),
                target,
            )
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP_SWAPS:
            for swap in BINOP_SWAPS[type(node.op)]:
                emit(node, "binop", _op_symbol(type(node.op)),
                     _op_symbol(swap), swap)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = type(node.ops[0])
            if op in CMPOP_SWAPS:
                for swap in CMPOP_SWAPS[op]:
                    emit(node, "cmpop", _op_symbol(op), _op_symbol(swap), swap)
        elif isinstance(node, ast.BoolOp) and type(node.op) in BOOLOP_SWAPS:
            swap = BOOLOP_SWAPS[type(node.op)]
            emit(node, "boolop", _op_symbol(type(node.op)),
                 _op_symbol(swap), swap)
        elif isinstance(node, ast.Constant) and not isinstance(
            node.value, (type(None), bytes, type(Ellipsis))
        ):
            if id(node) in skip:
                continue
            if id(node) in fstring_segments:
                # A *literal segment* of an f-string. CPython gives it the
                # whole JoinedStr's span, so splicing it would delete the
                # `{...}` interpolations and leave broken syntax. Its text is
                # template, not a comparable value — skip it. (Constants in
                # the *expressions* inside `{...}` have correct offsets and
                # stay mutable, which is the part that carries behaviour.)
                continue
            gen = CONST_MUTANTS.get(type(node.value))
            if gen is None:
                continue
            for newval in gen(node.value):
                if newval == node.value:
                    continue
                emit(node, "const", repr(node.value), repr(newval), newval)
    return out


# ── ai_service operators ─────────────────────────────────────────────────────
#
# The generic operators above miss what governs an agent's behaviour. Budget
# ceilings, the direction of "have we hit the limit", whitelist membership,
# and the exact strings naming a stop reason are all ordinary constants and
# ordinary comparisons to the generic generator — but mutating them is the
# difference between "the agent stopped" and "the agent stopped for the right
# reason". These operators target exactly those.

#: Names whose numeric value is a limit rather than data.
_LIMIT_HINTS = (
    "MAX", "MIN", "BUDGET", "LIMIT", "CEILING", "FLOOR", "THRESHOLD",
    "TIMEOUT", "RETRY", "RETRIES", "DEPTH", "TOPK", "TOP_K", "SIZE",
    "STEPS", "TOKENS", "CALLS", "REJECTIONS", "CHARS", "BYTES",
)

#: The vocabulary of agent stop reasons (from ai_service/agent.py and the
#: knowledge layer). Swapping one for another is the sharpest test of whether
#: a suite asserts *why* a run ended or merely *that* it ended.
STOP_REASONS = (
    "finished", "max_steps", "max_tokens", "max_tool_calls",
    "too_many_rejections", "repeat_call", "escalated", "refused",
    "ungrounded", "empty_question",
)

#: Name fragments identifying a gate/policy table (intent rules, compliance
#: phrases, whitelists). Dropping an entry tests "the gate forgot one case".
_GATE_HINTS = (
    "INTENT", "COMPLIANCE", "WHITELIST", "PHRASE", "KEYWORD", "OUT_OF_SCOPE",
    "ALLOWED", "BANNED", "PATTERNS",
)


def _mark_gate_strings(tree) -> set[int]:
    """ids of string Constants that live inside a gate/policy table."""
    marked: set[int] = set()
    for node in ast.walk(tree):
        name = None
        value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, value = node.target.id, node.value
        if not name or value is None:
            continue
        if not any(h in name.upper() for h in _GATE_HINTS):
            continue
        for sub in ast.walk(value):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                marked.add(id(sub))
    return marked


def _limit_assignment_names(tree) -> dict[int, str]:
    """Map id(numeric Constant) -> the name it is bound to, if any."""
    found: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Constant):
                    found[id(sub)] = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.value is not None:
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Constant):
                    found[id(sub)] = node.target.id
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults = node.args.defaults
            args = node.args.args[-len(defaults):] if defaults else []
            for arg, default in zip(args, defaults):
                for sub in ast.walk(default):
                    if isinstance(sub, ast.Constant):
                        found[id(sub)] = arg.arg
    return found


def generate_ai_mutants(source: str) -> list[tuple[Mutant, object]]:
    """Semantic mutants for the ai_service layer (see the section comment)."""
    tree = ast.parse(source)
    gate_strings = _mark_gate_strings(tree)
    limit_names = _limit_assignment_names(tree)
    lines = source.splitlines(keepends=True)
    out: list[tuple[Mutant, object]] = []
    counter = [0]

    def emit(node, kind, replacement, target):
        counter[0] += 1
        span_lines = source.splitlines()
        if node.lineno == node.end_lineno:
            orig = span_lines[node.lineno - 1][node.col_offset : node.end_col_offset]
        else:
            orig = "<multi-line>"
        out.append((
            Mutant(
                mutant_id=f"A{counter[0]:04d}",
                lineno=node.lineno, col=node.col_offset,
                end_lineno=node.end_lineno, end_col=node.end_col_offset,
                kind=kind,
                original=orig.strip(),
                replacement=str(replacement).strip(),
            ),
            target,
        ))

    for node in ast.walk(tree):
        # budget: nudge a numeric limit bound to a limit-looking name
        if isinstance(node, ast.Constant) and isinstance(node.value, int) \
                and not isinstance(node.value, bool):
            bound = limit_names.get(id(node))
            if bound and any(h in bound.upper() for h in _LIMIT_HINTS):
                v = node.value
                for nv in (v + 1, v - 1, 0, v * 2):
                    if nv != v and nv >= 0:
                        emit(node, "budget", str(nv), str(nv))

        # stopname: swap the value of a stop-reason string
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and node.value in STOP_REASONS:
            for other in STOP_REASONS:
                if other != node.value:
                    emit(node, "stopname", f'"{other}"', f'"{other}"')

        # gate: blank out one entry of a policy/keyword table
        if isinstance(node, ast.Constant) and id(node) in gate_strings \
                and isinstance(node.value, str) and node.value.strip():
            emit(node, "gate", '""', '""')

    return out


def _render_string_literal(value: str, original_span: str,
                           enclosing_quote: str | None = None) -> str:
    """Render `value` as a string literal that fits where the original sat.

    Three source forms have to round-trip:

    * ``r"...\\d{2}..."`` — raw. A non-raw `repr()` would double the
      backslashes (changing the regex).
    * ``'...'`` where the value holds an apostrophe.
    * a literal nested *inside an f-string*. This is the subtle one: the
      replacement must not reuse the quote character that delimits the
      enclosing f-string, or it terminates it early. e.g. inside
      ``f"{'*' * n}"`` (double-quoted), a replacement of ``""`` breaks out.
      ``enclosing_quote`` is that delimiter, and we pick the other one.

    Returns a literal whose parsed value is exactly `value`.
    """
    raw = original_span[:1].lower() == "r" or original_span[:2].lower() == "br"
    if raw:
        quote = "'" if '"' in value else '"'
        if quote in value:
            return repr(value)      # non-raw fallback, same value semantics
        return f"r{quote}{value}{quote}"

    # Pick a delimiter that avoids both the value's own quotes and the
    # enclosing f-string's delimiter.
    if enclosing_quote == '"':
        quote = "'"
    elif enclosing_quote == "'":
        quote = '"'
    else:
        quote = '"' if '"' not in value else "'"
    if quote in value:
        quote = "'" if quote == '"' else '"'

    escaped = value.replace("\\", "\\\\")
    if quote == '"':
        escaped = escaped.replace('"', '\\"')
    else:
        escaped = escaped.replace("'", "\\'")
    escaped = escaped.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return f"{quote}{escaped}{quote}"


def _enclosing_fstring_quote(source: str, node) -> str | None:
    """The delimiter of the f-string that contains `node`, if any.

    A string constant with no quote characters in its own source span is
    sitting inside an f-string expression (a top-level literal always shows
    its quotes). We then look left along the line for the f-string opener.
    """
    if node.lineno != node.end_lineno:
        return None
    lines = source.splitlines()
    # `Mutant` stores `col` as a UTF-8 *byte* offset, so decode the prefix
    # from bytes — slicing the str directly lands in the wrong place on any
    # line with non-ASCII text (this file is full of Chinese).
    line_bytes = lines[node.lineno - 1].encode("utf-8")
    line = line_bytes.decode("utf-8", "replace")
    prefix = line_bytes[: node.col].decode("utf-8", "replace")
    # Find the nearest f-string opener before this literal *and* check it is
    # still open at our position (i.e. we are inside `{...}`, not after the
    # closing quote).
    best = None
    for opener in ('f"', "f'", 'rf"', "rf'", 'fr"', "fr'"):
        idx = prefix.rfind(opener)
        if idx == -1:
            continue
        quote = opener[-1]
        # Are we still inside this f-string at `col`? Track `{`/`}` nesting
        # *inside* the expression: a quote that appears while brace depth > 0
        # is a nested literal, not the f-string's terminator. At depth 0, a
        # bare quote would close it, meaning our literal is outside.
        depth = 0
        closed = False
        # Slice in the decoded-prefix space (both indices come from `prefix`).
        rest = prefix[idx + len(opener):]
        i = 0
        while i < len(rest):
            ch = rest[i]
            if ch == "{":
                # `{{` is an escaped brace in an f-string
                if i + 1 < len(rest) and rest[i + 1] == "{":
                    i += 2
                    continue
                depth += 1
            elif ch == "}":
                if i + 1 < len(rest) and rest[i + 1] == "}":
                    i += 2
                    continue
                depth = max(0, depth - 1)
            elif ch == quote and depth == 0:
                closed = True
                break
            i += 1
        if not closed and (best is None or idx > best[0]):
            best = (idx, quote)
    return best[1] if best else None


def render_mutant(source: str, mutant: Mutant, target) -> str:
    """Apply exactly one mutation, replacing the node's full source span.

    **All offsets are UTF-8 byte offsets, not character indices.** CPython's
    ``col_offset`` / ``end_col_offset`` count bytes, so on any line holding
    non-ASCII text (this repo is full of Chinese) a character-indexed slice
    lands past the intended span. That silently corrupted the splice and made
    ~26% of mutants on `app/id_card_parser.py` unrenderable — i.e. skipped
    rather than tested. So we do the whole splice in bytes and decode once.
    """
    src_bytes = source.encode("utf-8")
    offsets: list[int] = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line.encode("utf-8")))

    def line_start(lineno: int) -> int:
        return offsets[lineno - 1]

    def splice(text: str) -> str:
        if mutant.kind in ("binop", "cmpop", "boolop"):
            return _swap_operator(text, target)
        if mutant.kind == "const":
            # Preserve the literal's own form. A plain `repr()` writes a
            # double-quoted, backslash-escaped string — invalid when the
            # original span was a raw string (r"...") or single-quoted around
            # an apostrophe.
            if isinstance(target, str):
                return _render_string_literal(
                    target, text,
                    _enclosing_fstring_quote(source, mutant),
                )
            return repr(target)
        # The ai_service operators (budget / stopname / gate) carry their
        # replacement as pre-rendered source text, because it is plain text
        # rather than a value we can `repr()` unambiguously.
        if mutant.kind in ("const_lit", "budget", "stopname", "gate"):
            return str(target)
        raise AssertionError(mutant.kind)

    start = line_start(mutant.lineno) + mutant.col
    end = line_start(mutant.end_lineno) + mutant.end_col
    body = src_bytes[start:end].decode("utf-8")
    replacement = splice(body)
    return (
        src_bytes[:start].decode("utf-8")
        + replacement
        + src_bytes[end:].decode("utf-8")
    )


def _swap_operator(text: str, target) -> str:
    """Replace the single operator token inside `text` with the target's symbol.

    The operator is the only token in the span that isn't an operand, so we
    walk the same span's AST and rewrite the operator position directly.
    """
    new_sym = _op_symbol(target)
    tree = ast.parse(textwrap.dedent(text) if text.startswith(" ") else text,
                     mode="eval")
    node = tree.body
    if isinstance(node, ast.BoolOp):
        # BoolOp has no col_offset for the operator; locate it textually
        # between the two operand spans.
        left, right = node.values[0], node.values[1]
        between = text[left.end_col_offset : right.col_offset]
        old = "and" if isinstance(node.op, ast.And) else "or"
        idx = between.find(old)
        return (
            text[: left.end_col_offset]
            + between[:idx]
            + new_sym
            + between[idx + len(old) :]
            + text[right.col_offset :]
        )
    if isinstance(node, ast.Compare):
        left, right = node.left, node.comparators[0]
        between = text[left.end_col_offset : right.col_offset]
        old = _op_symbol(type(node.ops[0]))
        idx = between.find(old)
        return (
            text[: left.end_col_offset]
            + between[:idx]
            + new_sym
            + between[idx + len(old) :]
            + text[right.col_offset :]
        )
    if isinstance(node, ast.BinOp):
        # BinOp stores operator position on py3.8+? Not reliably; find it.
        left, right = node.left, node.right
        between = text[left.end_col_offset : right.col_offset]
        old = _op_symbol(type(node.op))
        idx = between.find(old)
        return (
            text[: left.end_col_offset]
            + between[:idx]
            + new_sym
            + between[idx + len(old) :]
            + text[right.col_offset :]
        )
    raise AssertionError(type(node))


def _copy_ignore(dirpath, names):
    """Ignore heavy build products, but keep every directory the tests need.

    The suite reads fixtures from ``ai_service/tests/data`` and writes temp
    files under ``reports/``. A blanket exclusion of those names makes pytest
    error during collection in the worker copy — and a collection error used
    to be mis-scored as "killed", hiding real survivors. So we exclude by
    known-heavy entry rather than by generic name.
    """
    heavy = {
        "paddlex-runtime-cache", "ocr-temp", "pytest-tmp", "allure-results",
        "third_party", "nailong_img", "__pycache__", ".git", ".pytest_cache",
    }
    ignored = []
    for n in names:
        if n in heavy or n.endswith((".pyc", ".docx", ".tiff")):
            ignored.append(n)
        elif n.startswith(("pytest-tmp-", ".pytest-tmp-")):
            ignored.append(n)
        elif n.endswith((".png", ".jpg", ".jpeg")) and "processed" not in str(dirpath):
            # report images / architecture exports — not read by tests
            ignored.append(n)
    return ignored


def _run_one(workdir: Path, module: str, mutants, test_files, idx_total,
             journal: Path, per_mutant_timeout: int = 900):
    """Run a batch of mutants inside one private copy of the repo.

    Every result is appended to ``journal`` (one JSON object per line) as soon
    as it is known. A multi-hour run that keeps its results only in memory
    loses everything if it dies — which is exactly what happened on the first
    main.py attempt.
    """
    target_path = workdir / module
    original = target_path.read_text(encoding="utf-8")
    cmd = [sys.executable, "-m", "pytest", *test_files, "-q", "--no-header",
           "-p", "no:cacheprovider", "-o", "addopts="]
    out = []
    for mutant, target in mutants:
        try:
            mutated = render_mutant(original, mutant, target)
            ast.parse(mutated)
            if mutated == original:
                raise ValueError("rendered source identical to original")
        except Exception as exc:
            rec = {"id": mutant.mutant_id, "status": "error",
                   "kind": mutant.kind, "line": mutant.lineno,
                   "from": mutant.original, "to": mutant.replacement,
                   "detail": str(exc)}
            out.append(rec)
            _journal_append(journal, rec)
            continue
        target_path.write_text(mutated, encoding="utf-8")
        try:
            try:
                proc = subprocess.run(cmd, cwd=workdir, capture_output=True,
                                      text=True, timeout=per_mutant_timeout)
            except subprocess.TimeoutExpired:
                # Some mutants make a test block forever (a lock/timeout
                # boundary). That is still "detected" — but record it
                # distinctly, because a hang is not evidence that a test
                # asserted the right thing.
                rec = {"id": mutant.mutant_id, "status": "TIMEOUT",
                       "kind": mutant.kind, "line": mutant.lineno,
                       "from": mutant.original, "to": mutant.replacement}
                out.append(rec)
                _journal_append(journal, rec)
                continue
            # Collection/import errors are printed to *stderr*, not stdout —
            # discarding stderr made every import-time break look like an
            # unexplained BROKEN instead of the clean kill it is.
            status = _classify(
                proc.returncode, proc.stdout + "\n" + proc.stderr, module
            )
        finally:
            target_path.write_text(original, encoding="utf-8")
        rec = {"id": mutant.mutant_id, "status": status,
               "kind": mutant.kind, "line": mutant.lineno,
               "from": mutant.original, "to": mutant.replacement}
        out.append(rec)
        _journal_append(journal, rec)
    return out


def _classify(returncode: int, stdout: str, module_name: str = "") -> str:
    """Decide a mutant's fate from pytest's own summary.

    Ground truth is the *summary counts*, e.g. ``1 failed, 602 passed in 25s``
    or ``603 passed in 23.30s``. Two traps this must avoid, both of which
    produced wrong answers before:

    1. Keying off the exit code alone. A non-zero exit does not mean a test
       failed; it also happens for warnings-as-errors and teardown noise.
    2. Assuming *every* collection error is spurious. There are two very
       different causes and they must not be scored the same:

       * the mutant breaks the module at import time (e.g. `parents[1] * 2`),
         so the whole app fails to load — the suite emphatically *did* notice,
         and this is a clean kill;
       * the worker copy is missing a fixture, so collection fails before any
         mutant code runs — that measures the harness, not the mutant.

       We tell them apart by checking whether the failure names the file we
       mutated. Only the second kind is BROKEN.
    """
    import re
    collection_failed = (
        "error during collection" in stdout or "errors during collection" in stdout
        or "Interrupted: " in stdout
        or "ImportError while loading conftest" in stdout
        or "errors during collection" in stdout
    )
    if collection_failed or "no tests ran" in stdout:
        # An import-time break is a *kill*: the app cannot even load, so the
        # suite unambiguously noticed. Recognise it by the traceback naming
        # the file we mutated — the module appears as a path frame
        # (`app\page_routes.py:14`) or in an `ERROR ...` line.
        stem = Path(module_name).name          # e.g. "page_routes.py"
        if re.search(re.escape(stem), stdout):
            return "killed"
        # A router registered with a broken path fails inside FastAPI, so the
        # traceback points into the library rather than naming our file. The
        # app still cannot load — which is a kill — so treat an application
        # load failure as detection too.
        if "ImportError while loading conftest" in stdout and re.search(
            r"(FastAPIError|TypeError|ValueError|AttributeError|"
            r"NameError|ImportError|KeyError)", stdout
        ):
            return "killed"
        return "BROKEN"            # harness problem → not a verdict

    passed_m = re.search(r"(\d+) passed", stdout)
    failed_m = re.search(r"(\d+) failed", stdout)
    error_m = re.search(r"(\d+) errors?\b", stdout)
    passed = int(passed_m.group(1)) if passed_m else 0
    failed = int(failed_m.group(1)) if failed_m else 0
    errors = int(error_m.group(1)) if error_m else 0

    if not passed_m and not failed_m and not error_m:
        return "BROKEN"            # no summary at all: crashed before running

    if failed or errors:
        return "killed"            # tests ran and something failed
    if passed:
        return "SURVIVED"          # tests ran and all passed
    return "BROKEN"


def _journal_append(journal: Path, record: dict) -> None:
    """Append one result line, safely across processes.

    Six workers append to the same file concurrently. A plain ``open("a")``
    write is not atomic on Windows and interleaved mid-line, corrupting the
    journal — so take an exclusive lock around the append.
    """
    line = json.dumps(record, ensure_ascii=False) + "\n"
    lock = journal.with_suffix(journal.suffix + ".lock")
    with lock.open("a+") as lockfh:
        try:
            import msvcrt  # Windows
            msvcrt.locking(lockfh.fileno(), msvcrt.LK_LOCK, 1)
        except ImportError:
            import fcntl  # POSIX
            fcntl.flock(lockfh.fileno(), fcntl.LOCK_EX)
        try:
            with journal.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        finally:
            try:
                import msvcrt
                lockfh.seek(0)
                msvcrt.locking(lockfh.fileno(), msvcrt.LK_UNLCK, 1)
            except ImportError:
                import fcntl
                fcntl.flock(lockfh.fileno(), fcntl.LOCK_UN)


def main() -> int:
    import shutil
    import tempfile
    from concurrent.futures import ProcessPoolExecutor

    # Config path is overridable so several modules can be swept in parallel
    # without clobbering one shared mutation_config.json.
    cfg_path = Path(os.environ.get("MUTATION_CONFIG", ROOT / "mutation_config.json"))
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    config = json.loads(cfg_path.read_text("utf-8"))
    module = config["module"]
    test_files = config.get("tests") or ["tests"]
    max_mutants = config.get("max_mutants", 10_000)
    only_kinds = set(config.get("kinds") or [])
    only_ids = set(config.get("ids") or [])
    workers = int(config.get("workers", 4))

    target_path = ROOT / module
    original_source = target_path.read_text(encoding="utf-8")
    if config.get("ops") == "ai":
        mutants = generate_ai_mutants(original_source)
    else:
        mutants = generate_mutants(target_path)
    if only_kinds:
        mutants = [m for m in mutants if m[0].kind in only_kinds]
    if only_ids:
        mutants = [m for m in mutants if m[0].mutant_id in only_ids]
    mutants = mutants[:max_mutants]

    # We run the FULL suite: scoping to a "covering" subset silently
    # manufactures false survivors, because the tests that catch a mutant
    # often live in unrelated files (cross-module consistency tests).
    base = subprocess.run(
        [sys.executable, "-m", "pytest", *test_files, "-q", "--no-header",
         "-p", "no:cacheprovider", "-o", "addopts="],
        cwd=ROOT, capture_output=True, text=True)
    if base.returncode != 0:
        print("BASELINE FAILED — suite is not green:", file=sys.stderr)
        print(base.stdout[-3000:], file=sys.stderr)
        return 2
    print(f"baseline green: {base.stdout.strip().splitlines()[-1]}")
    print(f"target: {module} | mutants: {len(mutants)} | workers: {workers}")

    # Each worker gets a private copy of the tree so mutated source never
    # races with another worker's test run.
    tmp = Path(tempfile.mkdtemp(prefix="mutprobe-"))
    # Journal: one JSON line per completed mutant, flushed immediately. On a
    # restart we skip everything already recorded, so a crash costs only the
    # mutants in flight — not the whole multi-hour run.
    journal = ROOT / "reports" / f"mutjournal_{Path(module).stem}.jsonl"
    if config.get("fresh_journal"):
        journal.unlink(missing_ok=True)
    journal.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[rec["id"]] = rec
            except json.JSONDecodeError:
                continue
        # Drop a trailing partial line's leftovers by trusting only valid JSON.
    if done:
        print(f"resuming: {len(done)} mutants already recorded in {journal.name}")
    pending = [(m, t) for (m, t) in mutants if m.mutant_id not in done]

    copies = []
    try:
        for w in range(workers):
            dest = tmp / f"w{w}"
            # NOTE: do NOT exclude "data" or "reports" wholesale. Tests read
            # fixtures from ai_service/tests/data and write temp files under
            # reports/; excluding either makes the suite error during
            # collection, which silently mislabels every mutant.
            # `ignore_dangling_symlinks` + catching per-entry errors keeps a
            # single unreadable leftover (e.g. a stale pytest temp dir) from
            # aborting the whole copy.
            try:
                shutil.copytree(
                    ROOT, dest, ignore=_copy_ignore, dirs_exist_ok=True,
                    ignore_dangling_symlinks=True)
            except shutil.Error as err:
                real = [e for e in err.args[0]
                        if "pytest-tmp" not in str(e[0])]
                if real:
                    print(f"worker {w}: {len(real)} copy errors, first:"
                          f" {real[0][2][:120]}", flush=True)
            copies.append(dest)

        batches = [pending[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_run_one, copies[w], module, batches[w],
                            test_files, len(pending), journal,
                            int(config.get("per_mutant_timeout", 900)))
                for w in range(workers) if batches[w]
            ]
            for fut in futures:
                fut.result()  # raises if a worker died
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Prefer the journal as the source of truth so a resumed run is complete.
    merged = dict(done)
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                merged[rec["id"]] = rec
            except json.JSONDecodeError:
                continue
    results = sorted(merged.values(), key=lambda r: r["id"])

    killed = sum(1 for r in results if r["status"] == "killed")
    survived = [r for r in results if r["status"] == "SURVIVED"]
    errored = [r for r in results if r["status"] == "error"]
    broken = [r for r in results if r["status"] == "BROKEN"]
    timedout = [r for r in results if r["status"] == "TIMEOUT"]
    # Score counts only mutants the suite cleanly judged. BROKEN/TIMEOUT are
    # "detected but not cleanly adjudicated" and are reported separately so
    # they can't inflate the percentage.
    scored = killed + len(survived)
    score = (killed / scored * 100) if scored else 0.0

    out = ROOT / "reports" / f"mutation_{Path(module).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "module": module, "tests": test_files,
        "total_mutants": len(mutants), "tested": len(results),
        "killed": killed, "survived": len(survived),
        "errored": len(errored), "broken": len(broken),
        "timedout": len(timedout),
        "score_percent": round(score, 1),
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'=' * 60}")
    print(f"module      : {module}")
    print(f"mutants     : {len(mutants)} generated, {len(results)} run")
    print(f"killed      : {killed}")
    print(f"SURVIVED    : {len(survived)}")
    print(f"broken      : {len(broken)}")
    print(f"timed out   : {len(timedout)}")
    print(f"errored     : {len(errored)}")
    print(f"score       : {score:.1f}%")
    print(f"report      : {out}")
    if survived:
        print("\nSurviving mutants (tests did NOT notice):")
        for r in survived:
            print(f"  L{r['line']:<4} {r['kind']:<7} {r['from']} -> {r['to']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
