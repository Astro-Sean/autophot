"""Ratchet on silently-swallowed broad exceptions.

Repo rule (AGENTS.md section 5, item 6): external-tool failures and
quality-gate failures must be logged and quality-flagged, not swallowed
by broad ``except Exception`` blocks.  This test enforces the rule
mechanically: it counts ``except Exception``/``except BaseException``/
bare ``except`` handlers whose body contains no logging call and ends in
``pass``/``continue``/``return`` (the handler absorbs the exception and
the caller cannot distinguish "nothing happened" from "it failed").

The count is a ratchet, not a target: 379 such handlers existed when the
gate was added.  Any new silent handler fails CI unless the baseline is
deliberately raised - making the growth visible instead of silent.
"""

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent / "autophot"

# Measured baseline (AST scan, this test's own logic); 379 at
# introduction, lowered to 345 after pipeline/main.py handlers gained
# logging.
SILENT_BROAD_EXCEPT_BASELINE = 345

_LOG_FUNCS = {
    "info", "warning", "warn", "error", "debug", "exception", "critical",
    "log", "print", "write",
}


def _handler_logs(body) -> bool:
    """True if any statement in the handler calls a logging-ish function."""
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _LOG_FUNCS:
            return True
        if isinstance(func, ast.Name) and func.id in _LOG_FUNCS:
            return True
    return False


def _handler_swallows(body) -> bool:
    """True if the handler returns control without surfacing anything."""
    if all(isinstance(n, ast.Pass) for n in body):
        return True
    last = body[-1]
    if isinstance(last, (ast.Continue, ast.Break)):
        return True
    if isinstance(last, ast.Return):
        return True
    return False


def _silent_broad_excepts(path: pathlib.Path):
    hits = []
    for pyfile in sorted(path.rglob("*.py")):
        try:
            tree = ast.parse(pyfile.read_text())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            for handler in node.handlers:
                t = handler.type
                is_broad = t is None or (
                    isinstance(t, ast.Name)
                    and t.id in ("Exception", "BaseException")
                )
                if not is_broad:
                    continue
                if any(isinstance(n, ast.Raise) for n in ast.walk(ast.Module(body=handler.body, type_ignores=[]))):
                    continue
                if _handler_logs(handler.body):
                    continue
                if _handler_swallows(handler.body):
                    hits.append(f"{pyfile.relative_to(path.parent)}:{handler.lineno}")
    return hits


def test_silent_broad_excepts_do_not_grow():
    hits = _silent_broad_excepts(ROOT)
    assert len(hits) <= SILENT_BROAD_EXCEPT_BASELINE, (
        f"{len(hits)} silently-swallowed broad except handlers "
        f"(baseline {SILENT_BROAD_EXCEPT_BASELINE}). New handlers must "
        f"log the failure or record a quality flag; see AGENTS.md rule 6. "
        f"Newest offenders: {hits[-10:]}"
    )


def test_silent_broad_excepts_report():
    # Diagnostic companion: keeps the breakdown printable in pytest -v
    # output without asserting on it.
    hits = _silent_broad_excepts(ROOT)
    per_file = {}
    for h in hits:
        per_file[h.rsplit(":", 1)[0]] = per_file.get(h.rsplit(":", 1)[0], 0) + 1
    top = sorted(per_file.items(), key=lambda kv: -kv[1])[:10]
    print("silent broad excepts:", len(hits), "| top files:", top)
