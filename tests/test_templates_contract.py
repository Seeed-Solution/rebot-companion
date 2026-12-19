"""AST-based contract tests for ``examples/templates/*.py``.

Enforces the template rules from ``AGENTS.md`` automatically:
- top-level ``CONFIG`` dict constant (with safe starter ``speed_scale <= 0.5`` when present),
- stdlib-only imports apart from ``rebot`` (anywhere in the AST, no relative or dynamic imports),
- bounded loops (no unbounded ``while True`` / ``itertools.count`` / ``itertools.cycle``),
- beginner-friendly module docstring and basic safety hygiene (``with Arm()``, no ``force=True``,
  no ``e_stop()``, no ``allow_stale=True``).

Pure stdlib + ``pytest`` so it runs in both the main CI matrix (3.10-3.13) and ``stdlib-core`` (3.8).
"""

from __future__ import annotations

import ast
import sys
import sysconfig
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = REPO_ROOT / "examples" / "templates"


def _stdlib_top_level_modules() -> frozenset[str]:
    names = getattr(sys, "stdlib_module_names", None)
    if names is not None:
        return frozenset(names)
    # Python 3.8 / 3.9 fallback for the stdlib-core CI job.
    found: set[str] = set(sys.builtin_module_names)
    stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
    if stdlib_dir.is_dir():
        for entry in stdlib_dir.iterdir():
            if entry.suffix == ".py":
                found.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                found.add(entry.name)
    return frozenset(found)


ALLOWED_IMPORT_ROOTS: frozenset[str] = _stdlib_top_level_modules() | frozenset({"rebot"})
_UNBOUNDED_ITERTOOLS = frozenset({"count", "cycle"})


def check_top_level_config(tree: ast.Module) -> list[str]:
    """Verify a top-level ``CONFIG`` dict literal exists with safe starter defaults."""
    errors: list[str] = []
    config_value: ast.expr | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "CONFIG":
                    config_value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "CONFIG":
                config_value = node.value

    if config_value is None:
        return ["missing top-level CONFIG constant"]
    if not isinstance(config_value, ast.Dict) or not config_value.keys:
        return ["top-level CONFIG must be a non-empty dict literal"]

    for key_node, val_node in zip(config_value.keys, config_value.values):
        if isinstance(key_node, ast.Constant) and key_node.value == "speed_scale":
            if (
                not isinstance(val_node, ast.Constant)
                or isinstance(val_node.value, bool)
                or not isinstance(val_node.value, (int, float))
            ):
                errors.append("CONFIG['speed_scale'] must be a numeric literal")
            elif not (0.1 <= float(val_node.value) <= 0.5):
                errors.append(f"CONFIG['speed_scale']={val_node.value!r} must be within 0.1..0.5 for first real runs")
    return errors


def check_stdlib_only_imports(tree: ast.Module) -> list[str]:
    """Verify every import in the AST is stdlib or ``rebot`` (no third-party, relative, or dynamic imports)."""
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root == "importlib":
                    errors.append(f"line {node.lineno}: dynamic import module 'importlib' is disallowed")
                elif root not in ALLOWED_IMPORT_ROOTS:
                    errors.append(f"line {node.lineno}: non-stdlib import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                errors.append(f"line {node.lineno}: relative import is disallowed in standalone templates")
                continue
            root = (node.module or "").split(".")[0]
            if root == "importlib":
                errors.append(f"line {node.lineno}: dynamic import module 'importlib' is disallowed")
            elif root not in ALLOWED_IMPORT_ROOTS:
                errors.append(f"line {node.lineno}: non-stdlib import from '{node.module}'")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
            errors.append(f"line {node.lineno}: dynamic __import__() call is disallowed")
    return errors


def _has_direct_loop_exit(body: list[ast.stmt]) -> bool:
    """Return True if ``body`` contains a ``break``, ``return``, or ``raise`` outside nested loops/defs."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Break, ast.Return, ast.Raise)):
            return True
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _assigned_names(body: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
    return names


def _loaded_names(expr: ast.expr) -> set[str]:
    return {node.id for node in ast.walk(expr) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}


def check_bounded_loops(tree: ast.Module) -> list[str]:
    """Verify loops are bounded: no ``while True``, no unchanging ``while``, no unbounded ``itertools`` iterators."""
    errors: list[str] = []
    # Track aliases to itertools.count / cycle / repeat.
    itertools_aliases: set[str] = set()
    direct_unbounded_funcs: set[str] = set()
    direct_repeat_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "itertools":
                    itertools_aliases.add(alias.asname or "itertools")
        elif isinstance(node, ast.ImportFrom) and node.module == "itertools":
            for alias in node.names:
                bound_name = alias.asname or alias.name
                if alias.name in _UNBOUNDED_ITERTOOLS:
                    direct_unbounded_funcs.add(bound_name)
                elif alias.name == "repeat":
                    direct_repeat_funcs.add(bound_name)

    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            if isinstance(node.test, ast.Constant) and bool(node.test.value) is True:
                errors.append(
                    f"line {node.lineno}: unbounded 'while {node.test.value!r}:' loop; use a bounded for/range loop"
                )
            else:
                test_names = _loaded_names(node.test)
                mutated = _assigned_names(node.body)
                if not (test_names & mutated) and not _has_direct_loop_exit(node.body):
                    errors.append(
                        f"line {node.lineno}: while-loop condition is never updated and has no break/return/raise"
                    )
        elif isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(node.iter, ast.Call):
            func = node.iter.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id in itertools_aliases:
                    if func.attr in _UNBOUNDED_ITERTOOLS:
                        errors.append(f"line {node.lineno}: unbounded iterator itertools.{func.attr}()")
                    elif func.attr == "repeat" and len(node.iter.args) < 2 and not node.iter.keywords:
                        errors.append(f"line {node.lineno}: unbounded iterator itertools.repeat() without times")
            elif isinstance(func, ast.Name):
                if func.id in direct_unbounded_funcs:
                    errors.append(f"line {node.lineno}: unbounded iterator {func.id}()")
                elif func.id in direct_repeat_funcs and len(node.iter.args) < 2 and not node.iter.keywords:
                    errors.append(f"line {node.lineno}: unbounded iterator {func.id}() without times")
    return errors


def check_template_safety_and_structure(tree: ast.Module) -> list[str]:
    """Verify beginner docstring and core AGENTS.md safety invariants."""
    errors: list[str] = []
    if not (ast.get_docstring(tree) or "").strip():
        errors.append("missing beginner-friendly module docstring")

    with_arm_calls: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call):
                    func = item.context_expr.func
                    if (isinstance(func, ast.Name) and func.id == "Arm") or (
                        isinstance(func, ast.Attribute) and func.attr == "Arm"
                    ):
                        with_arm_calls.add(id(item.context_expr))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_arm_ctor = (isinstance(func, ast.Name) and func.id == "Arm") or (
            isinstance(func, ast.Attribute) and func.attr == "Arm"
        )
        if is_arm_ctor:
            if id(node) not in with_arm_calls:
                errors.append(f"line {node.lineno}: Arm() must be opened inside a 'with Arm() as arm:' block")
            for kw in node.keywords:
                if kw.arg == "force" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    errors.append(f"line {node.lineno}: Arm(force=True) is forbidden in templates")
        if isinstance(func, ast.Attribute) and func.attr == "e_stop":
            errors.append(f"line {node.lineno}: e_stop() is forbidden in normal template flow")
        for kw in node.keywords:
            if kw.arg == "allow_stale" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                errors.append(f"line {node.lineno}: allow_stale=True must not be hard-coded in templates")
    return errors


def validate_template_source(source: str, filename: str = "<template>") -> list[str]:
    tree = ast.parse(source, filename=filename)
    return (
        check_top_level_config(tree)
        + check_stdlib_only_imports(tree)
        + check_bounded_loops(tree)
        + check_template_safety_and_structure(tree)
    )


def _discover_templates() -> list[Path]:
    return sorted(p for p in TEMPLATES_DIR.glob("*.py") if p.name != "__init__.py")


def test_templates_directory_is_non_empty():
    templates = _discover_templates()
    assert templates, f"Expected template scripts in {TEMPLATES_DIR}"


@pytest.mark.parametrize("template_path", _discover_templates(), ids=lambda p: p.name)
def test_template_satisfies_ast_contract(template_path: Path):
    source = template_path.read_text(encoding="utf-8")
    violations = validate_template_source(source, filename=str(template_path))
    assert violations == [], f"{template_path.name} violated template contract: {violations}"


@pytest.mark.parametrize(
    ("snippet", "expected_fragment"),
    [
        (
            '"""Doc."""\nfrom rebot import Arm\nwith Arm() as arm:\n    arm.home()\n',
            "missing top-level CONFIG",
        ),
        (
            '"""Doc."""\nCONFIG = ["not", "a", "dict"]\n',
            "non-empty dict literal",
        ),
        (
            '"""Doc."""\nCONFIG = {"speed_scale": 0.8}\n',
            "within 0.1..0.5",
        ),
        (
            '"""Doc."""\nimport requests\nCONFIG = {"rounds": 1}\n',
            "non-stdlib import 'requests'",
        ),
        (
            '"""Doc."""\nCONFIG = {"rounds": 1}\ndef f():\n    import numpy\n    return numpy\n',
            "non-stdlib import 'numpy'",
        ),
        (
            '"""Doc."""\nfrom . import helper\nCONFIG = {"rounds": 1}\n',
            "relative import",
        ),
        (
            '"""Doc."""\nCONFIG = {"rounds": 1}\nmod = __import__("requests")\n',
            "__import__()",
        ),
        (
            '"""Doc."""\nCONFIG = {"rounds": 1}\nwhile True:\n    pass\n',
            "unbounded 'while True:'",
        ),
        (
            '"""Doc."""\nCONFIG = {"rounds": 1}\nflag = True\nwhile flag:\n    pass\n',
            "condition is never updated",
        ),
        (
            '"""Doc."""\nimport itertools\nCONFIG = {"rounds": 1}\nfor _ in itertools.count():\n    break\n',
            "itertools.count()",
        ),
        (
            '"""Doc."""\nfrom rebot import Arm\nCONFIG = {"rounds": 1}\nwith Arm(force=True) as arm:\n    arm.home()\n',
            "Arm(force=True)",
        ),
        (
            '"""Doc."""\nfrom rebot import Arm\nCONFIG = {"rounds": 1}\narm = Arm()\narm.home()\n',
            "with Arm() as arm:",
        ),
        (
            '"""Doc."""\nfrom rebot import Arm\nCONFIG = {"rounds": 1}\nwith Arm() as arm:\n    arm.e_stop()\n',
            "e_stop()",
        ),
        (
            '"""Doc."""\nfrom rebot import Arm\nCONFIG = {"rounds": 1}\n'
            'with Arm() as arm:\n    arm.run_sequence("x", allow_stale=True)\n',
            "allow_stale=True",
        ),
        (
            'CONFIG = {"rounds": 1}\n',
            "module docstring",
        ),
    ],
)
def test_template_contract_rejects_violations(snippet: str, expected_fragment: str):
    violations = validate_template_source(snippet)
    assert any(expected_fragment in v for v in violations), (
        f"Expected violation containing {expected_fragment!r}, got {violations!r}"
    )
