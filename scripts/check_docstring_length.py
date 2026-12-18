"""Enforce the four-line documentation rule on Python source files."""

import ast
import sys
from itertools import chain
from pathlib import Path
from typing import TypeAlias

Function: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef


def is_code(line: str) -> bool:
    """Exclude blank and comment-only lines from the implementation size."""
    return bool(line.strip()) and not line.lstrip().startswith("#")


def body_length(node: Function, lines: tuple[str, ...]) -> int:
    """Count physical implementation lines after the function docstring.

    Args:
        node: A parsed function or method, including asynchronous definitions.
        lines: Source lines of the entire module, in their original order.

    Returns:
        The number of nonblank code lines spanned by executable statements.
    """
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if not body:
        return 0
    start = body[0].lineno - 1
    return sum(map(is_code, lines[start : body[-1].end_lineno]))


def check_function(node: Function, lines: tuple[str, ...]) -> tuple[str, ...]:
    """Describe missing or undersized documentation for one function.

    Args:
        node: A function definition with source locations.
        lines: The unmodified module split into physical lines.

    Returns:
        An empty tuple on success or one diagnostic with a line number.
    """
    doc = (ast.get_docstring(node) or "").strip()
    minimum = 4 if body_length(node, lines) > 4 else 1
    if len(doc.splitlines()) >= minimum:
        return ()
    return (f"{node.lineno}: {node.name} requires {minimum} docstring line(s)",)


def check_source(source: str) -> tuple[str, ...]:
    """Check all function definitions, including nested functions and methods.

    Args:
        source: Complete Python module text.

    Returns:
        Function diagnostics or a syntax diagnostic if parsing fails.
    """
    try:
        module = ast.parse(source)
    except SyntaxError as error:
        return (f"{error.lineno}: {error.msg}",)
    lines = tuple(source.splitlines())
    return tuple(
        message
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for message in check_function(node, lines)
    )


def check_file(path: Path) -> tuple[str, ...]:
    """Read a UTF-8 file and attach its path to any diagnostics.

    Args:
        path: Python file selected by the command line.

    Returns:
        File-specific findings, including any failure to read the source.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        return (f"{path}: {error}",)
    return tuple(f"{path}:{message}" for message in check_source(source))


def sources(path: Path) -> tuple[Path, ...]:
    """Expand directories deterministically and retain explicit file paths."""
    return tuple(sorted(path.rglob("*.py"))) if path.is_dir() else (path,)


def main(args: tuple[str, ...]) -> int:
    """Report every finding and return a failing status if any were found.

    Args:
        args: Files or directories, defaulting to the project Python roots.

    Returns:
        Zero for success and one for a documentation, syntax, or read error.
    """
    targets = args or ("src", "scripts", "tests")
    paths = tuple(path for arg in targets for path in sources(Path(arg)))
    findings = tuple(chain.from_iterable(map(check_file, paths)))
    for message in findings:
        print(message, file=sys.stderr)
    return int(bool(findings))


if __name__ == "__main__":
    sys.exit(main(tuple(sys.argv[1:])))
