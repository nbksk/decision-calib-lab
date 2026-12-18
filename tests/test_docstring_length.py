"""Exercise boundary conditions for the AST documentation check."""

from scripts.check_docstring_length import check_source


def test_four_lines_allow_short_documentation() -> None:
    """Ignore the docstring, comments, and blank lines at the threshold.

    Three assignments and a return occupy exactly four lines of code.
    The extra whitespace and comment must not trigger the longer format.
    """
    source = '''def total():
    """Add three terms."""
    a = 1
    b = 2

    # The comment does not contribute to the line count.
    c = 3
    return a + b + c
'''
    assert not check_source(source)


def test_five_lines_require_long_documentation() -> None:
    """Reject a short docstring on a five-line asynchronous method.

    The fifth statement is the first one above the threshold. Expect the
    diagnostic to point to the method definition inside the class.
    """
    source = '''class Sample:
    async def total(self):
        """Sum four values."""
        a = 1
        b = 2
        c = 3
        d = 4
        return a + b + c + d
'''
    assert check_source(source) == ("2: total requires 4 docstring line(s)",)


def test_four_docstring_lines_satisfy_rule() -> None:
    """Accept a four-line description for a five-line implementation.

    The closing delimiter occupies its own line. The four lines of text
    meet the minimum length without counting that delimiter as content.
    """
    source = '''def total():
    """Compute a fixed sum.
    Each term represents a constant.
    No external input is required.
    The result is an integer.
    """
    a = 1
    b = 2
    c = 3
    d = 4
    return a + b + c + d
'''
    assert not check_source(source)


def test_missing_nested_docstring() -> None:
    """Check nested definitions even when the parent has documentation.

    Both functions are short enough for a single line of documentation.
    Only the inner definition lacks a docstring and should be reported.
    """
    source = '''def outer():
    """Call the inner function."""
    def inner():
        return 1
    return inner()
'''
    assert check_source(source) == ("3: inner requires 1 docstring line(s)",)


def test_invalid_python_is_reported() -> None:
    """Report invalid source instead of silently skipping it."""
    assert check_source("def broken(")
