"""Exercise offline domain parsing and immutable results."""

from decision_calib_lab.domain import (
    parse_grayzone_rows,
    parse_labeled_rows,
    parse_questions,
)
from decision_calib_lab.result import Err, Ok

ROW = '{"id":"a","text":"sample","label":1,"difficulty":"easy","category":"pr"}'


def test_labeled_rows() -> None:
    """Accept valid rows and reject duplicate identifiers."""
    assert isinstance(parse_labeled_rows((ROW,)), Ok)
    assert isinstance(parse_labeled_rows((ROW, ROW)), Err)


def test_invalid_rows() -> None:
    """Reject missing fields, invalid labels, and malformed JSON."""
    assert isinstance(parse_labeled_rows(('{"id":"a"}',)), Err)
    assert isinstance(parse_labeled_rows((ROW.replace('"label":1', '"label":2'),)), Err)
    assert isinstance(parse_labeled_rows(("{",)), Err)


def test_invalid_questions() -> None:
    """Reject duplicate question IDs and malformed YAML.

    Both structural errors must be returned as typed failures.
    Parsing should leave callers with a usable error description.
    """
    source = (
        "target_concept: ad\nquestions:\n"
        "  - {id: q, type: noul, text: test, inverted: false}\n"
        "  - {id: q, type: noul, text: test, inverted: true}\n"
    )
    assert isinstance(parse_questions(source), Err)
    assert isinstance(parse_questions("questions: ["), Err)


def test_duplicate_yaml_keys() -> None:
    """Reject duplicates at every mapping depth before YAML construction.

    The cases cover the root, a question, and nested choice criteria.
    Merge keys are rejected even when they would overwrite an explicit key.
    """
    sources = (
        "target_concept: a\ntarget_concept: b\nquestions: []",
        "target_concept: a\nquestions: [{id: q, id: r}]",
        "target_concept: a\nquestions: [{id: q, type: choice, text: t, "
        "inverted: false, criteria: {A: first, A: second, B: other}}]",
    )
    assert all(
        parse_questions(source) == Err("Duplicate YAML key") for source in sources
    )


def test_yaml_merge_key() -> None:
    """Reject merge keys before they can overwrite explicit criteria.

    The merged mapping contains a key also present explicitly.
    The parser must reject the merge before construction.
    """
    source = (
        "target_concept: a\nquestions: [{id: q, type: choice, text: t, "
        "inverted: false, criteria: {<<: {A: original}, A: fruit, B: bread}}]"
    )
    assert parse_questions(source) == Err(
        "YAML mapping keys must be strings; merge keys are unsupported"
    )


def test_recursive_alias() -> None:
    """Reject recursive aliases without traversing them indefinitely."""
    assert isinstance(parse_questions("target_concept: &a [*a]"), Err)


def test_invalid_yaml_date() -> None:
    """Return an error when the YAML loader cannot construct a date."""
    source = "target_concept: 2026-02-30\nquestions: []"
    assert isinstance(parse_questions(source), Err)


def test_invalid_explicit_yaml_scalars() -> None:
    """Return errors for malformed explicitly tagged scalar values.

    PyYAML can raise different built-in exceptions during construction.
    None of these failures should escape the parsing boundary.
    """
    scalars = ("!!timestamp bad", '!!int ""', '!!float ""', "!!bool x")
    assert all(
        isinstance(parse_questions(f"target_concept: {s}"), Err) for s in scalars
    )


def test_empty_and_invalid_datasets() -> None:
    """Reject empty datasets and invalid rows for both dataset types."""
    assert isinstance(parse_labeled_rows(()), Err)
    assert isinstance(parse_grayzone_rows(()), Err)
    assert isinstance(parse_grayzone_rows(("{",)), Err)
    assert isinstance(parse_labeled_rows(("",)), Err)


def test_grayzone_order_and_duplicates() -> None:
    """Preserve order and reject repeated gray-zone IDs.

    The valid input is deliberately not sorted by ID.
    Repeating an ID must invalidate the dataset.
    """
    first = '{"id":"b","text":"first"}'
    second = '{"id":"a","text":"second"}'
    result = parse_grayzone_rows((first, second))
    assert isinstance(result, Ok)
    assert tuple(row.id for row in result.value) == ("b", "a")
    assert isinstance(parse_grayzone_rows((first, first)), Err)


def test_labeled_order() -> None:
    """Preserve the order of valid labeled rows."""
    result = parse_labeled_rows((ROW.replace('"a"', '"b"'), ROW))
    assert isinstance(result, Ok)
    assert tuple(row.id for row in result.value) == ("b", "a")


def test_blank_dataset_fields() -> None:
    """Reject whitespace-only text and identifiers in both datasets."""
    assert isinstance(parse_labeled_rows((ROW.replace("sample", "  "),)), Err)
    assert isinstance(parse_labeled_rows((ROW.replace('"a"', '" a"'),)), Err)
    assert isinstance(parse_grayzone_rows(('{"id":" ","text":"t"}',)), Err)
    assert isinstance(parse_grayzone_rows(('{"id":"a","text":"  "}',)), Err)


def test_preserve_text_whitespace() -> None:
    """Keep nonblank input text exactly as supplied."""
    result = parse_labeled_rows((ROW.replace("sample", "  sample  "),))
    assert isinstance(result, Ok)
    assert result.value[0].text == "  sample  "


def test_question_whitespace() -> None:
    """Reject blank question fields and padded identifiers.

    Text and criteria retain meaningful whitespace when they are nonblank.
    Pair IDs follow the same identifier rules as question IDs.
    """
    source = (
        "target_concept: ad\nquestions:\n"
        "  - {id: q, pair_id: p, type: score, text: '  text  ', "
        "inverted: false, criteria: ['  low  ', high]}\n"
    )
    result = parse_questions(source)
    assert isinstance(result, Ok)
    assert result.value.questions[0].text == "  text  "
    assert result.value.questions[0].criteria == ("  low  ", "high")
    assert invalid_question_fields(source)


def invalid_question_fields(source: str) -> bool:
    """Check rejection of padded IDs and blank question values.

    Each replacement introduces one invalid field.
    The remaining question fields stay valid.
    """
    replacements = (
        ("id: q", "id: ' q'"),
        ("pair_id: p", "pair_id: ' '"),
        ("'  text  '", "' '"),
        ("'  low  '", "' '"),
    )
    return all(
        isinstance(parse_questions(source.replace(old, new)), Err)
        for old, new in replacements
    )
