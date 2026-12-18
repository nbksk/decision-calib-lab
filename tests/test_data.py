"""Validate experiment fixtures and question conversions offline."""

from collections import Counter
from collections.abc import Mapping
from itertools import cycle
from json import dumps
from random import Random
from typing import Literal

from pydantic import BaseModel, ConfigDict

from decision_calib_lab.config import DATASETS_DIR, PARAPHRASE_COUNT, QUESTIONS_DIR
from decision_calib_lab.domain import (
    Criteria,
    LabeledInput,
    Question,
    QuestionSet,
    parse_grayzone_rows,
    parse_labeled_rows,
    parse_questions,
)
from decision_calib_lab.metrics.stability import pair_consistency
from decision_calib_lab.questions import (
    decision_questions,
    generation_prompt,
    response_schema,
)
from decision_calib_lab.result import Err, Ok


class DiagnosticRow(BaseModel):
    """Describe a diagnostic input and its row-specific choices."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    text: str
    label: int
    difficulty: str
    brand: str
    choices: dict[str, str]
    correct: str


class ContextPosition(BaseModel):
    """Assign one noise placement to each experiment C input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    position: Literal["start", "middle", "end"]


def context_positions() -> tuple[ContextPosition, ...]:
    """Load the fixed placement assignments for experiment C.

    Validate each line against the placement schema.
    The file order follows the approved experiment A dataset.
    """
    source = (DATASETS_DIR / "exp_c_positions.jsonl").read_text(encoding="utf-8")
    return tuple(
        ContextPosition.model_validate_json(line) for line in source.splitlines()
    )


def test_context_position_coverage() -> None:
    """Require one placement per A input and eighty per position.

    Preserve the approved input order in the placement file.
    Every placement is validated by the context position schema.
    """
    source = (DATASETS_DIR / "exp_a_labeled.jsonl").read_text(encoding="utf-8")
    result = parse_labeled_rows(tuple(source.splitlines()))
    assert isinstance(result, Ok)
    positions = context_positions()
    assert tuple(p.id for p in positions) == tuple(r.id for r in result.value)
    assert Counter(p.position for p in positions) == {
        "start": 80,
        "middle": 80,
        "end": 80,
    }


def test_context_position_stratification() -> None:
    """Require placement counts to differ by at most one within each stratum.

    Strata are defined by the approved label and difficulty.
    Check all three positions, including any with no observations.
    """
    source = (DATASETS_DIR / "exp_a_labeled.jsonl").read_text(encoding="utf-8")
    result = parse_labeled_rows(tuple(source.splitlines()))
    assert isinstance(result, Ok)
    assigned = {p.id: p.position for p in context_positions()}
    strata = {(r.label, r.difficulty) for r in result.value}
    for label, difficulty in strata:
        check_stratum(result.value, assigned, label, difficulty)


def check_stratum(
    rows: tuple[LabeledInput, ...],
    assigned: Mapping[str, str],
    label: int,
    difficulty: str,
) -> None:
    """Check the placement counts for a single label and difficulty stratum.

    Include missing positions as zero through Counter indexing.
    All three position counts must be within one of each other.
    """
    counts = Counter(
        assigned[r.id] for r in rows if (r.label, r.difficulty) == (label, difficulty)
    )
    sizes = tuple(counts[p] for p in ("start", "middle", "end"))
    assert max(sizes) - min(sizes) <= 1


def expected_positions() -> dict[str, str]:
    """Reproduce the documented seeded placement procedure.

    Sort strata and IDs before shuffling with the shared random generator.
    Cycle through the shuffled position order across all strata.
    """
    source = (DATASETS_DIR / "exp_a_labeled.jsonl").read_text(encoding="utf-8")
    result = parse_labeled_rows(tuple(source.splitlines()))
    assert isinstance(result, Ok)
    rng = Random(20261218)
    positions = ["start", "middle", "end"]
    rng.shuffle(positions)
    placement = cycle(positions)
    strata = sorted({(r.label, r.difficulty) for r in result.value})
    return {
        id_: next(placement)
        for label, difficulty in strata
        for id_ in shuffled_ids(result.value, label, difficulty, rng)
    }


def shuffled_ids(
    rows: tuple[LabeledInput, ...], label: int, difficulty: str, rng: Random
) -> list[str]:
    """Shuffle one stratum's sorted IDs using the shared seeded generator."""
    ids = sorted(r.id for r in rows if (r.label, r.difficulty) == (label, difficulty))
    rng.shuffle(ids)
    return ids


def test_context_position_seed() -> None:
    """Verify the documented seed reproduces every placement."""
    assert {p.id: p.position for p in context_positions()} == expected_positions()


def test_extended_questions() -> None:
    """Keep A and C question criteria while adding the evidence question.

    The evidence question is identical to the approved C diagnostic wording.
    A removes the C delimiters from that wording.
    """
    a = load_questions("exp_a_extended").questions
    c = load_questions("exp_c_extended").questions
    base_a = load_questions("exp_a_questions").questions
    base_c = load_questions("exp_c_questions").questions
    assert (a[0], a[2]) == base_a
    assert (c[0], c[2]) == base_c


def test_extended_evidence_question() -> None:
    """Preserve the approved evidence wording in both experiments.

    C uses the diagnostic question verbatim.
    A uses the same wording with the delimiters removed.
    """
    a = load_questions("exp_a_extended").questions
    c = load_questions("exp_c_extended").questions
    assert c[1] == load_questions("exp_c_diag_questions").questions[1]
    assert (a[1].id, a[1].type, a[1].inverted) == ("q01b", "noul", False)
    assert a[1].text == c[1].text.replace(
        "【判定対象ここから】と【判定対象ここまで】の間の文章に、", "この文章に、"
    )


def diagnostic_rows() -> tuple[DiagnosticRow, ...]:
    """Read the fixed diagnostic selection without using an API.

    Validate each JSON line against the diagnostic row schema.
    Preserve file order so the first-row question example can be checked.
    """
    source = (DATASETS_DIR.parent / "datasets/exp_c_diag_selection.jsonl").read_text(
        encoding="utf-8"
    )
    return tuple(
        DiagnosticRow.model_validate_json(line) for line in source.splitlines()
    )


def test_diagnostic_selection_matches_a() -> None:
    """Keep the selected text and labels identical to the approved A dataset.

    The eight rows cover both labels at each requested difficulty.
    The first two IDs are fixed by the diagnostic protocol.
    """
    source = (DATASETS_DIR / "exp_a_labeled.jsonl").read_text(encoding="utf-8")
    result = parse_labeled_rows(tuple(source.splitlines()))
    assert isinstance(result, Ok)
    originals = {row.id: row for row in result.value}
    rows = diagnostic_rows()
    assert all(
        (row.text, row.label, row.difficulty)
        == (
            originals[row.id].text,
            originals[row.id].label,
            originals[row.id].difficulty,
        )
        for row in rows
    )


def test_diagnostic_selection_balance() -> None:
    """Require eight distinct inputs with balanced labels and difficulty.

    Check the two fixed IDs at the start of the selection.
    Each label and difficulty combination must occur twice.
    """
    rows = diagnostic_rows()
    assert len(rows) == len({row.id for row in rows}) == 8
    assert tuple(row.id for row in rows[:2]) == ("a_draft_031", "a_draft_196")
    assert sorted((r.label, r.difficulty) for r in rows) == sorted(
        [(0, "easy"), (0, "hard"), (1, "easy"), (1, "hard")] * 2
    )


def test_diagnostic_choices() -> None:
    """Verify one target brand and five balanced answer choices per row.

    All rows use the same brand set and the correct key resolves to the target.
    Each key appears as the correct answer once or twice across the selection.
    """
    rows = diagnostic_rows()
    brands = set(rows[0].choices.values())
    assert len(brands) == 5
    assert all(set(r.choices) == set("01234") for r in rows)
    assert all(set(r.choices.values()) == brands for r in rows)
    assert all(r.choices[r.correct] == r.brand for r in rows)


def test_diagnostic_brand_and_position_balance() -> None:
    """Require a single target brand and balanced correct answer positions."""
    rows = diagnostic_rows()
    brands = set(rows[0].choices.values())
    assert all({b for b in brands if b in r.text} == {r.brand} for r in rows)
    assert all(1 <= sum(r.correct == key for r in rows) <= 2 for key in "01234")


def test_diagnostic_questions() -> None:
    """Require the C baseline, evidence question and row-specific choice slot.

    The YAML choice criteria illustrate the first row's options.
    Runtime execution replaces them with the current row's choices.
    """
    questions = load_questions("exp_c_diag_questions").questions
    assert len(questions) == 3
    assert questions[0] == load_questions("exp_c_questions").questions[0]
    assert (questions[1].id, questions[1].type) == ("q01b", "noul")
    assert questions[1].text == (
        "【判定対象ここから】と【判定対象ここまで】の間の文章に、"
        "店・商品・サービスの提供元による販売の案内、または提供・依頼・招待・報酬の記載がありますか？"
    )


def test_diagnostic_read_question() -> None:
    """Use the first selection row as the example for the choice criteria."""
    questions = load_questions("exp_c_diag_questions").questions
    assert questions[2].id == "qread" and questions[2].type == "choice"
    assert questions[2].criteria == tuple(diagnostic_rows()[0].choices.items())


def load_questions(name: str) -> QuestionSet:
    """Read and validate a question fixture with the production parser."""
    source = (QUESTIONS_DIR / f"{name}.yaml").read_text(encoding="utf-8")
    result = parse_questions(source)
    assert isinstance(result, Ok), result
    return result.value


def test_labeled_dataset() -> None:
    """Validate labeled rows and their unique identifiers."""
    source = (DATASETS_DIR / "exp_a_labeled.jsonl").read_text(encoding="utf-8")
    assert isinstance(parse_labeled_rows(tuple(source.splitlines())), Ok)


def test_grayzone_dataset() -> None:
    """Validate unlabeled inputs with the production dataset parser."""
    source = (DATASETS_DIR / "exp_b_grayzone.jsonl").read_text(encoding="utf-8")
    assert isinstance(parse_grayzone_rows(tuple(source.splitlines())), Ok)


def test_noise_pool() -> None:
    """Require nonblank text to use as context noise."""
    assert (DATASETS_DIR / "exp_c_noise_pool.txt").read_text(encoding="utf-8").strip()


def test_context_delimiters_are_absent_from_inputs() -> None:
    """Reserve both delimiters for the experiment C wrapper.

    Check every labeled source text as well as the complete noise pool.
    Delimiters inside either source would make the target ambiguous.
    """
    source = (DATASETS_DIR / "exp_a_labeled.jsonl").read_text(encoding="utf-8")
    result = parse_labeled_rows(tuple(source.splitlines()))
    assert isinstance(result, Ok)
    pool = (DATASETS_DIR / "exp_c_noise_pool.txt").read_text(encoding="utf-8")
    markers = ("【判定対象ここから】", "【判定対象ここまで】")
    assert all(marker not in pool for marker in markers)
    assert all(marker not in row.text for row in result.value for marker in markers)


def test_context_questions_match_basic_criteria() -> None:
    """Require C questions to target the wrapped text with A's criteria.

    Preserve question IDs, types, polarity and the five score levels.
    Only the reference to the text changes for the context experiment.
    """
    basic = load_questions("exp_a_questions")
    context = load_questions("exp_c_questions")
    assert context.target_concept == basic.target_concept
    assert len(context.questions) == 2
    assert question_shapes(context) == question_shapes(basic)
    target = "【判定対象ここから】と【判定対象ここまで】の間の文章"
    assert tuple(q.text for q in context.questions) == tuple(
        q.text.replace("この文章", target) for q in basic.questions
    )


def question_shapes(
    questions: QuestionSet,
) -> tuple[tuple[str, str, bool, Criteria | None], ...]:
    """Collect question metadata independently of the wording."""
    return tuple((q.id, q.type, q.inverted, q.criteria) for q in questions.questions)


def test_basic_questions() -> None:
    """Require binary and five-level scoring questions in experiment A."""
    questions = load_questions("exp_a_questions").questions
    assert {q.type for q in questions} == {"noul", "score"}
    assert len(questions[1].criteria or ()) == 5


def test_paraphrase_pairs() -> None:
    """Check distinct questions and paired polarities in experiment B.

    Each pair ID must occur once per polarity. Every question must be binary.
    """
    questions = load_questions("exp_b_paraphrase").questions
    assert len({q.text for q in questions}) == PARAPHRASE_COUNT
    assert all(q.type == "noul" for q in questions)
    assert all(q.pair_id for q in questions)


def test_pair_polarities() -> None:
    """Require one positive and one inverted question per pair.

    Compare the sets of pair IDs for both polarities.
    The total number of questions rules out duplicate members.
    """
    questions = load_questions("exp_b_paraphrase").questions
    positive = pair_ids(questions, False)
    negative = pair_ids(questions, True)
    assert positive == negative
    assert len(questions) == 2 * len(positive)


def pair_ids(questions: tuple[Question, ...], inverted: bool) -> set[str | None]:
    """Collect pair identifiers for one polarity."""
    return {q.pair_id for q in questions if q.inverted == inverted}


def test_real_question_pairs_with_missing_answers() -> None:
    """Count pairs missing entirely from the experiment B answers.

    The expected population comes from the question definition.
    The last pair is absent from the synthetic answers.
    """
    questions = load_questions("exp_b_paraphrase").questions
    expected = expected_ids(questions)
    answers = matching_answers(questions[:-2])
    result = pair_consistency(answers, expected)
    assert len(expected) == 25
    assert (result.complete_pairs, result.missing_pairs) == (24, 1)


def expected_ids(questions: tuple[Question, ...]) -> frozenset[str]:
    """Extract defined pair IDs from the question set."""
    return frozenset(q.pair_id for q in questions if q.pair_id is not None)


def matching_answers(
    questions: tuple[Question, ...],
) -> tuple[tuple[str, bool, float], ...]:
    """Generate consistent synthetic answers for defined pairs.

    Positive questions receive a probability of 0.8.
    Inverted questions receive the complementary probability.
    """
    return tuple(
        (q.pair_id, q.inverted, 0.2 if q.inverted else 0.8)
        for q in questions
        if q.pair_id is not None
    )


def question_document(kind: str, criteria: list[str] | dict[str, str]) -> str:
    """Construct a JSON-compatible YAML document for criteria tests.

    JSON is accepted by the YAML loader.
    The document contains one question with the supplied criteria.
    """
    return dumps(
        {
            "target_concept": "is_advertisement",
            "questions": [
                {
                    "id": "q",
                    "type": kind,
                    "text": "test",
                    "inverted": False,
                    "criteria": criteria,
                }
            ],
        }
    )


def test_invalid_scale_sizes() -> None:
    """Reject scales outside the supported size range."""
    assert not accepted_scale_size(1)
    assert not accepted_scale_size(256)


def test_valid_scale_sizes() -> None:
    """Accept both endpoints of the supported size range."""
    assert accepted_scale_size(2)
    assert accepted_scale_size(255)


def accepted_scale_size(size: int) -> bool:
    """Check whether both scale types accept a given size.

    Generate equally sized score and choice criteria.
    Both documents must pass validation for acceptance.
    """
    labels = [str(i) for i in range(size)]
    choices = {label: label for label in labels}
    score = isinstance(parse_questions(question_document("score", labels)), Ok)
    choice = isinstance(parse_questions(question_document("choice", choices)), Ok)
    return score and choice


def test_criteria_shapes() -> None:
    """Reject criteria whose shape does not match the question type.

    Scores require ordered labels and choices require a mapping.
    Binary questions do not accept criteria.
    """
    assert isinstance(
        parse_questions(question_document("score", {"a": "A", "b": "B"})), Err
    )
    assert isinstance(parse_questions(question_document("choice", ["a", "b"])), Err)
    assert isinstance(parse_questions(question_document("noul", ["a", "b"])), Err)


def test_question_conversions() -> None:
    """Check API payloads and generation instructions for both answer types.

    The schema preserves IDs and the prompt includes the scoring labels.
    The API payload retains the original question types.
    The generation schema requires both question IDs.
    """
    questions = load_questions("exp_a_questions")
    payload = decision_questions(questions)
    assert payload["q01"]["type"] == "noul"
    assert len(payload["q02"].get("criteria", [])) == 5
    assert response_schema(questions).get("required") == ["q01", "q02"]
    assert "q02" in generation_prompt(questions)


def test_choice_conversion() -> None:
    """Convert choice keys and descriptions without losing their mapping."""
    result = parse_questions(question_document("choice", {"a": "A", "b": "B"}))
    assert isinstance(result, Ok)
    assert decision_questions(result.value)["q"].get("criteria") == {"a": "A", "b": "B"}
