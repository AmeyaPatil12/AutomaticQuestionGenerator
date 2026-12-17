"""
Automated tests. Run them with:   python -m pytest -q

They check the error handling, the quality rules and the exports, so you can
show in your viva that the system is tested, not just "working on my machine".
"""

import io
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.export import render
from modules.models import Question
from modules.paper_builder import build_answer_key, build_paper, build_question_set
from modules.pipeline import run_generation, split_counts
from modules.preprocessing import analyze_text, clean_text, load_nlp
from modules.question_validator import QuestionValidator, is_duplicate
from modules.text_extractor import extract_text
from utils.config import (
    DIFFICULTIES, MIXED, QT_FIB, QT_MCQ, QT_SA, QT_TF, QT_WH, QUESTION_TYPES, SAMPLE_TEXT_PATH,
)
from utils.exceptions import (
    EmptyInputError, NoMeaningfulSentencesError, PDFExtractionError, TextTooShortError,
    TooManyQuestionsError, UnsupportedFileError,
)

try:
    load_nlp()
except Exception:  # pragma: no cover
    pytest.skip("spaCy model en_core_web_sm is not installed", allow_module_level=True)


@pytest.fixture(scope="module")
def sample_text():
    return SAMPLE_TEXT_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def analysis(sample_text):
    return analyze_text(sample_text)


# ----------------------------- input handling ----------------------------- #
def test_empty_input():
    with pytest.raises(EmptyInputError):
        analyze_text("   \n ")


def test_short_text():
    with pytest.raises(TextTooShortError):
        analyze_text("Machine learning is fun. It is useful.")


def test_no_meaningful_sentences():
    junk = " ".join(["Introduction", "Chapter", "Overview", "Summary", "Contents"] * 12)
    with pytest.raises((NoMeaningfulSentencesError, TextTooShortError)):
        analyze_text(junk)


def test_unsupported_file_type():
    with pytest.raises(UnsupportedFileError):
        extract_text("notes.docx", b"hello")


def test_invalid_pdf():
    with pytest.raises(PDFExtractionError):
        extract_text("broken.pdf", b"this is not a pdf")


def test_empty_file():
    with pytest.raises(EmptyInputError):
        extract_text("empty.txt", b"")


def test_txt_and_pdf_extraction(sample_text):
    text, _ = extract_text("a.txt", sample_text.encode("utf-8"))
    assert "Artificial Intelligence" in text

    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    y = 800
    for line in re.split(r"(?<=\.)\s", sample_text[:600]):
        pdf.drawString(40, y, line[:110])
        y -= 16
    pdf.save()
    text, _ = extract_text("a.pdf", buffer.getvalue())
    assert "Artificial" in text


def test_cleaning_repairs_pdf_text():
    cleaned = clean_text("Machine learn-\ning is useful [1].\nPage 3\n\nHeading Here\n\nIt works.")
    assert "learning is useful" in cleaned and "[1]" not in cleaned and "Page 3" not in cleaned


# --------------------------------- pipeline -------------------------------- #
def test_analysis_basics(analysis):
    assert analysis.word_count > 300
    assert len(analysis.usable_sentences) > 20
    assert any(k.phrase.lower() == "machine learning" for k in analysis.keywords)
    assert "PERSON" in analysis.entity_counts


@pytest.mark.parametrize("qtype", QUESTION_TYPES)
def test_each_type_generates(analysis, qtype):
    questions, report = run_generation(analysis, qtype, "Medium", 5)
    assert 1 <= len(questions) <= 5
    assert all(q.qtype == qtype for q in questions)


def test_mixed_count_and_labels(analysis):
    questions, report = run_generation(analysis, MIXED, "Hard", 15)
    assert len(questions) == 15
    assert {q.qtype for q in questions} >= {QT_MCQ, QT_WH}
    assert all(q.difficulty in DIFFICULTIES for q in questions)
    assert all(q.marks >= 1 for q in questions)


def test_difficulty_changes_questions(analysis):
    easy, _ = run_generation(analysis, MIXED, "Easy", 10)
    hard, _ = run_generation(analysis, MIXED, "Hard", 10)
    mean = lambda qs: sum(q.difficulty_score for q in qs) / len(qs)
    assert mean(hard) > mean(easy)


def test_too_many_questions(analysis):
    with pytest.raises(TooManyQuestionsError):
        run_generation(analysis, MIXED, "Easy", 500)


def test_more_than_available_gives_warning(analysis):
    questions, report = run_generation(analysis, QT_SA, "Easy", 50)
    assert len(questions) < 50 and report.warnings


def test_same_seed_is_reproducible(analysis):
    a, _ = run_generation(analysis, MIXED, "Medium", 10, seed=7)
    b, _ = run_generation(analysis, MIXED, "Medium", 10, seed=7)
    assert [q.question for q in a] == [q.question for q in b]


# ------------------------------ quality control ----------------------------- #
def test_no_duplicates_and_answers_grounded(analysis):
    questions, _ = run_generation(analysis, MIXED, "Medium", 20)
    texts = [re.sub(r"\W+", " ", q.question.lower()) for q in questions]
    assert len(texts) == len(set(texts))
    for q in questions:
        if q.qtype in (QT_WH, QT_FIB):
            core = re.sub(r"\W+", " ", q.meta.get("answer_core", q.answer).lower()).strip()
            core = re.sub(r"^(because|by|to|in|at|on) ", "", core)
            assert core in re.sub(r"\W+", " ", analysis.clean_text.lower()), (q.question, q.answer)


def test_mcq_structure(analysis):
    questions, _ = run_generation(analysis, QT_MCQ, "Medium", 8)
    for q in questions:
        assert len(q.options) == 4 and len(set(o.lower() for o in q.options)) == 4
        assert q.options[q.correct_index] == q.answer
        assert q.explanation


def test_fill_blank_has_one_blank(analysis):
    questions, _ = run_generation(analysis, QT_FIB, "Easy", 8)
    assert all(q.question.count("_______") == 1 for q in questions)


def test_true_false_is_balanced(analysis):
    questions, _ = run_generation(analysis, QT_TF, "Medium", 10)
    values = [q.answer for q in questions]
    assert "True" in values and "False" in values
    for q in questions:
        if q.answer == "False":
            assert q.question.strip() != q.source_sentence.strip()


def test_validator_rejects_bad_questions(analysis):
    validator = QuestionValidator(analysis, load_nlp())
    idx = analysis.usable_sentences[0].index
    bad = [
        Question(QT_WH, "What it does?", "Something", sentence_index=idx, source_sentence="x"),
        Question(QT_WH, "Who invented quantum teleportation devices?", "Nobody", sentence_index=idx, source_sentence="x"),
        Question(QT_FIB, "No blank here at all.", "blank", sentence_index=idx, source_sentence="x"),
        Question(QT_MCQ, "What is this?", "A", options=["A", "A", "B", "C"], correct_index=0,
                 sentence_index=idx, source_sentence="x"),
    ]
    for q in bad:
        assert not validator.validate(q).valid


def test_duplicate_detection():
    a = Question(QT_WH, "Who developed the theory of relativity?", "Einstein", sentence_index=1)
    b = Question(QT_WH, "Who developed the relativity theory?", "Einstein", sentence_index=1)
    c = Question(QT_WH, "When was the transformer introduced?", "2017", sentence_index=5)
    assert is_duplicate(b, [a]) and not is_duplicate(c, [a])


def test_split_counts_sums_up():
    for total in (5, 10, 15, 20, 33):
        assert sum(split_counts(total, QUESTION_TYPES).values()) == total


def test_pronoun_resolution():
    text = ("Overfitting is a common problem in machine learning. It occurs when a model learns the training "
            "data too well and performs poorly on new data. Regularization reduces overfitting by penalizing "
            "complex models. Data quality is important because poor data produces unreliable predictions.")
    result = analyze_text(text)
    assert any(s.resolved and s.text.startswith("Overfitting") for s in result.sentences)


# ---------------------------------- export ---------------------------------- #
def test_exports_and_paper(analysis):
    questions, _ = run_generation(analysis, MIXED, "Medium", 10)
    paper = build_paper(questions, "Test", "AI", "My College")
    key = build_answer_key(paper)
    assert paper.total_marks == sum(q.marks for q in questions)
    for doc in (paper, key, build_question_set(questions, "Set", "AI", True)):
        for fmt, magic in (("pdf", b"%PDF"), ("docx", b"PK"), ("txt", b"")):
            data = render(doc, fmt)
            assert data.startswith(magic) and len(data) > 200
    assert b"Answer:" not in render(paper, "txt")
    assert b"Answer:" in render(build_question_set(questions, "Set", "AI", True), "txt")
