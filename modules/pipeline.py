"""
The end-to-end generation pipeline (everything after text analysis):

    Answer candidates -> Question generation -> Validation -> Difficulty
    classification -> Duplicate removal -> Final selection

Selection rules
---------------
* For "Mixed" requests the number of questions per type follows MIXED_WEIGHTS.
* Candidates are ranked by quality, sentence importance and how close their
  difficulty is to the requested level.
* Pass 1 keeps only questions whose classified difficulty equals the request.
  If there are not enough, pass 2 fills up with the nearest difficulty and the
  user is told exactly how many matched.
* A question is dropped if it is a near-duplicate of an accepted one, if the same
  fact has already been asked, or if its sentence already produced 3 questions.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional

from modules.difficulty_classifier import DifficultyClassifier
from modules.models import AnalyzedDocument, GenerationReport, Question
from modules.preprocessing import load_nlp
from modules.question_generator import QuestionGenerator
from modules.question_validator import QuestionValidator, is_duplicate
from utils.config import (
    DIFFICULTIES, DIFFICULTY_CENTER, MARKS, MAX_PER_SENTENCE, MAX_QUESTIONS, MIXED,
    MIXED_WEIGHTS, QT_FIB, QT_MCQ, QT_SA, QT_TF, QT_WH, QUESTION_TYPES,
)
from utils.exceptions import NoQuestionsGeneratedError, QGError, TooManyQuestionsError

TYPE_ORDER = [QT_MCQ, QT_FIB, QT_TF, QT_WH, QT_SA]
DIFF_ORDER = {d: i for i, d in enumerate(DIFFICULTIES)}


def split_counts(total: int, types: List[str]) -> Dict[str, int]:
    """Split `total` over the types using the Mixed weights (largest remainder method)."""
    if len(types) == 1:
        return {types[0]: total}
    weights = {t: MIXED_WEIGHTS.get(t, 0.1) for t in types}
    norm = sum(weights.values())
    raw = {t: total * w / norm for t, w in weights.items()}
    counts = {t: int(v) for t, v in raw.items()}
    leftover = total - sum(counts.values())
    for t in sorted(raw, key=lambda x: raw[x] - counts[x], reverse=True)[:leftover]:
        counts[t] += 1
    return counts


def _rank(q: Question, target: str) -> float:
    centre = DIFFICULTY_CENTER[target]
    return 0.45 * q.quality + 0.35 * q.importance - 0.9 * abs(q.difficulty_score - centre)


def run_generation(analysis: AnalyzedDocument, qtype: str, difficulty: str, count: int,
                   wh_words: Optional[List[str]] = None, seed: int = 42,
                   progress: Optional[Callable[[str], None]] = None):
    """
    Generate the final question list.

    Returns (questions, GenerationReport). Raises QGError subclasses for
    problems the user can fix.
    """
    def step(msg: str):
        if progress:
            progress(msg)

    started = time.time()
    if count < 1:
        raise TooManyQuestionsError("Please request at least one question.")
    if count > MAX_QUESTIONS:
        raise TooManyQuestionsError(
            f"{count} questions were requested, but the maximum is {MAX_QUESTIONS}.",
            f"Choose {MAX_QUESTIONS} or fewer questions.")
    if difficulty not in DIFFICULTIES:
        difficulty = "Medium"

    types = QUESTION_TYPES if qtype == MIXED else [qtype]
    report = GenerationReport(requested=count)
    nlp = load_nlp()

    step("Extracting answer candidates and generating questions")
    generator = QuestionGenerator(analysis, seed=seed, target_difficulty=difficulty)
    candidates = generator.generate(types, wh_words)
    report.candidates = len(candidates)

    step("Validating questions (grammar, grounding, answer support)")
    validator = QuestionValidator(analysis, nlp)
    reasons: Counter = Counter()
    valid: List[Question] = []
    for q in candidates:
        result = validator.validate(q)
        if result.valid:
            q.quality = result.quality
            q.notes = result.warnings
            valid.append(q)
        else:
            reasons.update(result.issues[:1])
    report.rejected = len(candidates) - len(valid)
    report.rejection_reasons = dict(reasons.most_common())

    step("Classifying difficulty")
    classifier = DifficultyClassifier(analysis)
    for q in valid:
        classifier.classify(q)

    step("Removing duplicates and selecting the best questions")
    by_type: Dict[str, List[Question]] = defaultdict(list)
    for q in valid:
        by_type[q.qtype].append(q)
    for lst in by_type.values():
        lst.sort(key=lambda q: _rank(q, difficulty), reverse=True)

    targets = split_counts(count, types)
    report.per_type_target = dict(targets)
    state = _SelectionState()

    # first: each type up to its own share, then fill gaps from any type
    for t in TYPE_ORDER:
        if t in targets:
            _select(by_type[t], targets[t], difficulty, state, exact=True, strict=True)
    for t in TYPE_ORDER:
        if t in targets:
            _select(by_type[t], targets[t], difficulty, state, exact=False, strict=True)
    for exact, strict in ((True, True), (False, True), (False, False)):
        if len(state.chosen) >= count:
            break
        pool = sorted((q for t in types for q in by_type[t]), key=lambda q: _rank(q, difficulty), reverse=True)
        _select(pool, count, difficulty, state, exact=exact, strict=strict, overall=True)

    chosen = state.chosen[:count]
    report.duplicates_removed = state.duplicates
    if not chosen:
        raise NoQuestionsGeneratedError("No valid questions could be generated from this text.")

    chosen.sort(key=lambda q: (TYPE_ORDER.index(q.qtype), q.sentence_index))
    for q in chosen:
        q.marks = MARKS[q.qtype][q.difficulty]
    report.produced = len(chosen)
    report.exact_difficulty_matches = sum(1 for q in chosen if q.difficulty == difficulty)
    report.per_type_produced = dict(Counter(q.qtype for q in chosen))
    report.seconds = round(time.time() - started, 2)

    if len(chosen) < count:
        report.warnings.append(
            f"Only {len(chosen)} of the {count} requested questions could be generated "
            f"from this text. Add more content for more questions.")
    elif report.exact_difficulty_matches < len(chosen):
        report.warnings.append(
            f"{report.exact_difficulty_matches} of {len(chosen)} questions are exactly "
            f"{difficulty}; the rest are the closest available difficulty (see each label).")
    for t, want in targets.items():
        got = report.per_type_produced.get(t, 0)
        if got < want and len(chosen) >= count:
            report.warnings.append(f"Not enough good {t} candidates ({got}/{want}); other types filled the gap.")
    return chosen, report


class _SelectionState:
    def __init__(self):
        self.chosen: List[Question] = []
        self.per_sentence: Counter = Counter()
        self.facts = set()
        self.duplicates = 0
        self.tf_true = 0
        self.tf_false = 0

    def accept(self, q: Question) -> None:
        self.chosen.append(q)
        self.per_sentence[q.sentence_index] += 1
        if q.qtype in (QT_WH, QT_MCQ, QT_FIB):
            self.facts.add(q.fact_key())
        if q.qtype == QT_TF:
            if q.meta.get("tf_value"):
                self.tf_true += 1
            else:
                self.tf_false += 1


def _select(pool: List[Question], limit: int, target: str, state: _SelectionState,
            exact: bool, strict: bool, overall: bool = False) -> None:
    """Greedy selection with duplicate, fact and per-sentence checks."""
    def type_count(qtype: str) -> int:
        return sum(1 for c in state.chosen if c.qtype == qtype)

    chosen_ids = {id(c) for c in state.chosen}
    ordered = list(pool)
    if not exact:
        # nearest difficulty first, keep the quality ranking inside each distance
        ordered.sort(key=lambda q: (abs(DIFF_ORDER[q.difficulty] - DIFF_ORDER[target]),
                                    -_rank(q, target)))
    for q in ordered:
        if id(q) in chosen_ids:
            continue
        if overall:
            if len(state.chosen) >= limit:
                break
        elif type_count(q.qtype) >= limit:
            break
        if exact and q.difficulty != target:
            continue
        if strict:
            if state.per_sentence[q.sentence_index] >= MAX_PER_SENTENCE:
                continue
            if q.qtype in (QT_WH, QT_MCQ, QT_FIB) and q.fact_key() in state.facts:
                continue
        if q.qtype == QT_TF:
            wants_false = state.tf_true > state.tf_false
            if (not q.meta.get("tf_value")) != wants_false and strict and _has_other_tf(ordered, q, state, chosen_ids):
                continue
        if is_duplicate(q, state.chosen):
            state.duplicates += 1
            continue
        state.accept(q)
        chosen_ids.add(id(q))


def _has_other_tf(ordered: List[Question], current: Question, state: _SelectionState, chosen_ids) -> bool:
    """Is there a not-yet-used True/False item of the wanted truth value?"""
    wants_false = state.tf_true > state.tf_false
    for q in ordered:
        if id(q) in chosen_ids or q is current or q.qtype != QT_TF:
            continue
        if (not q.meta.get("tf_value")) == wants_false and state.per_sentence[q.sentence_index] < MAX_PER_SENTENCE:
            return True
    return False
