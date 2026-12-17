"""
Step 11 of the pipeline: DIFFICULTY CLASSIFICATION.

The difficulty of a question depends on *what kind of thinking* it needs and on
*how hard the source sentence is*. We combine both in a transparent, weighted
score between 0 and 1 (no training data needed, every number can be explained
in a viva):

    score = 0.55 * reasoning_level      (what the question asks: recall ... analysis)
          + 0.18 * sentence_complexity  (length, clauses, parse-tree depth)
          + 0.10 * answer_length        (longer answers are harder to produce)
          + 0.10 * concept_rarity       (rare words = harder, repeated ones = easier)
          + 0.07 * option_closeness     (MCQ only: similar distractors are harder)

    Easy   : score <  0.36      Medium : 0.36 <= score < 0.55      Hard : score >= 0.55
    (the weights shown are for MCQ; other types share the MCQ-only 0.07 weight.)

"reasoning_level" follows the idea of Bloom's taxonomy:
    remember (definition, who, when, where)  -> low
    understand (what, how, purpose)          -> middle
    analyse (why, relationship, discuss)     -> high
"""

from __future__ import annotations

import math
from typing import Dict

from modules.models import AnalyzedDocument, Question
from utils.config import DIFFICULTY_THRESHOLDS, EASY, HARD, MEDIUM, QT_FIB, QT_MCQ, QT_SA, QT_TF, QT_WH

# reasoning level of every question template (0 = pure recall, 1 = deep analysis)
REASONING_LEVEL: Dict[str, float] = {
    # WH
    "definition": 0.12, "who_subject": 0.22, "who_agent": 0.24, "when": 0.20, "where": 0.24,
    "what_subject": 0.36, "what_object": 0.40, "what_prep": 0.46, "used_for": 0.44, "used_in": 0.46,
    "how_by": 0.62, "purpose": 0.56, "because": 0.82, "therefore": 0.92,
    # fill in the blank
    "fib_keyword": 0.20, "fib_entity": 0.30, "fib_number": 0.40,
    # true / false
    "tf_true": 0.30, "tf_false_swap_entity": 0.40, "tf_false_swap_concept": 0.46,
    "tf_false_antonym": 0.52, "tf_false_negation": 0.50,
    # short answer
    "sa_define": 0.34, "sa_apply": 0.62, "sa_why": 0.84, "sa_issues": 0.80, "sa_relationship": 0.95,
}


class DifficultyClassifier:
    def __init__(self, analysis: AnalyzedDocument):
        self.a = analysis
        self.low, self.high = DIFFICULTY_THRESHOLDS
        self._max_idf = max(analysis.idf.values()) if analysis.idf else 1.0
        self._min_idf = min(analysis.idf.values()) if analysis.idf else 0.0

    # ------------------------------------------------------------------ #
    # Educational prior: recalling an answer (fill in the blank) is harder than
    # recognising it (MCQ).
    TYPE_PRIOR = {QT_FIB: 0.10, QT_MCQ: 0.0, QT_TF: 0.0, QT_WH: 0.0, QT_SA: 0.0}

    def _reasoning(self, q: Question) -> float:
        return max(0.0, min(1.0, self._reasoning_base(q) + self.TYPE_PRIOR.get(q.qtype, 0.0)))

    def _reasoning_base(self, q: Question) -> float:
        subtype = q.subtype
        if subtype.startswith("mcq_cloze_"):
            return {"keyword": 0.30, "entity": 0.38, "number": 0.44}.get(subtype.split("_")[-1], 0.35)
        if subtype.startswith("mcq_"):
            return min(1.0, REASONING_LEVEL.get(subtype[4:], 0.4) + 0.06)
        return REASONING_LEVEL.get(subtype, 0.4)

    def _sentence_complexity(self, q: Question) -> float:
        idxs = [q.sentence_index] + list(q.context_indices)
        values = []
        for i in idxs:
            if not (0 <= i < len(self.a.sentences)):
                continue
            doc = self.a.sentences[i].doc
            n_tokens = len([t for t in doc if t.is_alpha])
            clauses = sum(1 for t in doc if t.dep_ in ("advcl", "relcl", "ccomp", "acl", "conj", "xcomp"))
            depth = max((len(list(t.ancestors)) for t in doc), default=0)
            values.append(0.5 * min(n_tokens / 36, 1) + 0.3 * min(clauses / 4, 1) + 0.2 * min(depth / 8, 1))
        base = sum(values) / len(values) if values else 0.3
        return min(1.0, base + (0.15 if len(values) > 1 else 0.0))

    @staticmethod
    def _answer_length(q: Question) -> float:
        if q.qtype == QT_TF:
            return 0.2
        text = q.meta.get("answer_core", q.answer)
        return min(len(text.split()) / 14, 1.0)

    def _concept_rarity(self, q: Question) -> float:
        words = [w.lower() for w in (q.concept or q.answer).replace("/", " ").split() if w.isalpha()]
        if not words or not self.a.idf:
            return 0.4
        span = (self._max_idf - self._min_idf) or 1.0
        values = [(self.a.idf.get(w, self._max_idf) - self._min_idf) / span for w in words]
        rarity = sum(values) / len(values)
        key = " ".join(words)
        kw = self.a.keyword_by_key.get(key)
        if kw is not None:
            rarity -= min(kw.frequency, 5) * 0.06     # frequently repeated concepts are easier
        return max(0.0, min(1.0, rarity))

    def _option_closeness(self, q: Question) -> float:
        if q.qtype != QT_MCQ or not q.options:
            return 0.0
        correct = set(q.answer.lower().split())
        overlaps = []
        for i, opt in enumerate(q.options):
            if i == q.correct_index:
                continue
            words = set(opt.lower().split())
            overlaps.append(len(words & correct) / max(len(words | correct), 1))
        overlap = (sum(overlaps) / len(overlaps)) if overlaps else 0.0
        similarity = float(q.meta.get("distractor_similarity", 0.0))
        return min(1.0, 0.25 + 2.0 * overlap + 2.5 * similarity)

    # ------------------------------------------------------------------ #
    def score(self, q: Question) -> float:
        features = {
            "reasoning_level": self._reasoning(q),
            "sentence_complexity": self._sentence_complexity(q),
            "answer_length": self._answer_length(q),
            "concept_rarity": self._concept_rarity(q),
            "option_closeness": self._option_closeness(q),
        }
        weights = {"reasoning_level": 0.55, "sentence_complexity": 0.18, "answer_length": 0.10,
                   "concept_rarity": 0.10, "option_closeness": 0.07}
        if q.qtype != QT_MCQ:      # re-distribute the MCQ-only weight
            weights = {"reasoning_level": 0.59, "sentence_complexity": 0.19, "answer_length": 0.11,
                       "concept_rarity": 0.11, "option_closeness": 0.0}
        total = sum(features[k] * weights[k] for k in weights)
        q.meta["difficulty_features"] = {k: round(v, 2) for k, v in features.items()}
        return round(total, 4)

    def label(self, score: float) -> str:
        if score < self.low:
            return EASY
        if score < self.high:
            return MEDIUM
        return HARD

    def classify(self, q: Question) -> Question:
        q.difficulty_score = self.score(q)
        q.difficulty = self.label(q.difficulty_score)
        return q
