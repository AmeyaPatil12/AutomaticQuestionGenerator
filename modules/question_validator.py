"""
Step 10 of the pipeline: QUESTION VALIDATION and DUPLICATE REMOVAL.

A candidate question is accepted only if it passes ALL of these checks:

 1. Form        - sensible length, capital letter, balanced quotes/brackets,
                  no doubled words or stray punctuation.
 2. Grammar     - WH questions start with a question word / auxiliary, contain a
                  verb and do not end in a dangling article, conjunction, etc.
 3. Self-contained - no unresolved pronouns such as "it", "they" or "this".
 4. Grounded question - at least 80 % of the content words of the question occur
                  in the source sentence (so the question is not invented).
 5. Grounded answer   - the answer text is found in the source text.
 6. No answer leakage - the question must not already contain its own answer.
 7. Type-specific rules - exactly one blank for fill-in-the-blank, four unique
                  options for MCQ, a changed statement for False items.

The module also removes near-duplicate questions (lemma overlap + TF-IDF).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

from modules.models import AnalyzedDocument, Question, ValidationResult
from utils.config import (
    DUPLICATE_SIMILARITY, MAX_QUESTION_WORDS, MIN_ANSWER_COVERAGE, MIN_QUESTION_WORDS,
    MIN_SUPPORT_COVERAGE, QT_FIB, QT_MCQ, QT_SA, QT_TF, QT_WH, TEMPLATE_WORDS,
)
from utils.helpers import containment, jaccard, normalize_for_match

WH_STARTERS = {"what", "who", "whom", "when", "where", "why", "how", "which", "in", "by", "for", "to", "from", "on", "at", "with"}
AUX_STARTERS = {"do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would",
                "should", "may", "might", "must", "has", "have", "had"}
BAD_END_POS = {"DET", "CCONJ", "SCONJ", "PART", "AUX", "ADP", "PRON"}
DANGLING = {"it", "they", "he", "she", "them", "him", "this", "these", "those", "we", "you"}
POSSESSIVES = {"its", "their", "his", "her", "our", "your"}


class QuestionValidator:
    def __init__(self, analysis: AnalyzedDocument, nlp):
        self.a = analysis
        self.nlp = nlp
        self._text_norm = " " + normalize_for_match(analysis.clean_text) + " "
        self._sent_lemmas: Dict[int, Set[str]] = {}

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _lemmas_of_sentence(self, idx: int) -> Set[str]:
        if idx not in self._sent_lemmas:
            doc = self.a.sentences[idx].doc
            self._sent_lemmas[idx] = {t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop}
        return self._sent_lemmas[idx]

    def _evidence_lemmas(self, q: Question) -> Set[str]:
        out = set(self._lemmas_of_sentence(q.sentence_index))
        for i in q.context_indices:
            out |= self._lemmas_of_sentence(i)
        return out

    @staticmethod
    def _content_lemmas(doc) -> Set[str]:
        return {t.lemma_.lower() for t in doc
                if t.is_alpha and not t.is_stop and t.lemma_.lower() not in TEMPLATE_WORDS
                and t.lower_ not in TEMPLATE_WORDS}

    def answer_in_text(self, answer: str, q: Question) -> bool:
        """Is the answer supported by the source sentence(s) or the document?"""
        core = re.sub(r"^(because|by|to|in|on|at|during|since|after|before|until|through|via)\s+", "",
                      answer.strip(), flags=re.I)
        norm = normalize_for_match(core)
        if not norm:
            return False
        if f" {norm} " in self._text_norm:
            return True
        doc = self.nlp(answer)
        lemmas = {t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop}
        if not lemmas:
            return False
        return containment(lemmas, self._evidence_lemmas(q) | self._all_lemmas()) >= MIN_ANSWER_COVERAGE

    def _all_lemmas(self) -> Set[str]:
        if "__all__" not in self.__dict__:
            self.__dict__["__all__"] = {t.lemma_.lower() for t in self.a.doc if t.is_alpha and not t.is_stop}
        return self.__dict__["__all__"]

    # ------------------------------------------------------------------ #
    # main entry
    # ------------------------------------------------------------------ #
    def validate(self, q: Question) -> ValidationResult:
        issues: List[str] = []
        warnings: List[str] = []
        text = q.question.strip()
        words = text.split()

        # 1. form ------------------------------------------------------- #
        if not (MIN_QUESTION_WORDS <= len(words) <= MAX_QUESTION_WORDS + (14 if q.qtype in (QT_FIB, QT_TF, QT_MCQ) else 0)):
            issues.append("Bad length")
        if not text or not text[0].isalnum() and text[0] not in "\"'":
            issues.append("Does not start properly")
        if text.count("(") != text.count(")") or text.count('"') % 2:
            issues.append("Unbalanced brackets or quotes")
        if re.search(r"\b(\w+)\s+\1\b", text, re.I) and not re.search(r"\bhad had\b|\bthat that\b", text, re.I):
            issues.append("Repeated word")
        if re.search(r"[,;:]\s*[,;:?.]|\s{2,}|\?\s*\?|\.\.", text.replace(q.meta.get("blank", ""), "")):
            issues.append("Stray punctuation")
        if not q.answer or not q.answer.strip():
            issues.append("Empty answer")

        doc = self.nlp(text)

        # 2-3. grammar and self-containedness ---------------------------- #
        if q.qtype in (QT_WH, QT_MCQ) and not q.meta.get("cloze"):
            first = words[0].lower().strip("\"'") if words else ""
            if first not in WH_STARTERS and first not in AUX_STARTERS:
                issues.append("Not a question")
            if not text.endswith("?"):
                issues.append("Missing question mark")
            if not any(t.pos_ in ("VERB", "AUX") for t in doc):
                issues.append("No verb")
            last = [t for t in doc if not t.is_punct]
            if last:
                tail = last[-1]
                if tail.pos_ in BAD_END_POS and not (tail.pos_ == "ADP" and q.meta.get("allow_stranded")):
                    if not (tail.pos_ == "AUX" and tail.lemma_ != "be" and False):
                        issues.append("Question ends badly")
        if q.qtype != QT_TF or q.meta.get("tf_value") is not None:
            for t in doc:
                low = t.lower_
                if low in DANGLING and q.qtype != QT_SA:
                    issues.append("Unresolved pronoun")
                    break
                if low == "such" and (t.i + 1 >= len(doc) or doc[t.i + 1].lower_ != "as"):
                    issues.append("Unresolved reference")
                    break
                if low in POSSESSIVES and not any(x.dep_ in ("nsubj", "nsubjpass") and x.pos_ != "PRON" for x in doc):
                    issues.append("Unresolved possessive")
                    break

        # 4. question grounded in source -------------------------------- #
        if q.qtype != QT_TF:
            content = self._content_lemmas(doc)
            evidence = self._evidence_lemmas(q)
            if content:
                coverage = len(content & evidence) / len(content)
                if coverage < MIN_SUPPORT_COVERAGE:
                    issues.append("Question not supported by source")
        else:
            if q.meta.get("tf_value") is False and normalize_for_match(q.question) == normalize_for_match(q.source_sentence):
                issues.append("False statement unchanged")

        # 5-6. answer support and leakage -------------------------------- #
        if q.qtype in (QT_WH, QT_FIB, QT_MCQ):
            if not self.answer_in_text(q.answer, q):
                issues.append("Answer not found in text")
            if q.qtype != QT_FIB:
                core = normalize_for_match(q.meta.get("answer_core", q.answer))
                question_norm = " " + normalize_for_match(re.sub(r"_{3,}", " ", q.question)) + " "
                if core and f" {core} " in question_norm and q.subtype != "definition":
                    issues.append("Answer appears in question")
        elif q.qtype == QT_SA:
            if not self.answer_in_text(q.answer, q):
                issues.append("Answer not found in text")

        # 7. type-specific rules ------------------------------------------ #
        if q.qtype == QT_FIB:
            if q.question.count("_______") != 1:
                issues.append("Needs exactly one blank")
            if len(q.answer.split()) > 4:
                issues.append("Blank answer too long")
            if normalize_for_match(q.answer) in {"it", "they", "this", "that", "which"}:
                issues.append("Weak blank")
        if q.qtype == QT_MCQ:
            keys = [normalize_for_match(o) for o in q.options]
            if len(q.options) != 4 or len(set(keys)) != 4 or any(not k for k in keys):
                issues.append("Options not unique")
            elif q.correct_index < 0 or normalize_for_match(q.options[q.correct_index]) != normalize_for_match(q.answer):
                issues.append("Correct option missing")
            else:
                lens = [len(o.split()) for o in q.options]
                if max(lens) > 3 * max(min(lens), 1) + 3:
                    warnings.append("Option lengths differ")
                src = " " + normalize_for_match(q.source_sentence) + " "
                for i, o in enumerate(q.options):
                    if i != q.correct_index and f" {normalize_for_match(o)} " in src:
                        issues.append("A distractor is also in the source sentence")
                        break
        if q.qtype == QT_TF and q.answer not in ("True", "False"):
            issues.append("Bad True/False answer")

        quality = 1.0 - 0.15 * len(warnings)
        if len(words) > 24:
            quality -= 0.05
        if q.qtype == QT_WH and q.subtype in ("what_subject", "what_object"):
            quality -= 0.05
        if q.subtype in ("definition", "because", "therefore", "how_by", "who_agent", "when", "where"):
            quality += 0.1
        return ValidationResult(valid=not issues, issues=issues, warnings=warnings,
                                quality=max(0.1, min(1.2, quality)))


# ---------------------------------------------------------------------- #
# Duplicate / near-duplicate detection
# ---------------------------------------------------------------------- #
def question_signature(q: Question, nlp=None) -> Set[str]:
    """Bag of lowercase content words used to compare questions."""
    text = re.sub(r"_{3,}", " ", q.question)
    words = {w for w in normalize_for_match(text).split() if len(w) > 2 and w not in TEMPLATE_WORDS}
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words}


def is_duplicate(q: Question, accepted: List[Question], threshold: float = DUPLICATE_SIMILARITY) -> bool:
    qn = normalize_for_match(q.question)
    sig = question_signature(q)
    for other in accepted:
        if qn == normalize_for_match(other.question):
            return True
        if q.qtype == QT_TF and other.qtype == QT_TF and q.sentence_index == other.sentence_index:
            return True                      # one True/False item per sentence
        osig = question_signature(other)
        if jaccard(sig, osig) >= threshold:
            return True
        if q.qtype == other.qtype and q.sentence_index == other.sentence_index and \
                normalize_for_match(q.answer) == normalize_for_match(other.answer):
            return True
    return False
