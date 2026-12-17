"""
DISTRACTOR GENERATION for multiple-choice questions.

A good distractor is *plausible* (same kind of thing as the answer) but *wrong*.
We build them only from the source text, so the options never contain invented
facts:

  * people  -> other people mentioned in the text
  * places  -> other places mentioned in the text
  * dates   -> other dates in the text (or nearby years)
  * numbers -> nearby numbers
  * concepts -> other important noun phrases of the same grammatical number
  * definitions -> the definitions of other concepts in the text

Difficulty controls *how close* the distractors are to the answer:
Easy picks topically distant options, Hard picks the most similar ones
(measured with TF-IDF cosine similarity of the sentences they come from).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from modules.models import AnalyzedDocument
from utils.config import EASY, HARD
from utils.helpers import capitalize_first, normalize_for_match

PERSON_LABELS = {"PERSON"}
PLACE_LABELS = {"GPE", "LOC", "FAC"}
DATE_LABELS = {"DATE", "TIME"}
NUMBER_LABELS = {"CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL"}
PROPER_LABELS = {"ORG", "NORP", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"}


def group_of(label: str) -> str:
    if label in PERSON_LABELS:
        return "PERSON"
    if label in PLACE_LABELS:
        return "PLACE"
    if label in DATE_LABELS:
        return "DATE"
    if label in NUMBER_LABELS:
        return "NUMBER"
    if label in PROPER_LABELS:
        return "PROPER"
    return "CONCEPT"


@dataclass
class PoolItem:
    text: str
    idx: int
    group: str
    plural: bool
    words: int


class DistractorGenerator:
    def __init__(self, analysis: AnalyzedDocument, rng: random.Random):
        self.a = analysis
        self.rng = rng
        self.pools: Dict[str, List[PoolItem]] = {
            g: [] for g in ("PERSON", "PLACE", "DATE", "NUMBER", "PROPER", "CONCEPT")}
        self.definitions: List[tuple] = []     # (concept, definition_text, sentence_idx)
        self.last_similarity = 0.0
        self._build_pools()

    # ------------------------------------------------------------------ #
    # Pools
    # ------------------------------------------------------------------ #
    @staticmethod
    def _date_format(text: str) -> str:
        if re.search(r"(?i)january|february|march|april|may|june|july|august|september|october|november|december", text):
            return "month"
        if re.fullmatch(r"\s*\d{4}\s*", text):
            return "year"
        return "other"

    def _add(self, item: PoolItem) -> None:
        if item.group == "DATE" and not re.search(r"\d|century|decade", item.text, re.I):
            return                      # 'today', 'recently' ... are not good options
        pool = self.pools[item.group]
        key = normalize_for_match(item.text)
        if not key or any(normalize_for_match(p.text) == key for p in pool):
            return
        pool.append(item)

    def _build_pools(self) -> None:
        for s in self.a.usable_sentences:
            for ent in s.doc.ents:
                text = ent.text.strip()
                if text.lower().startswith("the "):
                    text = text[4:]
                self._add(PoolItem(text, s.index, group_of(ent.label_),
                                   ent.root.tag_ in ("NNS", "NNPS"), len(text.split())))
        for kw in self.a.keywords:
            if kw.label != "CONCEPT" or (kw.frequency < 2 and kw.score < 0.45):
                continue
            first_idx = kw.sentence_ids[0] if kw.sentence_ids else 0
            plural = kw.phrase.split()[-1].endswith("s") and not kw.phrase.endswith("ss")
            self._add(PoolItem(kw.phrase, first_idx, "CONCEPT", plural, len(kw.phrase.split())))

    def add_definition(self, concept: str, definition: str, idx: int) -> None:
        self.definitions.append((concept, definition, idx))

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _similarity(self, i: int, j: int) -> float:
        m = self.a.tfidf_matrix
        if m is None or i < 0 or j < 0 or i >= m.shape[0] or j >= m.shape[0]:
            return 0.0
        return float(m[i].multiply(m[j]).sum())

    @staticmethod
    def _conflicts(candidate: str, answer: str, blocked_text: str) -> bool:
        c, a = normalize_for_match(candidate), normalize_for_match(answer)
        if not c or c == a or c in a or a in c:
            return True
        # candidate words must not already appear in the question / source sentence
        return bool(re.search(rf"\b{re.escape(c)}\b", blocked_text))

    @staticmethod
    def _match_case(candidate: str, answer: str) -> str:
        if answer[:1].isupper():
            return candidate if candidate[:1].isupper() else capitalize_first(candidate)
        if candidate.isupper() or any(ch.isupper() for ch in candidate[1:]):
            return candidate          # acronyms such as NLP or names like ImageNet
        return candidate[:1].lower() + candidate[1:]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def get(self, answer: str, group: str, source_idx: int, question: str,
            evidence: str, difficulty: str, k: int = 3) -> List[str]:
        """Return up to `k` distractor strings for a short answer."""
        blocked = normalize_for_match(question + " " + evidence)
        answer_words = len(answer.split())
        answer_plural = answer.split()[-1].lower().endswith("s") if answer.split() else False

        candidates: List[PoolItem] = []
        for item in self.pools.get(group, []):
            if self._conflicts(item.text, answer, blocked):
                continue
            if group == "DATE" and self._date_format(item.text) != self._date_format(answer):
                continue
            if group == "CONCEPT":
                if abs(item.words - answer_words) > 2:
                    continue
                if item.plural != answer_plural:
                    continue
            candidates.append(item)

        # Proper-noun answers can also borrow other proper nouns / acronym-like concepts
        if group == "PROPER" and len(candidates) < k:
            for item in self.pools["CONCEPT"]:
                if item.text[:1].isupper() and not self._conflicts(item.text, answer, blocked):
                    candidates.append(item)

        picked = self._select(candidates, source_idx, difficulty, k)
        self.last_similarity = (sum(self._similarity(source_idx, p.idx) for p in picked) / len(picked)) if picked else 0.0
        results = [self._match_case(p.text, answer) for p in picked]

        if len(results) < k and group in ("DATE", "NUMBER"):
            for extra in self._numeric_neighbours(answer, blocked, k - len(results), results):
                results.append(extra)
        return results[:k]

    def _select(self, candidates: List[PoolItem], source_idx: int, difficulty: str, k: int) -> List[PoolItem]:
        if len(candidates) <= k:
            return list(candidates)
        ranked = sorted(candidates, key=lambda c: self._similarity(source_idx, c.idx), reverse=True)
        n = len(ranked)
        if difficulty == HARD:
            window = ranked[:max(k + 1, n // 2)]
        elif difficulty == EASY:
            window = ranked[-max(k + 2, n // 2):]
        else:
            lo = n // 4
            window = ranked[lo: lo + max(k + 2, n // 2)]
        window = window if len(window) >= k else ranked
        return self.rng.sample(window, k)

    def _numeric_neighbours(self, answer: str, blocked: str, need: int, existing: List[str]) -> List[str]:
        """Invent nearby numbers/years (the only place we generate text ourselves)."""
        found = re.search(r"\d[\d,]*", answer)
        if not found:
            return []
        raw = found.group(0)
        value = int(raw.replace(",", ""))
        used = {normalize_for_match(x) for x in existing} | {normalize_for_match(answer)}
        out: List[str] = []
        is_year = len(raw) == 4 and 1000 <= value <= 2100
        offsets = [-9, -5, -3, -2, -1, 1, 2, 3, 4, 6, 8, 11] if is_year else [-2, -1, 1, 2, 3, 5, 10]
        self.rng.shuffle(offsets)
        for off in offsets:
            new_value = value + off if is_year else max(1, value + off * max(1, value // 10))
            if new_value <= 0:
                continue
            text = answer.replace(raw, f"{new_value:,}" if "," in raw else str(new_value), 1)
            key = normalize_for_match(text)
            if key in used or re.search(rf"\b{re.escape(key)}\b", blocked):
                continue
            used.add(key)
            out.append(text)
            if len(out) >= need:
                break
        return out

    def get_definitions(self, concept: str, definition: str, source_idx: int, difficulty: str,
                        k: int = 3) -> List[str]:
        """Distractors for 'What is X?' - the definitions of other concepts in the text."""
        target_words = len(definition.split())
        pool = []
        for other, text, idx in self.definitions:
            if normalize_for_match(other) == normalize_for_match(concept):
                continue
            if normalize_for_match(text) == normalize_for_match(definition):
                continue
            words = len(text.split())
            if not (0.5 * target_words <= words <= 1.8 * target_words + 2):
                continue
            pool.append(PoolItem(text, idx, "DEFINITION", False, words))
        picked = self._select(pool, source_idx, difficulty, k)
        self.last_similarity = (sum(self._similarity(source_idx, p.idx) for p in picked) / len(picked)) if picked else 0.0
        return [p.text for p in picked]
