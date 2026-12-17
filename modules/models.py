"""
Shared data structures (dataclasses) used by every module.

Keeping them in one file avoids circular imports and makes it easy to see what
information flows through the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

LETTERS = "ABCDEFGH"


@dataclass
class Keyword:
    """An important concept found in the text (noun phrase or named entity)."""

    phrase: str                 # how to show it to the user
    key: str                    # lemma-based key used for matching
    score: float = 0.0          # 0-1 importance
    frequency: int = 1
    label: str = "CONCEPT"      # spaCy entity label or CONCEPT
    sentence_ids: List[int] = field(default_factory=list)


@dataclass
class SentenceInfo:
    """One sentence together with everything the NLP pipeline learned about it."""

    index: int
    text: str                   # sentence used for generation (pronouns may be resolved)
    original_text: str          # sentence exactly as written in the source
    doc: Any                    # standalone spaCy Doc of this sentence
    usable: bool = False
    resolved: bool = False      # True if a leading "It/They" was replaced
    word_tokens: List[str] = field(default_factory=list)
    pos_tags: List[Tuple[str, str, str]] = field(default_factory=list)   # (token, UPOS, fine tag)
    entities: List[Tuple[str, str]] = field(default_factory=list)        # (text, label)
    noun_phrases: List[str] = field(default_factory=list)
    keyword_keys: List[str] = field(default_factory=list)
    score: float = 0.0          # 0-1 importance


@dataclass
class AnalyzedDocument:
    """Result of the whole preprocessing stage."""

    raw_text: str
    clean_text: str
    doc: Any
    sentences: List[SentenceInfo]
    keywords: List[Keyword]
    word_count: int
    sentence_count: int
    entity_counts: Dict[str, int]
    vectorizer: Any = None      # fitted TF-IDF vectorizer (for similarity)
    tfidf_matrix: Any = None
    idf: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def usable_sentences(self) -> List[SentenceInfo]:
        return [s for s in self.sentences if s.usable]

    @property
    def keyword_by_key(self) -> Dict[str, Keyword]:
        return {k.key: k for k in self.keywords}

    @property
    def all_text_lower(self) -> str:
        return self.clean_text.lower()


@dataclass
class Question:
    """A generated question with its answer and metadata."""

    qtype: str
    question: str
    answer: str
    explanation: str = ""
    difficulty: str = "Medium"
    options: List[str] = field(default_factory=list)   # MCQ option texts, in display order
    correct_index: int = -1                            # index in `options`
    marks: int = 1
    source_sentence: str = ""
    sentence_index: int = -1
    context_indices: List[int] = field(default_factory=list)  # extra supporting sentences
    wh_word: str = ""
    subtype: str = ""           # template family, e.g. "definition", "because"
    concept: str = ""
    difficulty_score: float = 0.0
    quality: float = 1.0
    importance: float = 0.0
    notes: List[str] = field(default_factory=list)     # validation / classification notes
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def correct_letter(self) -> str:
        return LETTERS[self.correct_index] if 0 <= self.correct_index < len(self.options) else ""

    @property
    def answer_display(self) -> str:
        if self.qtype == "MCQ" and self.correct_letter:
            return f"{self.correct_letter}) {self.answer}"
        return self.answer

    def fact_key(self) -> Tuple[int, str]:
        from utils.helpers import normalize_for_match
        return (self.sentence_index, normalize_for_match(self.answer)[:60])


@dataclass
class ValidationResult:
    valid: bool
    issues: List[str] = field(default_factory=list)     # reasons for rejection
    warnings: List[str] = field(default_factory=list)   # minor problems
    quality: float = 1.0


@dataclass
class GenerationReport:
    """Numbers shown in the 'Quality control' panel of the UI."""

    requested: int = 0
    produced: int = 0
    candidates: int = 0
    rejected: int = 0
    duplicates_removed: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    exact_difficulty_matches: int = 0
    warnings: List[str] = field(default_factory=list)
    per_type_target: Dict[str, int] = field(default_factory=dict)
    per_type_produced: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
