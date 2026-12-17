"""
Steps 5-6 of the pipeline: KEYWORD EXTRACTION and SENTENCE IMPORTANCE.

Why these techniques?
---------------------
* Keywords/concepts tell us *what the text is about*. A good question asks about
  an important concept, not about a random word.
* TF-IDF gives a high weight to words that are frequent in the document but not
  spread over every sentence - i.e. words that carry a specific meaning.
* Sentence importance (a weighted score of keyword coverage, TF-IDF, named
  entities, definition patterns and length) lets us generate questions only from
  sentences that teach something.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np

from modules.models import Keyword, SentenceInfo
from utils.config import ENTITY_LABELS_FOR_KEYWORDS, GENERIC_NOUNS

DEFINITION_PATTERN = re.compile(
    r"\b(is|are|was|were)\s+(a|an|the)\b|\b(refers? to|is defined as|is known as|"
    r"is called|means|consists? of|is made up of|enables?|allows?|helps?)\b",
    re.IGNORECASE,
)
CAUSAL_PATTERN = re.compile(
    r"\b(because|therefore|thus|consequently|as a result|due to|leads? to|"
    r"results? in|causes?|so that|in order to)\b", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# TF-IDF over sentences
# --------------------------------------------------------------------------- #
def build_tfidf(sentences: List[SentenceInfo]):
    """Fit a TF-IDF model where every sentence is a tiny 'document'."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [s.text for s in sentences if s.usable] or [s.text for s in sentences]
    try:
        vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{1,}\b",
        )
        matrix = vectorizer.fit_transform([s.text for s in sentences])
        idf = dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_))
        return vectorizer, matrix, idf
    except ValueError:
        # "empty vocabulary" - the text contains only stop words
        return None, None, {}


# --------------------------------------------------------------------------- #
# Keyword extraction
# --------------------------------------------------------------------------- #
def _clean_chunk(chunk) -> List:
    """Strip determiners, pronouns and other stop-words from the start of a chunk."""
    toks = list(chunk)
    while toks and (toks[0].is_stop or toks[0].pos_ in ("DET", "PRON", "ADP", "PUNCT", "NUM")
                    or toks[0].tag_ in ("PRP$", "WDT", "CD")):
        toks = toks[1:]
    while toks and (toks[-1].is_punct or toks[-1].is_stop):
        toks = toks[:-1]
    return toks


def extract_keywords(doc, sentences: List[SentenceInfo], idf: Dict[str, float],
                     top_n: int = 40) -> List[Keyword]:
    """
    Collect noun phrases and named entities, score them, and return the top N.

    score = (1 + 1.5 * log(frequency)) * mean(IDF of its words) * length_bonus * entity_bonus
    """
    surfaces: Dict[str, Counter] = defaultdict(Counter)
    labels: Dict[str, str] = {}
    sent_ids: Dict[str, set] = defaultdict(set)
    proper: Dict[str, bool] = defaultdict(bool)
    token_lists: Dict[str, List[str]] = {}

    for s in sentences:
        if not s.usable:
            continue
        sdoc = s.doc
        seen_spans = set()

        # 1) named entities
        for ent in sdoc.ents:
            if ent.label_ not in ENTITY_LABELS_FOR_KEYWORDS:
                continue
            toks = [t for t in ent if not t.is_punct]
            if toks and toks[0].lower_ in ("the",):
                toks = toks[1:]
            if not toks:
                continue
            key = " ".join(t.lemma_.lower() for t in toks)
            if len(key) < 2 or key in GENERIC_NOUNS:
                continue
            surfaces[key][sdoc[toks[0].i: toks[-1].i + 1].text] += 1
            labels[key] = ent.label_
            sent_ids[key].add(s.index)
            proper[key] = True
            token_lists[key] = [t.lower_ for t in toks]
            seen_spans.add((toks[0].i, toks[-1].i))

        # 2) noun phrases (chunking)
        for chunk in sdoc.noun_chunks:
            toks = _clean_chunk(chunk)
            if not toks or len(toks) > 4:
                continue
            if (toks[0].i, toks[-1].i) in seen_spans:
                continue          # already counted as a named entity
            head = chunk.root
            if head.pos_ not in ("NOUN", "PROPN") or head.is_stop:
                continue
            if head.lemma_.lower() in GENERIC_NOUNS and len(toks) == 1:
                continue
            if all(not t.is_alpha for t in toks):
                continue
            key = " ".join(t.lemma_.lower() for t in toks)
            if len(key) < 3:
                continue
            surfaces[key][sdoc[toks[0].i: toks[-1].i + 1].text] += 1
            labels.setdefault(key, head.ent_type_ if head.ent_type_ in ENTITY_LABELS_FOR_KEYWORDS else "CONCEPT")
            sent_ids[key].add(s.index)
            proper[key] = proper[key] or head.pos_ == "PROPN"
            token_lists.setdefault(key, [t.lower_ for t in toks])

    keywords: List[Keyword] = []
    max_idf = max(idf.values()) if idf else 1.0
    for key, counter in surfaces.items():
        freq = sum(counter.values())
        words = token_lists.get(key, key.split())
        idfs = [idf.get(w, max_idf) for w in words if w.isalpha()] or [max_idf]
        length_bonus = {1: 1.0, 2: 1.2}.get(len(words), 1.25)
        entity_bonus = 1.1 if labels.get(key, "CONCEPT") != "CONCEPT" else 1.0
        score = (1 + 1.5 * math.log(freq)) * float(np.mean(idfs)) * length_bonus * entity_bonus
        surface = counter.most_common(1)[0][0]
        if not proper[key] and not (len(surface) > 1 and surface.isupper()) and not any(
                ch.isupper() for ch in surface[1:]):
            surface = surface.lower()
        keywords.append(Keyword(phrase=surface, key=key, score=score, frequency=freq,
                                label=labels.get(key, "CONCEPT"), sentence_ids=sorted(sent_ids[key])))

    if not keywords:
        return []
    top = max(k.score for k in keywords) or 1.0
    for k in keywords:
        k.score = round(k.score / top, 4)
    keywords = _merge_nested(keywords)
    keywords.sort(key=lambda k: (-k.score, -k.frequency, k.phrase))
    return keywords[:top_n]


def _merge_nested(keywords: List[Keyword]) -> List[Keyword]:
    """Drop a single-word keyword when a longer keyword containing it scores about as well."""
    by_key = {k.key: k for k in keywords}
    drop = set()
    for k in keywords:
        if " " in k.key:
            continue
        for other in keywords:
            if other.key != k.key and " " in other.key and k.key in other.key.split():
                if other.frequency >= k.frequency * 0.7:
                    drop.add(k.key)
                    break
    return [k for k in keywords if k.key not in drop]


# --------------------------------------------------------------------------- #
# Sentence importance
# --------------------------------------------------------------------------- #
def score_sentences(sentences: List[SentenceInfo], keywords: List[Keyword], tfidf_matrix) -> None:
    """Assign `score` (0-1) to every sentence, in place."""
    usable = [s for s in sentences if s.usable]
    if not usable:
        return
    top_keywords = keywords[:30]
    denom = sum(k.score for k in top_keywords[:10]) or 1.0
    keyword_keys = {k.key: k.score for k in top_keywords}

    raw: List[float] = []
    for s in usable:
        lemma_text = " " + " ".join(t.lemma_.lower() for t in s.doc if not t.is_punct) + " "
        covered = [score for key, score in keyword_keys.items() if f" {key} " in lemma_text]
        s.keyword_keys = [key for key in keyword_keys if f" {key} " in lemma_text]
        coverage = min(1.0, sum(covered) / denom)

        tfidf_value = 0.0
        if tfidf_matrix is not None:
            row = tfidf_matrix[s.index]
            tfidf_value = float(row.sum()) / math.sqrt(max(row.nnz, 1))

        n_tokens = max(len(s.word_tokens), 1)
        entity_density = min(1.0, len(s.entities) / n_tokens * 6)

        pattern = 0.0
        if DEFINITION_PATTERN.search(s.text):
            pattern += 0.6
        if CAUSAL_PATTERN.search(s.text):
            pattern += 0.4
        if re.search(r"\b\d{3,4}\b", s.text):
            pattern += 0.2
        pattern = min(pattern, 1.0)

        position = 1.0 / (1.0 + 0.04 * s.index)
        length_score = math.exp(-((n_tokens - 18) ** 2) / (2 * 9 ** 2))   # peak around 18 words

        raw.append(0.35 * coverage + 0.20 * tfidf_value + 0.12 * entity_density
                   + 0.15 * pattern + 0.05 * position + 0.13 * length_score)

    lo, hi = min(raw), max(raw)
    span = (hi - lo) or 1.0
    for s, value in zip(usable, raw):
        s.score = round((value - lo) / span, 4)
