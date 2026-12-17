"""
Steps 2-7 of the pipeline: CLEANING, TOKENIZATION, POS TAGGING, NER, CHUNKING,
KEYWORDS and SENTENCE IMPORTANCE.

spaCy does the heavy lifting (it gives us a dependency parse, which the question
generator needs). NLTK is used for the classic textbook view of the same steps
(sentence/word tokenizer, POS tagger, regular-expression chunker, stop-words) so
you can compare the two libraries in the "NLP Analysis" page.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional

from modules.keyword_extractor import build_tfidf, extract_keywords, score_sentences
from modules.linguistics import find_child, find_subject, np_tokens, sentence_root
from modules.models import AnalyzedDocument, SentenceInfo
from utils.config import (
    MAX_CHARS, MIN_USABLE_SENTENCES, MIN_WORDS, SPACY_MODEL,
)
from utils.exceptions import (
    EmptyInputError, ModelNotFoundError, NoMeaningfulSentencesError, TextTooShortError,
)
from utils.helpers import get_logger, normalize_ws

log = get_logger("preprocessing")

_NLP = None


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_nlp():
    """Load (once) the spaCy English model. Raises ModelNotFoundError if missing."""
    global _NLP
    if _NLP is None:
        try:
            import spacy
        except ImportError as exc:  # pragma: no cover
            raise ModelNotFoundError(
                "spaCy is not installed.", "Run:  pip install -r requirements.txt") from exc
        try:
            _NLP = spacy.load(SPACY_MODEL)
        except OSError as exc:
            raise ModelNotFoundError(
                f"The spaCy model '{SPACY_MODEL}' is not installed.",
                f"Run:  python -m spacy download {SPACY_MODEL}") from exc
    return _NLP


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_HEADING_RE = re.compile(r"^[A-Z0-9][^.!?;:]{0,70}$")


def clean_text(text: str) -> str:
    """
    Make raw text (especially text copied from PDFs) ready for NLP:
      * repair words broken by line-end hyphens ("learn-\\ning" -> "learning")
      * remove citation marks like [1], URLs, bullets and page numbers
      * join lines that belong to the same sentence
      * end headings with a full stop so that they become their own "sentence"
    """
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)
    text = re.sub(r"\[\d+(?:[,\-\u2013]\s*\d+)*\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[\u2022\u25cf\u25aa\u25a0\u2023\u2043\u00b7]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)

    paragraphs = re.split(r"\n\s*\n", text)
    cleaned: List[str] = []
    for para in paragraphs:
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        lines = [ln for ln in lines if not re.fullmatch(r"(?i)(page\s*)?\d{1,4}(\s*of\s*\d{1,4})?", ln)]
        if not lines:
            continue
        merged = ""
        for ln in lines:
            looks_like_heading = bool(_HEADING_RE.match(ln)) and len(ln.split()) <= 9 and not ln.endswith((",", "and", "or"))
            if merged == "":
                merged = ln
            elif looks_like_heading and merged.endswith((".", "!", "?")):
                merged += " " + ln
            else:
                merged += " " + ln
        cleaned.append(merged)

    out_paragraphs = []
    for para in cleaned:
        para = normalize_ws(para)
        # a one-line paragraph without end punctuation is a heading
        if para and para[-1] not in ".!?\"'" and len(para.split()) <= 12:
            para += "."
        out_paragraphs.append(para)
    return "\n\n".join(out_paragraphs)


# --------------------------------------------------------------------------- #
# Sentence filtering
# --------------------------------------------------------------------------- #
def _is_usable(sdoc) -> bool:
    """A usable sentence is a complete, statement-like sentence with a verb."""
    tokens = [t for t in sdoc if not t.is_space]
    words = [t for t in tokens if t.is_alpha]
    if not (5 <= len(words) <= 45):
        return False
    if len(words) / max(len(tokens), 1) < 0.6:
        return False
    if not any(t.pos_ in ("VERB", "AUX") for t in tokens):
        return False
    if sdoc.text.strip().endswith("?"):
        return False
    upper = sum(1 for t in words if t.text.isupper() and len(t.text) > 1)
    if upper / max(len(words), 1) > 0.5:
        return False
    root = sentence_root(sdoc)
    if root is None or find_subject(root) is None and root.lemma_ != "be":
        # imperative / fragment sentences make poor questions
        if not any(t.dep_ in ("nsubj", "nsubjpass") for t in tokens):
            return False
    return True


_KNOWN_ACRONYM_PLACES = {"US", "UK", "USA", "UAE", "EU"}


def _common_words(doc) -> set:
    """Words that appear in lower case as ordinary nouns/verbs/adjectives in the text."""
    return {t.lower_ for t in doc
            if t.is_alpha and t.text.islower() and t.pos_ in ("NOUN", "VERB", "ADJ")}


def _entity_is_reliable(ent, common_words: set) -> bool:
    """
    The small spaCy model sometimes labels concepts ("machine learning") as
    people or places. We only trust PERSON/GPE/LOC/FAC labels when every word
    looks like a real proper name.
    """
    if ent.label_ == "PERSON":
        return all(t.text[:1].isupper() and not t.text.isupper() and t.lower_ not in common_words
                   for t in ent if t.is_alpha)
    if ent.label_ in ("GPE", "LOC", "FAC"):
        if ent.text.isupper() and ent.text not in _KNOWN_ACRONYM_PLACES:
            return False
        return all(t.text[:1].isupper() and t.lower_ not in common_words
                   for t in ent if t.is_alpha and t.lower_ not in ("of", "the", "and"))
    return True


def _clean_entities(sdoc, common_words: set) -> None:
    """Remove untrustworthy entity labels from a sentence Doc (in place)."""
    good = [e for e in sdoc.ents if _entity_is_reliable(e, common_words)]
    if len(good) != len(sdoc.ents):
        sdoc.set_ents(good)


def _make_sentence_info(index: int, span, nlp, common_words: set) -> SentenceInfo:
    sdoc = span.as_doc()
    _clean_entities(sdoc, common_words)
    return _fill_info(SentenceInfo(index=index, text=span.text.strip(),
                                   original_text=span.text.strip(), doc=sdoc), sdoc)


def _fill_info(info: SentenceInfo, sdoc) -> SentenceInfo:
    info.doc = sdoc
    info.usable = _is_usable(sdoc)
    info.word_tokens = [t.text for t in sdoc if t.is_alpha or t.like_num]
    info.pos_tags = [(t.text, t.pos_, t.tag_) for t in sdoc if not t.is_space]
    info.entities = [(e.text, e.label_) for e in sdoc.ents]
    info.noun_phrases = [c.text for c in sdoc.noun_chunks]
    return info


# --------------------------------------------------------------------------- #
# Light-weight pronoun resolution
# --------------------------------------------------------------------------- #
def resolve_leading_pronouns(sentences: List[SentenceInfo], nlp, common_words: set = frozenset()) -> int:
    """
    If a sentence starts with 'It' or 'They', replace it with the subject noun
    phrase of the previous sentence (when the grammatical number agrees).

    Example:  "Overfitting hurts accuracy. It occurs when ..."
           -> "Overfitting occurs when ..."

    This is a deliberately simple, conservative heuristic (not full
    coreference resolution): it only fires when the match is unambiguous.
    """
    resolved = 0
    prev_subject = None   # (text, is_plural)
    for info in sentences:
        sdoc = info.doc
        if len(sdoc) == 0:
            continue
        first = sdoc[0]
        if first.lower_ in ("it", "they") and first.dep_ in ("nsubj", "nsubjpass") and prev_subject:
            text, plural = prev_subject
            if (first.lower_ == "they") == plural:
                new_text = text[:1].upper() + text[1:] + sdoc.text[len(first.text):]
                new_doc = nlp(new_text)
                _clean_entities(new_doc, set(common_words))
                info.text = new_text
                info.resolved = True
                _fill_info(info, new_doc)
                resolved += 1
        # remember the subject of this sentence for the next one
        root = sentence_root(info.doc)
        subj = find_subject(root) if root is not None else None
        if subj is not None and (subj.pos_ in ("NOUN", "PROPN") or subj.tag_ in ("VBG", "NN", "NNS", "NNP", "NNPS")) \
                and subj.is_alpha and not subj.is_stop:
            toks = np_tokens(subj, max_len=7)
            if toks:
                from modules.linguistics import lower_first_text
                prev_subject = (lower_first_text(toks), subj.tag_ in ("NNS", "NNPS"))
        elif subj is not None and subj.pos_ == "PRON" and info.resolved:
            pass  # keep the resolved subject for chains of sentences
        else:
            prev_subject = None
    return resolved


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def analyze_text(raw_text: str, progress=None) -> AnalyzedDocument:
    """
    Run the whole preprocessing stage and return an AnalyzedDocument.

    `progress` is an optional callable(message) used by the UI to show steps.
    """
    def step(msg: str):
        if progress:
            progress(msg)

    if not raw_text or not raw_text.strip():
        raise EmptyInputError("The input is empty.")

    warnings: List[str] = []
    text = raw_text
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        warnings.append(f"Very long input: only the first {MAX_CHARS:,} characters were analysed.")

    step("Cleaning text")
    cleaned = clean_text(text)
    if len(re.findall(r"\b[\w'-]+\b", cleaned)) < MIN_WORDS:
        raise TextTooShortError(
            f"The text has fewer than {MIN_WORDS} words, which is too short to generate good questions.")

    step("Loading language model")
    nlp = load_nlp()

    step("Tokenizing, POS tagging, parsing and finding named entities")
    doc = nlp(cleaned)

    common = _common_words(doc)
    sentences: List[SentenceInfo] = []
    for idx, span in enumerate(doc.sents):
        if not span.text.strip():
            continue
        sentences.append(_make_sentence_info(len(sentences), span, nlp, common))

    step("Resolving simple pronouns")
    n_resolved = resolve_leading_pronouns(sentences, nlp, common)

    usable = [s for s in sentences if s.usable]
    if len(usable) < MIN_USABLE_SENTENCES:
        raise NoMeaningfulSentencesError(
            f"Only {len(usable)} meaningful sentence(s) were found; at least {MIN_USABLE_SENTENCES} are needed.")

    step("Extracting keywords (TF-IDF + noun phrases)")
    vectorizer, matrix, idf = build_tfidf(sentences)
    keywords = extract_keywords(doc, sentences, idf)

    step("Scoring sentence importance")
    score_sentences(sentences, keywords, matrix)

    entity_counts = Counter(label for s in sentences for _, label in s.entities)
    words = [t for t in doc if t.is_alpha]
    if n_resolved:
        warnings.append(f"{n_resolved} sentence(s) started with 'It/They'; the pronoun was replaced by its subject.")

    return AnalyzedDocument(
        raw_text=raw_text, clean_text=cleaned, doc=doc, sentences=sentences,
        keywords=keywords, word_count=len(words), sentence_count=len(sentences),
        entity_counts=dict(entity_counts), vectorizer=vectorizer, tfidf_matrix=matrix,
        idf=idf, warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# NLTK "textbook" view (used by the NLP Analysis page)
# --------------------------------------------------------------------------- #
_NLTK_RESOURCES = {
    "tokenizer": [("tokenizers/punkt_tab", "punkt_tab"), ("tokenizers/punkt", "punkt")],
    "tagger": [("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
               ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger")],
    "stopwords": [("corpora/stopwords", "stopwords")],
}
_NLTK_STATE: Optional[Dict[str, bool]] = None


def ensure_nltk(download: bool = True) -> Dict[str, bool]:
    """Check (and if allowed, download) the NLTK data packages we use."""
    global _NLTK_STATE
    if _NLTK_STATE is not None and all(_NLTK_STATE.values()):
        return _NLTK_STATE
    try:
        import nltk
    except ImportError:
        _NLTK_STATE = {k: False for k in _NLTK_RESOURCES}
        return _NLTK_STATE

    state = {}
    for name, options in _NLTK_RESOURCES.items():
        found = False
        for path, package in options:
            try:
                nltk.data.find(path)
                found = True
                break
            except LookupError:
                if download:
                    try:
                        if nltk.download(package, quiet=True):
                            nltk.data.find(path)
                            found = True
                            break
                    except Exception:
                        continue
        state[name] = found
    _NLTK_STATE = state
    return state


NLTK_CHUNK_GRAMMAR = r"""
  NP: {<DT|PRP\$>?<JJ.*>*<NN.*>+}
  PP: {<IN><NP>}
"""


def nltk_view(sentence: str) -> Optional[dict]:
    """
    Run the classic NLTK pipeline on one sentence.
    Returns None if the NLTK data is not available.
    """
    state = ensure_nltk()
    if not (state.get("tokenizer") and state.get("tagger")):
        return None
    import nltk
    from nltk.chunk import RegexpParser

    tokens = nltk.word_tokenize(sentence)
    tagged = nltk.pos_tag(tokens)
    tree = RegexpParser(NLTK_CHUNK_GRAMMAR).parse(tagged)
    chunks = [" ".join(w for w, _ in st.leaves()) for st in tree.subtrees() if st.label() == "NP"]
    stop = set()
    if state.get("stopwords"):
        from nltk.corpus import stopwords
        stop = set(stopwords.words("english"))
    return {
        "tokens": tokens,
        "pos": tagged,
        "noun_phrases": chunks,
        "without_stopwords": [t for t in tokens if t.lower() not in stop and t.isalnum()],
        "stopwords_removed": [t for t in tokens if t.lower() in stop],
    }


def nltk_sentence_count(text: str) -> Optional[int]:
    state = ensure_nltk()
    if not state.get("tokenizer"):
        return None
    import nltk
    return len(nltk.sent_tokenize(text))
