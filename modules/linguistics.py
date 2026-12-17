"""
Linguistic helpers: small, well-tested building blocks that work on spaCy
dependency parses. The question generator combines them to build questions.

Key ideas
---------
* A sentence has a ROOT verb. Its children tell us the subject, objects and
  prepositional phrases (who did what, when, where, why).
* To ask about the *subject* we replace the subject with a WH word:
      "Einstein developed relativity."  ->  "Who developed relativity?"
* To ask about anything else we move the auxiliary verb in front of the subject
  (subject-auxiliary inversion), using "do-support" when there is no auxiliary:
      "Einstein developed relativity in 1915." -> "When did Einstein develop relativity?"
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Set

from utils.config import DISCOURSE_ADVERBS, PERSON_NOUNS

# Dependency labels whose whole sub-tree is a separate clause we do not copy
# into a question (this keeps questions short and grammatical).
CLAUSE_DEPS = {"advcl", "relcl", "acl", "ccomp", "parataxis", "csubj", "appos"}

SUBJECT_PRONOUNS = {"it", "they", "he", "she", "this", "these", "those", "them",
                    "him", "we", "you", "i", "me", "us", "there", "which", "who"}
POSSESSIVE_PRONOUNS = {"its", "their", "his", "her", "our", "your", "my"}
COMMA_LIKE = {",", ";", ":"}


# --------------------------------------------------------------------------- #
# Token utilities
# --------------------------------------------------------------------------- #
def is_pronoun_like(tok) -> bool:
    return tok.pos_ == "PRON" or tok.lower_ in SUBJECT_PRONOUNS


def is_verbal(tok) -> bool:
    return tok.pos_ in ("VERB", "AUX")


def subtree_ids(tok) -> Set[int]:
    return {t.i for t in tok.subtree}


def sentence_root(doc):
    for tok in doc:
        if tok.dep_ == "ROOT":
            return tok
    return None


def find_child(tok, *deps):
    for child in tok.children:
        if child.dep_ in deps:
            return child
    return None


def find_children(tok, *deps) -> List:
    return [c for c in tok.children if c.dep_ in deps]


def find_subject(root):
    return find_child(root, "nsubj", "nsubjpass")


def entity_label(tok) -> str:
    """Entity label of a token ('' if it is not part of a named entity)."""
    return tok.ent_type_ or ""


def is_clause_dep(tok) -> bool:
    """True if this token starts a sub-clause that should not be copied."""
    if tok.dep_ in CLAUSE_DEPS:
        return True
    return tok.dep_ in ("conj", "cc") and tok.head.pos_ in ("VERB", "AUX")


def clause_exclusions(root, within=None) -> Set[int]:
    """Indices of all tokens that belong to sub-clauses of `root`'s subtree."""
    out: Set[int] = set()
    for tok in root.subtree:
        if tok.i == root.i:
            continue
        if is_clause_dep(tok):
            out |= subtree_ids(tok)
    return out


# --------------------------------------------------------------------------- #
# Turning tokens into text
# --------------------------------------------------------------------------- #
def detok(tokens: Sequence, override=None) -> str:
    """Join tokens into a string, preserving the original spacing."""
    override = override or {}
    toks = sorted(tokens, key=lambda t: t.i)
    out = []
    for n, tok in enumerate(toks):
        out.append(override.get(tok.i, tok.text))
        if n < len(toks) - 1:
            nxt = toks[n + 1]
            out.append(tok.whitespace_ if nxt.i == tok.i + 1 else " ")
    return _fix_text("".join(out))


def _fix_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:?!)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = text.strip(" ,;:")
    # Unbalanced quotation marks look broken, so drop them.
    if text.count('"') % 2 == 1:
        text = text.replace('"', "")
    if (text.count("\u201c") + text.count("\u201d")) % 2 == 1:
        text = text.replace("\u201c", "").replace("\u201d", "")
    return text


def trim_tokens(tokens: List) -> List:
    """Drop leading/trailing punctuation tokens (commas, full stops...)."""
    toks = sorted(tokens, key=lambda t: t.i)
    while toks and toks[0].is_punct and toks[0].text not in ('"', "\u201c", "(", "'"):
        toks = toks[1:]
    while toks and toks[-1].is_punct and toks[-1].text not in ('"', "\u201d", ")", "'"):
        toks = toks[:-1]
    return toks


def lower_first_text(tokens: Sequence) -> str:
    """Detokenise, lower-casing the first word unless it is a name or acronym."""
    toks = trim_tokens(list(tokens))
    if not toks:
        return ""
    text = detok(toks)
    first = toks[0]
    alpha = [t for t in toks if t.is_alpha and t.lower_ not in ("of", "the", "and", "in", "for")]
    title_case = len(alpha) >= 2 and all(t.text[:1].isupper() for t in alpha)   # "Machine Learning"
    keep_case = title_case or (
        first.pos_ == "PROPN"
        or bool(first.ent_type_)
        or (len(first.text) > 1 and first.text.isupper())
        or first.text == "I"
        or any(ch.isupper() for ch in first.text[1:])
    )
    return text if keep_case else text[:1].lower() + text[1:]


# --------------------------------------------------------------------------- #
# Noun phrases
# --------------------------------------------------------------------------- #
def np_tokens(head, max_len: int = 16) -> List:
    """
    The noun phrase headed by `head`, *including* its prepositional modifiers
    ("the use of AI in healthcare") but excluding relative clauses, comma-
    separated appositives and verbal coordination.
    """
    excluded: Set[int] = set()
    for tok in head.subtree:
        if tok.i == head.i:
            continue
        if tok.dep_ in CLAUSE_DEPS:
            if tok.dep_ == "appos" and not _comma_before(tok):
                continue  # e.g. 'the term "AI"' keeps its short appositive
            excluded |= subtree_ids(tok)
        elif tok.dep_ in ("conj", "cc") and tok.head.pos_ in ("VERB", "AUX"):
            excluded |= subtree_ids(tok)
        elif tok.is_punct and tok.text in COMMA_LIKE and not _is_list_comma(tok):
            excluded.add(tok.i)
    kept = sorted((t for t in head.subtree if t.i not in excluded), key=lambda t: t.i)
    # keep only the contiguous run that contains the head
    run = [head]
    i = kept.index(head)
    left = i - 1
    while left >= 0 and kept[left].i == run[0].i - 1:
        run.insert(0, kept[left])
        left -= 1
    right = i + 1
    while right < len(kept) and kept[right].i == run[-1].i + 1:
        run.append(kept[right])
        right += 1
    run = trim_tokens(run)
    return run if 0 < len(run) <= max_len else []


def _is_list_comma(tok) -> bool:
    """A comma that separates items of a list ('A, B and C') is attached to a noun."""
    return tok.text == "," and tok.head.pos_ in ("NOUN", "PROPN", "ADJ") and tok.head.i < tok.i


def _comma_before(tok) -> bool:
    left = tok.left_edge.i - 1
    return left >= 0 and tok.doc[left].text == ","


def phrase_tokens(head, max_len: int = 28) -> List:
    """The full sub-tree of `head` (used for answers, so clauses are kept)."""
    toks = trim_tokens(list(head.subtree))
    return toks if 0 < len(toks) <= max_len else []


def head_is_person(tokens: Sequence, head=None) -> bool:
    if not tokens:
        return False
    head = head or tokens[-1]
    return head.ent_type_ == "PERSON" or head.lemma_.lower() in PERSON_NOUNS


# --------------------------------------------------------------------------- #
# Leading adverbials and discourse words
# --------------------------------------------------------------------------- #
def leading_tokens(root, subj) -> List:
    """Short adverbial phrases standing in front of the subject (e.g. 'In 1956,')."""
    out = []
    for child in root.children:
        if child.i >= subj.left_edge.i:
            continue
        if child.dep_ in ("prep", "advmod", "npadvmod", "tmod", "intj", "cc"):
            sub = list(child.subtree)
            if sub and sub[-1].i < subj.left_edge.i:
                out.extend(sub)
    return sorted(out, key=lambda t: t.i)


def strip_discourse(tokens: List) -> List:
    """Remove words like 'However,' or 'Therefore,' from a token list."""
    toks = sorted(tokens, key=lambda t: t.i)
    cleaned = []
    skip_comma_after = None
    for tok in toks:
        if tok.lower_ in DISCOURSE_ADVERBS and tok.dep_ in ("advmod", "intj", "npadvmod", "cc"):
            skip_comma_after = tok.i
            continue
        if skip_comma_after is not None and tok.i == skip_comma_after + 1 and tok.text == ",":
            skip_comma_after = None
            continue
        cleaned.append(tok)
    return cleaned


def contains_verb(tokens: Iterable) -> bool:
    return any(t.pos_ in ("VERB", "AUX") for t in tokens)


# --------------------------------------------------------------------------- #
# Question builders
# --------------------------------------------------------------------------- #
def finish_question(text: str) -> str:
    """Normalise spacing, capitalise and end with a question mark."""
    text = _fix_text(text)
    text = text.rstrip(" .?!")
    if not text:
        return ""
    return text[0].upper() + text[1:] + "?"


def _verb_group(root):
    """
    Split the verb group into (first_auxiliary, remaining_verb_pieces, used_ids).
    Returns None if we cannot build a safe interrogative (negation, odd tense).
    """
    if any(c.dep_ == "neg" for c in root.children):
        return None
    auxs = sorted((c for c in root.children if c.dep_ in ("aux", "auxpass")), key=lambda t: t.i)
    used = {root.i}
    pieces: List[str] = []
    if auxs:
        first = auxs[0].text.lower()
        pieces = [a.text.lower() for a in auxs[1:]] + [root.text]
        used |= {a.i for a in auxs}
    elif root.lemma_ == "be":
        first = root.text.lower()
        pieces = []
    else:
        first = {"VBD": "did", "VBZ": "does", "VBP": "do"}.get(root.tag_)
        if first is None:
            return None
        pieces = [root.lemma_.lower() if root.lemma_ != "-PRON-" else root.text]
    for child in root.children:       # phrasal-verb particles: "set up", "carry out"
        if child.dep_ == "prt":
            pieces.append(child.text)
            used.add(child.i)
    return first, pieces, used



def _rest_tokens(root, excluded: Set[int]) -> List:
    """Tokens of the clause that are not excluded and are not sentence punctuation."""
    out = []
    for tok in root.subtree:
        if tok.i in excluded:
            continue
        if tok.is_punct and (tok.text in ".!?" or (tok.text in COMMA_LIKE and not _is_list_comma(tok))):
            continue
        out.append(tok)
    return sorted(out, key=lambda t: t.i)


def build_interrogative(root, wh: str, drop: Optional[Set[int]] = None,
                        max_rest: int = 22) -> Optional[str]:
    """
    Build 'WH + auxiliary + subject + verb + rest?' from the clause at `root`.
    Tokens listed in `drop` (the answer) are left out.
    Returns None when no grammatical question can be built.
    """
    drop = set(drop or ())
    subj = find_subject(root)
    if subj is None or is_pronoun_like(subj) or subj.i in drop:
        return None
    group = _verb_group(root)
    if group is None:
        return None
    first, verb_pieces, verb_ids = group
    subj_np = np_tokens(subj)
    if not subj_np:
        return None
    subj_text = lower_first_text(subj_np)

    lead = [t for t in strip_discourse(leading_tokens(root, subj)) if t.i not in drop]
    lead_ids = {t.i for t in leading_tokens(root, subj)}
    excluded = set(drop) | subtree_ids(subj) | verb_ids | clause_exclusions(root) | lead_ids

    excluded |= {c.i for c in root.children
                 if c.dep_ == "advmod" and c.i < root.i and c.i > subj.right_edge.i}
    rest = _rest_tokens(root, excluded)

    # If the question would be long, drop trailing prepositional phrases.
    preps = sorted((c for c in root.children if c.dep_ == "prep" and c.i not in drop), key=lambda t: t.i)
    while len(rest) > max_rest and preps:
        cut = subtree_ids(preps.pop())
        rest = [t for t in rest if t.i not in cut]
    if len(rest) > max_rest:
        return None

    lead_text = ""
    if lead and len(lead) <= 8 and not contains_verb(lead):
        lead_text = lower_first_text(lead)
    parts = [wh, first, subj_text, " ".join(verb_pieces), detok(rest) if rest else "", lead_text]
    return finish_question(" ".join(p for p in parts if p))


_IRREGULAR_3SG = {"have": "has", "do": "does", "go": "goes", "be": "is"}


def third_person(lemma: str) -> str:
    """'slow' -> 'slows', 'carry' -> 'carries', 'have' -> 'has'."""
    lemma = lemma.lower()
    if lemma in _IRREGULAR_3SG:
        return _IRREGULAR_3SG[lemma]
    if lemma.endswith("y") and len(lemma) > 1 and lemma[-2] not in "aeiou":
        return lemma[:-1] + "ies"
    if lemma.endswith(("s", "x", "z", "ch", "sh", "o")):
        return lemma + "es"
    return lemma + "s"


def _singular_verb_forms(root) -> dict:
    """
    'What' and 'Who' take a singular verb: "What slows down the enzymes?".
    Returns {token_index: new_text} for the verb group of `root`.
    """
    out = {}
    group = [root] + [c for c in root.children if c.dep_ in ("aux", "auxpass")]
    for tok in group:
        low = tok.lower_
        if low == "are":
            out[tok.i] = "is"
        elif low == "were":
            out[tok.i] = "was"
        elif low == "have" and tok.tag_ in ("VBP", "VB") and tok.dep_ in ("aux", "auxpass"):
            out[tok.i] = "has"
        elif low == "do" and tok.dep_ == "aux":
            out[tok.i] = "does"
        elif tok.tag_ == "VBP" and tok.dep_ == "ROOT":
            out[tok.i] = third_person(tok.lemma_)
    return out


def build_subject_question(root, wh: str, drop: Optional[Set[int]] = None,
                           max_rest: int = 22) -> Optional[str]:
    """Replace the subject with a WH word: 'WH + verb phrase + rest?'."""
    drop = set(drop or ())
    subj = find_subject(root)
    if subj is None or is_pronoun_like(subj) or not is_verbal(root):
        return None
    if any(c.dep_ == "neg" for c in root.children):
        return None
    lead_all = leading_tokens(root, subj)
    lead = strip_discourse(lead_all)
    excluded = set(drop) | subtree_ids(subj) | clause_exclusions(root) | {t.i for t in lead_all}
    rest = _rest_tokens(root, excluded)
    preps = sorted((c for c in root.children if c.dep_ == "prep" and c.i not in drop), key=lambda t: t.i)
    while len(rest) > max_rest and preps:
        cut = subtree_ids(preps.pop())
        rest = [t for t in rest if t.i not in cut]
    if len(rest) > max_rest or not rest:
        return None
    lead_text = ""
    if lead and len(lead) <= 8 and not contains_verb(lead):
        lead_text = lower_first_text(lead)
    return finish_question(" ".join(p for p in [wh, detok(rest, _singular_verb_forms(root)), lead_text] if p))


def declarative_clause(root, drop: Optional[Set[int]] = None, max_len: int = 26) -> str:
    """The main clause as plain text (sub-clauses, commas and discourse words removed)."""
    drop = set(drop or ())
    excluded = drop | clause_exclusions(root)
    toks = [t for t in root.subtree if t.i not in excluded and not (t.is_punct and t.text in COMMA_LIKE | set(".!?"))]
    toks = strip_discourse(toks)
    if not toks or len(toks) > max_len:
        return ""
    return lower_first_text(toks)


# --------------------------------------------------------------------------- #
# Sentence-level checks
# --------------------------------------------------------------------------- #
def has_unresolved_reference(doc) -> bool:
    """True if the text contains pronouns/determiners that point outside the sentence."""
    for tok in doc:
        low = tok.lower_
        if low in {"it", "they", "he", "she", "them", "him", "this", "these", "those", "we", "you"}:
            return True
        if low == "such" and (tok.i + 1 >= len(doc) or doc[tok.i + 1].lower_ != "as"):
            return True
    return False
