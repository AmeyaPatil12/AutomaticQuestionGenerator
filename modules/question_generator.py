"""
Steps 8-9 of the pipeline: ANSWER CANDIDATE EXTRACTION and QUESTION GENERATION.

How a question is made (the short version)
------------------------------------------
1. Pick an important sentence (see keyword_extractor.score_sentences).
2. Find an *answer candidate* in it with the dependency parse / NER:
      PERSON -> Who      DATE -> When      GPE/LOC -> Where
      subject or object noun phrase -> What
      "because ..." clause -> Why       "by doing ..." phrase -> How
      "X is a Y ..." -> What is X?
3. Rewrite the sentence into a question (subject-auxiliary inversion,
   do-support, or replacing the subject with a WH word) - see linguistics.py.
4. The answer is always a piece of the source sentence, so nothing is invented.

Every item the generator returns is only a *candidate*. Candidates are checked by
question_validator.py and labelled by difficulty_classifier.py before the final
selection in pipeline.py.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Set, Tuple

from modules import linguistics as L
from modules.distractors import DistractorGenerator, group_of
from modules.models import AnalyzedDocument, Question, SentenceInfo
from utils.config import (
    BENEFIT_WORDS, CHALLENGE_WORDS, CONCLUSION_MARKERS, DISCOURSE_ADVERBS, MARKS,
    PERSON_NOUNS, QT_FIB, QT_MCQ, QT_SA, QT_TF, QT_WH, USE_VERBS,
)
from utils.helpers import (
    capitalize_first, lower_first_word, normalize_for_match, pluralize, strip_end_punct,
)

BLANK = "_______"
ISSUE_NOUNS = {"challenge", "risk", "limitation", "drawback", "concern", "issue", "problem",
               "disadvantage", "threat", "benefit", "advantage"}
TIME_PREPS = {"in", "on", "during", "at", "by", "around", "since", "after", "before", "until"}
PLACE_PREPS = {"in", "at", "near", "across", "within", "throughout", "inside"}
STRAND_VERBS = {
    "refer": {"to"}, "focus": {"on"}, "rely": {"on", "upon"}, "depend": {"on", "upon"},
    "lead": {"to"}, "result": {"in", "from"}, "contribute": {"to"}, "specialize": {"in"},
    "relate": {"to"}, "belong": {"to"}, "apply": {"to"}, "react": {"to"},
}
ANTONYMS = {
    "increase": "decrease", "increases": "decreases", "increased": "decreased",
    "increasing": "decreasing", "decrease": "increase", "decreases": "increases",
    "improve": "worsen", "improves": "worsens", "improved": "worsened",
    "more": "fewer", "larger": "smaller", "smaller": "larger", "large": "small",
    "high": "low", "higher": "lower", "lower": "higher", "faster": "slower",
    "better": "worse", "early": "late", "reduce": "increase", "reduces": "increases",
    "major": "minor", "dominant": "minor", "supervised": "unsupervised",
    "unsupervised": "supervised", "labeled": "unlabeled", "unlabeled": "labeled",
    "correct": "wrong", "poorly": "well", "well": "poorly", "unreliable": "reliable",
    "complex": "simple", "sensitive": "insensitive", "hidden": "visible",
}


class QuestionGenerator:
    """Generates *candidate* questions of every type from an AnalyzedDocument."""

    def __init__(self, analysis: AnalyzedDocument, seed: int = 42, target_difficulty: str = "Medium"):
        self.a = analysis
        self.target = target_difficulty
        self.rng = random.Random(seed)
        self.distractors = DistractorGenerator(analysis, self.rng)
        self.keyword_keys: Dict[str, float] = {k.key: k.score for k in analysis.keywords}
        self.keyword_by_key = analysis.keyword_by_key
        self.top_keys = {k.key for k in analysis.keywords[:25]}
        self._kw_phrases = {normalize_for_match(k.phrase) for k in analysis.keywords}
        self._wh_cache: Dict[int, List[Question]] = {}
        self._def_cache: Dict[int, Optional[Question]] = {}
        self._prime_definitions()

    # ================================================================== #
    # Public API
    # ================================================================== #
    def generate(self, qtypes: List[str], wh_words: Optional[List[str]] = None) -> List[Question]:
        wh_filter = {w.lower() for w in wh_words} if wh_words else None
        out: List[Question] = []
        for s in self.a.usable_sentences:
            for qtype in qtypes:
                if qtype == QT_WH:
                    out.extend(q for q in self.wh_items(s) if not wh_filter or q.wh_word.lower() in wh_filter)
                elif qtype == QT_MCQ:
                    out.extend(self.mcq_items(s))
                elif qtype == QT_FIB:
                    out.extend(self.fib_items(s))
                elif qtype == QT_TF:
                    out.extend(self.tf_items(s))
                elif qtype == QT_SA:
                    out.extend(self.sa_items(s))
        if QT_SA in qtypes:
            out.extend(self.sa_relationship_items())
        return out

    # ================================================================== #
    # Shared helpers
    # ================================================================== #
    def _new(self, qtype: str, s: SentenceInfo, question: str, answer: str, subtype: str,
             wh: str = "", concept: str = "", explanation: str = "", **meta) -> Question:
        return Question(
            qtype=qtype, question=question, answer=answer, explanation=explanation,
            source_sentence=s.original_text, sentence_index=s.index, wh_word=wh,
            subtype=subtype, concept=concept, importance=s.score, meta=dict(meta),
        )

    @staticmethod
    def _evidence(s: SentenceInfo) -> str:
        return f'The text states: "{s.original_text}"'

    def _key_of(self, tokens) -> str:
        return " ".join(t.lemma_.lower() for t in tokens if not t.is_punct and not t.is_stop)

    def _is_important(self, tokens) -> bool:
        """Is this noun phrase a keyword/entity (worth asking about)?"""
        if not tokens:
            return False
        if any(t.ent_type_ for t in tokens):
            return True
        key = self._key_of(tokens)
        if key in self.keyword_keys:
            return True
        words = set(key.split())
        return any(set(k.split()) <= words or words <= set(k.split()) for k in self.top_keys if k) \
            if len(words) <= 3 else False

    @staticmethod
    def _label_of(tokens, head=None) -> str:
        head = head or tokens[-1]
        return head.ent_type_ or "CONCEPT"

    @staticmethod
    def _answer_text(tokens) -> str:
        text = L.detok(L.trim_tokens(list(tokens)))
        return capitalize_first(text)

    def _is_keyword_text(self, text: str) -> bool:
        norm = re.sub(r"^(the|a|an)\s+", "", normalize_for_match(text))
        singular = norm[:-1] if norm.endswith("s") else norm
        return norm in self._kw_phrases or singular in self._kw_phrases or norm + "s" in self._kw_phrases

    def _short(self, tokens, limit: int = 8) -> bool:
        return 0 < len(tokens) <= limit

    def _usable_for_wh(self, s: SentenceInfo) -> bool:
        return not L.has_unresolved_reference(s.doc) or s.resolved is True and not self._has_pronouns_left(s)

    @staticmethod
    def _has_pronouns_left(s: SentenceInfo) -> bool:
        return L.has_unresolved_reference(s.doc)

    # ================================================================== #
    # WH questions
    # ================================================================== #
    def wh_items(self, s: SentenceInfo) -> List[Question]:
        if s.index in self._wh_cache:
            return self._wh_cache[s.index]
        items: List[Question] = []
        doc = s.doc
        root = L.sentence_root(doc)
        if root is not None and L.is_verbal(root) and not self._leading_pronoun(doc):
            for fn in (self._wh_definition, self._wh_because, self._wh_therefore, self._wh_how,
                       self._wh_purpose, self._wh_agent, self._wh_when_where,
                       self._wh_subject, self._wh_object, self._wh_prep_object):
                try:
                    items.extend(fn(s, root))
                except (IndexError, ValueError, AttributeError, TypeError):
                    continue     # a parse we did not expect: skip this template safely
        self._wh_cache[s.index] = items
        return items

    @staticmethod
    def _leading_pronoun(doc) -> bool:
        return len(doc) > 0 and doc[0].lower_ in {"it", "they", "he", "she", "this", "these", "those", "such"}

    def _mk_wh(self, s: SentenceInfo, question: Optional[str], answer: str, wh: str, subtype: str,
               concept: str = "", answer_tokens=None, core: str = "", label: str = "CONCEPT",
               context: Optional[List[int]] = None, stranded: bool = False,
               explanation: str = "") -> List[Question]:
        if not question or not answer:
            return []
        q = self._new(QT_WH, s, question, answer, subtype, wh=wh, concept=concept,
                      explanation=explanation or self._evidence(s),
                      answer_core=core or answer, answer_label=label,
                      answer_group=group_of(label), allow_stranded=stranded)
        if context:
            q.context_indices = list(context)
        return [q]

    # ---------------- definitions: "X is a Y that ..." ----------------- #
    def _prime_definitions(self) -> None:
        """Collect every definition first, so MCQ can use them as distractors."""
        for s in self.a.usable_sentences:
            q = self._definition_question(s)
            self._def_cache[s.index] = q
            if q is not None:
                self.distractors.add_definition(q.concept, q.answer, s.index)

    def _definition_question(self, s: SentenceInfo) -> Optional[Question]:
        doc = s.doc
        root = L.sentence_root(doc)
        if root is None or self._leading_pronoun(doc):
            return None
        subj = L.find_subject(root)
        if subj is None or L.is_pronoun_like(subj) or subj.dep_ != "nsubj":
            return None
        subj_np = L.np_tokens(subj, max_len=8)
        if not subj_np or not self._is_important(subj_np):
            return None
        concept = L.lower_first_text(subj_np)

        if root.lemma_ == "be" and not any(c.dep_ in ("aux", "auxpass") for c in root.children):
            attr = L.find_child(root, "attr")
            if attr is None or attr.pos_ not in ("NOUN", "PROPN"):
                return None
            if attr.lower_ in {"one", "example", "part", "result"}:
                return None
            ans_tokens = L.phrase_tokens(attr, max_len=26)
            if len(ans_tokens) < 3:
                return None
            ans_tokens = [t for t in ans_tokens]
            question = L.finish_question(f"What {root.text.lower()} {concept}")
            return self._new(QT_WH, s, question, self._answer_text(ans_tokens), "definition",
                             wh="What", concept=concept, explanation=self._evidence(s),
                             answer_core=self._answer_text(ans_tokens), answer_label="DEFINITION",
                             answer_group="DEFINITION", allow_stranded=False)
        return None

    def _wh_definition(self, s: SentenceInfo, root) -> List[Question]:
        q = self._def_cache.get(s.index)
        return [q] if q is not None else []

    # ---------------- "because" -> Why --------------------------------- #
    def _wh_because(self, s: SentenceInfo, root) -> List[Question]:
        out: List[Question] = []
        for adv in L.find_children(root, "advcl"):
            mark = L.find_child(adv, "mark")
            if mark is None or mark.lower_ not in ("because", "since", "as"):
                continue
            if adv.i < root.i:
                continue
            drop = L.subtree_ids(adv)
            question = L.build_interrogative(root, "Why", drop=drop)
            answer_tokens = L.phrase_tokens(adv, max_len=30)
            if not question or not answer_tokens:
                continue
            answer = self._answer_text(answer_tokens)
            out += self._mk_wh(s, question, answer, "Why", "because", core=answer,
                               explanation=self._evidence(s))
        return out

    # ---------------- "Therefore, ..." -> Why (uses previous sentence) -- #
    def _wh_therefore(self, s: SentenceInfo, root) -> List[Question]:
        low = s.original_text.lower()
        if not any(low.startswith(m) for m in CONCLUSION_MARKERS) or s.index == 0:
            return []
        prev = self.a.sentences[s.index - 1]
        if not prev.usable or L.has_unresolved_reference(prev.doc):
            return []
        question = L.build_interrogative(root, "Why")
        if not question:
            return []
        answer = strip_end_punct(prev.original_text)
        return self._mk_wh(s, question, answer + ".", "Why", "therefore", core=answer,
                           context=[prev.index],
                           explanation=f'The reason is given in the previous sentence: "{prev.original_text}"')

    # ---------------- "by doing ..." -> How ----------------------------- #
    def _wh_how(self, s: SentenceInfo, root) -> List[Question]:
        out: List[Question] = []
        for child in root.children:
            how_tokens = None
            if child.dep_ == "prep" and child.lower_ in ("by", "through", "via"):
                pcomp = L.find_child(child, "pcomp")
                if pcomp is not None and pcomp.tag_ == "VBG":
                    how_tokens = L.phrase_tokens(child, max_len=26)
                elif child.lower_ in ("through", "via") and L.find_child(child, "pobj") is not None:
                    how_tokens = L.phrase_tokens(child, max_len=20)
            elif child.dep_ in ("advcl", "xcomp") and child.tag_ == "VBG" and child.lower_ in (
                    "using", "utilizing", "employing", "applying", "identifying", "analyzing"):
                if child.i > root.i:
                    how_tokens = L.phrase_tokens(child, max_len=26)
            if not how_tokens:
                continue
            drop = {t.i for t in how_tokens}
            question = L.build_interrogative(root, "How", drop=drop)
            if question:
                answer = self._answer_text(how_tokens)
                if answer.split()[0].lower() not in ("by", "through", "via"):
                    answer = "By " + lower_first_word(answer)
                out += self._mk_wh(s, question, answer, "How", "how_by", core=answer)
        return out

    # ---------------- "used for / to ..." -> What / Where / Why ------------ #
    def _wh_purpose(self, s: SentenceInfo, root) -> List[Question]:
        out: List[Question] = []
        subj = L.find_subject(root)
        if subj is None or L.is_pronoun_like(subj):
            return out
        passive = subj.dep_ == "nsubjpass"
        is_use = root.lemma_ in USE_VERBS

        # purpose clause: "... to detect diseases"
        purpose = None
        for child in root.children:
            if child.dep_ in ("advcl", "xcomp") and child.tag_ == "VB" and \
                    any(c.dep_ == "aux" and c.lower_ == "to" for c in child.children) and child.i > root.i:
                purpose = child
                break
        if purpose is not None:
            ptoks = L.phrase_tokens(purpose, max_len=26)
            if ptoks:
                answer = self._answer_text(ptoks)
                if not answer.lower().startswith("to "):
                    answer = "To " + lower_first_word(answer)
                drop = {t.i for t in ptoks}
                if is_use and passive:
                    subj_np = L.np_tokens(subj)
                    if subj_np:
                        q = L.finish_question(f"What {self._aux_for(root)} {L.lower_first_text(subj_np)} {root.text} for")
                        out += self._mk_wh(s, q, answer, "What", "used_for", core=answer, stranded=True)
                else:
                    q = L.build_interrogative(root, "Why", drop=drop)
                    out += self._mk_wh(s, q, answer, "Why", "purpose", core=answer)

        # location of use: "NLP is used in applications such as ..."
        if is_use and passive:
            for child in root.children:
                if child.dep_ == "prep" and child.lower_ in ("in", "across", "for") and child.i > root.i:
                    ptoks = L.phrase_tokens(child, max_len=26)
                    if not ptoks or any(t.ent_type_ in ("DATE", "TIME") for t in ptoks):
                        continue
                    drop = {t.i for t in ptoks}
                    wh = "Where" if child.lower_ in ("in", "across") else "What"
                    if child.lower_ == "for":
                        continue
                    question = L.build_interrogative(root, wh, drop=drop)
                    out += self._mk_wh(s, question, self._answer_text(ptoks), wh, "used_in",
                                       core=self._answer_text(ptoks))
                    break
        return out

    @staticmethod
    def _aux_for(root) -> str:
        auxs = sorted((c for c in root.children if c.dep_ in ("aux", "auxpass")), key=lambda t: t.i)
        return auxs[0].text.lower() if auxs else "is"

    # ---------------- passive agent -> By whom ----------------------------- #
    def _wh_agent(self, s: SentenceInfo, root) -> List[Question]:
        agent = L.find_child(root, "agent")
        if agent is None:
            return []
        pobj = L.find_child(agent, "pobj")
        if pobj is None:
            return []
        toks = L.np_tokens(pobj, max_len=8)
        if not toks or not L.head_is_person(toks, pobj):
            return []
        drop = L.subtree_ids(agent)
        question = L.build_interrogative(root, "By whom", drop=drop)
        answer = self._answer_text(toks)
        return self._mk_wh(s, question, answer, "Who", "who_agent", core=answer, label="PERSON")

    # ---------------- When / Where --------------------------------------- #
    def _wh_when_where(self, s: SentenceInfo, root) -> List[Question]:
        out: List[Question] = []
        for child in root.children:
            if child.dep_ not in ("prep", "npadvmod", "tmod", "advmod"):
                continue
            sub = list(child.subtree)
            labels = {t.ent_type_ for t in sub if t.ent_type_}
            if child.dep_ == "prep":
                prep = child.lower_
                pobj = L.find_child(child, "pobj")
                if pobj is None:
                    continue
                label = pobj.ent_type_
                if not label:
                    label = next((l for l in labels), "")
            else:
                prep = ""
                label = next((l for l in labels), "")
            if label in ("DATE", "TIME") and not re.search(r"\d|century|decade|age|era", child.text if False else " ".join(t.text for t in sub), re.I):
                continue          # 'today', 'recently' ... are not real dates
            if label in ("DATE", "TIME") and (not prep or prep in TIME_PREPS):
                wh, kind = "When", "when"
            elif label in ("GPE", "LOC", "FAC") and (not prep or prep in PLACE_PREPS):
                wh, kind = "Where", "where"
            else:
                continue
            ptoks = L.phrase_tokens(child, max_len=14)
            if not ptoks or any(t.pos_ in ("VERB", "AUX") for t in ptoks):
                continue
            drop = {t.i for t in ptoks}
            question = L.build_interrogative(root, wh, drop=drop)
            answer = self._answer_text(ptoks)
            core_tokens = [t for t in ptoks if t.dep_ not in ("prep", "case", "det") or t.lower_ in ("the",)] \
                if prep else ptoks
            core = L.detok([t for t in ptoks if t.i != child.i]) if prep else answer
            out += self._mk_wh(s, question, answer, wh, kind, core=core or answer, label=label)
        return out

    # ---------------- Subject answers (Who / What) ------------------------ #
    def _wh_subject(self, s: SentenceInfo, root) -> List[Question]:
        subj = L.find_child(root, "nsubj")
        if subj is None or L.is_pronoun_like(subj) or root.lemma_ == "be":
            return []
        toks = L.np_tokens(subj, max_len=8)
        if not toks or not self._is_important(toks):
            return []
        label = self._label_of(toks, subj)
        person = L.head_is_person(toks, subj)
        wh = "Who" if person else "What"
        question = L.build_subject_question(root, wh)
        answer = self._answer_text(toks)
        subtype = "who_subject" if person else "what_subject"
        return self._mk_wh(s, question, answer, wh, subtype, core=answer,
                           label="PERSON" if person else label, concept=answer)

    # ---------------- Object answers (What / Whom) ------------------------ #
    def _wh_object(self, s: SentenceInfo, root) -> List[Question]:
        dobj = L.find_child(root, "dobj")
        subj = L.find_subject(root)
        if dobj is None or subj is None or subj.dep_ != "nsubj" or L.is_pronoun_like(subj):
            return []
        toks = L.np_tokens(dobj, max_len=10)
        if not toks or not self._is_important(toks):
            return []
        if L.is_pronoun_like(dobj):
            return []
        person = L.head_is_person(toks, dobj)
        wh = "Whom" if person else "What"
        drop = L.subtree_ids(dobj)
        question = L.build_interrogative(root, wh, drop=drop)
        answer = self._answer_text(L.phrase_tokens(dobj, max_len=14) or toks)
        label = "PERSON" if person else self._label_of(toks, dobj)
        return self._mk_wh(s, question, answer, "Who" if person else "What", "what_object", core=answer,
                           label=label, concept=answer)

    # ---------------- "focus on / refer to / lead to" -> What ... on? ---- #
    def _wh_prep_object(self, s: SentenceInfo, root) -> List[Question]:
        allowed = STRAND_VERBS.get(root.lemma_)
        if not allowed:
            return []
        for child in root.children:
            if child.dep_ == "prep" and child.lower_ in allowed:
                pobj = L.find_child(child, "pobj", "pcomp")
                if pobj is None:
                    continue
                ptoks = L.phrase_tokens(pobj, max_len=24)
                if not ptoks:
                    continue
                drop = L.subtree_ids(child)
                question = L.build_interrogative(root, "What", drop=drop)
                if not question:
                    continue
                question = question[:-1] + f" {child.lower_}?"
                answer = self._answer_text(ptoks)
                return self._mk_wh(s, question, answer, "What", "what_prep", core=answer, stranded=True)
        return []

    # ================================================================== #
    # MCQ
    # ================================================================== #
    def mcq_items(self, s: SentenceInfo, difficulty_hint: Optional[str] = None) -> List[Question]:
        out: List[Question] = []
        evidence_ctx = s.original_text
        for base in self.wh_items(s):
            made = self._mcq_from_wh(base, s, evidence_ctx)
            if made is not None:
                out.append(made)
        for cloze in self._cloze_candidates(s)[:2]:
            made = self._mcq_from_cloze(cloze, s)
            if made is not None:
                out.append(made)
        return out

    def _finish_mcq(self, q: Question, correct: str, distractors: List[str]) -> Optional[Question]:
        options = [correct] + distractors
        seen, unique = set(), []
        for opt in options:
            key = normalize_for_match(opt)
            if key and key not in seen:
                seen.add(key)
                unique.append(opt)
        if len(unique) < 4:
            return None
        unique = unique[:4]
        self.rng.shuffle(unique)
        q.options = unique
        q.correct_index = unique.index(correct)
        q.answer = correct
        letter = q.correct_letter
        q.explanation = (f'Correct option: {letter}. {self._evidence_text(q)} '
                         f'The other options are not supported by this sentence.')
        return q

    @staticmethod
    def _evidence_text(q: Question) -> str:
        return f'The text states: "{q.source_sentence}"'

    def _mcq_from_wh(self, base: Question, s: SentenceInfo, evidence: str) -> Optional[Question]:
        if base.subtype in ("because", "therefore", "how_by", "purpose", "used_for", "used_in"):
            return None
        sub = base.subtype
        diff = self.target
        q = self._new(QT_MCQ, s, base.question, base.answer, "mcq_" + sub, wh=base.wh_word,
                      concept=base.concept, answer_label=base.meta.get("answer_label", "CONCEPT"),
                      answer_group=base.meta.get("answer_group", "CONCEPT"),
                      allow_stranded=base.meta.get("allow_stranded", False))
        if sub == "definition":
            correct = base.answer
            if len(correct.split()) > 24:
                return None
            ds = self.distractors.get_definitions(base.concept, correct, s.index, diff)
        else:
            correct = base.meta.get("answer_core", base.answer)
            if len(correct.split()) > 6:
                return None
            group = base.meta.get("answer_group", "CONCEPT")
            if group == "CONCEPT" and not self._is_keyword_text(correct):
                return None          # no same-kind distractors can be found for odd answers
            ds = self.distractors.get(correct, group, s.index, base.question, evidence, diff)
        if len(ds) < 3:
            return None
        q.meta["distractor_similarity"] = self.distractors.last_similarity
        return self._finish_mcq(q, correct, ds)

    def _mcq_from_cloze(self, cloze: dict, s: SentenceInfo) -> Optional[Question]:
        answer = cloze["answer"]
        if len(answer.split()) > 4:
            return None
        sentence = cloze["sentence"]
        question = f"Choose the option that correctly completes the statement: {sentence}"
        q = self._new(QT_MCQ, s, question, answer, "mcq_cloze_" + cloze["kind"], concept=answer,
                      answer_label=cloze["label"], answer_group=group_of(cloze["label"]), cloze=True)
        group = group_of(cloze["label"])
        if group == "CONCEPT" and not self._is_keyword_text(answer):
            return None
        ds = self.distractors.get(answer, group, s.index, sentence, s.original_text, self.target)
        if len(ds) < 3:
            return None
        q.meta["distractor_similarity"] = self.distractors.last_similarity
        return self._finish_mcq(q, answer, ds)

    # ================================================================== #
    # Fill in the blank
    # ================================================================== #
    def _cloze_candidates(self, s: SentenceInfo) -> List[dict]:
        doc = s.doc
        if self._leading_pronoun(doc) or not (7 <= len(s.word_tokens) <= 32):
            return []
        text = doc.text
        found: List[dict] = []
        used_spans: List[Tuple[int, int]] = []

        def add(start_tok, end_tok, kind, label, bonus):
            span = doc[start_tok:end_tok + 1]
            answer = span.text.strip()
            if not answer or len(answer) < 3 or len(answer.split()) > 3:
                return
            if answer.lower() in DISCOURSE_ADVERBS or span[0].is_stop and len(span) == 1:
                return
            low_text = text.lower()
            if low_text.count(answer.lower()) != 1:
                return                       # the answer would appear elsewhere in the sentence
            start, end = span.start_char, span.end_char
            if any(not (end <= a or start >= b) for a, b in used_spans):
                return
            sentence = text[:start] + BLANK + text[end:]
            if not re.match(r"[A-Za-z0-9\"']", sentence.strip()):
                return
            used_spans.append((start, end))
            found.append({"answer": answer, "sentence": sentence.strip(), "kind": kind,
                          "label": label, "score": bonus + s.score})

        for ent in doc.ents:
            if ent.label_ in ("ORDINAL",):
                continue
            toks = [t for t in ent if t.lower_ != "the"] if ent[0].lower_ == "the" else list(ent)
            if toks:
                kind = "number" if ent.label_ in ("DATE", "CARDINAL", "PERCENT", "MONEY", "QUANTITY", "TIME") else "entity"
                add(toks[0].i, toks[-1].i, kind, ent.label_, 0.5)
        for chunk in doc.noun_chunks:
            toks = list(chunk)
            while toks and (toks[0].is_stop or toks[0].pos_ in ("DET", "PRON", "NUM", "ADP")):
                toks = toks[1:]
            if not toks or len(toks) > 3 or toks[-1].pos_ not in ("NOUN", "PROPN"):
                continue
            key = self._key_of(toks)
            if key in self.keyword_keys:
                add(toks[0].i, toks[-1].i, "keyword", toks[-1].ent_type_ or "CONCEPT",
                    0.6 + 0.4 * self.keyword_keys[key])
        found.sort(key=lambda d: -d["score"])
        return found

    def fib_items(self, s: SentenceInfo) -> List[Question]:
        out: List[Question] = []
        for cloze in self._cloze_candidates(s)[:3]:
            question = cloze["sentence"]
            n_words = len(cloze['answer'].split())
            hint = f"(Hint: the missing answer is {n_words} word{'s' if n_words != 1 else ''} long.)"
            q = self._new(QT_FIB, s, question, cloze["answer"], "fib_" + cloze["kind"],
                          concept=cloze["answer"],
                          explanation=f'{self._evidence(s)} {hint}',
                          answer_label=cloze["label"])
            out.append(q)
        return out

    # ================================================================== #
    # True / False
    # ================================================================== #
    def _tf_statement(self, s: SentenceInfo) -> Optional[str]:
        doc = s.doc
        if not (6 <= len(s.word_tokens) <= 30) or self._leading_pronoun(doc) or L.has_unresolved_reference(doc):
            return None
        text = s.text.strip()
        m = re.match(r"^(?:%s)\s*,\s*" % "|".join(sorted(DISCOURSE_ADVERBS, key=len, reverse=True)), text, re.I)
        if m:
            text = capitalize_first(text[m.end():])
        if re.match(r"^(?:Therefore|Thus|Hence|Consequently)\b", text):
            return None
        return text

    def tf_items(self, s: SentenceInfo) -> List[Question]:
        statement = self._tf_statement(s)
        if not statement:
            return []
        out: List[Question] = []
        true_q = self._new(QT_TF, s, statement, "True", "tf_true", concept="",
                           explanation=f'True. {self._evidence(s)}', tf_value=True)
        out.append(true_q)
        for text, kind in self._false_variants(s, statement):
            if self._supported_elsewhere(text, s.index):
                continue
            q = self._new(QT_TF, s, text, "False", "tf_false_" + kind,
                          explanation=f'False. The text actually states: "{s.original_text}"',
                          tf_value=False, modification=kind)
            out.append(q)
        return out

    def _false_variants(self, s: SentenceInfo, statement: str) -> List[Tuple[str, str]]:
        variants: List[Tuple[str, str]] = []
        doc = s.doc
        base = s.text.strip()
        stripped_prefix = base[: len(base) - len(statement)] if statement != base and base.endswith(statement[1:]) else ""

        def wrap(new_sentence: str) -> str:
            return new_sentence if not stripped_prefix else new_sentence

        # 1) swap a named entity / number for another of the same kind
        for ent in doc.ents:
            if ent.label_ not in ("PERSON", "DATE", "CARDINAL", "GPE", "ORG", "NORP", "PRODUCT", "EVENT", "PERCENT"):
                continue
            if ent.start > 0 and doc[ent.start - 1].lower_ in ("a", "an"):
                continue
            repl = self._swap_entity(ent, s)
            if repl and repl.lower() != ent.text.lower():
                new = doc.text[:ent.start_char] + repl + doc.text[ent.end_char:]
                variants.append((self._tf_restyle(new, statement, doc.text), "swap_entity"))
                break
        # 2) swap a key concept for another concept with the same grammatical number
        swap_kw = self._swap_keyword(s)
        if swap_kw:
            variants.append((self._tf_restyle(swap_kw, statement, doc.text), "swap_concept"))
        # 3) replace a word with its opposite
        ant = self._antonym_swap(doc)
        if ant:
            variants.append((self._tf_restyle(ant, statement, doc.text), "antonym"))
        # 4) negate the main verb
        neg = self._negate(doc)
        if neg:
            variants.append((self._tf_restyle(neg, statement, doc.text), "negation"))
        return variants

    @staticmethod
    def _tf_restyle(new_text: str, statement: str, original: str) -> str:
        """Apply the same leading-connector removal that was applied to the true statement."""
        new_text, original = new_text.strip(), original.strip()
        if statement != original:
            lead_len = len(original) - len(statement)
            if lead_len > 0 and len(new_text) > lead_len:
                new_text = capitalize_first(new_text[lead_len:])
        return new_text

    def _swap_entity(self, ent, s: SentenceInfo) -> Optional[str]:
        group = group_of(ent.label_)
        if group in ("DATE", "NUMBER"):
            m = re.search(r"\d[\d,]*", ent.text)
            if m:
                raw = m.group(0)
                value = int(raw.replace(",", ""))
                is_year = len(raw) == 4 and 1000 <= value <= 2100
                offs = [-12, -7, -5, -3, 3, 5, 7, 9] if is_year else [2, 3, 5, 10]
                self.rng.shuffle(offs)
                new_value = value + offs[0] if is_year else value * offs[0]
                return ent.text.replace(raw, str(new_value), 1)
        pool = [p for p in self.distractors.pools.get(group, [])
                if normalize_for_match(p.text) != normalize_for_match(ent.text)
                and normalize_for_match(p.text) not in normalize_for_match(s.text)]
        if not pool:
            return None
        pool.sort(key=lambda p: self.distractors._similarity(s.index, p.idx), reverse=True)
        return self.rng.choice(pool[:3]).text

    def _swap_keyword(self, s: SentenceInfo) -> Optional[str]:
        doc = s.doc
        for chunk in doc.noun_chunks:
            toks = [t for t in chunk if not t.is_stop and t.pos_ in ("NOUN", "PROPN", "ADJ")]
            if not toks or chunk.root.pos_ != "NOUN" or chunk.root.dep_ not in ("dobj", "pobj", "attr"):
                continue
            if doc[max(chunk.start - 1, 0)].lower_ in ("a", "an") and chunk.start > 0:
                continue
            key = self._key_of(toks)
            kw = self.keyword_by_key.get(key)
            if kw is None or kw.frequency < 2 or len(toks) > 3:
                continue
            plural = chunk.root.tag_ == "NNS"
            pool = [p for p in self.distractors.pools["CONCEPT"]
                    if p.plural == plural and abs(p.words - len(toks)) <= 1 and p.text.lower() != "data"
                    and normalize_for_match(p.text) not in normalize_for_match(s.text)
                    and normalize_for_match(p.text) != normalize_for_match(" ".join(t.text for t in toks))]
            if not pool:
                continue
            pool.sort(key=lambda p: self.distractors._similarity(s.index, p.idx), reverse=True)
            repl = self.rng.choice(pool[:3]).text
            start, end = toks[0].idx, toks[-1].idx + len(toks[-1].text)
            return doc.text[:start] + repl + doc.text[end:]
        return None

    def _antonym_swap(self, doc) -> Optional[str]:
        for tok in doc:
            low = tok.lower_
            if low in ANTONYMS and tok.pos_ in ("ADJ", "ADV", "VERB", "NOUN"):
                new = ANTONYMS[low]
                new = new.capitalize() if tok.text[:1].isupper() else new
                return doc.text[:tok.idx] + new + doc.text[tok.idx + len(tok.text):]
        return None

    def _negate(self, doc) -> Optional[str]:
        root = L.sentence_root(doc)
        if root is None or not L.is_verbal(root) or L.find_subject(root) is None:
            return None
        if any(t.dep_ == "neg" for t in doc) or any(c.dep_ == "conj" and c.pos_ == "VERB" for c in root.children):
            return None
        auxs = sorted((c for c in root.children if c.dep_ in ("aux", "auxpass")), key=lambda t: t.i)
        text = doc.text
        if auxs:
            aux = auxs[0]
            if aux.lower_ == "to":
                return None
            if aux.lower_ == "can":
                return text[:aux.idx] + "cannot" + text[aux.idx + len(aux.text):]
            end = aux.idx + len(aux.text)
            return text[:end] + " not" + text[end:]
        if root.lemma_ == "be":
            end = root.idx + len(root.text)
            return text[:end] + " not" + text[end:]
        aux = {"VBD": "did", "VBZ": "does", "VBP": "do"}.get(root.tag_)
        if aux is None:
            return None
        return text[:root.idx] + f"{aux} not {root.lemma_}" + text[root.idx + len(root.text):]

    def _supported_elsewhere(self, statement: str, own_index: int) -> bool:
        """A 'false' statement must not be (nearly) stated by any other sentence."""
        words = {w for w in normalize_for_match(statement).split() if len(w) > 2}
        if not words:
            return True
        for other in self.a.sentences:
            if other.index == own_index:
                continue
            other_words = set(normalize_for_match(other.text).split())
            if len(words & other_words) / len(words) >= 0.8:
                return True
        return False

    # ================================================================== #
    # Short answer
    # ================================================================== #
    def sa_items(self, s: SentenceInfo) -> List[Question]:
        out: List[Question] = []
        doc = s.doc
        root = L.sentence_root(doc)
        if root is None or L.has_unresolved_reference(doc) or self._leading_pronoun(doc):
            return out
        evidence = s.original_text

        # a) Define / explain a concept
        d = self._def_cache.get(s.index)
        if d is not None:
            concept = d.concept
            template = ["Define {c}.", "What is meant by {c}?", "Explain the term {c} in your own words."]
            question = template[s.index % 3].format(c=concept)
            out.append(self._new(QT_SA, s, question, evidence, "sa_define", concept=concept,
                                 explanation=self._key_points(evidence)))

        # b) Explain why (because-clause)
        for adv in L.find_children(root, "advcl"):
            mark = L.find_child(adv, "mark")
            if mark is not None and mark.lower_ in ("because", "since") and adv.i > root.i:
                main = L.declarative_clause(root, drop=L.subtree_ids(adv))
                if main and L.find_subject(root) is not None:
                    out.append(self._new(QT_SA, s, f"Explain why {main}.", evidence, "sa_why",
                                         concept=main, explanation=self._key_points(evidence)))
                    break

        # c) Benefits / challenges
        lemmas = {t.lemma_.lower() for t in doc}
        issue_words = [t for t in doc if t.lemma_.lower() in ISSUE_NOUNS and t.pos_ == "NOUN"]
        if issue_words:
            topic = self._topic_of(s, exclude={t.lemma_.lower() for t in issue_words})
            if topic:
                word = pluralize(issue_words[0].lemma_.lower())
                out.append(self._new(QT_SA, s, f"Discuss the {word} associated with {topic}.", evidence,
                                     "sa_issues", concept=topic, explanation=self._key_points(evidence)))

        # d) Describe how something is used / works
        if root.lemma_ in USE_VERBS or root.lemma_ in ("allow", "enable", "help", "rely"):
            topic = self._topic_of(s)
            if topic:
                out.append(self._new(QT_SA, s, f"Describe how {topic} is applied, according to the text.",
                                     evidence, "sa_apply", concept=topic,
                                     explanation=self._key_points(evidence)))
        return out

    def _topic_of(self, s: SentenceInfo, exclude: Optional[Set[str]] = None) -> str:
        """The most important keyword mentioned in the sentence."""
        exclude = exclude or set()
        best, best_score = "", 0.0
        for key in s.keyword_keys:
            kw = self.keyword_by_key.get(key)
            if kw and kw.score > best_score and key not in exclude and kw.label in ("CONCEPT", "ORG", "PRODUCT"):
                best, best_score = kw.phrase, kw.score
        return best

    @staticmethod
    def _concept_text(kw) -> str:
        """Lower-case a concept at the start of a sentence, but keep names like ImageNet."""
        phrase = kw.phrase
        if kw.label != "CONCEPT" or any(ch.isupper() for ch in phrase[1:]):
            return phrase
        return phrase[:1].lower() + phrase[1:]

    def sa_relationship_items(self) -> List[Question]:
        """Hard synthesis questions: relate two important concepts that co-occur."""
        out: List[Question] = []
        usable = self.a.usable_sentences
        for s in usable:
            kws = [self.keyword_by_key[k] for k in s.keyword_keys
                   if k in self.keyword_by_key and self.keyword_by_key[k].label in ("CONCEPT", "ORG", "PRODUCT")]
            kws = sorted(kws, key=lambda k: -k.score)
            if len(kws) < 2 or L.has_unresolved_reference(s.doc):
                continue
            kws = [k for k in kws if k.frequency >= 2]
            if len(kws) < 2:
                continue
            a, b = kws[0], kws[1]
            if a.key in b.key or b.key in a.key:
                continue
            a_text = self._concept_text(a)
            b_text = self._concept_text(b)
            others = [o for o in usable if o.index != s.index and a.key in " ".join(
                t.lemma_.lower() for t in o.doc) and not L.has_unresolved_reference(o.doc)]
            context = sorted([s] + others[:1], key=lambda x: x.index)
            answer = " ".join(c.original_text for c in context)
            q = self._new(QT_SA, s, f"Discuss the relationship between {a_text} and {b_text}.",
                          answer, "sa_relationship", concept=f"{a.phrase} / {b.phrase}",
                          explanation=self._key_points(answer))
            q.context_indices = [c.index for c in context if c.index != s.index]
            out.append(q)
        return out

    def _key_points(self, text: str) -> str:
        low = " " + normalize_for_match(text) + " "
        points = [k.phrase for k in self.a.keywords if f" {normalize_for_match(k.phrase)} " in low][:5]
        if not points:
            return "A model answer is taken directly from the source text."
        return "Key points to include: " + ", ".join(points) + "."
