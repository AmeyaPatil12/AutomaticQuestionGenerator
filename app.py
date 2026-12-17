"""
Automatic Question Generation System using NLP  -  Streamlit web application.

Run with:   streamlit run app.py
"""

from __future__ import annotations

import html
import importlib
import subprocess
import sys
import traceback
from collections import Counter

import pandas as pd
import streamlit as st

from modules.export import MIME, render
from modules.models import LETTERS, AnalyzedDocument, Question
from modules.paper_builder import (
    build_answer_key, build_paper, build_question_set, numbered, suggest_duration,
)
from modules.pipeline import run_generation
from modules.preprocessing import analyze_text, ensure_nltk, load_nlp, nltk_view
from modules.text_extractor import extract_text
from utils.config import (
    APP_TITLE, DEFAULT_COUNTS, DEFAULT_PAPER_INSTRUCTIONS, DIFFICULTIES, MAX_QUESTIONS, MIN_WORDS,
    MIXED, QT_FIB, QT_MCQ, QT_SA, QT_TF, QT_WH, QUESTION_TYPES, SAMPLE_TEXT_PATH, SPACY_MODEL,
    WH_WORDS,
)
from utils.exceptions import ModelNotFoundError, QGError
from utils.helpers import quick_text_stats, safe_filename, text_hash
from utils.styles import CSS

st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

esc = html.escape

PAGE_INPUT = "Input"
PAGE_NLP = "NLP analysis"
PAGE_QUESTIONS = "Questions"
PAGE_PAPER = "Question paper"
PAGE_EXPORT = "Export"
PAGE_ABOUT = "How it works"
PAGES = [PAGE_INPUT, PAGE_NLP, PAGE_QUESTIONS, PAGE_PAPER, PAGE_EXPORT, PAGE_ABOUT]

ENTITY_COLORS = {
    "PERSON": "#FFE3A3", "ORG": "#CFE0FF", "GPE": "#CDEFD9", "LOC": "#CDEFD9", "FAC": "#CDEFD9",
    "DATE": "#F9D3E3", "TIME": "#F9D3E3", "CARDINAL": "#E4E0F7", "QUANTITY": "#E4E0F7",
    "PERCENT": "#E4E0F7", "MONEY": "#E4E0F7", "NORP": "#FFD9C7", "PRODUCT": "#D5F0F2",
    "EVENT": "#F5E6B8", "WORK_OF_ART": "#F5E6B8", "LAW": "#E5E5E5", "LANGUAGE": "#E5E5E5",
}
ENTITY_MEANING = {
    "PERSON": "People", "ORG": "Organisations / companies", "GPE": "Countries, cities",
    "LOC": "Other locations", "FAC": "Buildings, venues", "DATE": "Dates and periods",
    "TIME": "Times", "CARDINAL": "Numbers", "QUANTITY": "Measurements", "PERCENT": "Percentages",
    "MONEY": "Money", "NORP": "Groups (nationalities...)", "PRODUCT": "Products",
    "EVENT": "Events", "WORK_OF_ART": "Titles of works", "LAW": "Laws", "LANGUAGE": "Languages",
    "ORDINAL": "first, second...",
}


# =========================================================================== #
# Small helpers
# =========================================================================== #
def stat_tile(value, label: str) -> str:
    return f'<div class="stat"><div class="v">{esc(str(value))}</div><div class="l">{esc(label)}</div></div>'


def why_box(text: str) -> None:
    st.markdown(f'<div class="why"><b>Why this technique?</b> {text}</div>', unsafe_allow_html=True)


def show_error(err: Exception) -> None:
    if isinstance(err, QGError):
        st.error(f"**{err.user_message}**" + (f"\n\n{err.hint}" if err.hint else ""))
    else:
        st.error("Something unexpected went wrong. Details are shown below so that you can report them.")
        with st.expander("Technical details"):
            st.code("".join(traceback.format_exception(type(err), err, err.__traceback__)))


def get_analysis(text: str, progress=None) -> AnalyzedDocument:
    """Analyse the text once and reuse the result while the text is unchanged."""
    key = text_hash(text)
    if st.session_state.get("analysis_key") == key and st.session_state.get("analysis") is not None:
        return st.session_state["analysis"]
    analysis = analyze_text(text, progress=progress)
    st.session_state["analysis"] = analysis
    st.session_state["analysis_key"] = key
    st.session_state["questions"] = None
    st.session_state["report"] = None
    st.session_state["paper"] = None
    return analysis


def current_analysis():
    """The stored analysis if it belongs to the text that is currently in the box."""
    text = st.session_state.get("input_text", "")
    if text and st.session_state.get("analysis_key") == text_hash(text):
        return st.session_state.get("analysis")
    return None


# =========================================================================== #
# Missing-model screen
# =========================================================================== #
def model_missing_screen(err: ModelNotFoundError) -> None:
    st.markdown('<div class="hero"><h1>One quick setup step</h1>'
                '<p class="lead">The English language model used for NLP is not installed yet.</p></div>',
                unsafe_allow_html=True)
    st.error(f"**{err.user_message}**")
    st.markdown("Click the button to download it (about 12 MB, needs internet). "
                "Or run this command in the VS Code terminal and refresh the page:")
    st.code(f"python -m spacy download {SPACY_MODEL}", language="bash")
    if st.button("Download the language model now", type="primary"):
        with st.spinner("Downloading... this can take a minute."):
            result = subprocess.run([sys.executable, "-m", "spacy", "download", SPACY_MODEL],
                                    capture_output=True, text=True)
        if result.returncode == 0:
            importlib.invalidate_caches()
            st.success("Done. Reloading the app...")
            st.rerun()
        else:
            st.error("The download failed. Check your internet connection, then run the command above.")
            st.code((result.stderr or result.stdout)[-1500:])
    st.stop()


# =========================================================================== #
# Sidebar
# =========================================================================== #
def render_sidebar() -> dict:
    sb = st.sidebar
    sb.markdown("### Question generator")
    sb.caption("Choose your material, then set the options below.")

    sb.markdown("**1. Study material**")
    uploaded = sb.file_uploader("Upload a TXT or PDF file", type=["txt", "pdf"],
                                label_visibility="collapsed", key="uploader")
    if uploaded is not None:
        signature = (uploaded.name, uploaded.size)
        if st.session_state.get("file_signature") != signature:
            try:
                text, warnings = extract_text(uploaded.name, uploaded.getvalue())
                st.session_state["input_text"] = text
                st.session_state["file_signature"] = signature
                st.session_state["source_label"] = f"Extracted from {uploaded.name}"
                st.session_state["upload_warnings"] = warnings
                st.session_state["upload_error"] = None
                st.session_state["nav"] = PAGE_INPUT
            except QGError as err:
                st.session_state["file_signature"] = signature
                st.session_state["upload_error"] = err
            except Exception as err:  # unexpected parser failure
                st.session_state["file_signature"] = signature
                st.session_state["upload_error"] = err
    if st.session_state.get("upload_error") is not None and uploaded is not None:
        err = st.session_state["upload_error"]
        sb.error(err.user_message if isinstance(err, QGError) else "This file could not be read.")
        if isinstance(err, QGError) and err.hint:
            sb.caption(err.hint)
    if sb.button("Load sample text (AI & ML)"):
        st.session_state["input_text"] = SAMPLE_TEXT_PATH.read_text(encoding="utf-8")
        st.session_state["source_label"] = "Sample text: Artificial Intelligence and Machine Learning"
        st.session_state["upload_warnings"] = []
        st.session_state["nav"] = PAGE_INPUT

    sb.markdown("**2. Question type**")
    qtype = sb.selectbox("Question type", [MIXED] + QUESTION_TYPES, label_visibility="collapsed")
    wh_words = WH_WORDS
    if qtype in (QT_WH, MIXED):
        with sb.expander("WH words to include"):
            wh_words = st.multiselect("WH words", WH_WORDS, default=WH_WORDS, label_visibility="collapsed")
            if not wh_words:
                st.caption("Nothing selected: all WH words will be used.")
                wh_words = WH_WORDS

    sb.markdown("**3. Difficulty**")
    difficulty = sb.select_slider("Difficulty", options=DIFFICULTIES, value="Medium",
                                  label_visibility="collapsed")

    sb.markdown("**4. Number of questions**")
    choice = sb.radio("Number of questions", [str(c) for c in DEFAULT_COUNTS] + ["Custom"],
                      index=1, horizontal=True, label_visibility="collapsed")
    if choice == "Custom":
        count = int(sb.number_input("How many questions?", min_value=1, max_value=100, value=12, step=1))
    else:
        count = int(choice)

    with sb.expander("Advanced"):
        seed = int(st.number_input("Random seed", min_value=0, max_value=9999, value=42,
                                   help="Same seed + same text = same questions. Change it for a different mix."))

    clicked = sb.button("Generate questions", type="primary", key="generate")
    sb.caption("Everything runs on your computer. No API key and no internet are needed "
               "(after the one-time setup).")
    return {"qtype": qtype, "wh_words": wh_words, "difficulty": difficulty, "count": count,
            "seed": seed, "clicked": clicked}


# =========================================================================== #
# Hero
# =========================================================================== #
def render_hero() -> None:
    st.markdown(
        f"""<div class="hero"><h1>{esc(APP_TITLE)}</h1>
<p class="lead">Give it study material as text, a TXT file or a PDF. It reads the content with NLP,
finds the sentences and concepts that matter, and turns them into questions with answers you can
trace back to the source.</p>
<div class="demo">
<span class="tag">Sentence</span><span class="src"><mark>Albert Einstein</mark> developed the theory of relativity.</span>
<span class="tag">Question</span><span class="qst"><mark>Who</mark> developed the theory of relativity?</span>
</div></div>""", unsafe_allow_html=True)


# =========================================================================== #
# Generation
# =========================================================================== #
def handle_generate(cfg: dict) -> None:
    text = st.session_state.get("input_text", "")
    try:
        with st.status("Running the NLP pipeline...", expanded=True) as status:
            analysis = get_analysis(text, progress=lambda m: st.write(f"• {m}"))
            questions, report = run_generation(
                analysis, cfg["qtype"], cfg["difficulty"], cfg["count"], wh_words=cfg["wh_words"],
                seed=cfg["seed"], progress=lambda m: st.write(f"• {m}"))
            status.update(label=f"Done: {len(questions)} questions generated", state="complete",
                          expanded=False)
        st.session_state["questions"] = questions
        st.session_state["report"] = report
        st.session_state["settings"] = dict(cfg)
        st.session_state["paper"] = None
        st.session_state["nav"] = PAGE_QUESTIONS
        st.session_state["flash_error"] = None
    except ModelNotFoundError as err:
        model_missing_screen(err)
    except Exception as err:  # QGError or unexpected
        st.session_state["flash_error"] = err
        st.session_state["nav"] = PAGE_INPUT


# =========================================================================== #
# Page: Input
# =========================================================================== #
def page_input() -> None:
    for w in st.session_state.get("upload_warnings") or []:
        st.warning(w)
    if st.session_state.get("flash_error") is not None:
        show_error(st.session_state["flash_error"])

    st.markdown("#### Study material")
    label = st.session_state.get("source_label")
    st.caption(label if label else "Paste text below, or upload a TXT/PDF file from the sidebar. "
                                   "Extracted text appears here and can be edited.")
    text = st.text_area("Study material", key="input_text", height=300, label_visibility="collapsed",
                        placeholder="Paste your notes, a textbook paragraph or an article here...")
    stats = quick_text_stats(text)

    if not text.strip():
        st.markdown('<div class="empty"><h3>Nothing to read yet</h3>'
                    '<div class="muted">Paste at least a few paragraphs, upload a file, or load the sample '
                    'text about Artificial Intelligence and Machine Learning from the sidebar. '
                    f'At least {MIN_WORDS} words are needed.</div></div>', unsafe_allow_html=True)
        return

    cols = st.columns(4)
    for col, (value, name) in zip(cols, [(stats["words"], "Words"), (stats["sentences"], "Sentences"),
                                         (stats["characters"], "Characters"),
                                         (f'{stats["reading_minutes"]} min', "Reading time")]):
        col.markdown(stat_tile(value, name), unsafe_allow_html=True)
    if stats["words"] < MIN_WORDS:
        st.warning(f"The text has {stats['words']} words. At least {MIN_WORDS} are needed to generate good questions.")

    analysis = current_analysis()
    if analysis is not None:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        st.markdown("##### After NLP analysis")
        cols = st.columns(4)
        for col, (value, name) in zip(cols, [
                (analysis.word_count, "Words (spaCy)"), (analysis.sentence_count, "Sentences (spaCy)"),
                (len(analysis.usable_sentences), "Usable sentences"), (len(analysis.keywords), "Keywords")]):
            col.markdown(stat_tile(value, name), unsafe_allow_html=True)
        for w in analysis.warnings:
            st.info(w)
        st.caption("Next: press **Generate questions** in the sidebar.")


# =========================================================================== #
# Page: NLP analysis
# =========================================================================== #
def highlight_entities(analysis: AnalyzedDocument, limit: int = 5000) -> str:
    parts, used = [], 0
    for s in analysis.sentences:
        doc = s.doc
        cursor = 0
        piece = []
        for ent in doc.ents:
            piece.append(esc(doc.text[cursor:ent.start_char]))
            color = ENTITY_COLORS.get(ent.label_, "#E5E5E5")
            piece.append(f'<span class="ent" style="background:{color}">{esc(ent.text)}<small>{esc(ent.label_)}</small></span>')
            cursor = ent.end_char
        piece.append(esc(doc.text[cursor:]))
        parts.append("".join(piece))
        used += len(doc.text)
        if used > limit:
            parts.append("...")
            break
    return '<div class="card ents">' + " ".join(parts) + "</div>"


def page_nlp() -> None:
    text = st.session_state.get("input_text", "")
    analysis = current_analysis()
    if analysis is None:
        st.markdown('<div class="empty"><h3>No analysis yet</h3><div class="muted">Analyse the current text '
                    'to see every NLP step: tokens, POS tags, entities, noun phrases, keywords and sentence '
                    'importance.</div></div>', unsafe_allow_html=True)
        if st.button("Analyse the text now", type="primary", disabled=not text.strip()):
            try:
                with st.spinner("Analysing..."):
                    get_analysis(text)
                st.rerun()
            except ModelNotFoundError as err:
                model_missing_screen(err)
            except Exception as err:
                show_error(err)
        return

    usable = analysis.usable_sentences
    cols = st.columns(5)
    for col, (value, name) in zip(cols, [
            (analysis.word_count, "Words"), (analysis.sentence_count, "Sentences"),
            (len(usable), "Usable sentences"), (len(analysis.keywords), "Keywords"),
            (sum(analysis.entity_counts.values()), "Named entities")]):
        col.markdown(stat_tile(value, name), unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)

    tabs = st.tabs(["Sentences", "Tokens and POS tags", "Stop-words", "Named entities",
                    "Noun phrases", "Keywords", "Sentence importance"])

    # ---- sentences ---- #
    with tabs[0]:
        why_box("Sentence tokenization splits the text into sentences. Questions are generated one "
                "sentence at a time, so the boundaries must be right. Headings, fragments and sentences "
                "without a verb are marked as not usable.")
        df = pd.DataFrame([{"#": s.index + 1, "Sentence": s.original_text, "Words": len(s.word_tokens),
                            "Usable": "yes" if s.usable else "no", "Importance": s.score}
                           for s in analysis.sentences])
        st.dataframe(df, hide_index=True, height=360,
                     column_config={"Importance": st.column_config.ProgressColumn(
                         "Importance", min_value=0.0, max_value=1.0, format="%.2f"),
                         "Sentence": st.column_config.TextColumn(width="large")})
        n_nltk = None
        try:
            from modules.preprocessing import nltk_sentence_count
            n_nltk = nltk_sentence_count(analysis.clean_text)
        except Exception:
            pass
        if n_nltk is not None:
            st.caption(f"spaCy found {analysis.sentence_count} sentences; NLTK's Punkt tokenizer found {n_nltk}.")

    # ---- tokens + POS ---- #
    with tabs[1]:
        why_box("Word tokenization breaks a sentence into words and punctuation. POS (part-of-speech) "
                "tagging labels each token as noun, verb, adjective... The generator needs this to find "
                "the subject, the verb and the objects of a sentence, and to decide which noun phrases "
                "can be answers.")
        choices = {f"{s.index + 1}. {s.original_text[:90]}": s for s in usable}
        pick = st.selectbox("Choose a sentence", list(choices))
        sentence = choices[pick]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**spaCy** (used by the generator)")
            st.dataframe(pd.DataFrame(sentence.pos_tags, columns=["Token", "POS", "Fine tag"]),
                         hide_index=True, height=330)
        with c2:
            st.markdown("**NLTK** (textbook comparison)")
            with st.spinner("Preparing NLTK data..."):
                view = nltk_view(sentence.original_text)
            if view is None:
                st.info("NLTK data is not installed. Run `python setup_models.py` to enable this view.")
            else:
                st.dataframe(pd.DataFrame(view["pos"], columns=["Token", "Penn tag"]),
                             hide_index=True, height=330)

    # ---- stop words ---- #
    with tabs[2]:
        why_box("Stop-words (the, of, is...) carry little meaning, so we <b>remove</b> them when finding "
                "keywords and measuring similarity. We <b>keep</b> them when writing questions, because a "
                "question like \"What is machine learning?\" needs its function words to be grammatical.")
        sent = st.selectbox("Choose a sentence", list(choices), key="stop_pick")
        info = choices[sent]
        kept = [t.text for t in info.doc if not t.is_stop and not t.is_punct]
        removed = [t.text for t in info.doc if t.is_stop]
        st.markdown(f"**Original:** {esc(info.original_text)}")
        st.markdown(f"**Content words kept:** {esc(' '.join(kept))}")
        st.markdown(f"**Stop-words removed ({len(removed)}):** {esc(', '.join(removed))}")

    # ---- entities ---- #
    with tabs[3]:
        why_box("Named Entity Recognition (NER) finds people, places, dates, organisations and numbers. "
                "They are ideal answer candidates: <b>PERSON</b> becomes a <i>Who</i> question, "
                "<b>DATE</b> a <i>When</i> question and <b>GPE/LOC</b> a <i>Where</i> question.")
        st.markdown(highlight_entities(analysis), unsafe_allow_html=True)
        if analysis.entity_counts:
            rows = [{"Label": k, "Meaning": ENTITY_MEANING.get(k, ""), "Count": v}
                    for k, v in sorted(analysis.entity_counts.items(), key=lambda kv: -kv[1])]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("The small spaCy model sometimes mislabels technical terms. Labels that do not look like "
                   "real names (for example a lower-case concept tagged as a person) are removed automatically.")

    # ---- noun phrases ---- #
    with tabs[4]:
        why_box("Chunking groups words into noun phrases such as \"the theory of relativity\". Noun phrases "
                "are the building blocks of answers and of fill-in-the-blank gaps.")
        sent = st.selectbox("Choose a sentence", list(choices), key="np_pick")
        info = choices[sent]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**spaCy noun chunks**")
            st.write(", ".join(info.noun_phrases) or "none")
        with c2:
            st.markdown("**NLTK RegexpParser chunks**")
            view = nltk_view(info.original_text)
            st.write(", ".join(view["noun_phrases"]) if view else "NLTK data not installed")

    # ---- keywords ---- #
    with tabs[5]:
        why_box("Important keywords tell us what the text is really about. Each noun phrase is scored with "
                "<b>TF-IDF</b> (high when a term is frequent in the document but specific), a bonus for "
                "multi-word terms and named entities, and the number of times it occurs.")
        kw = pd.DataFrame([{"Keyword": k.phrase, "Score": k.score, "Mentions": k.frequency, "Type": k.label}
                           for k in analysis.keywords])
        if kw.empty:
            st.info("No keywords were found.")
        else:
            st.bar_chart(kw.head(15).set_index("Keyword")["Score"], horizontal=True)
            st.dataframe(kw, hide_index=True, height=300,
                         column_config={"Score": st.column_config.ProgressColumn(
                             "Score", min_value=0.0, max_value=1.0, format="%.2f")})

    # ---- importance ---- #
    with tabs[6]:
        why_box("Not every sentence teaches something. Each sentence gets an importance score from keyword "
                "coverage (35%), TF-IDF weight (20%), named entities (12%), definition/cause patterns (15%), "
                "a sweet-spot length (13%) and position (5%). Questions come from the best sentences first.")
        top = sorted(usable, key=lambda s: -s.score)[:12]
        st.dataframe(pd.DataFrame([{"Sentence": s.original_text, "Importance": s.score,
                                    "Keywords found": ", ".join(s.keyword_keys[:4])} for s in top]),
                     hide_index=True, column_config={
                         "Importance": st.column_config.ProgressColumn("Importance", min_value=0.0,
                                                                       max_value=1.0, format="%.2f"),
                         "Sentence": st.column_config.TextColumn(width="large")})


# =========================================================================== #
# Question cards
# =========================================================================== #
def question_card(number: int, q: Question, show_answers: bool, show_marks: bool = True) -> str:
    diff = q.difficulty.lower()
    text = esc(q.question).replace("_______", '<span class="blank">&nbsp;</span>')
    meta = [f"<b>Q{number}</b>", esc(q.qtype), f'<span class="d-{diff}">{esc(q.difficulty)}</span>']
    if show_marks:
        meta.append(f"{q.marks} mark{'s' if q.marks != 1 else ''}")
    out = [f'<div class="q-card {diff}"><div class="q-meta">' + "".join(f"<span>{m}</span>" for m in meta) + "</div>",
           f'<div class="q-text">{text}</div>']
    if q.qtype == QT_MCQ:
        items = []
        for i, option in enumerate(q.options):
            cls = ' class="correct"' if show_answers and i == q.correct_index else ""
            items.append(f'<li{cls}><span class="k">{LETTERS[i]}</span>{esc(option)}</li>')
        out.append('<ul class="q-opts">' + "".join(items) + "</ul>")
    if show_answers:
        if q.qtype == QT_MCQ:
            answer = f"{q.correct_letter}) {esc(q.answer)}"
        else:
            answer = esc(q.answer)
        out.append(f'<div class="q-ans"><b>Answer:</b> <mark>{answer}</mark>'
                   f'<div class="why-text">{esc(q.explanation)}</div></div>')
    out.append("</div>")
    return "".join(out)


def page_questions() -> None:
    questions = st.session_state.get("questions")
    report = st.session_state.get("report")
    if not questions:
        if st.session_state.get("flash_error") is not None:
            show_error(st.session_state["flash_error"])
        st.markdown('<div class="empty"><h3>No questions yet</h3><div class="muted">Load or paste your '
                    'material, choose the options in the sidebar and press <b>Generate questions</b>.'
                    '</div></div>', unsafe_allow_html=True)
        return

    cfg = st.session_state.get("settings", {})
    counts = Counter(q.qtype for q in questions)
    diffs = Counter(q.difficulty for q in questions)
    total_marks = sum(q.marks for q in questions)
    cols = st.columns(4)
    for col, (value, name) in zip(cols, [(len(questions), "Questions"), (total_marks, "Total marks"),
                                         (len(counts), "Question types"),
                                         (" / ".join(f"{diffs.get(d, 0)}" for d in DIFFICULTIES), "Easy / Medium / Hard")]):
        col.markdown(stat_tile(value, name), unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)

    if report is not None:
        for w in report.warnings:
            st.warning(w)

    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        type_filter = st.multiselect("Show types", QUESTION_TYPES, default=[t for t in QUESTION_TYPES if t in counts])
    with c2:
        diff_filter = st.multiselect("Show difficulty", DIFFICULTIES, default=DIFFICULTIES)
    with c3:
        show_answers = st.toggle("Show answers", value=True, key="show_answers")

    numbering = {id(q): n for n, q in enumerate(questions, 1)}
    shown = [q for q in questions if q.qtype in type_filter and q.difficulty in diff_filter]
    if not shown:
        st.info("No questions match the filters.")
    for q in shown:
        st.markdown(question_card(numbering[id(q)], q, show_answers), unsafe_allow_html=True)
        with st.expander("Source and difficulty details", expanded=False):
            st.markdown(f"**Source sentence:** {q.source_sentence}")
            for idx in q.context_indices:
                analysis = st.session_state.get("analysis")
                if analysis is not None and 0 <= idx < len(analysis.sentences):
                    st.markdown(f"**Supporting sentence:** {analysis.sentences[idx].original_text}")
            feats = q.meta.get("difficulty_features", {})
            st.markdown(f"**Difficulty score:** {q.difficulty_score:.2f} → {q.difficulty}  \n"
                        f"**Template:** `{q.subtype}`  \n"
                        + "  \n".join(f"{k.replace('_', ' ')}: {v}" for k, v in feats.items()))

    if report is not None:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        with st.expander("Quality control report", expanded=False):
            st.markdown("Every candidate question passes through validation, difficulty classification and "
                        "duplicate removal before it is shown.")
            cols = st.columns(5)
            for col, (value, name) in zip(cols, [(report.candidates, "Candidates"), (report.rejected, "Rejected"),
                                                 (report.duplicates_removed, "Duplicates removed"),
                                                 (report.produced, "Final questions"), (f"{report.seconds}s", "Time")]):
                col.markdown(stat_tile(value, name), unsafe_allow_html=True)
            if report.rejection_reasons:
                st.markdown("**Why candidates were rejected**")
                df = pd.DataFrame({"Reason": list(report.rejection_reasons), "Count": list(report.rejection_reasons.values())})
                st.dataframe(df, hide_index=True)
            st.markdown("**Questions per type (target → produced)**")
            st.dataframe(pd.DataFrame([{"Type": t, "Target": report.per_type_target.get(t, "-"),
                                        "Produced": report.per_type_produced.get(t, 0)}
                                       for t in QUESTION_TYPES]), hide_index=True)


# =========================================================================== #
# Question paper
# =========================================================================== #
def paper_html(doc, show_answers: bool = False) -> str:
    parts = ['<div class="paper">', f"<h2>{esc(doc.title)}</h2>"]
    if doc.subtitle:
        parts.append(f'<div class="inst">{esc(doc.subtitle)}</div>')
    parts.append('<div class="metagrid">' + "".join(
        f"<div><b>{esc(k)}:</b> {esc(v)}</div>" for k, v in doc.meta) + "</div>")
    if doc.instructions:
        parts.append("<b>General instructions</b><ol style='margin:4px 0 0 18px; padding:0; font-size:0.93rem'>"
                     + "".join(f"<li>{esc(i)}</li>" for i in doc.instructions) + "</ol>")
    for sec in doc.sections:
        marks = f"<span>({sec.marks} marks)</span>" if doc.show_marks else ""
        parts.append(f"<h4><span>{esc(sec.title)}</span>{marks}</h4>")
        if sec.description and not doc.key_only:
            parts.append(f'<div class="note">{esc(sec.description)}</div>')
        for offset, q in enumerate(sec.questions):
            n = sec.start_number + offset
            if doc.key_only:
                parts.append(f'<div class="pq"><div><b>{n}.</b> {esc(q.answer_display)}</div></div>')
                continue
            text = esc(q.question)
            mark = f'<span class="m">[{q.marks}]</span>' if doc.show_marks else ""
            parts.append(f'<div class="pq"><div><b>Q{n}.</b> {text}</div>{mark}</div>')
            if q.qtype == QT_MCQ:
                parts.append('<ol class="opts">' + "".join(
                    f"<li>{LETTERS[i]})&nbsp; {esc(o)}</li>" for i, o in enumerate(q.options)) + "</ol>")
    parts.append("</div>")
    return "".join(parts)


def page_paper() -> None:
    questions = st.session_state.get("questions")
    if not questions:
        st.markdown('<div class="empty"><h3>Generate questions first</h3><div class="muted">The question '
                    'paper is built from the questions you generated. Pick the options in the sidebar and '
                    'press <b>Generate questions</b>.</div></div>', unsafe_allow_html=True)
        return

    cfg = st.session_state.get("settings", {})
    total = sum(q.marks for q in questions)
    st.markdown("#### Paper details")
    c1, c2 = st.columns(2)
    title = c1.text_input("Paper title", value="Practice Test", key="paper_title")
    institute = c2.text_input("Institute / course (optional)", value="", key="paper_institute")
    c3, c4 = st.columns(2)
    subject = c3.text_input("Subject / topic", value="Artificial Intelligence and Machine Learning"
                            if "Artificial Intelligence" in st.session_state.get("input_text", "")[:300] else "",
                            key="paper_subject", placeholder="e.g. Machine Learning")
    duration = c4.number_input("Duration (minutes)", min_value=5, max_value=300,
                               value=suggest_duration(total), step=5, key=f"paper_duration_{total}")
    instr_text = st.text_area("Instructions (one per line)", value="\n".join(DEFAULT_PAPER_INSTRUCTIONS),
                              height=130, key="paper_instructions")

    if st.button("Generate question paper", type="primary"):
        diffs = {q.difficulty for q in questions}
        label = next(iter(diffs)) if len(diffs) == 1 else "Mixed (" + cfg.get("difficulty", "Medium") + " target)"
        instructions = [ln.strip() for ln in instr_text.splitlines() if ln.strip()]
        paper = build_paper(questions, title, subject, institute, int(duration), label, instructions)
        st.session_state["paper"] = paper
        st.session_state["paper_key"] = build_answer_key(paper)

    paper = st.session_state.get("paper")
    if paper is None:
        st.caption("Press the button to create a formatted paper and a separate answer key.")
        return

    st.markdown(f"**{paper.total_questions} questions · {paper.total_marks} marks**")
    tab_paper, tab_key = st.tabs(["Question paper", "Answer key"])
    with tab_paper:
        st.markdown(paper_html(paper), unsafe_allow_html=True)
    with tab_key:
        st.markdown(paper_html(st.session_state["paper_key"]), unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    download_row(paper, "paper", "Paper")
    download_row(st.session_state["paper_key"], "key", "Answer key")


def download_row(doc, key: str, label: str) -> None:
    st.markdown(f"**{label}**")
    cols = st.columns(3)
    stem = safe_filename(doc.title)
    for col, fmt in zip(cols, ("pdf", "docx", "txt")):
        try:
            data = render(doc, fmt)
            col.download_button(f"Download {fmt.upper()}", data=data, file_name=f"{stem}.{fmt}",
                                mime=MIME[fmt], key=f"dl_{key}_{fmt}")
        except Exception as err:   # never let a failed export break the page
            col.error(f"{fmt.upper()} export failed: {err}")


# =========================================================================== #
# Export
# =========================================================================== #
def page_export() -> None:
    questions = st.session_state.get("questions")
    if not questions:
        st.markdown('<div class="empty"><h3>Nothing to export yet</h3><div class="muted">Generate questions '
                    'first, then download them as PDF, DOCX or TXT.</div></div>', unsafe_allow_html=True)
        return
    st.markdown("#### Download the question set")
    c1, c2 = st.columns([2, 1])
    title = c1.text_input("Document title", value="Generated Questions", key="export_title")
    with_answers = c2.toggle("Include answers", value=True, key="export_answers")
    topic = "Artificial Intelligence and Machine Learning" if "Artificial Intelligence" in \
        st.session_state.get("input_text", "")[:300] else "Study material"
    doc = build_question_set(questions, title, topic, with_answers)
    download_row(doc, "set", "Questions" + (" with answers" if with_answers else " only"))
    st.markdown("&nbsp;", unsafe_allow_html=True)
    if st.session_state.get("paper") is not None:
        st.markdown("#### Question paper and answer key")
        download_row(st.session_state["paper"], "p2", "Question paper")
        download_row(st.session_state["paper_key"], "k2", "Answer key")
    else:
        st.caption("Create a question paper on the **Question paper** page to download it here as well.")


# =========================================================================== #
# About
# =========================================================================== #
def page_about() -> None:
    st.markdown("#### How the system works")
    steps = ["Input text / TXT / PDF", "Cleaning", "Sentence tokenization", "POS tagging",
             "Named entities", "Keywords and sentence importance", "Answer candidates",
             "Question generation", "Validation", "Difficulty classification", "Duplicate removal",
             "Final questions", "Export"]
    chips = '<span class="sep">&rarr;</span>'.join(f"<span>{esc(s)}</span>" for s in steps)
    st.markdown(f'<div class="flow">{chips}</div>', unsafe_allow_html=True)

    st.markdown("##### Question generation, with an example")
    st.markdown("""
The generator never invents facts. Every answer is a piece of a sentence from your text.

| Answer candidate found by NLP | Rule used | Example |
|---|---|---|
| Subject that is a person | Replace the subject with **Who** | *Einstein developed relativity.* → **Who** developed relativity? |
| Object noun phrase | Move the auxiliary before the subject (**do-support**) | → **What did** Einstein develop? |
| DATE entity | Remove the date phrase, ask **When** | → **When did** Einstein develop relativity? |
| GPE / LOC entity | Remove the place phrase, ask **Where** | → **Where did** the conference take place? |
| "X is a Y that ..." | Definition → **What is X?** | → What is machine learning? |
| "..., because ..." clause | Ask **Why** about the main clause | → Why does the use of AI raise ethical concerns? |
| "... by doing ..." phrase | Ask **How** | → How is a classifier measured? |
| Keyword or entity | Replace it with a blank | → Einstein developed the theory of ______. |
""")
    st.markdown("##### Difficulty")
    st.markdown("""
Every question gets a score from 0 to 1: **55 %** how much reasoning it needs (recall → understanding → analysis,
like Bloom's taxonomy), **18 %** how complex the source sentence is, **10 %** answer length, **10 %** how rare the
concept is, and **7 %** (MCQ only) how close the wrong options are. Below 0.36 is *Easy*, up to 0.55 *Medium*,
above that *Hard*. The sidebar level selects the questions whose score is closest to it; if there are not enough, the
nearest levels fill the gap and every card shows its real label.
""")
    st.markdown("##### Quality control")
    st.markdown("""
A question is accepted only if it has a valid form, is grammatical (starts with a question word, has a verb, does not
end in a dangling word), contains no unresolved pronoun, uses words that occur in the source sentence, has an answer
that occurs in the text, does not contain its own answer, and (for MCQ) has four distinct options none of which is also
stated in the source sentence. Near-duplicates are removed using word overlap.
""")
    st.markdown("##### Honest limitations")
    st.markdown("""
* The small spaCy model can mislabel entities and parse unusual sentences wrongly; the validator removes most, but
  not all, of the resulting bad questions. Review the questions before using them in a real exam.
* Questions are built with grammar rules, so they are accurate but less varied than questions written by a large
  language model. Because the answers must come from the text, the system cannot ask for opinions or outside knowledge.
* Scanned PDFs (images) have no selectable text and cannot be read without OCR.
""")


# =========================================================================== #
# Main
# =========================================================================== #
def main() -> None:
    try:
        load_nlp()
    except ModelNotFoundError as err:
        model_missing_screen(err)

    st.session_state.setdefault("input_text", "")
    st.session_state.setdefault("nav", PAGE_INPUT)

    cfg = render_sidebar()
    render_hero()
    if cfg["clicked"]:
        handle_generate(cfg)

    try:
        page = st.segmented_control("Section", PAGES, key="nav", label_visibility="collapsed")
    except AttributeError:      # very old Streamlit versions
        page = st.radio("Section", PAGES, key="nav", horizontal=True, label_visibility="collapsed")
    page = page or PAGE_INPUT
    st.markdown("&nbsp;", unsafe_allow_html=True)

    {PAGE_INPUT: page_input, PAGE_NLP: page_nlp, PAGE_QUESTIONS: page_questions,
     PAGE_PAPER: page_paper, PAGE_EXPORT: page_export, PAGE_ABOUT: page_about}[page]()


main()
