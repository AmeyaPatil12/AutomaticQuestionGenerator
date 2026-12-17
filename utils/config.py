"""
Central configuration for the Automatic Question Generation System.

Every tunable number, label and word-list lives here so that you can change the
behaviour of the project without touching the NLP code.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SAMPLE_TEXT_PATH = DATA_DIR / "sample_ai_ml.txt"

# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
APP_TITLE = "Automatic Question Generation System using NLP"
APP_SHORT_TITLE = "Question Generator"
SPACY_MODEL = "en_core_web_sm"

# --------------------------------------------------------------------------- #
# Input limits
# --------------------------------------------------------------------------- #
MIN_WORDS = 40            # shorter text cannot give meaningful questions
MIN_USABLE_SENTENCES = 3  # sentences that pass the "usable" filter
MAX_CHARS = 150_000       # very long text is truncated (with a warning)
MAX_FILE_MB = 10
MAX_QUESTIONS = 50
DEFAULT_COUNTS = [5, 10, 15, 20]

# --------------------------------------------------------------------------- #
# Question types and difficulty labels
# --------------------------------------------------------------------------- #
QT_WH = "WH Question"
QT_MCQ = "MCQ"
QT_FIB = "Fill in the Blank"
QT_TF = "True / False"
QT_SA = "Short Answer"

QUESTION_TYPES = [QT_WH, QT_MCQ, QT_FIB, QT_TF, QT_SA]
MIXED = "All Types (Mixed)"
WH_WORDS = ["What", "Who", "When", "Where", "Why", "How"]

EASY, MEDIUM, HARD = "Easy", "Medium", "Hard"
DIFFICULTIES = [EASY, MEDIUM, HARD]

# How many questions of each type a "Mixed" request receives (relative weights).
MIXED_WEIGHTS = {QT_WH: 0.28, QT_MCQ: 0.26, QT_FIB: 0.20, QT_TF: 0.14, QT_SA: 0.12}

# --------------------------------------------------------------------------- #
# Difficulty model
# --------------------------------------------------------------------------- #
# A question's difficulty score is a number between 0 and 1.
DIFFICULTY_THRESHOLDS = (0.36, 0.55)           # < 0.36 Easy, < 0.55 Medium, else Hard
DIFFICULTY_CENTER = {EASY: 0.24, MEDIUM: 0.45, HARD: 0.66}

# --------------------------------------------------------------------------- #
# Marks used for the question paper
# --------------------------------------------------------------------------- #
MARKS = {
    QT_MCQ: {EASY: 1, MEDIUM: 1, HARD: 2},
    QT_FIB: {EASY: 1, MEDIUM: 1, HARD: 2},
    QT_TF: {EASY: 1, MEDIUM: 1, HARD: 2},
    QT_WH: {EASY: 2, MEDIUM: 3, HARD: 4},
    QT_SA: {EASY: 3, MEDIUM: 4, HARD: 5},
}

# Order and titles of the sections inside a question paper.
PAPER_SECTIONS = [
    (QT_MCQ, "Multiple Choice Questions", "Choose the single best option."),
    (QT_FIB, "Fill in the Blanks", "Write the missing word or phrase."),
    (QT_TF, "True or False", "State whether each statement is True or False."),
    (QT_WH, "Short Questions (WH)", "Answer in one or two sentences."),
    (QT_SA, "Short Answer Questions", "Answer in 3 to 5 sentences."),
]

DEFAULT_PAPER_INSTRUCTIONS = [
    "All questions are compulsory.",
    "Read every question carefully before answering.",
    "The marks for each question are shown in square brackets on the right.",
    "Answer all questions using only the study material provided.",
    "Write neatly and use the space provided.",
]

# --------------------------------------------------------------------------- #
# Validation thresholds
# --------------------------------------------------------------------------- #
MIN_QUESTION_WORDS = 4
MAX_QUESTION_WORDS = 38
MIN_SUPPORT_COVERAGE = 0.80       # share of question content words found in the source
MIN_ANSWER_COVERAGE = 0.85        # share of answer content words found in the source
DUPLICATE_SIMILARITY = 0.72       # lemma-overlap above which two questions are "the same"
MAX_PER_SENTENCE = 3              # at most this many questions from one sentence

# --------------------------------------------------------------------------- #
# Word lists used by the rules (kept here so they are easy to extend)
# --------------------------------------------------------------------------- #
ENTITY_LABELS_FOR_KEYWORDS = {
    "PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART",
    "NORP", "LAW", "FAC", "LANGUAGE",
}

GENERIC_NOUNS = {
    "thing", "way", "lot", "kind", "type", "number", "example", "part", "form",
    "time", "result", "fact", "case", "area", "side", "people", "one", "end",
    "bit", "something", "anything", "everything", "name", "set", "level",
    "point", "order", "term", "word", "text", "sentence", "section",
}

DISCOURSE_ADVERBS = {
    "however", "therefore", "thus", "moreover", "furthermore", "also",
    "additionally", "consequently", "finally", "meanwhile", "instead",
    "similarly", "then", "hence", "besides", "nevertheless", "overall",
    "indeed", "today", "currently", "nowadays", "often", "usually",
    "generally", "typically", "recently", "increasingly", "first", "second",
}

CONCLUSION_MARKERS = ("therefore", "thus", "consequently", "hence", "as a result")

PERSON_NOUNS = {
    "scientist", "researcher", "doctor", "engineer", "developer", "teacher",
    "student", "mathematician", "physicist", "philosopher", "pioneer",
    "inventor", "author", "scholar", "professor", "programmer", "analyst",
    "physician", "surgeon", "founder", "chemist", "biologist", "economist",
    "nurse", "lawyer", "psychologist", "statistician", "designer", "architect",
}

USE_VERBS = {"use", "employ", "apply", "utilize", "utilise", "adopt"}
LIST_NOUNS = {
    "type", "kind", "category", "branch", "form", "component", "stage",
    "step", "phase", "layer", "method", "technique", "approach", "model",
}
BENEFIT_WORDS = {"benefit", "advantage", "improve", "improvement", "efficient", "accuracy"}
CHALLENGE_WORDS = {
    "challenge", "risk", "limitation", "drawback", "concern", "issue",
    "problem", "disadvantage", "bias", "ethical", "privacy", "threat",
}

# Words that questions may contain even though they are not in the source text.
TEMPLATE_WORDS = {
    "what", "who", "whom", "whose", "when", "where", "why", "how", "which",
    "do", "does", "did", "is", "are", "was", "were", "be", "been", "can",
    "could", "will", "would", "should", "may", "might", "must", "have", "has",
    "had", "explain", "describe", "define", "discuss", "state", "name",
    "list", "mean", "meant", "purpose", "role", "relationship", "between",
    "concept", "following", "correctly", "complete", "completes", "statement",
    "choose", "word", "phrase", "true", "false", "text", "according",
    "fill", "blank", "area", "context", "use", "base", "term", "kind", "type",
    "reason", "effect", "consequence", "challenge", "benefit", "risk",
    "advantage", "associate", "compare", "difference", "similarity", "best",
    "option", "select", "answer", "refer", "responsible", "important",
    "main", "key", "passage", "according",
}
