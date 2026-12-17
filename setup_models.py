"""
One-time setup: downloads the NLP resources the project needs.

    python setup_models.py

1. spaCy English model (en_core_web_sm, ~12 MB)  - tokenizer, POS tagger, parser, NER
2. NLTK data (punkt tokenizer, POS tagger, stop-words)  - textbook comparison view

You need an internet connection only for this step.
"""

import subprocess
import sys

from utils.config import SPACY_MODEL


def setup_spacy() -> bool:
    try:
        import spacy
        spacy.load(SPACY_MODEL)
        print(f"[OK] spaCy model '{SPACY_MODEL}' is already installed.")
        return True
    except Exception:
        pass
    print(f"Downloading spaCy model '{SPACY_MODEL}' ...")
    result = subprocess.run([sys.executable, "-m", "spacy", "download", SPACY_MODEL])
    if result.returncode != 0:
        print(f"[FAILED] Could not download the spaCy model. Check your internet connection and run:\n"
              f"    python -m spacy download {SPACY_MODEL}")
        return False
    print("[OK] spaCy model installed.")
    return True


def setup_nltk() -> bool:
    from modules.preprocessing import ensure_nltk
    print("Checking NLTK data ...")
    state = ensure_nltk(download=True)
    ok = all(state.values())
    for name, available in state.items():
        print(f"  {'[OK]' if available else '[MISSING]'} {name}")
    if not ok:
        print("Some NLTK data is missing. The app still works; only the NLTK comparison view is limited.")
    return ok


if __name__ == "__main__":
    spacy_ok = setup_spacy()
    nltk_ok = setup_nltk()
    print("\nSetup finished." if spacy_ok else "\nSetup incomplete: fix the spaCy step above.")
    print("Next: run  streamlit run app.py   (or double-click run_app.bat on Windows)")
    sys.exit(0 if spacy_ok else 1)
