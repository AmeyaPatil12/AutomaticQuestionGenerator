"""
Command-line demo: generates questions from the sample text and prints them.

Use it to check that your installation works *before* starting the web app:

    python demo_cli.py
    python demo_cli.py --type MCQ --difficulty Hard --count 10
    python demo_cli.py --file my_notes.txt

Run  python demo_cli.py --help  for all options.
"""

import argparse
import sys

from modules.pipeline import run_generation
from modules.preprocessing import analyze_text
from modules.text_extractor import extract_text
from utils.config import (
    DIFFICULTIES, MIXED, QT_FIB, QT_MCQ, QT_SA, QT_TF, QT_WH, SAMPLE_TEXT_PATH,
)
from utils.exceptions import QGError

TYPE_CHOICES = {"mixed": MIXED, "wh": QT_WH, "mcq": QT_MCQ, "fib": QT_FIB, "tf": QT_TF, "sa": QT_SA}


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatic Question Generation - command-line demo")
    parser.add_argument("--file", help="TXT or PDF file (default: the built-in sample text)")
    parser.add_argument("--type", default="mixed", choices=sorted(TYPE_CHOICES), help="question type")
    parser.add_argument("--difficulty", default="Medium", choices=DIFFICULTIES)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        if args.file:
            with open(args.file, "rb") as handle:
                text, warnings = extract_text(args.file, handle.read())
        else:
            text, warnings = SAMPLE_TEXT_PATH.read_text(encoding="utf-8"), []
        for w in warnings:
            print("Warning:", w)

        analysis = analyze_text(text, progress=lambda m: print(f"  - {m}"))
        print(f"\nWords: {analysis.word_count} | Sentences: {analysis.sentence_count} "
              f"| Usable: {len(analysis.usable_sentences)} | Keywords: {len(analysis.keywords)}\n")
        questions, report = run_generation(analysis, TYPE_CHOICES[args.type], args.difficulty,
                                           args.count, seed=args.seed)
    except QGError as err:
        print(f"\nERROR: {err.user_message}\n{err.hint}")
        return 1

    for n, q in enumerate(questions, 1):
        print(f"Q{n}. [{q.qtype} | {q.difficulty} | {q.marks} mark(s)] {q.question}")
        for i, option in enumerate(q.options):
            print(f"     {'ABCD'[i]}) {option}")
        print(f"     Answer: {q.answer_display}")
        if q.explanation:
            print(f"     Explanation: {q.explanation}")
        print()
    print(f"Candidates: {report.candidates} | rejected: {report.rejected} | "
          f"duplicates removed: {report.duplicates_removed} | final: {report.produced} "
          f"| time: {report.seconds}s")
    for w in report.warnings:
        print("Note:", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
