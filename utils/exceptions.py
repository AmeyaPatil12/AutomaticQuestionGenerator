"""
Custom exceptions.

Every exception carries a short, user-friendly message (`user_message`) and an
optional hint on how to fix the problem. The Streamlit UI catches `QGError`
and shows these messages instead of a scary Python traceback.
"""


class QGError(Exception):
    """Base class for all expected, user-facing errors."""

    title = "Something went wrong"
    hint = ""

    def __init__(self, message: str = "", hint: str = ""):
        super().__init__(message or self.title)
        self.user_message = message or self.title
        if hint:
            self.hint = hint


class EmptyInputError(QGError):
    title = "No text to work with"
    hint = "Paste some text, upload a TXT/PDF file, or load the sample text."


class TextTooShortError(QGError):
    title = "The text is too short"
    hint = "Add a few more paragraphs of educational content (at least 40 words)."


class NoMeaningfulSentencesError(QGError):
    title = "No meaningful sentences were found"
    hint = (
        "The text should contain complete sentences (subject + verb). "
        "Lists, headings and tables alone cannot be turned into questions."
    )


class UnsupportedFileError(QGError):
    title = "Unsupported file type"
    hint = "Please upload a .txt or .pdf file."


class PDFExtractionError(QGError):
    title = "The PDF could not be read"
    hint = (
        "The file may be corrupted, password-protected, or a scanned image. "
        "Try copying the text out of the PDF and pasting it instead."
    )


class FileTooLargeError(QGError):
    title = "The file is too large"


class ModelNotFoundError(QGError):
    title = "The spaCy language model is not installed"
    hint = "Run:  python -m spacy download en_core_web_sm"


class TooManyQuestionsError(QGError):
    title = "Too many questions requested"


class NoQuestionsGeneratedError(QGError):
    title = "No valid questions could be generated"
    hint = (
        "Try a different question type or difficulty, or provide a longer, "
        "more detailed text."
    )
