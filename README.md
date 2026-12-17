# Automatic Question Generation System using NLP

A complete, working academic project. It reads educational content (pasted text, a TXT file or a PDF),
analyses it with NLP, and generates **WH questions, MCQs, fill-in-the-blanks, true/false and short-answer
questions** with answers and explanations, at **Easy / Medium / Hard** level. It can also build a formatted
**question paper with a separate answer key** and export everything to **PDF, DOCX and TXT**.

* 100 % local: **no paid API, no API key, no internet** after the one-time setup.
* Every answer is a piece of a sentence from your text, so nothing is invented.
* Built with Python, Streamlit, spaCy, NLTK, scikit-learn, pypdf, python-docx and ReportLab.

---

## 1. Project structure

```
automatic-question-generator/
├── app.py                      Streamlit web application (all pages)
├── demo_cli.py                 Command-line demo (test without the browser)
├── setup_models.py             One-time download of spaCy + NLTK models
├── setup_windows.bat           Double-click: creates venv, installs everything
├── run_app.bat                 Double-click: starts the app
├── requirements.txt
├── README.md
├── .streamlit/config.toml      Theme and upload limit
├── data/
│   ├── sample_ai_ml.txt        Demo text: Artificial Intelligence and Machine Learning
│   └── sample_expected_output.md   Real generated questions for the demo text
├── models/                     (empty; models are installed by setup_models.py)
├── modules/
│   ├── text_extractor.py       TXT / PDF reading
│   ├── preprocessing.py        Cleaning, tokenization, POS, NER, chunking, pronouns, NLTK view
│   ├── keyword_extractor.py    TF-IDF keywords + sentence importance
│   ├── linguistics.py          Dependency-parse helpers that build question text
│   ├── question_generator.py   Answer candidates + all five question types
│   ├── distractors.py          Wrong options for MCQs (taken from the text)
│   ├── question_validator.py   Quality control + duplicate detection
│   ├── difficulty_classifier.py  Easy / Medium / Hard scoring
│   ├── pipeline.py             Orchestrates and selects the final questions
│   ├── paper_builder.py        Question paper + answer key structure
│   ├── export.py               TXT / DOCX / PDF writers
│   └── models.py               Shared dataclasses
├── utils/
│   ├── config.py               All settings and word lists
│   ├── helpers.py              Small helper functions
│   ├── exceptions.py           User-friendly error classes
│   └── styles.py               CSS of the interface
└── tests/test_pipeline.py      28 automated tests
```

---

## 2. Installation on Windows + VS Code (for beginners)

### Step 0 - Install the tools (once)

1. **Python 3.11 or 3.12** from <https://www.python.org/downloads/>.
   During installation **tick "Add python.exe to PATH"**. (Avoid very new Python versions such as 3.14: some
   NLP packages are not available for them yet.)
2. **Visual Studio Code** from <https://code.visualstudio.com/>.
3. In VS Code open the Extensions panel (`Ctrl+Shift+X`) and install **Python** (by Microsoft).

### Step 1 - Get the project folder

*Option A (easiest):* unzip `automatic-question-generator.zip` somewhere simple, for example
`C:\Projects\automatic-question-generator`.

*Option B (type it yourself):* create the folder, then create every file listed in section 1 and paste the code
into it. In VS Code: **File → Open Folder**, choose the folder, then use the "New File" icon in the Explorer panel
(right-click a folder to add `modules`, `utils`, `data`, `tests`, `.streamlit`). The files `modules/__init__.py`,
`utils/__init__.py` and `tests/__init__.py` can be empty.

### Step 2 - Open the folder in VS Code

**File → Open Folder → select `automatic-question-generator`.** The Explorer panel on the left must show
`app.py`, `modules`, `utils` and so on directly.

### Step 3 - Install everything (one double-click)

In Windows Explorer open the project folder and **double-click `setup_windows.bat`**. It will

1. create a virtual environment (`venv` folder),
2. install all packages from `requirements.txt` (a few minutes),
3. download the spaCy English model and the NLTK data.

Wait until it says **"Setup complete!"**.

<details>
<summary>Prefer typing the commands yourself? (VS Code terminal)</summary>

Open the terminal in VS Code: **Terminal → New Terminal**, make sure it says `Command Prompt` or `PowerShell`, then:

```
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_models.py
```

If PowerShell refuses to run `activate` ("running scripts is disabled"), either switch the terminal to
**Command Prompt** (the drop-down next to the `+` icon) or run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.
The prompt shows `(venv)` when the environment is active.
</details>

In VS Code press `Ctrl+Shift+P`, type **Python: Select Interpreter** and choose the one inside `venv`.

### Step 4 - Check the installation (optional but recommended)

In the VS Code terminal (with `(venv)` active):

```
python demo_cli.py
```

You should see about ten generated questions. If you do, the NLP pipeline works.

### Step 5 - Start the web application

Double-click **`run_app.bat`**, or in the terminal type:

```
streamlit run app.py
```

Your browser opens automatically. If it does not, open **<http://localhost:8501>**.
Stop the app with `Ctrl+C` in the terminal (or by closing the black window).

---

## 3. Using the application

1. **Provide content** - paste text, or upload a `.txt` / `.pdf` in the sidebar, or press **Load sample text**.
   Extracted text appears in the text box (you can edit it). Word and sentence counts are shown.
2. **Choose options in the sidebar** - question type (or mixed), WH words, difficulty, number of questions
   (5 / 10 / 15 / 20 / custom).
3. Press **Generate questions**. The app jumps to the **Questions** section.
4. **Questions** - cards with type, difficulty and marks; MCQ options; answers with explanation; the source
   sentence; a *Show answers* switch; filters; and a **Quality control report** (candidates, rejected, duplicates).
5. **NLP analysis** - see every pipeline step with a "Why this technique?" explanation.
6. **Question paper** - enter title, subject, duration and instructions, press **Generate question paper**. You get
   a formatted paper and a separate **answer key**, each downloadable as PDF, DOCX and TXT.
7. **Export** - download the question set (with or without answers) as PDF, DOCX or TXT.

---

## 4. How it works

```
Input text / TXT / PDF
        ↓  text_extractor.py      pypdf, encoding detection, size and type checks
   Cleaning                       fix PDF line breaks, remove [1], URLs, page numbers
        ↓  preprocessing.py
Sentence tokenization             spaCy parser (+ NLTK Punkt for comparison)
POS tagging                       spaCy (+ NLTK perceptron tagger for comparison)
Named Entity Recognition          spaCy NER, with unreliable labels filtered out
Chunking / noun phrases           spaCy noun chunks (+ NLTK RegexpParser)
        ↓  keyword_extractor.py
Keywords + sentence importance    TF-IDF, entity/definition/cause patterns
        ↓  question_generator.py
Answer candidates                 PERSON / DATE / GPE / subject / object / definition / clause
Question generation               dependency-parse rules (see below)
        ↓  question_validator.py
Validation                        grammar, grounding, answer support, MCQ rules
        ↓  difficulty_classifier.py
Difficulty classification         weighted linguistic score → Easy / Medium / Hard
        ↓  pipeline.py
Duplicate removal + selection     similarity, fact and per-sentence limits
        ↓  paper_builder.py / export.py
Question paper, PDF / DOCX / TXT
```

### 4.1 Why each NLP technique is used

| Technique | Why it is needed |
|---|---|
| Cleaning | PDFs contain broken lines, hyphenated words and page numbers that confuse every later step. |
| Sentence tokenization | Questions are generated one sentence at a time. |
| Word tokenization | Splits a sentence into words/punctuation, the unit of all later analysis. |
| POS tagging | Tells nouns from verbs; needed to find subject, verb, objects and noun phrases. |
| Dependency parsing | Gives *who did what to whom, when, where, why*: the basis of every WH question. |
| Named Entity Recognition | PERSON → Who, DATE → When, GPE/LOC → Where. Great answer candidates. |
| Chunking (noun phrases) | Answers and blanks are noun phrases such as "the theory of relativity". |
| Stop-word handling | Removed for keywords/similarity, **kept** in questions (they make grammar work). |
| TF-IDF keywords | Picks concepts that characterise the text instead of random words. |
| Sentence importance | Questions come from sentences that teach something. |
| Light pronoun resolution | "It occurs when…" becomes "Overfitting occurs when…", so the question is self-contained. |

### 4.2 Question generation logic

The sample sentence is *"Albert Einstein developed the theory of relativity in the early twentieth century."*

| Answer candidate | Transformation | Question → Answer |
|---|---|---|
| PERSON subject | replace subject with **Who** | Who developed the theory of relativity in the early twentieth century? → Albert Einstein |
| Object noun phrase | auxiliary before subject (**do-support**: *developed* → *did … develop*) | What did Albert Einstein develop in the early twentieth century? → The theory of relativity |
| DATE entity | drop the date phrase, ask **When** | When did Albert Einstein develop the theory of relativity? → In the early twentieth century |
| GPE / LOC entity | drop the place phrase, ask **Where** | Where did … ? |
| "X is a Y that …" | definition | What is Machine Learning? |
| "…, because …" | **Why** about the main clause | Why does the use of AI in healthcare raise ethical concerns? |
| "… by doing …" | **How** | How is the performance of a classification model measured? |
| "Therefore, …" | **Why**, answer = previous sentence | Why must developers test AI systems? |
| keyword / entity / number | replace by a blank | Fill in the blank |
| true sentence | keep it (True) or change an entity, concept, number, antonym or negate the verb (False) | True / False |
| definition or key concepts | Define / Explain / Discuss the relationship between A and B | Short answer |

**MCQ distractors** come only from the text: other people for a person, other dates for a date, other key
concepts of the same kind and grammatical number for a concept, the definitions of other concepts for a
definition. Easy questions use topically distant distractors, Hard questions use the closest ones (TF-IDF
cosine similarity). Nearby numbers/years are generated only when the text has too few.

### 4.3 Difficulty

```
score = 0.55·reasoning level + 0.18·sentence complexity + 0.10·answer length
      + 0.10·concept rarity  + 0.07·option closeness (MCQ)
Easy < 0.36 ≤ Medium < 0.55 ≤ Hard
```

*Reasoning level* follows Bloom's taxonomy: recall (definition, who, when, where) is low, understanding
(what, how, purpose) is in the middle, analysis (why, relationship) is high. The sidebar difficulty picks the
questions whose score is closest to it. If the text does not have enough questions of that level, the nearest levels
fill the gap, **each card shows its real label**, and the app tells you how many matched exactly.

### 4.4 Quality control (validation)

A question is rejected unless it passes all checks:

1. sensible length, capital letter, balanced quotes/brackets, no repeated words or stray punctuation;
2. WH questions start with a question word/auxiliary, contain a verb and do not end with a dangling word;
3. no unresolved pronouns (*it, they, this, these…*);
4. at least 80 % of its content words occur in the source sentence;
5. the answer occurs in the source text;
6. the question does not contain its own answer;
7. type rules: one blank for fill-in-the-blank; four unique options with one correct option for MCQ, and no
   distractor that is also stated in the source sentence; a False statement must differ from the source and must not
   be (nearly) stated by another sentence.

Duplicates are removed by exact match, word-overlap (Jaccard ≥ 0.72), "same fact in the same sentence" and a limit
of three questions per sentence. The report shows candidates, rejections (with reasons) and duplicates removed.

### 4.5 Is a transformer needed? (honest answer)

This project deliberately uses **rules + dependency parsing + statistics**, not a generative transformer:

* a generative model (e.g. T5/GPT) can *hallucinate*, which breaks the requirement that answers come only from the
  text; rules guarantee grounding;
* it runs on any laptop in about a second, with no GPU and no downloads of hundreds of MB;
* every step can be explained in a viva.

If you want to extend it: add a module `models/transformer_qg.py` that loads a free Hugging Face model such as
`valhalla/t5-small-qg-hl` (answer-aware question generation) and use it to *paraphrase* or *add* candidates, keeping
the same validator so that ungrounded questions are still rejected. The architecture (candidate → validate →
classify → select) is built for exactly this.

---

## 5. Demonstration

* Demo text: `data/sample_ai_ml.txt` (about 485 words on Artificial Intelligence and Machine Learning).
* Press **Load sample text** in the sidebar, then **Generate questions**.
* Real generated sets (identical on your computer because the default random seed is 42) are in
  `data/sample_expected_output.md`. A few examples:

| Type / level | Question | Answer |
|---|---|---|
| WH / Easy | By whom was the term "artificial intelligence" coined in 1956 at the Dartmouth Conference? | John McCarthy |
| WH / Easy | What is Machine Learning? | A subset of Artificial Intelligence that enables computers to learn from data without being explicitly programmed |
| WH / Hard | Why does the use of AI in healthcare raise ethical concerns? | Because algorithms can inherit bias from the data used to train them |
| WH / Hard | How is the performance of a classification model measured? | By using metrics such as accuracy, precision, and recall |
| MCQ / Medium | What released ChatGPT in November 2022? (A OpenAI, B AlphaGo, C AlexNet, D NLP) | A) OpenAI |
| Fill in the blank | Deep learning models achieved major breakthroughs in image recognition after _______ … | 2012 |
| True/False | Deep learning models achieved *minor* breakthroughs in image recognition after 2012 … | False |
| Short answer / Hard | Discuss the relationship between artificial intelligence and machine learning. | the two defining sentences |

Suggested 5-minute demo: (1) paste text → counts; (2) NLP analysis tab → entities and keywords; (3) generate 10
mixed Medium questions; (4) switch to Hard and compare; (5) quality control report; (6) create a question paper,
show the answer key; (7) download the PDF.

---

## 6. Error handling

| Situation | What the user sees |
|---|---|
| Empty input | "No text to work with" + what to do |
| Text under 40 words | "The text is too short" |
| Only headings/fragments | "No meaningful sentences were found" |
| Invalid / damaged / scanned / protected PDF | "The PDF could not be read" + suggestion to paste the text |
| `.docx`, `.png`, … uploaded | "Unsupported file type" |
| File larger than 10 MB | "The file is too large" |
| spaCy model missing | Setup screen with a **Download the language model now** button |
| More than 50 questions | "Too many questions requested" |
| Fewer good questions than requested | Warning: only N could be generated |
| Duplicates | Removed automatically; count shown in the QC report |
| Unexpected bug | Friendly message + expandable technical details |

---

## 7. Troubleshooting

| Problem | Solution |
|---|---|
| `'python' is not recognized` | Reinstall Python and tick **Add python.exe to PATH**, or use `py` instead of `python`. |
| `streamlit is not recognized` | The virtual environment is not active. Run `venv\Scripts\activate`, or use `run_app.bat`. |
| PowerShell: "running scripts is disabled" | Use Command Prompt, or `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. |
| `Can't find model 'en_core_web_sm'` | `python -m spacy download en_core_web_sm` (or the button in the app). |
| `pip install` fails on spaCy / numpy | Use Python 3.11 or 3.12; upgrade pip: `python -m pip install --upgrade pip`. |
| NLTK view says "data not installed" | `python setup_models.py` (needs internet once). The rest of the app works without it. |
| Browser does not open | Open <http://localhost:8501> manually. |
| "Port 8501 is already in use" | `streamlit run app.py --server.port 8502` and open that address. |
| PDF gives "No selectable text" | The PDF is a scan. Copy the text manually or use an OCR tool first. |
| Fewer questions than requested | The text is short. Add more content, or select "All types (Mixed)". |
| Everything is slow the first time | spaCy loads its model once (a few seconds); later runs are fast. |
| Import error `No module named 'modules'` | Run the commands from inside the project folder (where `app.py` is). |

Run the automated tests with `python -m pytest -q` (28 tests).

---

## 8. Possible viva questions

* **Why not just call ChatGPT?** The goal is a genuine NLP system: explainable, free, offline, and guaranteed to
  stay grounded in the source text (see 4.5).
* **How do you make sure answers are in the text?** The answer is cut from the sentence itself, then the validator
  re-checks that it occurs in the text and that the question uses only words from the source sentence.
* **How are MCQ distractors chosen?** From other entities/concepts of the same type in the text; closeness depends
  on difficulty (TF-IDF cosine similarity).
* **How do you define difficulty?** Weighted linguistic score (4.3) inspired by Bloom's taxonomy.
* **What is the role of dependency parsing?** It identifies subject, object and adverbials, which decides the WH
  word and the sentence transformation.
* **What are the limitations?** Small spaCy model (some wrong entities/parses), rule-based variety, no OCR, English
  only. Review the questions before using them in a real exam.
* **Future work:** transformer paraphrasing (4.5), OCR for scanned PDFs, multilingual models, learning the
  difficulty weights from labelled questions, coreference resolution.

---

## 9. Technologies and references

spaCy (tokenization, tagging, dependency parsing, NER) · NLTK (Punkt, perceptron tagger, RegexpParser, stop-words) ·
scikit-learn (TF-IDF, cosine similarity) · pypdf · python-docx · ReportLab · Streamlit.
Bloom, B. S. (1956) *Taxonomy of Educational Objectives*; Heilman & Smith (2010) *Good Question! Statistical
Ranking for Question Generation* (rule-based question generation + ranking); Salton & Buckley (1988) *Term-weighting
approaches in automatic text retrieval* (TF-IDF).
