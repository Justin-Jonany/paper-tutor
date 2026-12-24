# paper-tutor

A reader for research papers that runs on your Mac: the PDF on one side, a chat on the other. A small language model on the machine answers questions about the paper. Code then marks which passage each sentence matches, so you can click through to the page and check it.

The aim is help with reading one paper closely without sending it, or your questions about it, to a service. It has to work on any paper, so nothing in it is tuned to a subject.

![The app: library, the paper with a cited sentence marked, and the chat](docs/screenshot.png)

*A real answer from the 9B on an 82-page paper. Clicking "p. 29" jumped to the page and marked the sentence.*

**What stays on the Mac:** the PDFs, the parsed text, chats, highlights, notes and the models. Everything is stored under `data/`, and questions are answered locally.

**What leaves it:**

- **To Claude, only when you press "Prepare with Claude":** that paper (a rebuilt copy of its pages, and its parsed text), through your own Claude Code login. Never chats, notes or highlights. Claude Code itself attaches the account email, date, folder path and OS. A queued job resumes after a restart without a second press; Cancel removes it.
- **arXiv:** "Add from arXiv" downloads the PDF you name.
- **The eval tools** (development only) send paper text, questions and answers to Claude.

## How it works

```mermaid
flowchart LR
    PDF --> P[Parser] --> L[(Library)]
    L -.->|optional button| PR[Prepare:<br/>Claude or local] -.-> L
    L --> F{Paper fits?}
    F -->|yes| W[Prompt holds<br/>the whole paper]
    F -->|no| N[Prompt holds<br/>an overview, 'lean']
    W --> Q[Your question]
    N --> Q
    Q --> S[Automatic search] --> M[Local model] <-->|tools| T[search, read section,<br/>get table, view figure]
    M --> A[Answer] --> C[Code adds citations<br/>and checks numbers] -->|click| PG[Page, passage marked]
```

**Adding a paper**

1. Drop in PDFs or arXiv ids. A rule-based parser cuts each one into blocks (paragraphs, headings, tables, captions, figures), each with its page and position.
2. In the background, while the 9B is loaded, it reads each table from a picture of it and replaces the parsed version if the reading passes the checks.
3. Optionally, press Prepare to get a "pack": a summary, short section descriptions and figure descriptions. Claude's pack also has notes, key terms, likely questions and corrected tables.
4. When you open the paper, the model reads its prompt in the background, so the first question does not wait.

**Asking a question**

1. The **prompt** (what the model is given before your question) is either the whole paper or, if that does not fit, the overview.
2. The app searches the paper and attaches the best passages to your question.
3. The model writes its answer and can call **tools** (functions the app runs for it) to look further.
4. When the answer ends, code adds page buttons and underlines numbers it cannot find in what the model was given.

You can also quote selected text into a question, drag a box around a region (the 9B gets it as a picture), highlight, edit or regenerate a question as a new branch, and export a chat to Markdown.

## Techniques

Token: the unit a model reads, about three quarters of a word. 9B and 27B: the two local models, named by their size in billions of parameters. The 9B is fast and the default; the 27B is slower.

| Technique | What it does, and why |
|---|---|
| Rule-based PDF parsing (PyMuPDF) | Turns page layout into ordered blocks. Fast, needs no model, and every block keeps its place on the page. |
| Whole, lean or auto prompt | `whole` loads the paper; `lean` loads an overview of at most 6,000 tokens; `auto` (default) uses whole unless something would be cut. On the three dev papers the overview was 2,645 to 5,024 tokens, against 8,528 to 26,070 for the whole paper. |
| Word search plus meaning search (lean) | Ranks passages by shared words (BM25) and by similarity of meaning (a small embedding model), then merges the two by rank. In a search-only test on the long dev paper, a right passage was in the first 8 for 11 of 14 questions, against 7 with words alone. |
| Notes that point to passages (lean) | A pack's notes and questions can be matched by the search, but what comes back is the paper passage they refer to. |
| Tools | Search, read a section, get a table, and in lean mode view a figure, so the model can fetch what is not in front of it. |
| Tables read from pictures | The 9B's vision input transcribes each table. Its numbers are checked against the PDF's own text, and their positions against the columns. On 15 papers not used to build it, 88 of 134 tables were replaced, 23 already agreed and 23 kept the parser's text; 62 replacements checked by eye had no wrong number, but 3 had worse labels. |
| Saved paper state and warm-up | The model's processed form of a prompt is saved to disk. After a restart or model switch the first word took 0.4 s (9B) and 0.7 to 1.8 s (27B) instead of 28 s to 2 minutes. Files are 1 to 2.4 GB for a long paper, capped at 20 GB in total. |
| Draft model (27B) | A small helper guesses the next words and the 27B checks them: 19.6 instead of 14.3 tokens a second in one measurement. |
| Citations added by code | The model is not asked to cite; asking cost the 9B right answers. Code picks the passage that shares a sentence's numbers or rarest words. |

A page button means "this passage fits this sentence best", not "the model used it" or "this is proven". Of 30 marks checked in the browser, 20 were right, 6 partly right and 4 pointed at another statement on the same topic. A wrong number that happens to be printed elsewhere in the paper is not underlined.

## Preparing a paper: Claude or offline

Both are optional; you can chat without either.

| | With Claude | Offline (9B on the Mac) |
|---|---|---|
| One 82-page paper | 71 s | about 6 minutes |
| Four other papers (15 to 47 pages), one at a time | 72 to 102 s each | not run |
| Three papers (22, 5 and 82 pages) | not timed as one set | 10 minutes, 13 with their tables |
| Where the paper goes | Anthropic | stays on the Mac |
| Writes | summary, sections, figures, notes, terms, questions, tables | summary, sections, figures |
| Answers in testing | better on the dev questions (9B), no gain on the held-out ones | no gain |

**Offline preparation still takes a long time, and it did not improve the answers. With Claude it takes one to two minutes.** It once took 42 minutes for the three papers; the notes, terms and questions the 9B wrote pushed the right passage down in search, so it no longer writes them.

If Claude is unavailable or fails, the local model does the job and the paper's card says why. Every line of either pack is checked against the paper, and lines that fail are dropped. A paper that fits whole does not have the overview in its prompt, but you can still read the pack, and Claude's corrected tables apply.

## Evaluation

### The test questions ("goldens")

155 questions and 15 two-turn follow-ups, each with an answer key, the facts an answer must contain, likely wrong claims, and the quotes that support it.

| Set | Papers | Items | Use |
|---|---|---|---|
| Short, dev | 2 | 50 questions + 6 follow-ups | looked at while building |
| Short, held out | 3 | 75 questions + 9 follow-ups | kept unread for the final test |
| Long, dev | 1 (82 pages) | 15 questions | looked at while building |
| Long, held out | 1 (47 pages) | 15 questions | kept unread for the final test |

The dev papers are *SOARS: System One Assisted Reranking for Agentic Search* (2611.32917), *NumTrace: Auditing the Number Provenance of Financial Analyst Agents* (2610.34887) and *Who heeds the call to conserve in an energy emergency?* (2607.27584).

Each short paper has 25 questions: 5 table look-ups, 4 single facts, 4 "why this method", 3 answered only in an appendix, 3 needing two sections, 3 the paper does not answer, and one each of false premise, vague wording and critique. (The paper with no appendix has 7 "why" questions instead.) Long papers have their own mix, including figures, "explain this" and several questions in one message.

How they were made. Models did the writing and checking:

1. Short sets: written by Claude Sonnet from the paper text alone, under written rules (`evals/goldens/SPEC.md`).
2. Checked blind, in up to three rounds, then all 125 screened by Claude Opus: 93 fine, 32 fixed, 0 dropped.
3. On two papers, a model from another vendor answered blind as a cross-check: 27 of 28 agreed on each.
4. A validator checks that quotes exist word for word and that required numbers appear in them. A manifest of file hashes then freezes the sets, so any later edit shows.
5. Long sets: written later and checked by the helpers that wrote them, with no independent reader.

The record shows no human check of individual questions.

### A run and the judge

`evals/run.py` sends each question to the running app as the page would and records the answer and timings. `evals/grade.py` then grades: code checks what it can, and with `--judge-all` Claude Sonnet, with no tools, grades every answer as right, partial, wrong or invented. It does not know which setup produced the answer.

### Dev results

Right answers out of 56 short / 15 long, one run each. Higher is better. "Lean" rows force the overview even on short papers.

| Setup | 9B | 27B |
|---|---|---|
| Whole paper | 55 / 10 | 55 / 13 |
| Lean, prepared with Claude | 54 / 12 | 56 / 12 |
| Lean, not prepared | 50 / 9 | 55 / 12 |
| Lean, prepared offline (earlier writer) | 49 / 8 | 53 / 8 |
| Lean, prepared offline (current writer) | 48 / 11 | not run |

- Lean is slower to start once a paper has been read: median first word 5.5 s against 0.3 s (9B, short set) and 13.0 s against 4.9 s (27B). It is much quicker at reading a paper the first time: 6.5 s against 34 s for the 82-page paper on the 9B.
- Most misses had the right passage in front of the model: a reading failure, not a search failure.
- For scale, a frontier Claude model given the whole parsed paper got 55 right and 1 partial of the 56 short questions, on an earlier version.

### Held-out results

Run once, on 2026-12-24, with the code and the rules of the comparison fixed beforehand. 99 questions on four papers kept out of the tuning. Offline preparation was left out, since it had shown no gain. Right answers out of 84 short / 15 long, and all 99:

| Setup | 9B | 27B |
|---|---|---|
| Whole paper | 74 / 10, **84** | 82 / 11, **93** |
| Lean, prepared with Claude | 78 / 10, **88** | 83 / 12, **95** |
| Lean, not prepared | 76 / 11, **87** | 82 / 13, **95** |

- **The three setups cannot be told apart.** In the planned paired comparisons (exact McNemar test: only questions where exactly one of two setups was right count) every p-value is 0.42 or higher, on both models.
- **Preparing with Claude did not raise the score here.** On the dev questions it had helped the 9B (66 of 71 against 59, p = 0.04); on these it did not (88 against 87). What it does give is something to read: a checked summary, section guide and notes, in one to two minutes.
- **The model matters more than the setup.** The 27B got 7 to 9 more right than the 9B in every setup (p about 0.01 to 0.02, though this comparison was not planned in advance).
- No answer was graded as invented, and all 10 questions the paper does not answer were handled correctly in all six runs.
- **Figures fail:** 0 of 2 in all six runs. Table look-ups are the 9B's other weak spot (12 to 14 of 17; the 27B 15 to 16).
- "Whole paper" was not quite whole for three of the four papers: they did not fit, so 30 to 57 pieces were left to the tools. That is when `auto` switches to lean.

### How far to trust this

- Single runs, and only one long paper in each set. A few questions of difference can be chance.
- The judge is a model, and the questions were written by models.
- The dev papers were used while building (the first 9B score on the 56 was 47), so dev numbers flatter the app.
- A few small details of held-out items reached development sessions by accident; none is recorded as used.

## Set up

**Needs:** a Mac with Apple silicon and 24 GB of memory (built and measured on an M5 Pro), [llama.cpp](https://github.com/ggml-org/llama.cpp) for `llama-server` (used here: 1.2.0), [uv](https://docs.astral.sh/uv/), and, for the Claude button and the eval judge, a logged-in Claude Code.

```bash
brew install llama.cpp uv
```

**Model files** (not in the repo). The Qwen files are Unsloth's versions on Hugging Face; the embedding model is from `ggml-org/embeddinggemma-300M-GGUF`.

| File | Folder | Needed |
|---|---|---|
| `Qwen3.5-9B-Q4_K_M.gguf` | `~/.cache/klavis-models/` | yes, the default model |
| `mmproj-Qwen3.5-9B-F16.gguf` | `~/.cache/klavis-models/` | for tables and region pictures |
| `Qwen3.8-27B-UD-IQ3_S.gguf` (11 GB) | `models/` | only for the 27B |
| `mtp-Qwen3.8-27B-Q4_0.gguf` | `models/` | its draft model |
| `mmproj-Qwen3.8-27B-F16.gguf` | `models/` | not loaded by default |
| `embeddinggemma-300M-Q8_0.gguf` (334 MB) | `models/` | for meaning search |

**Start:**

```bash
./start.sh          # the 9B
./start.sh 27b      # the 27B with its draft model
```

It prints "ready" once the model is loaded and opens the browser at `http://127.0.0.1:8765`. Ctrl-C stops the app and the model server it started. The model menu in the chat switches models; one is loaded at a time.

Options: `--context whole|lean|auto` (what goes in the prompt, default `auto`), `--no-draft` (27B without its draft model), `--no-meaning-search`, `--no-open`. Environment: `TUTOR_PORT` and `LLAMA_PORT` (default 8765 and 8091), `DATA_DIR` and `MODELS_DIR` (default `./data` and `./models`). `./start.sh --help` lists the rest.

**Data:** `data/library/` (one folder per paper), `data/chats.db` (chats and highlights), `data/chat-images/`, `data/slots/` (saved paper states) and `data/tables.db` (table readings). Logs go to `logs/`. Saved states can be turned back into paper text and a first question; delete `data/slots/` to clear them.

**Tests** need no models or papers; they use a fake engine and made-up papers, and take several minutes. There is no CI, so run them before pushing.

```bash
uv sync --locked
uv run playwright install chromium
uv run pytest -q
```

**An eval on the dev papers.** Put `2611.32917.pdf` and `2610.34887.pdf` in `papers/`, then:

```bash
uv run python library.py add papers/2611.32917.pdf papers/2610.34887.pdf
./start.sh --no-open                       # leave running; use a second terminal below
python3 evals/run.py --tutor http://127.0.0.1:8765 --model-label 9b --out results/dev --pilot
python3 evals/run.py --tutor http://127.0.0.1:8765 --model-label 9b --out results/dev
python3 evals/grade.py --results results/dev/results.jsonl \
  --goldens evals/goldens/data/2611.32917.json evals/goldens/data/2610.34887.json \
  --run-judge --judge-all --judge-cmd 'claude -p --model sonnet --tools "" --no-session-persistence --setting-sources "" --strict-mcp-config --disable-slash-commands --output-format text'
python3 evals/report.py --results results/dev/results.jsonl --grades results/dev/grades.jsonl
```

For the long paper, add its PDF too and pass `--set long` to `run.py` (and its goldens file to `grade.py`). Held-out papers are refused without `--final-run`.

## Limits

- Each chat is about one paper. It does not compare papers.
- Figures are the weak point: most runs got at least one of the two dev figure questions wrong or partly wrong. The 27B gets no pictures.
- Equations and unusual layouts can be parsed badly; the paper's card says which pages may be affected.
- Scanned pages without a text layer are flagged, not read.
- Table labels can still come out wrong even when every number is right.

## Future work

- **Questions about figures.** The final test had only two, about one paper, and both were wrong in all six runs. The 27B gets no pictures, so it could only say it could not tell. The 9B can see pictures but opened the figure in two of its six answers, and misread it both times. A first step to try: attach the figure whenever a question is about one, instead of leaving it to the model to ask.
- **A new held-out set** to measure that fairly, with more figure questions and more long papers, and several runs per setup. The current one is used up.

## Map of the code

- `tutor.py`: web server, prompt, tools and chat turn. `engine.py`: starts and switches the model servers.
- `pdfparse.py`, `library.py`: PDF to blocks, and the paper library.
- `lean.py`, `retrieval.py`: the overview prompt; word and meaning search.
- `prepare.py`, `citations.py`: Prepare; page buttons and the number check.
- `tableread.py`, `tablequeue.py`: tables read from pictures, in the background.
- `papercache.py`, `warmup.py`: saved paper states and warm-up.
- `chats.py`, `regionpic.py`: saved chats and highlights; region pictures.
- `web/`: the page (plain JavaScript, PDF.js). `context/`: the model's instructions. `evals/`, `tests/`: evaluation and tests.

`CLAUDE.md` is the detailed map and `DECISIONS.md` records each decision with the measurements behind it.
