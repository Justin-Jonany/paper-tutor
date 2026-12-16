# paper-tutor decisions

This file holds settled decisions only, then the status log. Entries are append-only: one dated entry each, and an old entry is never rewritten. To change a decision, add a new entry that says what it supersedes and mark the old one "Superseded by ...". Things still under discussion live in the plan (`~/Handoffs/paper-tutor-product.md`), not here. The status log at the bottom gets one dated line or short paragraph per working session.

## Decisions

### 2026-12-02 — Personal project, private repo
Personal project, private repo. Not commercial.

### 2026-12-02 — General, not tailored
The app must work on any research paper. Nothing may be tuned to the current test papers' topics, above all when building context and notes.

### 2026-12-02 — Process
A lead session plans and reviews; Sonnet subagents do the work. Changes arrive as PRs on top of `main`, and the owner merges them. Worktrees live in `~/Projects/paper-tutor-wt/`.

### 2026-12-02 — Citations never break the UI
A missing, unknown or malformed citation shows a warning and nothing else changes.

### 2026-12-02 — Cloud use is opt-in and paper-only
The app asks before sending a paper to a cloud model. Cloud calls send the paper only. Chat works with no prepared context.

### 2026-12-02 — Goldens are judged by the lead session
The lead session judges the goldens, with an isolated Opus screen as the bar. Opus runs only on samples, after a pilot and a cost estimate.

### 2026-12-02 — arXiv HTML only
arXiv HTML only, no PDF work, no image support. Superseded by 2026-12-15 "Scope" and 2026-12-15 "Figures".

### 2026-12-15 — Scope
An offline reader with a PDF viewer beside the chat. The reader can select or highlight text and send it to the chat. Chats are saved and can be restarted from any earlier message. Several local models are supported, each evaluated. Supersedes the 2026-12-02 "arXiv HTML only" entry on PDFs.

### 2026-12-15 — Figures
Figure and image understanding is in scope. Supersedes the 2026-12-02 "arXiv HTML only" entry on images.

### 2026-12-15 — Large documents
Design for large PDFs (long appendices, surveys, theses), not for the six small test papers.

### 2026-12-15 — Fine-tuning allowed
Fine-tuning is allowed where it measurably helps and stays general across fields. (Earlier the same day the owner had said none was needed.)

### 2026-12-15 — Context is prepared from the UI
Drop papers in (several at once), press a button, and choose online (a frontier model) or offline (local models).

### 2026-12-15 — Citation checker
A small open decision model run locally checks each cited sentence against its cited passage, and only where a citation makes sense. It works in the style of the hosted "Jev" model: it returns a probability that a claim is supported, in one pass.

### 2026-12-15 — Fewer PRs
Work in phases with one or two PRs each, not waves.

### 2026-12-15 — Docs layout
Decisions and the status log live in this file. The plan under discussion stays outside the repo in `~/Handoffs/paper-tutor-product.md`. `CLAUDE.md` is the project map.

### 2026-12-15 — Repo cleanup
The leftovers of the first use of the app were removed. Study copies: `reading/` (3 files). Hand-made single-paper notes: `context/main/` (7 files), `context/soars/summary.md`, `context/numtrace/summary.md`. One-off check reports: `checks/facts.md`, `checks/facts-recheck.md`, `checks/app.md`. Personal-profile hooks: `justin.md`, `accesspoint.md` and `ranker.md` are no longer loaded by `tutor.py` and the "About" sections are gone from `context/system.md`. The shipped notes lists are empty; `checks/questions.json` and the `.gitignore` lines for the personal files stay.

### 2026-12-15 — Hosting: llama-server
Local models are served by llama.cpp's `llama-server`. It already has every feature the plan uses (several models behind one server, embeddings and reranking, prompt cache saved to disk, grammars, image input). Other backends are only benchmarked, not adopted.

### 2026-12-15 — Text comes from the PDF
Every paper's text is parsed from its PDF from the start, for arXiv papers too. arXiv HTML is not a text source in the app; it is kept only as a reference for measuring parse quality on test papers that have it.

### 2026-12-15 — Large-document goldens
Four large documents from other fields get their own golden questions, after a cost estimate. The existing goldens cover five small papers from one subject area.

### 2026-12-15 — Lead model
An Opus session orchestrates; subagents stay Sonnet.

### 2026-12-15 — Personal notes deleted
The owner had the three untracked personal notes files (`context/justin.md`, `context/accesspoint.md`, `context/ranker.md`) deleted from his disk, so their `.gitignore` lines were removed.

### 2026-12-15 — CI off, checks run locally
GitHub Actions is disabled for the repo: the account's Actions billing is blocked, so the runs on PR #3 failed in seconds without running a test. `.github/workflows/tests.yml` stays as the definition of the checks. The checks are run locally before every push and their real output goes in the PR body.

### 2026-12-15 — Paper packages live in the data folder
One folder per paper under `DATA_DIR/library/<id>/` with the PDF, `meta.json`, `blocks.json` and figure crops. `papers/` stays the developer's stash of test PDFs and arXiv-HTML reference files and is not read by the app. Decided by the lead session; the owner can overturn it.

### 2026-12-15 — Fast parser: PyMuPDF
The fast parser is PyMuPDF (`pymupdf`, pinned), the app's first runtime dependency; the app now needs Python 3.11 or later and runs through uv. PyMuPDF is AGPL-3.0 (or a paid licence), which is fine for a private personal tool and must be revisited if the repo is ever published or distributed. PyMuPDF is the only package the app asks for, but `pymupdf==2.2` itself requires eleven more (from `uv tree --no-dev`): networkx, numpy, onnxruntime (81 MB installed, a 22 MB wheel on a Mac), flatbuffers, packaging, protobuf, psutil, pymupdf-layout, pymupdf4llm, pyyaml and tabulate. Importing `pymupdf` loads none of them (checked in `sys.modules`) and the app never imports them, so they cost disk space and install time only. Decided by the lead session; the owner can overturn it.

### 2026-12-15 — Old check questions dropped
`checks/questions.json`, the old held-out set of 20 check questions from the first use of the app, is removed. The 125 goldens under `evals/goldens/` replaced it, nothing in the code or the plan read it, and two of its items depended on notes files that were deleted earlier. Decided by the owner.

### 2026-12-15 — Codex is no longer used
The owner's Codex subscription ran out, so Codex is no longer used. The cross-check of the answer key on two papers was finished before that, and no further Codex runs are planned. A later second-opinion check needs another route and the owner's OK. Decided by the owner.

### 2026-12-15 — The judge grades every answer
For the dev baselines the judge (Claude Sonnet through the CLI, tools off) grades every answer of every local model, not only those the code grader cannot decide; the code grade is kept beside it as a cross-check. A 5-call pilot measured about 4,000 tokens and 6 seconds per call, so three models on the 56 dev items is about 168 calls. Decided by the owner.

### 2026-12-16 — Frontier-model comparison arm (the note that the local prompt leaves the appendix to the tools is superseded in part by 2026-12-16 "Appendix in the prompt")
`evals/run_frontier.py` answers the golden questions with a frontier model through the Claude CLI, so the local models can be set beside it in the same report. It gets what the app's baseline gets (the shared tutor instructions, the parsed paper text from `blocks.json`, the question), writes the same result lines as `run.py`, and is graded by `grade.py` and `report.py` unchanged. Known unfairness: it has no tools (so the instructions get one extra line saying so, and the appendix is included in full, where the local prompt leaves it to the tools and may drop sections to fit its token limit); it reads the parsed text, not the PDF; the CLI adds its own system prompt; one repeat, so a single run per question; the local models run at the app's sampling and this one at the CLI's. No notes or chats are sent; the app's baseline has none either. Dev papers only; held-out ids are refused without `--final-run`. Run once for the 56 dev items with the owner's approval (gate G3).

### 2026-12-15 — Saved chats
Chats are saved on disk in one SQLite file in the data folder (`<DATA_DIR>/chats.db`, with region-selection images under `<DATA_DIR>/chat-images/`). Messages form a tree: editing a question or regenerating an answer adds a sibling and never deletes the old branch, and a chat shows the path to its active leaf. Highlights live in the same file. Deleting a paper deletes its chats, their images and its highlights, and the page says how many before it asks. A region the reader selects in the PDF reaches the model as the text of the blocks under it, with a note that it was a region, until the app can send images to a model; the crop itself is stored so the page can show it. Decided by the lead session; the owner can overturn it.

### 2026-12-16 — MLX skipped
The owner decided not to try MLX (Apple's own inference library). Nobody has run it on this Mac. One published test of a similar 27B model found it no faster than llama.cpp (17 against 18 tokens a second), and llama.cpp with a draft model was far ahead (32). MLX also has no draft model here. The speed-up to ship for the 27B is its draft model, measured on this Mac at 14.3 against 19.6 tokens a second. Revisit only if fine-tuning happens, since that needs MLX. Decided by the owner.

### 2026-12-16 — Gate G1: both local models stay
Both local models stay and the reader picks in the app: the 9B (fast, the default) and the 27B (slow, clearly better), with a third option if one earns its place. Decided by the owner.

### 2026-12-16 — Parser pick (its "under discussion" line is superseded by 2026-12-16 "Tables are read from pictures: every table, by the 9B, when the paper is added")
Marker, Docling and pymupdf4llm are not adopted. Our own rules parse every page. Tables, and the equations on flagged pages, are then read from a picture of the region by a local vision model in the background (in the trial, the 9B with its vision file: 299 of 314 table rows, no misread digit in 3,360 numbers, and for equations 9 right, 2 with small errors and 0 wrong out of 11), and every table number is checked against the PDF's own text. The frontier model does the same repair when the app is online. Until a region is repaired, the model is told its equations may be garbled. Decided by the owner. Under discussion and not decided: reading every table rather than only the flagged ones (a table with two columns glued into one cell passes the current measure and would not be flagged), and doing it when the paper is added, queued behind chat.

### 2026-12-16 — Appendix in the prompt
The appendix is loaded after the main text when the paper fits the fixed prompt limit, and is the first thing dropped when it does not. A fact's place in the paper is not known in advance, and a model that is not shown the appendix tends to answer or refuse without looking. Supersedes, in part, the note in "Frontier-model comparison arm" that the local prompt leaves the appendix to the tools.

### 2026-12-16 — Automatic search
Every question gets up to 3 passages (at most 1,500 tokens) from the sections that are not loaded in the fixed prompt, found by a keyword search on the question. They are added to what the model sees for that turn only: they are not stored as the reader's words and do not enter the next turn's history. They take precedence over the oldest turns of a long chat: when a turn would have fitted without them, it is dropped for them, and the panel says so. The passages are labelled by the paper section they come from, so the model can cite a section instead of "a search".

### 2026-12-16 — Tables are read from pictures: every table, by the 9B, when the paper is added
Supersedes the "under discussion" line of "Parser pick". Decided by the owner on 2026-12-16: every table (not only the flagged ones) is read from a picture by the 9B with its vision file, in a background queue behind chat, when the paper is added. The 9B does the reading for both chat models. The result is stored as text in the paper's own folder (SQLite, no database server). The queue waits while the 27B is loaded. Papers are parsed in parallel, since the fast parse needs no model. Trial numbers (dev papers only, scratch folder `parser-trial/autobox/`): with the parser's own table boxes, 300 to 302 of 314 rows exact, against 299 with hand-typed boxes; 4 tables at once is 1.57 times faster than one at a time for about 2 GB more memory, with identical output; of 14 tables judged by eye, 7 fully right, 6 with right numbers but a row or column name not tied to every value, and 1 wrong; the 27B with its own vision file (0.93 GB, downloaded with the owner's OK) reads names better but is 2 to 3 times slower.

### 2026-12-16 — The 27B runs with its draft model by default
`start.sh 27b` starts the 27B with its draft model; `--no-mtp` turns it off. The dev baseline rerun with it: 56 of 56 correct (55 without it, on the earlier app). Writing ran at 13.8 to 19.1 tokens a second in that run; the prompts had also changed, so this is not a clean comparison.

### 2026-12-16 — Model manager
The reader picks the model in the app. Decided by the lead session; the owner can overturn. (1) The app owns the engine process: `tutor.py` launches `llama-server` through `engine.py`, remembers its pid and stops only that pid (SIGTERM, then SIGKILL after a wait); `start.sh` now only starts the app with the initial model. It never kills by name or by port, and a port that something else holds makes the model "failed" with a message naming the port. An engine already running is used only when `--engine URL` is given, and is then not managed. (2) One model is loaded at a time; switching stops the old one first, and if the new one fails the old one is loaded again (if that fails too, no model is loaded and a question is answered with a message, not left to wait). A switch is refused while an answer is being written. (3) A model is refused when its files plus a per-model allowance for the context do not fit in physical memory minus 4 GB, with the numbers in the message; within 2 GB of that it loads with a warning. (4) The 27B's vision file is present but not loaded by default (it costs memory and the 9B reads the pictures); the 9B loads its vision file when it is there. A missing draft or vision file only drops that feature and says so; a missing or incomplete main file makes the model unavailable. (5) A chat records the model that wrote each answer but does not switch the model: opening a chat changes nothing. Measured on a live run with the real models: the 9B with its vision file used 7.9 to 8.1 GB resident against an estimate of 9.1 GB, and the 27B with its draft model 9.5 GB resident against an estimate of 17.4 GB; resident size undercounts memory-mapped and GPU memory, so the estimate is deliberately cautious and was not tuned. Not part of this entry: saving the processed paper per model, sending pictures to the model.

## Status log

- 2026-12-02: repo created (private), initial commit pushed, plan written. The three profile files, models, papers, logs and data are ignored by git.
- 2026-12-02: Wave 1 done as two draft PRs. #1 test-foundation (branch test-foundation): fake engine, synthetic ecology paper, pytest + Playwright, CI; GitHub run 46807449659 green (142 passed, 7 strict xfail = known bugs: 4 parallel tool results overflow, EOF mid-answer reported as done, malformed HTML crash, read_section("B") returns Abstract, question sent before paper list loads). #2 goldens (branch goldens): SPEC, validate.py, freeze.py, selftest, 125 questions + 15 follow-ups for 5 papers; authored by Sonnet, blind-checked up to 3 rounds; Opus screened 15 (3 grader-breaking, fixed). Not frozen. Decisions (Justin): the lead judges goldens; Opus only on samples; nothing tailored to these papers' topics (LLMs, ranking, finance), above all context/notes; add context/system.md to PR 5. Open: full Opus screen of goldens (about 1-1.5M Opus tokens) pending Justin; Codex cross-check not done; Opus PDF-observation study (opus-study/ in ~/Projects/paper-tutor-wt): pilot done ($0.13; Opus read the whole PDF in one call), 7 runs blocked by auto mode pending Justin's direct OK. Agents leaked held-out details in four reports, so this lead session saw some; use a fresh session for PR 7 onward. Worktrees: ~/Projects/paper-tutor-wt/{test-foundation,goldens}; golden work folders golden-authors/, golden-blind/, golden-round2/, golden-round3/, golden-screen/ there.
- 2026-12-02 (later): Full Opus screen of the remaining 125 goldens (Justin approved): ok 93, fix 32, drop 0, 10 grader-breaking; fixes applied, notes that only silenced validator errors removed, weak equivalents removed; all 5 sets 0 errors, selftest passes; committed 16ec75d on goldens, NOT pushed (auto mode blocked push/PR edit; needs Justin's OK). Not frozen. Open: validator can't accept an equivalent for a non-numeric cross_section part without a note (2611.20423-q19 left unfixed for this); Codex cross-check. Opus PDF study done (8 runs, ~$2.14, isolation clean, coded in opus-study/coding/): 8/8 pass; Opus reads the whole PDF in one Read (attached as a document), no Grep/search/re-reads, cites section+page+table, turn 2 answers from cache (~$0.02); cost tracks the paper's token count; paged Read failed (no poppler). Implication for PR 5 context: whole paper as a stable cached prefix with page/section/table markers, own text layer, retrieval only as a later cost optimisation.
- 2026-12-15: Plan rewritten at Justin's request: PDF viewer, selection to chat, highlights, branching chats, several models, online/offline context packs, live citation checks. 11 PRs in 5 waves became 5 phases with 6 new PRs. Old PR numbers above (PR 5, PR 7) refer to the old plan. Nothing built since 2026-12-02. Waiting for Justin's go and his answers on hosting and text source.
- 2026-12-15 (later): Decisions and status log moved here from the handoff. Repo cleanup on branch `repo-cleanup`, stacked on #1: leftovers removed, `CLAUDE.md` and `DECISIONS.md` added. Test result on the branch: 142 passed, 7 xfailed (same as #1).
- 2026-12-15 (evening): Draft PR opened for `repo-cleanup` (stacked on #1). Settled today: hosting stays on llama-server; text is parsed from the PDF for every paper; four large-document goldens to be added; an Opus session leads from here. The three personal notes files were deleted from disk and their ignore lines removed. Next: review cycle for #1 and #2, then Phase 1.
- 2026-12-15 (night): New lead session. CI: GitHub Actions is disabled for the repo; the checks are run locally before every push. Review cycle for the Phase 0 PRs done. #1: `code-review` at medium plus a security review done by hand (the skill's own git context ran in the main checkout); 3 fixes in d3df35c (a strict-xfail browser test that could never flip, `ingest.py` on a missing papers folder, a bad-id test that could reach the network); 143 passed, 7 xfailed. #2: 16ec75d was already pushed; validator gap fixed and 2611.20423-q19 updated (af2b1b5); review found that the cross_section rule ignored equivalents (two held-out items, 2608.12875-q17 and 2610.12083-q17, reworked and blind-checked), a symlinked manifest was followed, and examples had been copied from the real papers (replaced); Codex cross-check on 2611.32917 and 2610.12083 with model gpt-6-luna, the CLI's configured default not being available to the account (27 of 28 agree on each; 2610.12083-q11 reworded, 2611.32917-q06 kept); goldens frozen in fd64054. #3: #1's fixes merged in, reviewed, small fixes to `context/system.md` wording, two comments and one new test. Merge order #1, #3, #2; #2 no longer touches the root `.gitignore`, so the three no longer conflict. Held-out leaks to the lead this session: one number that sat in `SPEC.md` as an example (since replaced) and a few descriptive phrases about the two reworked q17 items from a checker's report; a reviewer also read `checks/questions.json`. A fresh lead from Phase 4 on, as planned. Open for the owner: two questions in `checks/questions.json` (R01, R02) depend on the deleted ranker notes, so 18 of its 20 are answerable now. Started, both stacked on `repo-cleanup`: `reader` (PDF parser first) and `models-evals` (eval runner, graders, report).
- 2026-12-15 (late night): Phase 1 `reader` opened as draft PR #5, stacked on #3: a fast PDF parser (PyMuPDF), a paper library in the data folder with a worker that parses each paper in a child process, library endpoints, a vendored PDF.js viewer and a three-panel layout. The lead's rerun at c5ff384 gave 499 passed, 6 xfailed (the "question sent before the list loads" bug is fixed, so its xfail is gone). Live run at c5ff384 with the 9B model on ports 8191 and 8865: both dev PDFs went from queued to ready in 7.7 s, a plain question about the first pages got an on-topic answer (first token 10.9 s, done in 14.3 s, no tool calls), and switching papers kept the conversation. Two review rounds on `reader` (backend, then web), each `code-review` at medium by an Opus subagent, with the security review done by hand because the skill's own git context is empty. Backend: 7 security and 11 correctness findings, the worst a refused request whose unread body was run as the next request; all fixed except three left on purpose (the synthetic fixture id equals a real arXiv id, an upload is held in memory, arXiv redirects). Web: 2 important and 10 smaller findings; all fixed except the accessibility nits and static-file caching. Parser trial so far: the fast parser alone; a light Marker run (313 MB of models, in a scratch folder, not in the repo) recovered tables and sideways pages but not equations. The equation half needs a download over 500 MB and waits for the owner's OK. No parser pick yet. Phase 2 `models-evals` part 1 is draft PR #4, stacked on #3 and containing #2 by merge: eval runner, a code grader with a "certain or judge" rule, a blind judge hook (never run), a report, and a speed benchmark on the 9B (about 1000 tokens/s prompt processing, 35 to 41 tokens/s generation, 0.84 s to first token on a cached prefix). The lead's rerun at 570cb0a gave 324 passed, 7 xfailed. Two review rounds; the second found that 7 of 13 planted wrong answers were graded correct, which led to the "certain or judge" rule; 2 of 13 still pass and are written down as limits. About 55% of dev items need the judge. Waiting for the owner: merges (#1, #3, #2, then #5 and #4), downloads over 500 MB, gate G3 for the judge run, and what to do with the two `checks/questions.json` items that depended on deleted notes.
- 2026-12-15 (late night, 2): The old check questions (`checks/questions.json`) were dropped and Codex is off, both at the owner's word. A second live run and a pymupdf4llm comparison were started; results go in the PR.
- 2026-12-16: Second lead session: reader got table-row rules (rows exact 88.5 / 96.4 / 97.2 % on the three dev-parse papers) and load-robust tests; chats PR #7 opened and reviewed in two rounds; parser trials done (pymupdf4llm, Docling, 9B vision, table repair); parser pick still open with the owner; evals got id mapping, judge pilot and judge-all.
- 2026-12-16 (third lead session): Review rounds done on #5 (table and heading rules), #7 (the earlier fixes) and #6 (judge-all, frontier arm); fixes pushed (reader 45205fa, chats 6a83f9f, models-evals-2 fdffb18). MLX skipped. The 27B's vision file is downloaded (0.93 GB, the owner approved). `chats` is merged into `models-evals-2`. App fixes for the 9B's misses: the appendix is in the prompt when the paper fits and goes first when it does not; every question gets an automatic search of the sections that are not loaded; an identical repeated tool call is not run again; `get_table` with a row filter returns the whole table when it fits, and otherwise the matching rows with the rows that continue them.
- 2026-12-16 (later): dev baseline rerun after the app fixes: the 9B 47 to 55 of 56, the 27B with the draft model 56 of 56, none newly wrong (the same papers the fixes were aimed at, so this is not proof they help in general). With the fixed prompt limited to 12,000 and to 6,000 tokens the 9B got 52 and 51 correct (1 partial each), the automatic search attaching passages on 28 and 55 of 56 questions. Review of the app fixes done.
- 2026-12-16 (model picker): Model manager and picker built (test U10) and opened as draft PR #8, on top of #6. The app now starts and stops its own model server, and the reader switches between the 9B and the 27B in the chat header. Live run with the real models: the 9B loaded in about 3 s, the switch to the 27B took 4 to 7 s, the switch back 3 s, a switch during an answer was refused, and the stop was clean. Suite: 1073 passed, 5 xfailed. Not yet run live: cold start, the tight-memory warning, a busy port, the fall-back after a failed switch. Next: saved paper state per model, picture input, the table-reading queue (repair PR), three repeats of the 9B baseline.
