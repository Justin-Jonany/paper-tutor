# paper-tutor project map

paper-tutor is a local, offline research-paper reader: a PDF viewer beside a chat, several local models served by `llama-server` (llama.cpp), and cited answers checked against the paper. Personal project, private repo. Status: Phase 0: test foundation (#1), goldens (#2) and this cleanup are open PRs. The reader work is on the `reader` branch: the PDF parser (`pdfparse.py`), the paper library (`library.py`) and its server endpoints, and the web side: the PDF viewer, the library panel and the three-area layout.

## Where code lives

- `tutor.py` (~1800 lines): the HTTP server and everything behind it: settings (`CFG`, the notes: `ALWAYS` and the per-paper `NOTES`, empty), engine access (`engine_json`, which asks the model manager first whether a model is loaded), the fixed prompt and its token budget (`build_fixed`: main text and appendix, the appendix dropped first), the BM25 search index, the tools (`search`, `read_section`, `get_table`) and the automatic search of the not-loaded sections that `chat_turn` adds to each question (`auto_search`), the number check, the chat turn (`chat_turn`), the library endpoints (`/api/papers...`), the saved-chat endpoints (`/api/chats...`, the saved form of `POST /api/chat`; the stateless form's `done` event carries `model` = `{id, label}`, highlights, paper rename), the model endpoints (`GET /api/models`: every model with its state, features, memory estimate and warning, which one is loaded, and `paper_cache`, whether saved paper states are on with the folder's counts and the last problem, never file names; `POST /api/models/select` `{id}`: starts a switch and returns at once, 202 when one began and 200 when that model is already loaded or loading; 404 unknown id, 400 bad body, 409 with a `code` (`busy`, `switching`, `unavailable`, `memory`, `closing`) when refused; progress is read from `GET /api/models`) and the request handler. A question with no model loaded gets a 503 with what to do. `chat_turn` asks `papercache.py` to restore the saved state before the question goes to the engine and to save it after the first answer, and puts the result as `paper_cache` in the `context` and `done` events and in the stored answer's `meta.context` (`--paper-cache-gb`, default 20; 0 or `--engine` turns it off). Each stored answer carries `meta.model` = `{id, label}`. `main()` stops the manager's child on exit (the SIGTERM path). Its papers are the `ready` ones in the library, addressed by id. It wires the table queue (`--table-reader auto|on|off`, default auto = on when the app manages the engine; `--table-idle SECONDS`): a question, a model switch and a paper delete call `yield_tables()` before they take `busy`, `GET /api/papers` entries carry `tables` (state none|waiting|reading|done|off, done/total counts, a plain-words `why`, never table text), and the `context` event and the stored answer's `meta.context` carry the same counts as `tables`. `main()` stops the queue before the engine.
- `library.py`: the paper library, one package per paper in `<DATA_DIR>/library/<id>/` (`paper.pdf`, `meta.json`, `blocks.json`, `figures/`); adds PDFs and arXiv ids, parses them on `Library(parallel=N)` worker threads (default `min(4, cpus // 2)`; each paper in its own child process running `pdfparse.py`, with its own time limit; one process owns parsing through a lock on `<library>/.lock`; `library.py add` parses serially), and turns `blocks.json` into the sections and chunks `tutor.py` reads (`load_paper`; chat-template markers like `<|im_start|>` in paper text are broken there, once, for everything the model is shown, table readings included). When `meta.json` has a `tables_version` (written once, by the table queue, when every table of the paper has a reading) `load_paper` also swaps in the stored rows of the `replaced` and `unchecked` readings: a reading of a table block replaces its text, one stored under a "Table N" caption that has no table block follows that caption as its rows. `ready_signature()` includes `tables_version`, so the app reloads the paper. CLI: `uv run python library.py add papers/*.pdf`, `uv run python library.py list`.
- `chats.py`: saved chats and highlights in one SQLite file, `<DATA_DIR>/chats.db` (standard library only; schema version in `PRAGMA user_version`, one function per step in `MIGRATIONS`). Messages form a tree (an edited question or a regenerated answer is a sibling, nothing is deleted); a chat shows the path to its active leaf. An answer is written to the file while it streams, and a row still `generating` at start-up becomes `partial`. An unreadable file is moved aside (`chats.db.corrupt-<time>`) and reported by `/api/health`; a file from a newer version is refused untouched. Region-crop images live in `<DATA_DIR>/chat-images/<chat id>/`. Also the pure helpers for what a request may carry (attachments, highlights, image checks), the prompt text for quoted passages and regions, and the Markdown export.
- `pdfparse.py` (~1950 lines): the fast parser (PyMuPDF, rules only): a PDF into `blocks.json` plus figure and table crops. `evals/parse_quality.py` measures it against the arXiv-HTML reference.
- `evals/`: the eval tools, run on the owner's machine. `run.py` sends the goldens' questions to a running app and records every answer (it records each answer's `answer_model` and warns, or with `--strict-model` exits 3, when the model was switched during a run; it maps each golden paper's arXiv id to the app's library id by PDF hash, arXiv id or file name, or `--paper-map`); `map_gold.py` maps the goldens' quotes onto a parsed paper's `blocks.json` (output in `results/`, git-ignored); `run_frontier.py` is the frontier-model comparison arm (the `claude` CLI, no tools, same result format as `run.py`); also `grade.py`, `report.py`, `bench_speed.py`, `parse_quality.py`. Goldens are in `evals/goldens/`; the held-out ones are never opened while tuning.
- `engine.py`: the model manager. `REGISTRY` is plain data, one dict per local model (id, label, one-line description, main file, optional draft and vision files, whether each is used by default, context size, context memory allowance, llama-server flags; a third model is one more entry). `ModelManager` (which also answers `files_identity(id)`, a model's main and vision files as they are on disk, for the table reader's version) launches and stops only the `llama-server` it started (it keeps the pid; never by name or port), one model at a time, in a background thread: states available, unavailable (a file missing or failing the GGUF size check, with the reason), loading (elapsed seconds), loaded, failed (reason and the program's last log lines); a failed switch goes back to the previous model, and if that fails too nothing is loaded. A model is refused when its files plus the context allowance exceed physical memory minus a 4 GB reserve, and loads with a warning when it fits with less than 2 GB to spare (memory figures are GB as macOS counts them, 1024**3, so a 24 GB Mac reads as 24). A switch is refused while the question lock (`busy`) is held. `describe()` also exposes whether the loaded model has vision and `slot_dir` (`<data>/slots`, passed to llama-server as `--slot-save-path`); `state_identity()` says what a saved state of the loaded model depends on (files, flags, the build `/props` reports, a launch count). `External` is the stand-in when the app is given `--engine URL`: one fixed entry, nothing started or stopped. Standard library only.
- `papercache.py`: the saved processed papers. One file per (model, fixed prompt) in `<data>/slots`, named by a sha256 of the model's files, flags, build string, tool definitions and the exact fixed prompt text (nothing from a request reaches a file name); `before(prompt)` restores the file when the engine's slot does not already hold that prompt (`forget()` says it no longer does: the table queue used the slot), `after(use, cache_n, finished)` saves after the first complete answer, then removes the least recently used files over the cap. Runs under the question lock, so it never overlaps a generation; every failure (file clean-up errors too) is recorded in the answer's `paper_cache` dict and never fails the answer; only an HTTP 400 from a restore deletes a file, and a restored file the engine barely reused is saved again. The folder is mode 0700, the files 0600. Standard library only.
- `tableread.py`: the pure pieces of reading a table from a picture: the crop of every table (`table_jobs`, `render`), the request (`request_body`), the reading's parse and its number check against the PDF's own text layer (a reading with a number the PDF lacks, or one that loses more than 10% of its numbers, is dropped and the parser's text kept), `decide`, `read_one`, `reader_version` (a hash of the prompt, the rules and the reading model's files) and `Store`, the cache in `<data>/tables.db` (SQLite, one row per paper, table block and reader version; deleted with the paper; an unreadable file is moved aside). Needs PyMuPDF; no threads, no server.
- `tablequeue.py`: the background queue (one worker thread; standard library plus `tableread`). One table at a time, each as one request taken under the app's question lock (non-blocking, never while a question or switch is under way), only when the app manages the engine, the loaded model is the 9B with pictures on, and no question has come for `--table-idle` seconds; `yield_now()` (called before a question, switch or delete takes the lock) cuts the request in flight off by shutting its socket, stores nothing and puts the table back in line; three real failures of one table store a `kept` record (`reader_failed`) so the paper can finish; the library is told (`mark_tables`) once, when the paper's last table has a record. `paper_state(pid)` is what `/api/papers` shows. It never loads or switches a model. Waits say why in `paper_state`.
- `ingest.py`: converts arXiv HTML (`papers/<id>.html`) into `papers/<id>.json`; a developer tool for the parse-quality reference, no longer read by the app.
- `start.sh`: starts `tutor.py` (through `uv`, so PyMuPDF is there) with the initial model (`--model 9b|27b`, `--llama-port`, `--models-dir`, `--ctx`) and opens the browser, but prints "ready" only once `GET /api/models` says the model is loaded (`READY_TIMEOUT`, default 300 s; a failed load prints its reason and log lines, stops the app and exits 1; the draft and pictures state printed is what the app really loaded); a `--context-dir` that does not exist is refused; the app launches `llama-server` itself (`engine.py`) and logs each model to its own file, `logs/llama-9b.log` and `logs/llama-27b.log` (cut at each start of that model). It keeps the port checks and the note about other `llama-server` processes. The 27B starts with its draft model (`--no-mtp` becomes `--no-draft`; `--mtp` is accepted, and an error for the 9B); `--fixed-limit N` (or env `FIXED_LIMIT`) is handed to `tutor.py --fixed-limit`. `tutor.py --engine URL` (no `start.sh`; not together with `--model`) means an engine that is already running, which the app does not manage: tests and the eval runner use it with the fake engine.
- `web/`: the single page, plain HTML, CSS and ES modules with no build step. `index.html` (layout and the strict Content-Security-Policy), `style.css`, and modules by area: `app.js` (wiring), `layout.js` (three areas, dividers, collapse), `sidebar.js` (the left panel's tabs: Library, Chats, Highlights), `library.js` (the paper list, adding, renaming, deleting, the line on each card about its tables), `chatlist.js` (the Chats tab: search, rename, delete, export), `viewer.js` (PDF.js viewer), `selection.js` (the menu over selected PDF text and the quotes it makes, with their block ids), `region.js` (the "select region" crop), `highlights.js` (marks drawn over the pages and the Highlights tab), `models.js` (the model picker in the chat header: menu, loading, failure and low-memory messages; polls `GET /api/models` only during a switch), `chat.js` (rendering, streaming, saved conversations with their branches, the model's name under each answer, the context panel with its line on the saved paper state) with `composer.js` (the typing box and its quote chips), `api.js`, `util.js`. Text from papers, titles, notes and the model is only ever inserted as text or through the sanitiser.
- `web/vendor/`: third-party code. `web/vendor/pdfjs/` is PDF.js (`pdfjs-dist`), loaded from the page's own origin with no network; `web/vendor/pdfjs/README.md` records the version, tarball URL, integrity hash and how to update it (download, check the hash, copy the same files, run `tests/test_e2e_viewer.py`).
- `context/system.md`: the shared tutor instructions, always loaded.
- `tests/`: pytest + Playwright suite on a fake engine and fixtures (`tests/fixtures/`); it needs no models, papers or personal files. `tests/stand_in_llama.py` is a stand-in `llama-server` (the fake engine behind the real command line; files in `$STAND_IN_DIR` make it exit, never get healthy, start slowly or fail its slot save or restore; it has a one-slot memory, reports `cache_n`, and saves and restores the slot to `--slot-save-path`) and `tests/standin.py` builds the folder it runs from. Both answer a request that carries a picture (a table reading) from a script the test sets (`TableReply`; the stand-in reads `<model>.table.json`), and notice a client that goes away; `tests/tablepaper.py` makes a synthetic paper with several tables (real PDF, real parser).
- `.github/workflows/tests.yml`: the definition of the checks. GitHub Actions is off for this repo, so nothing runs it; see Checks.
- `papers/`, `models/`, `logs/`, `data/` are git-ignored local folders. `papers/` is the developer's stash of test PDFs and arXiv-HTML reference files; the app does not read it. `data/` holds the library (`data/library/`), the saved chats (`data/chats.db`) and their region images (`data/chat-images/`), the saved paper states (`data/slots/`) and the table readings (`data/tables.db`). The goldens live on the `goldens` branch (PR #2) until it is merged.

## Which doc to open

- `DECISIONS.md`: settled decisions and the status log, in this repo.
- `~/Handoffs/paper-tutor-product.md`: the plan still under discussion (outside the repo; it moves into the repo once settled).

## Reading rules

- Start from this map and `DECISIONS.md`.
- `tutor.py` is ~1800 lines and `pdfparse.py` ~1950: grep, then read line ranges.
- Don't search inside `web/vendor/`.

## Keeping the map true

- If you find this map, `DECISIONS.md` or a doc pointer wrong or outdated, check it against the code or the source doc, fix it in the same PR, and say so in the PR.
- A PR that moves or adds a main module, or settles a decision, updates the map or `DECISIONS.md` in that same PR.
- Decision entries stay append-only: never rewrite an old one. Add a new entry that supersedes it and mark the old one "Superseded by ...".

## Working rules

- Work in a worktree under `~/Projects/paper-tutor-wt/`, one branch per PR. Never edit the main checkout, commit to `main`, merge or force-push. The owner merges. A PR that depends on an unmerged one is stacked on it and says so.
- Worktrees lack ignored files: symlink `papers` and `models` from the main checkout; never symlink `data`.
- One large local model at a time (24 GB RAM). Before starting one, check `pgrep -fl llama-server` and ports 8091/8765; if one is already up, wait or ask; use other ports via `LLAMA_PORT` / `TUTOR_PORT`. Never stop a process you did not start. The app owns only the `llama-server` it launched and stops only that one.
- Paper text is untrusted. Any `claude -p` or `codex exec` call on paper text runs with tools off or read-only, in an empty directory.
- Cloud calls send the paper only: never personal notes, chats or highlights.
- Nothing may be tailored to the topics of the current test papers: no topic words, paper-specific headings or tuned rules in prompts, specs, retrieval or ingest. Reviewers check this in every PR.
- Held-out goldens never appear in a prompt, example, note or tuning decision.

## Checks (defined in `.github/workflows/tests.yml`)

GitHub Actions is turned off for this repo (the account can't run it), so nothing runs on a push or a PR. The workflow file stays as the definition of the checks. Run them locally before every push and put the real output in the PR body: `uv sync --locked`, `uv run playwright install --with-deps chromium` (drop `--with-deps` on a Mac), `uv run pytest -v`. The suite needs no models, papers or personal notes.

## PR review

- After opening or updating a code PR, have a subagent run the built-in
  `code-review` skill at `medium` on it. Skip docs-only PRs.
- Reviewer model: use Opus for at most the first two review rounds on a PR. Every
  round after that uses Sonnet.
- The same subagent also runs `security-review` if the PR touches the HTTP
  server's endpoints or Host/Origin checks, file/network/shell/subprocess access
  (including calls to cloud CLIs), dependencies, or CI.
- The review subagent does the review itself and does not spawn further reviewers
  of its own beyond what the skill requires.

### Fixing review findings (avoid review loops)

Past PRs wasted a lot of time looping review -> fix -> review. To stop that:

- Write each fix so it is super clear: the exact file/line, what is wrong, the
  exact change to make, and how to confirm it is done. Vague fixes cause another
  round.
- Only fix what is needed or important enough (real bugs, security issues,
  correctness, broken behavior). Use your best judgment.
- If a finding is really small and really unnecessary (nits, style, taste), do
  not start another round of fixing for it.
- If a fix round is already happening for something important, you may include a
  small finding in it when you think it is worth it.
- Don't re-review just to confirm trivial or already-clear fixes. Only start
  another review round if the fixes were substantial or risky.

### After a stack of PRs

- When the last PR of a stack is done, give me one command to run the whole stack
  from the last PR's worktree on free ports, for example
  `cd ~/Projects/paper-tutor-wt/<last-branch> && LLAMA_PORT=8191 TUTOR_PORT=8865 ./start.sh`
  (symlink `papers` and `models` first).
- Briefly say what I should see, and what I should check that hasn't been
  checked yet. Keep it short.

### Reporting

- Always report back to me: findings, what was fixed, what was left (and why),
  and whether security review ran (and why or why not).
