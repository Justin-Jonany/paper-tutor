# App review (wave 2 agent 11)

Tested with the 9B through start.sh, real context plus temp copies. Nothing running afterwards.

## Issues

1. should fix (near blocks): get_table("1") is cut at 2,500 tokens. Table 1 is 2,734 tokens; the cut falls inside the last row (Trained, OC-SFT) and drops the footnotes (the tie-break note, 0.094/0.489 to 0.200/0.851). Repro: tool_get_table {"number":"1"} then capped(). Fix: raise the cap for get_table, or split long tables by row with the caption repeated and add a "part" argument.
2. should fix: read_section has no paging. H.4 is 29,665 tokens and H.2 is 5,830, but only the first ~2,470 tokens are reachable. The notice says "use a narrower section", and for H.4 there is none. Fix: add an offset or part argument.
3. should fix: with the real notes (main paper) the fixed prompt is 27,812 tokens, at the 28,000 limit. Dropped and shown in the panel: 2 Related work, Ethics, Reproducibility, AI use, Acknowledgments, 7 Conclusion, 6.4, 6.3, 6.2. The "drop from the end" rule removes the results sections 6.2-6.4 and the Conclusion before 5 Experimental setup (4.2k tokens). video.md (about 900 tokens) is still missing; adding it drops more of the paper. Fix: trim the notes, or drop in a different order (Experimental setup details before 6.x).
4. should fix: one non-UTF-8 note file (even a search-only one) raises UnicodeDecodeError. read_note catches only OSError. Result: /api/papers returns 500, so the page cannot list papers; every chat fails with "UnicodeDecodeError"; get_index crashes. Repro: write bytes \xff\xfe into context/justin.md in a temp copy. Fix: read with errors="replace" or catch ValueError and mark the file "unreadable".
5. should fix: the number check passes a wrong number if it appears anywhere in the sources. 162 of 999 random 3-decimal values 0.001-0.999 count as "verified" against the real main prompt, and 46 of the integers 1-100. Example: answer "0.031" for the round-robin Jaccard (true value 0.443) is not underlined, because 0.031 is in the prompt. Fix, at least: also check that each number sits near its cited location, or say in the UI that the check only proves "appears somewhere".
6. nit: the model emitted a raw <tool_call> XML block as its final answer once (after a bad scope "system"; seen on 1 of 2 runs of the same question). Strip or detect tool-call text after the call limit.
7. nit: the number check has false positives: 97% against a note saying 0.97, 1.2k against 1,200, and digits in LaTeX such as \frac{1}{2} (small integers are mostly in the sources, so this is rarely visible). False negatives: sign flip (+0.05 against -0.05), digits adjacent to letters (x7), a different number that exists elsewhere (item 5).
8. nit: malformed payloads ({"messages":[1]}, content as a list) return "AttributeError ..." text. Safe, but ugly.
9. nit: a second browser tab waits up to 15 s and then gets 409 "another question is still running". A tab that asks while the first is busy is queued, not rejected, if the first finishes within 15 s.
10. nit: search also returns chunks from files that are already loaded (main notes), which wastes tool tokens. Root notes (system, justin, accesspoint, ranker) are not searchable (fine, they are always loaded).
11. nit: a 20k-word note file gives an error ("fixed prompt is 126,778 tokens ... shorten the notes") with no panel. Loud, so OK.
12. nit: if the model sends 4 parallel tool calls, the "room" check uses the same usage figure for each result, so the sum can overflow the context (reasoning only, not reproduced).
13. nit: markdown links in answers are clickable and navigate the tab away (the CSP blocks fetches, not navigation). A model answer containing the literal text @@M9@@ would hit store[9] undefined in renderMarkdown (reading only, not verified in a browser).

## Fine

- Port: 8091 and 8765 both bind 127.0.0.1 only; llama-server port set by LLAMA_PORT; the engine URL is one flag.
- Panel total vs my own rebuild sent to /tokenize: 27,709 = 27,709 (exact). The engine's prompt is about 617 tokens higher (template and tool definitions), still under 28k plus margin.
- Order fixed and stable. The second question processed 4 tokens, the third 28 (LCP cache reuse, f_sim_best 1.000).
- SOARS and NumTrace: the panel showed the summary as MISSING plus a loading notice, and the model said "not in my notes". Now the summaries exist (3,876 and 4,451 tokens; fixed totals 20,030 and 17,942, nothing dropped).
- Canaries: each file with a canary (random value) in a temp copy was found, 14 of 14. Loaded files (10) were found once each file name was in the canary line. With canaries that did not name their file, the 9B confused neighbouring files (numbers.md returned critiques.md's value): this is the model, not loading. Search-only qa.md and background.md: the model did not call search on its own (answered "not in my notes" or the wrong canary); the search tool itself finds them (checked in process).
- Content questions answered only from each real file were right: ranker.md (min_score 3; pool index 7 goes to batch 2), accesspoint.md, justin.md, critiques.md/numbers.md (Pool-PSI 0.102/0.099/0.063/0.031). No underlines.
- Missing, empty, 20k-word, symlinked and directory-as-file context files: missing and empty show as MISSING plus a notice to the model; symlinks are followed; the directory case counts as missing. A file named qa.md or background.md is search-only.
- Tool cap: 2,499 and 2,500 tokens pass, 2,501 is cut and gets a notice; the result stays under the cap (2,467-2,468).
- History dropping: 6 turns of 1,700 tokens, the oldest 2 turns dropped and listed in the panel; engine prompt 35,378. A question over the budget (8,300 tokens) gives a clear error.
- Stop (real socket close) frees the server in 0.1 s; New chat and refresh behave the same way.
- start.sh: busy llama and tutor ports refuse and print the owner (the process lives on, not killed); missing 9B, incomplete 27B (2.26 of 12.04 GB), --mtp on 9b, a bad context dir and an unknown argument give clear errors; run from "/" works; SIGTERM stops both its own processes. The MTP flags (--spec-type draft-mtp, -md) exist in llama-server --help; MTP itself not run.
- Server: path traversal gives 404; foreign Host gives 403; foreign Origin gives 403; bad JSON gives 400.
- Page: CSP is default-src none (script, style, font, img, connect self only); vendor files have only XML namespace URLs; the KaTeX fonts (60 files) are present and every font in the CSS exists. KaTeX with throwOnError found 0 errors in 99 math strings in the notes and 1,327 in the paper's main JSON.
- ingest data (read only, did not re-run): 6 papers, no lost lines in 5 and 1 line in 2611.20423 (a 629-word bullet split across chunks, text kept); max chunk 350 words.

## Not tested (usage limit)

Real headless-browser render and XSS execution (the browser was in use by another agent), 27B and MTP runs, re-running uv run ingest.py, a very long chat in the UI, empty question in the UI (the server answers "last message must be from the user"), paste with script or HTML in the UI, malformed tool calls beyond the one case seen, and the 9B conversation with a real 2,500-token tool result cap at the 4-call limit (done once: 4 calls ran, final prompt 32,023).

Left running: nothing.
