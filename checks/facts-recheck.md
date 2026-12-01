# Fact re-check (independent), 2026-11-29. Report only; nothing edited. Errors only, most serious first.

## qa.md (42 entries, checked against 2608.26762 JSON and ranker.md)
1. line 91 (Does OC-SFT make the scorer fully order-invariant): "about one sixth of the kept documents can differ between orders". 1 - 0.835 = 0.165 is the share of the UNION of two retained sets not shared, not a share of the kept documents [Table 1, Jacc.]. Same error already fixed in critiques.md line 36. Replace: "about one sixth of the union of two retained sets is not shared between orders (1 - 0.835)".
2. line 61 (GPT-5.4 more stable than OC-SFT): "The authors say their convention favours the baseline [App A]". Ambiguous; "baseline" means GPT-5.4 (the comparison scorer), not single-order distillation. App A names only pair flip (lower for GPT-5.4 than OC-SFT, reverses under stable sort). Replace: "The authors say the tie-break convention they report favours GPT-5.4 [App A]; they name pair flip".
3. line 124: "12 base models are trained [Sec 5]". Sec 5 says 11 dense bases plus two controls (MoE Gemma-4 26B-A4B and Qwen3-Reranker-4B). The count of 12 is in the Abstract and Sec 6.3/7 (OC-SFT below order-averaged on "all 12, including the sparse MoE"). Replace location with [Abstract, Sec 6.3, Sec 7].
4. line 55: "Pair flip is high for every scorer in this task." Table 1 Pair column runs 0.489 (GPT-5.4) to 0.878; 0.489 and 0.636 (BSC) are not clearly "high". Not a paper claim. Replace: "Pair flip ranges from 0.489 (GPT-5.4) to 0.878 (Round-robin) [Table 1, column Pair]".
5. line 121: "ranker judges that write scores out differ [Sec 4]". Sec 4 only says the readout cannot omit or repeat a candidate, unlike a generated ranking. The claim about ranker judges is the notes' inference; mark "Opinion:".
6. line 82: reductions 51.3% / 45.4% presented right after the medians 2.239 / 1.101 / 1.240 s. They are medians of per-collection reductions, not computed from those medians (1.240/2.239 gives 44.6%) [Table 31 caption]. Add that clause (numbers.md line 96 has it).
7. line 97: "App H reports a sixteen-collection public mean next to each result". Source: "alongside every per-collection cell" [Reproducibility Statement]. Reword.
8. line 112: slide quote is under the heading "In the production design" (Thema production), not the rebuild; entry does not say so (ranker.md line 48 does).
9. line 115 "The paper does not support it": the slide compares batched judging with one-at-a-time; paper shows one-at-a-time has no order effect, which is consistent with the slide. Soften: "The paper does not test the slide's claim; it shows batched scoring depends on order".
10. line 40: nDCG@1 "asks only whether the top response is right". Sec 5: "normalized relevance gain of the top-ranked response" (graded for Nectar).
Everything else in qa.md (Table 1 cells, Tables 5, 26, 31, 23, 21, 16, App A limits, 0.9848/0.8353, 196 of 198, Fig 4) matched the JSON.

## soars/summary.md (vs 2611.32917 JSON)
All Table 1 cells quoted (Overlap column, original question + sub-query), all Table 2 accuracy/recall/docs-read/calibration cells, dagger status, 10.2% / 63.8%, RQ3 numbers, Sec 3.1.x settings: match.
1. lines 12-13: "Existing rerankers rank only by the agent's sub-query. They ignore the original question" / "also use the first tokens". Sec 1 says "typically rank ... solely based on" and "rely on initial document tokens". Add "typically"; "ignore" -> "overlook".
2. line 66: "SOARS has the highest recall on all four metrics in this setting". Sec 3.2.1: "Under the combined setting" and Oracle is higher (46.3 etc.). Add "among the non-oracle rerankers, with Overlap passages".
3. line 24: "made by TypeSafe AI" comes from the citation "Jev (TypeSafe AI, 2026)" only; fine but state as "cited as".
4. line 87: "Surfaced gold recall barely changes" - paper says "similar"; GPT-5.5 94.4 to 97.8 (+3.4) and Haiku 94.1 to 96.1. Use "is similar (no dagger)".
5. line 49: "[Table 2, rows 'LLM' and '+ SOARS']": "LLM" is the column header; rows are the model names and "+ SOARS". Figures 1 and 2 are not in the JSON, so "efficiency results compare only with and without SOARS" (line 51) rests on text of Sec 3.2.3 only. The core statement (agent experiments compare only vanilla vs +SOARS; other rerankers only in Table 1) IS supported by Sec 3.1.2, 3.1.4, 3.2.1, 3.2.3 and Table 2.
6. Lines that need the previous line: 59-65 (bare numbers, need line 58 column order), 74-79 and 82-84 (need "without then with SOARS" line), 93-94 and 96 (need "results are on BrowseComp-Plus" line 91), 95 ("it reads more evidence"), 127 style none. 
7. line 109-113 Link to Justin: Fact 5 "worked on" ok; Fact 4 cites ranker_SKILL.md and README but the cache key text is in design.md line 170; "integer" is from judge_prompt.md (not cited). Facts match README/design.md/resume.md.
8. line 105 and 116: negative claims ("text does not say whether order changes Jev's scores") true for the JSON.

## numtrace/summary.md (vs 2610.34887 JSON)
Verified: 540 / 12 families / 2,306 / 1,579 / 2,163 / 41,726 / 216 rules (22 / 194) / 24 of 60 / 9 usable groups / Table 3 all quoted cells / Table 4 rows and 67.5-81.8% / Table 11 13F-GROUP and 13F-POS / 172 of 394, 86 / H intervals / 853, 96.1 [94.6, 97.2], 820 / 443 of 444 / 420 = 360 + 60 / Table 9 88.0, 90.6, 80.7 / 131 of 152 / 18 artifact classes / 70.8 to 93.8 (Claude only; in-sample per Limitations "Scorer") / 172 of 224 and 2 of 78 / false-fail ~20%, false-pass ~5% / 36.8, 4.3, 20.8 / 17.4, 17.8, 3.3 / App E.1 example / "support fails whenever value or binding fails" (App F). Carta/design.md/README link lines match their sources.
1. line 105: "six queries of five chunks retrieved all needed chunks for 57% of 512 questions". Source: "offline study with templated queries ... 57% of the 512 questions with scorable evidence". Add "templated" and "with scorable evidence".
2. line 94: "After the fixes, 2 of 78 were": source says "in a new sample" (App G). Add.
3. line 22: binding five fields cited [Sec 2.3]; the check itself is [Sec 3.2 "Binding"]. Add.
4. line 113: "NumTrace goes further than Carta grounding" is the notes' opinion; prefix "Opinion:".
5. Dependence on previous line: 14, 31, 33, 92, 112-113, 117-119 (use "that formula", "the change", "Carta grounding" without restating).

## Fixes from facts.md (items 3)
Table 1 re-run by script: all 99 cells in numbers.md match the JSON (the 3 script "mismatches" were only the dash cells). Fixed correctly: P1 (critiques 21; note App A names pair flip only, "on the flip columns" is a slight extension), P2, P3, P4, P5, P6, P7 and the P8 items I re-read (numbers 61, 72, 95-96, 125; critiques 14, 34, 36, 40; terms 63; sections 23, 109-110, 129-131, 134-140). No new numeric errors found. Remaining small issue: sections.md line 138 says "Qwen3-4B" for Table 26 block b, but the table does not name the scorer (numbers.md line 82 says so; the two notes differ). background.md line 22 gain function 2^rel - 1 is not in the paper (labelled general knowledge, ok).

## Profile files (read at 19:57:16 mtime; re-checked mtimes at 20:03, unchanged)
accesspoint.md: lines 8-19 match both raw HTML pages (fetched with curl). 
1. lines 6-7: both sites show the same hero line "Agent-native private capital markets." and the same HTML title "Agent-native services for private capital markets" (venant.ai: "Agent-native services for private capital origination and distribution." in the body). Line 7 "returned inconsistently ... not quoted" can be replaced with these quotes; the note's claim that only the first site has that tagline is wrong.
justin.md: facts match skill, resume.md, CV, why-accesspoint.md; Carta rules followed.
1. line 37 starts "It is the saving ..." and relies on the previous line; line 15 "designed and built three agent products" vs why-accesspoint.md "designed and productionized the ranker end to end; heavily involved in the others" (source-supported but a model may overstate). Lines 49-54 "comfortable with" are not stated in sources (inferred; plan lists RAG/embeddings/RRF/LoRA only; BM25, cosine, LLM judges added).
ranker.md: all pipeline, defaults, prompt versions, tie order, slide quotes, design.md quote checked against rank.py, README, design.md, slides.html: correct.
1. line 42: "pool of 43 candidates": slide says "cosine rank among 43 candidates" (pool of 50 appears elsewhere for the 101-company DB); say "43 candidates".
system.md: complete against plan rules; no errors.

## Not checked / could not verify
- map.md, terms.md, background.md, sections.md beyond the spot-checks listed; critiques.md lines 11 (Table 7 top-10 claim), 28.
- qa.md GitHub README statement (line 100) and slide claims beyond slides.html text.
- SOARS Figures 1-2 content; "paper has no appendix" (no pdftotext; JSON has no appendix sections).
- Website text verified from raw HTML; slides read as text, not rendered.
