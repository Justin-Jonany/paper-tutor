# Fact check of context notes vs arXiv 2608.26762 JSON (wave 2, agent 7)

Scope: context/main/{map,sections,terms,numbers,critiques,background}.md, plus ranker.md, justin.md, accesspoint.md, system.md against their sources. qa.md, soars/, numtrace/ not checked. No notes were edited.

Method: Table 1 (all 99 cells, 11 rows x 9 columns) compared by script against the JSON rows: all match, including the dash cells for GPT-5.4 tau-PSI. Other tables (2, 3, 4, 5, 9, 10, 11, 14, 15, 16, 21, 22, 23, 24, 26, 30, 31, 34) read cell by cell against the row and column the note names. Every derived line and toy example recomputed by hand.

## Problems (by severity)

### P1. critiques.md line 21, "favours the baseline" is only true for some columns
Quoted: "The paper's tie-break rule favours the baseline: pair flip 0.489 under the paper's rule against 0.851 under a stable sort [Table 1 note b, App A]."
Source: App A ends "The convention we report is the one that favours the baseline", after saying the rule "also gives it a lower pair-flip rate than OC-SFT" and that the withheld tau-PSI 0.118 "would favour it too". But on nDCG@10 the kept rule gives GPT-5.4 0.468, LOWER than the 0.511 under input-order ties (App A; sections.md line 131 has both numbers). Answer flip is 0.094 vs 0.200 [Table 1 note b]. "Baseline" here means GPT-5.4, not single-order distillation; a 9B model will mix these up.
Replace with: "The authors say their tie-break convention favours GPT-5.4, the comparison baseline, on the flip columns: answer flip 0.094 (0.200 under stable sort), pair flip 0.489 (0.851 under stable sort) [Table 1 note b, App A]. On nDCG@10 the kept rule is lower for GPT-5.4: 0.468 against 0.511 under input-order ties [App A]."

### P2. numbers.md line 86 vs critiques.md line 20, GPT-5.4 same-order floor: two notes disagree, and the probe is tiny
numbers.md: "GPT-5.4 rescoring the same permutation agrees on 0.963 of grades; same-order tau-PSI floor 0.023 [Sec C.2]."
critiques.md: "GPT-5.4's floor is unmeasured, so its overlap is lowered by noise as well as order [App A]."
Source: C.2 measured 0.963 and 0.023 "on one query from each of DL19, FiQA and Climate-FEVER" (3 queries). App A says the floor for retained-set overlap is unmeasured (Table 26 has no GPT-5.4 row). Both statements are true, but a reader will see a contradiction.
Replace numbers.md line 86 with: "GPT-5.4 rescoring the same permutation, on one query from each of DL19, FiQA and Climate-FEVER only, agrees on 0.963 of grades and gives a same-order tau-PSI of 0.023 [Sec C.2]. Its same-order retained-set overlap is not measured [App A]."
Replace critiques.md line 20 end with: "GPT-5.4's same-order retained-set overlap is unmeasured; a 3-query probe gave 0.963 grade agreement [App A, Sec C.2], so its overlap is lowered by noise as well as order."

### P3. critiques.md line 31, "Batching does not help passage relevance" is too strong
Quoted: "Batching does not help passage relevance. One-at-a-time scoring has no order effect and matched on passage relevance: 0.466 against 0.459..."
Source: Sec 6.4 says "On passage relevance at B=20 the width effect is indistinguishable from zero" (one permutation, Table 16 +0.000). With order averaging over K=10 the width effect is +0.020, interval [+0.0063, +0.0429] [Table 16, Table 26 block a]. The 0.466 is "a pointwise student trained for that width" (trained at B=1), not the same checkpoint served at B=1 (that is 0.459, Table 16).
Replace with: "At one permutation, batching does not measurably help passage relevance: a pointwise student trained for B=1 scores 0.466 against 0.459 for the batched checkpoint, on an interval covering zero [Sec 6.4]. Averaging ten permutations adds +0.020 nDCG@10 [Table 16]. Batching's benefit there is speed: ..."

### P4. numbers.md line 113 and line 63, the two Jaccard gaps use different bases (the user asked)
numbers.md line 63: "0.835 - 0.656 = 0.179 ... [Fig 1b gives span 0.179]". Line 113: "+0.169 [Table 21]". Both correct for what they cite, but nothing says why they differ.
Source: Table 1 is the 3-seed mean ("trained rows self-distilled 3-seed means"; Table 22 repeats 0.835 and 0.656 as three-seed means). Table 21 caption: "seed 42, independently selected checkpoints on each base" (one seed). The paper does not state the reason for the 0.010 gap beyond that basis difference.
Add to line 113: "This is the seed-42 value. The 3-seed means in Table 1 give 0.835 - 0.656 = 0.179. The two are different bases; the paper does not explain the gap further." Same for line 134 of sections.md? See P8.

### P5. numbers.md line 85, 0.985 "same-order reproduction" is one scorer, one perturbation, 16 collections
Quoted: "Open-weight scorers reproduce 0.985 of the retained set at fixed order [App A, Table 26]."
Source: Table 26 block (b) basis: "16 public ones at seed 42"; row "B=20, Engine-call batching, fixed candidate order = 0.9848" (B=1 gives 0.9797). The perturbation is engine-call batching, not literally rescoring one order twice. App A says "ours reproduce 0.985"; C.2 says "open-weight scorers ... 0.985". Table 26 does not name which variant. critiques.md line 20 and sections.md line 133 repeat it.
Replace with: "At a fixed candidate order, changing only engine-call batching leaves retained-set overlap at 0.9848 at B=20 and 0.9797 at B=1 (16 public collections, seed 42, Qwen3-4B) [Table 26 block b]. The authors say open-weight scorers reproduce 0.985 [App A, Sec C.2]."
Also note: sections.md line 134 "0.8353" is the 16-collection seed-42 value, not Table 1's 18-collection 3-seed 0.835. Add "(16 public collections, seed 42)".

### P6. sections.md line 128, Sec 7 paraphrase overclaims for calibration
Quoted: "round-robin partitioning and logit calibration did not make any of the three decisions measurably more reproducible, and that OC-SFT did."
Source Sec 7: "round-robin partitioning improved ranking quality without making any of the three decisions measurably more reproducible, while logit calibration improved neither quality nor retained-set overlap." Calibration is tested on retained-set overlap (Sec 6.2); for the other two consumers Table 1 shows CapCal answer flip 0.217 vs 0.221 and pair flip 0.874 vs 0.877, with no interval given.
Replace with: "Round-robin partitioning improved ranking quality without making any of the three decisions measurably more reproducible. Logit calibration improved neither quality nor retained-set overlap. OC-SFT made all three decisions more reproducible [Sec 7]."

### P7. background.md line 13, listwise toy contradicts the paper's taxonomy
Quoted: "Toy: listwise shows A, B, C together and asks for one grade each."
Source: Sec 1: generative listwise rerankers "emit a ranked list and no per-candidate score"; "Batched pointwise scoring ... retains both". One grade each from a shared prompt is the paper's batched pointwise, which map.md line 4 and terms.md line 9 define. Line 10 of background.md ("outputs an order or scores for all of them") blurs the same boundary.
Replace line 13 with: "Toy: listwise shows A, B, C together and asks for a ranked list, such as C, A, B. Batched pointwise (the paper's setting) shows A, B, C together and asks for one grade each."

### P8. Smaller wording and location issues
- sections.md line 134 / numbers.md line 82-84: see P5 for the basis note.
- numbers.md line 72, "[Sec 1, Sec 6.3]": 0.125 versus 0.149-0.164 is stated in Sec 1 only; Sec 6.3 gives no numbers for it. Use [Sec 1, Table 1 column Ans.].
- numbers.md line 61, 'This is the "no decision change" result.': paper says no measurable change; Table 9 block c Jaccard change +0.004, CI [-0.007, +0.016]. Replace with "no measurable change: interval [-0.007, +0.016] covers zero [Table 9 block c]".
- numbers.md line 94-95 vs 95: "cuts median per-query latency by 45.4%" reads as reduction of the median latency, and line 95 gives 2.239 s and 1.240 s, which gives 44.6%. Table 31 says summary rows are equal-collection medians of the per-collection reductions (45.4%, interval [42.0, 51.7]). Replace with "median across the 16 public collections of the per-collection reduction at B=20 is 45.4%; the medians of the raw latencies are 2.239 s and 1.240 s". The same wording applies to sections.md line 122 and critiques.md line 31 ("45% lower per-query latency", which does match Sec 6.4 text).
- critiques.md line 14: "Most reported reductions come with paired bootstrap intervals and Holm-adjusted tests [Sec B.4]". B.4 says Holm adjustment covers the OC-SFT contrasts in Table 1 only (adjusted p <= 0.0013). Replace with "Table 1's OC-SFT leads are Holm-adjusted (p <= 0.0013) [Sec B.4]; intervals are paired bootstraps [Sec 5]".
- critiques.md line 36, "about one sixth of the retained set can differ between orders": 1 - 0.835 = 0.165 is the share of the union of two retained sets that is not shared, not a share of one retained set. Replace with "about one sixth of the union of two retained sets is not shared between orders (1 - 0.835)".
- critiques.md line 21 "pair flip 0.489 ... " ok, see P1. critiques.md line 40 "The gain is stability, not correctness": paper says "no measurable accuracy change/trade-off" [Sec 6.3, Table 23 block d]; fine but add "no measurable accuracy change".
- terms.md line 63 toy: uses the [0,1] scale, but training uses the raw 0-3 grade scale ("The loss uses the raw 0-3 grade scale; lambda is on the grade scale" [App B.3]). Add "(in training the scores are on the 0-3 grade scale)".
- critiques.md line 34: the claim that judges which write scores as text "differ from this readout" is the notes' inference; the paper only says generated rankings can omit or repeat a candidate and that FIRST uses logits differently [Sec 4, Sec B.1]. Mark as Opinion or reword to "A readout from logits differs from a judge that writes scores as text".
- sections.md line 23: "permutation augmentation (as in RankVicuna)" is the Sec 5 wording; Sec 2 only says RankVicuna "distills from shuffled orders". Cite [Sec 2, Sec 5].
- numbers.md line 124 / sections.md line 109 (Table 14): the caption says single-order uses seed 42 and OC-SFT the mean of seeds 42-44, "not matched on seeds, so we read the ordering rather than the size of the difference". Add that caveat; the 0.628 vs 0.453 gap is not a like-for-like size.

## justin.md, ranker.md, accesspoint.md, system.md

Sources read: job-search SKILL.md, resume.md, CV tex, outreach-log.md, why-accesspoint.md, the work-showcase copies in scratchpad a4/ (rank.py, design.md, README.md, judge prompts, SKILL, slides.html), and both public sites (fetched 2026-11-29 through a summariser, so wording not verbatim-proof).

ranker.md: every line checked against rank.py, design.md, README.md, judge_prompt.md, SKILL.md and slides.html. All pass, including pool[k::5], i % 5, k1 1.5, b 0.75, RRF_K 60, defaults (pool 50, batches 5, top 10, --min-score 0 in rank.py, 3 in the skill), prompt versions v2 / acq-v1, judge order (score, then RRF, then stage-1 RRF), unjudged last, the slide scores, the $7 / 5 min and $0.40-0.80 / 2 min lines, and the exact quote "Better, more consistent and cheaper than one at a time, but slower." No Carta wording is involved. Two small points:
- line 46-49: design.md (cited in line 12) says round-robin batches mean "a judge's calibration does not depend on whether it happened to be handed all good or all bad companies". The slides do not say this, so line 46 ("only") is right for the slides, but the notes omit the design.md rationale, which is the same idea as the paper's Sec 6.2 (equal grades in different windows mean different relevance). Add one line quoting design.md so the tutor does not say Justin gave no rationale. Still no consistency claim for round-robin.
- line 3: "small rebuild of the Thema AI acquisition ranker" is right (slide: "This repo is a small rebuild"), but add that production Thema mixed BM25, cosine and a financial score with the LLM score, and the rebuild made the judge lead (slide "Changed on purpose"). Otherwise a model may say the production ranker was judge-first.

justin.md: facts match the skill, resume.md, CV and why-accesspoint.md (dates, 10-person seed-stage, team of 3, 95%, 50% to 95%, 6 million, Gemma-300M LoRA, XGBoost, 20% tighter, $2.29 to $0.24, F1 96.1 to 98.0, $87K / $90k, OSC, FLARE, Loaf, graduation May 2027). Carta rules followed: "worked on", "several document extractors", no tool-call count, no scope beyond one document type for the $87K. Issues:
- line 32 ("Never say one extractor or one document type") and line 37 ("for one full re-run of the backlog of one document type") look like a conflict. The skill allows "one document type (without naming it)" for the $87K only. Add "(line 32 is about the refactor's scope, not the $87K figure)".
- line 40 writes out "SPAs or stock purchase agreements" in a prohibition. A small model can echo words it reads. Replace with "Never name specific legal document types."
- lines 49-54 ("Justin is comfortable with ...") are not stated in the sources; they are inferred from his work (the plan lists them). resume.md supports RRF, BM25, cosine, LoRA, LLM judges, paired t-test, prediction intervals by what he built. Low risk; reword to "Justin has built with ..." if strictness is wanted.
- line 15 "designed and built three agent products" matches resume.md but why-accesspoint.md says "designed and productionized the ranker end to end; heavily involved in the others". Not a conflict in the notes, but the tutor should not say he built all three alone.

accesspoint.md: lines 8, 11-20 match the public sites (problem line, three products, Boston and New York, Apollo, Meta and DeepMind, no names or funding or headcount, SOC 2 Type II underway). Dominic Waltz lines match why-accesspoint.md and outreach-log.md. Slide deck title matches slides.html. Prompts about what Dominic liked are correctly marked not recorded. Issues:
- line 7: venant.ai tagline is given as "Agent-native services for private capital origination and distribution." The fetch of venant.ai returned "Agent-native private capital markets." for both sites, and why-accesspoint.md quotes "Agent-native services for private capital markets." Three versions; none matches line 7. Could not verify; use the why-accesspoint.md wording or re-fetch and quote verbatim.
- line 9 ("runs on the data and systems customers already use, connects the parties to a deal, helps customers close") is attributed to the AccessPoint site; why-accesspoint.md sources it to venant.ai. My fetches did not return it. Unverified; attribute to "the sites" or to venant.ai.
- line 14-16 "team members originated and structured billions of dollars of private capital deals at Apollo": site wording is "in private capital deals"; fine.

system.md: contains every required rule from the plan (answer from notes and paper, cite location, copy numbers with row and column, "not in the paper", claim vs opinion, check critiques.md and search before "not tested", short steps with a small example, don't invent facts about Justin). No Carta wording. It depends on: critiques.md and the Table 5 pointer (line 29, correct: Pool-PSI 0.031 / 0.099 is in Table 5); ranker.md (line 43-44); justin.md and accesspoint.md (lines 41, 47). No claim beyond sources.

## Checked and correct (the items the user asked about)
- Table 1 rows: all 99 cells match (map, sections, numbers).
- Pool-PSI [Table 5]: OC-SFT 0.031, single-order 0.099, row Pool-PSI; off the shelf 0.102, order-avg 0.063. Correct in map.md 27, sections.md 97, numbers.md 76, critiques.md 10. 0.099 - 0.031 = 0.068 correct.
- GPT-5.4 flips: 0.094 -> 0.200 (answer), 0.489 -> 0.851 (pair) [Table 1 note b]. Numbers correct; wording issue is P1.
- "12 bases": Table 21 and Table 35 caption list 12 = 11 dense + the sparse MoE (Gemma-26B-A4B). Qwen3-Reranker-4B is a separate control (Sec 5) and not counted. critiques.md 9 and 50 correct; Table 21 range +0.106 (Gemma-26B-A4B MoE) to +0.369 (Qwen3-1.7B) correct; 196 of 198 correct (Qwen3-1.7B and Gemma-31B each 17/18).
- Table 10 non-monotone line: T=2 0.176, T=3 0.153, T=5 0.161, T=10 0.130; text calls 0.153 the floor over T = 2, 3, 5 [App D.2]. Percentages 71.4, 63.5, 64.3, 62.7 correct.
- "45%" latency: Table 31 Public-16 median row, B=20 reduction 45.4% [42.0, 51.7], B=10 51.3%; one L40S, warm vLLM, concurrency 1. See wording note in P8.
- 0.466 vs 0.459: Sec 6.4 text; Table 28 block b B=1-trained student serve B=1 = 0.466; Table 16 reranking B=1 and B=20 = 0.459. Correct, see P3 for scope. (Aside: Table 28b gives 0.466 -> 0.415, a drop of 0.051, while Sec G.3 text says 0.050. critiques.md 41 repeats the text's 0.050.)
- "11 of 18 collections": Table 22 caption and Sec 6.1 / F.2 text. Correct. I could not recompute it (per-collection quality is in Tables 35, 36 and 32, not tied to the seven systems here).
- "One sixth": see P8.
- Table 1 round-robin: 0.370 -> 0.422 nDCG@10, 0.439 -> 0.443 Jaccard. Correct.
- Derived lines in numbers.md (12 differences), all toy examples in terms.md and background.md (expected grade 1.8/3 = 0.6; Jaccard 2/6; verdict flip 3/6; answer flip 2/3 and 0.25; loss 0.01 and 0.0025; tau-PSI 0.1 and 0.167; nDCG 8.5/8.893 = 0.956; LoRA 32,000; threshold toy Jaccard 0): all recompute correctly.
- Tables 2, 3, 4, 9, 11, 14, 15, 16, 23, 24, 30, 34 cited cells: all match the row and column named. Table 3: Climate-FEVER 1,535 queries, 1,381 with verdict labels (sections.md 67 is fine). Table 23 block a (Climate-FEVER verdict flip 0.0263), block b (HotpotQA answer flip 0.0487), block d (verdict accuracy -0.0036, [-0.0111, +0.0038]) correct.

## Dependencies (lines that need an earlier line to make sense)
- numbers.md lines 14-50 all depend on the method-name key in numbers.md lines 5-6 and the basis line 11.
- numbers.md lines 63 and 113 depend on each other (P4).
- sections.md line 98 ("all 12 bases") depends on terms/critiques naming the 12; sections.md line 62 says "11 dense bases", so a reader needs the Table 21 explanation (11 dense + 1 MoE).
- critiques.md line 21 depends on sections.md lines 131-132 for the nDCG@10 side (P1).
- critiques.md line 20 depends on numbers.md line 86 (P2).
- terms.md line 17 ("strided is the ranker's word") depends on ranker.md; terms.md line 33 and background.md line 14 define batched pointwise, which background.md line 13 contradicts (P7).
- system.md lines 43-44 depend on ranker.md; lines 41 and 47 depend on justin.md and accesspoint.md.

## Counts
Lines checked: about 640 non-empty lines (map 28, sections 115, terms 65, numbers 100, critiques 48, background 45, ranker 53, justin 65, accesspoint 56, system 51; headers and blank lines excluded, bullet lines with several numbers counted once).
Lines with a problem: 22 (P1-P7 plus the 14 items under P8 and the profile-file items; some are suggestions, not errors).
Lines with no problem: the rest, about 600.

## Could not verify
- Whether quality and overlap winners differ on exactly 11 of 18 collections (needs per-collection quality for the same seven systems; only the paper's statement is available).
- The GitHub README claim about the release (critiques.md line 43) is outside the JSON; only the paper side was checked.
- Website wording is from a summarising fetch, not raw HTML (accesspoint.md lines 7 and 9).
- The reason for the 0.010 gap between Table 21 and Table 1 Jaccard (only the basis difference is stated).
- The nDCG gain formula 2^rel - 1 in background.md is general knowledge; the paper does not state its gain function.
- Figures (Fig 1, 3, 4) are not in the JSON as numbers except via captions; claims citing them were checked against caption text only.
