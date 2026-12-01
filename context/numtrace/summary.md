# NumTrace summary (arXiv 2610.34887)

Title: NumTrace: Auditing the Number Provenance of Financial Analyst Agents.
Locations in brackets point to the paper, for example [Table 3] or [Sec 4.2].
Headings without a number are quoted by name, for example [Sec 3, "Binding"].

## Problem
A financial analyst agent can report a number that appears in a filing but belongs to the wrong account. [Abstract]
The wrong account means a wrong entity, concept, period, unit, or scope. [Abstract]
A number-in-source check accepts such a claim, because the number appears in the filing. [Sec 1]
A reference-answer check rejects such a claim but does not say why it fails. [Sec 1]
The error is called RNWA, which stands for right number, wrong account. [Sec 1]
Example of RNWA: GPT-6 Astra reported 256 shares as the Point72 group's Take-Two holding. The reference value is 2,854,645. [Fig 1, Sec 1]
In that example, the 256 shares are one member firm's holding. [Sec 1]

## Value, binding, support
NumTrace gives each numerical claim three verdicts: pass, fail, or not applicable. [Sec 3.2]
The value verdict asks whether the digits and arithmetic match the cited source. [Sec 3.2]
The binding verdict asks whether the number refers to what the claim says. [Sec 3.2]
The support verdict asks whether the cited source is authoritative (a primary filing, not superseded) and backs the number and its binding. [Sec 3.2]
The value check ignores scale and sign. A claim of "$0.54 million" for a printed $542 passes value and fails binding on unit. [Sec 3, "Value"]
The binding check compares five fields: entity, concept, period, unit, scope. [Sec 2.3; the check itself is in Sec 3.2, "Binding"]
In Form 13F, the scope field separates a filer from a co-filing group. [Sec 2.3]
In deferred compensation, the scope field separates an executive, a plan, and a company. [Sec 2.3]
The support check fails whenever the value check or the binding check fails. [App F, "How to read a box"]

## RNWA formula
A claim has an RNWA error when it passes the value check and fails the binding check. [Sec 3, "RNWA errors"]
The RNWA rate is $\widehat{r}_{\mathrm{RNWA}} = \frac{|\{i \in \mathcal{S} : V_i = 1,\ B_i = 0\}|}{N} = \frac{1}{N}\sum_{i \in \mathcal{S}} V_i (1 - B_i)$. [Sec 3, "The RNWA rate as a joint error rate", Eq 1]
In that formula, $\mathcal{S}$ is the set of scored claims and $N = |\mathcal{S}|$. [Sec 3, "The RNWA rate as a joint error rate"]
In the RNWA rate formula, $V_i = 1$ means the value check passes and $B_i = 1$ means the binding check passes. [Sec 3, "The RNWA rate as a joint error rate"]
The identity $1 - \overline{VB} = (1 - \overline{V}) + \widehat{r}_{\mathrm{RNWA}}$ holds. [App E.1, Eq 2]
The RNWA rate equals the value-only pass rate minus the joint value-and-binding pass rate. [App E.1]
Two sets of claims can both have 90% value and 90% binding pass rates, with RNWA rates of 10% and 0%. [App E.1]

## How the benchmark is built
NumTrace has 540 questions in 12 families over three filing types. [Sec 2]
The NumTrace corpus is a frozen snapshot of 2,163 SEC EDGAR documents, cut into 41,726 chunks. [Sec 2.1]
The NumTrace snapshot has as-of dates from 2022Q3 to 2026Q2. [Sec 2.1]
The NumTrace statement facts are filtered to the freeze date 2026-10-02. [Sec 2.3, "Statement reference answers from XBRL"]
The three filing types are financial statements (120 questions), Item 402(i) deferred compensation (200 questions), and Form 13F holdings (220 questions). [Sec 2.2]
The NumTrace questions have 2,306 answer slots in total. [Sec 2]
The NumTrace questions ask for 1,579 of those slots directly. [Sec 2]
The NumTrace reference answers come from 216 deterministic rules. [Sec 2.3]
Of the 216 rules, 22 follow an external authority and 194 are the authors' own design choices. [Sec 2.3]
The Form 13F traps are unit by filing date, amendments, and group totals that depend on membership. [Sec 2.2]
The 13F-GROUP family draws on 9 usable multi-member groups. [Sec 2.2]
In 24 of the 60 13F-GROUP questions, no other member counts, so the reference equals the filer's own rows. [Sec 2.2]
The agent pipeline has four stages: retrieve, extract, calculate, synthesize. [Sec 2.3, "Pipeline"]
The agent pipeline retrieves with BM25 and returns the top 5 chunks per query. [Sec 2.3, "Pipeline"]
NumTrace tests three agents on all 540 questions: Claude Opus 5.5, GPT-6 Astra, DeepSeek-V4.1-Flash. [Sec 2.3, "Agents"]
Each NumTrace agent has one scored run per question. [Sec 2.3, "Agents"]

## Table 3 (results as percent of scored claims)
Table 3 has the columns Scored, Value, Bind. (binding), Supp. (support), and RNWA. [Table 3]
Claude over all filings has Scored 1,454, Value 99.0, Bind. 93.8, Supp. 92.4, RNWA 6.2. [Table 3, Filing = All, Agent = Claude]
GPT over all filings has Scored 1,347, Value 98.8, Bind. 94.7, Supp. 93.2, RNWA 5.3. [Table 3, Filing = All, Agent = GPT]
DeepSeek over all filings has Scored 1,568, Value 95.2, Bind. 84.6, Supp. 78.1, RNWA 14.9. [Table 3, Filing = All, Agent = DeepSeek]
Claude on Form 13F has Scored 423, Value 97.9, Bind. 81.8, Supp. 79.4, RNWA 18.2. [Table 3, Filing = 13F, Agent = Claude]
GPT on Form 13F has Scored 387, Value 97.7, Bind. 82.7, Supp. 80.4, RNWA 17.3. [Table 3, Filing = 13F, Agent = GPT]
DeepSeek on Form 13F has Scored 492, Value 92.9, Bind. 65.4, Supp. 57.3, RNWA 34.3. [Table 3, Filing = 13F, Agent = DeepSeek]
Claude on financial statements has Bind. 98.2 and RNWA 1.8. [Table 3, Filing = Stmts, Agent = Claude]
Every NumTrace agent passes the value check for at least 91.6% of scored claims in every filing type. [Sec 4.1]
The binding pass rate is lowest on Form 13F, at 65.4–82.7%. [Sec 4.1]

## Table 4 (most failing claims are RNWA)
The RNWA share of failing claims is 82% for Claude, 77% for GPT, and 68% for DeepSeek. [Table 4, row "RNWA share of failing claims"]
The RNWA count over the failing count is 90/110 for Claude, 71/92 for GPT, and 233/345 for DeepSeek. [Table 4, row "RNWA / failing"]
After removing result mismatches, the RNWA share of failing claims is 72% for Claude, 62% for GPT, and 54% for DeepSeek. [Table 4, row "Share excl. result mismatches"]
The abstract range 67.5–81.8% of failing claims is 233/345 and 90/110 from Table 4. [Abstract, Table 4]
Part of the RNWA share comes from the design, because scale errors and result mismatches count as binding errors. [Sec 4.1]

## Co-filing groups
The 13F-GROUP family is the hardest family for every agent. Its binding pass rate is 41.9–48.5%. [Sec 4.2]
The 13F-POS family (one filer's position) has a binding pass rate of 87.8–100%. [Sec 4.2]
On 13F-GROUP, the binding pass rate is 48.5 for Claude, 41.9 for GPT, and 43.0 for DeepSeek. [Table 11, Family = 13F-GROUP, Bind. %]
On 13F-POS, the binding pass rate is 100.0 for Claude, 100.0 for GPT, and 87.8 for DeepSeek. [Table 11, Family = 13F-POS, Bind. %]
The 13F-GROUP family has 11% of the questions but 44% of all RNWA claims (172 of 394). [Sec 4.2]
Half of the 13F-GROUP RNWA claims (86) equal one filer's own position. [Sec 4.2]
Example from NumTrace: Claude reported Jennison Associates' 23,240,649 Broadcom shares as Prudential's group holding. The reference value is 28,526,203. [Sec 4.2]
Resampling by groups gives 13F-GROUP binding intervals of [28.6, 68.1] for Claude, [22.0, 63.9] for GPT, and [28.8, 58.7] for DeepSeek. [App H]

## Human review and scorer debugging
The domain review of reference answers covered 200 questions and 853 slots, with slot accuracy 96.1% [94.6, 97.2] (820 of 853). [Sec 3.4, "Reference answers: domain review"]
The independent re-implementation of the rules agrees on 443 of 444 slots, on 110 sampled questions. [Sec 3.4, "Reference answers: independent re-implementation"]
The expert review of agent claims covered 420 items: 360 claims and 60 unanswered slots. [Sec 3.4, "Expert review of agent claims"]
The weighted binding pass rate over all agents is 88.0% by expert labels and 90.6% by scorer. [Table 9, Agent = All, Verdict = binding]
The weighted binding pass rate for DeepSeek is 80.7% by expert labels. DeepSeek stays lowest. [Table 9, Agent = DeepSeek, Verdict = binding]
Among sampled failing claims, 86% (131 of 152) have RNWA errors in the expert review. [Sec 4.1]
The authors debugged the scorer on a sample of Claude's failing claims. The review found 18 artifact classes, and each was fixed. [Sec 3.4, "Scorer debugging"]
With model outputs unchanged, the scorer fixes raised Claude's binding pass rate from 70.8% to 93.8%. [Sec 3.4, "Scorer debugging"; Sec 4.2, "Debug the scorer"]
The change from 70.8% to 93.8% in the binding pass rate is for Claude only. It does not describe GPT or DeepSeek.
The change from 70.8% to 93.8% is in-sample, because the scorer was fixed after inspecting Claude's outputs. [Limitations, "Scorer"]
Before the scorer fixes, 172 of 224 sampled failures were scorer artifacts. After the fixes, 2 of 78 in a new sample were. [App G]
The authors then applied the frozen scorer unchanged to GPT and DeepSeek. [App G]

## Limits
The 13F-GROUP results rest on 9 usable groups. [Sec 5; Limitations, "Runs and statistics"]
The expert review estimates the scorer's false-fail rate at about 20% for binding and its false-pass rate at about 5%. [Limitations, "Scorer"]
Each NumTrace agent answered each question once, so run-to-run variance is not reported. [Limitations, "Runs and statistics"]
Of the 216 rules, 194 are conventions, and other reasonable conventions would change some reference values. [Limitations, "Reference answers"]
The agent comparison is not like-for-like: two agents run through coding-agent CLIs and one through an API. [Sec 2.3, "Agents"]
The share of claims left unscored is 36.8% for Claude, 4.3% for GPT, and 20.8% for DeepSeek. The paper therefore does not rank the agents. [Sec 4.2, "Report coverage next to accuracy"]
Claude and GPT refuse 17.4% and 17.8% of asked slots. DeepSeek refuses 3.3%. [Sec 4.2, "Report coverage next to accuracy"]
In an offline retrieval study, with templated queries, six queries of five chunks retrieved all needed chunks for 57% of the 512 questions with scorable evidence, but only 10% of 13F-TOP questions. [Sec 2.3, "Retrieval coverage"]
The paper has not tested whether XBRL tags would help agents. [Sec 4.2, "Use structured financial semantics"]

## Link to Justin's work
Wording rules from the job-search skill: say "worked on", never "led". Do not give a tool-call count.
At Carta, Justin worked on bounding-box grounding. A bounding box ties an extracted value to where it sits on the PDF, so reviewers can check it. [resume.md, Carta, "Bounding boxes"]
The Carta method turned LLM citations into short phrases and cosine-matched them to AWS Textract output, which raised bounding-box coverage by 31%. [resume.md, Carta; CV .tex, Work Experience]
Carta grounding and NumTrace both tie a reported number to a location in the source.
Opinion: NumTrace goes further than Carta grounding (tying a number to a source location), because NumTrace also checks that the number means what the claim says.
The demo repo copy stores each extracted value in a table named field_sources. [design.md, field_sources]
The field_sources table has columns raw_value, page_id, source_url, confidence (high, medium, low), and chosen. [design.md, field_sources]
The demo repo keeps every candidate value the parser found, not only the winner, so conflicts stay visible. [design.md; README.md]
The demo repo picks a winner by higher confidence, then source priority, then the most recently fetched page. [design.md, field_sources]
The demo repo README shows a query that lists where a company's employee count came from, with three values, each with its confidence and page type. [README.md, step 5 "Ask where a number came from"]
The demo repo README states the benefit as: any number traces to a URL, and conflicts stay visible. [README.md, tradeoffs table]
The demo repo files describe a source for each number. They do not describe a check that a value's entity, period, unit, or scope is right. That check is NumTrace's binding.
Any further detail of the demo's source-per-number design is not in the sources available for this summary.

## Ten questions and answers
Q1. What is an RNWA error?
A1. RNWA means right number, wrong account. The claim passes the value check and fails the binding check. [Sec 3, "RNWA errors"]
Q2. What are the five binding fields?
A2. The five binding fields are entity, concept, period, unit, and scope. [Sec 2.3]
Q3. What is the RNWA formula?
A3. $\widehat{r}_{\mathrm{RNWA}} = \frac{1}{N}\sum_{i \in \mathcal{S}} V_i (1 - B_i)$. [Sec 3, "The RNWA rate as a joint error rate", Eq 1]
Q4. What did Claude's binding pass rate change from and to after scorer debugging?
A4. Claude's binding pass rate rose from 70.8% to 93.8%. This is Claude's rate only, and it is in-sample. [Sec 3.4, "Scorer debugging"; Limitations, "Scorer"]
Q5. Which question family is hardest?
A5. The 13F-GROUP family is hardest. Its binding pass rate is 41.9–48.5%. [Sec 4.2]
Q6. How many usable groups does 13F-GROUP rest on?
A6. The 13F-GROUP family rests on 9 usable groups, so its rates are uncertain. [Sec 4.2, App H]
Q7. What is DeepSeek's binding pass rate on Form 13F?
A7. DeepSeek's binding pass rate on Form 13F is 65.4%. Claude is 81.8% and GPT is 82.7%. [Table 3, Filing = 13F, Bind.]
Q8. What share of failing claims are RNWA?
A8. The RNWA share of failing claims is 82% for Claude, 77% for GPT, and 68% for DeepSeek. [Table 4, row "RNWA share of failing claims"]
Q9. Does the number-in-source check catch the Point72 error?
A9. No. The number 256 appears in the filing, so the number-in-source check passes it. [Sec 1]
Q10. How were the reference answers validated?
A10. A domain reviewer checked 853 slots and found 96.1% accuracy. A programmer re-implemented the rules and matched 443 of 444 slots. [Sec 3.4]
