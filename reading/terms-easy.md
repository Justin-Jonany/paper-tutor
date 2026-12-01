# Terms for "Equal Ranking Quality, Different Decisions" (arXiv 2608.26762)

This file explains the terms the paper uses. It is meant to be read next to `paper-easy.md`, which links here. Every worked example is made up for teaching and is marked "Made-up example"; none of them are paper data. Numbers from the paper carry a location in brackets, such as [Table 1] or [Sec 6.4].

## Index

Ranking basics: [candidates, pool and first stage](#pool) · [pointwise, pairwise, listwise, batched pointwise](#pointwise) · [window, round-robin vs contiguous](#window) · [permutation](#permutation) · [logits](#logits) · [grade distribution and expected grade](#expected-grade) · [calibration](#calibration)

Ranking metrics: [nDCG](#ndcg) · [Kendall tau](#kendall-tau) · [Jaccard](#jaccard)

Stability metrics: [threshold / cutoff](#threshold) · [retained set](#retained-set) · [answer flip](#answer-flip) · [pair flip](#pair-flip) · [verdict flip](#verdict-flip) · [tau-PSI](#tau-psi) · [Pool-PSI](#pool-psi) · [mu and delta (order marginal and residual)](#mu-delta) · [tie-break](#tie-break)

The paper's setup: [the symbols B, M, K, T, N](#symbols) · [fixed answer skeleton and readout](#readout) · [frozen consumer](#frozen-consumer)

Training ideas: [distillation](#distillation) · [self-distillation, teacher and student](#teacher-student) · [LoRA](#lora) · [consistency regularization](#consistency) · [OC-SFT loss](#oc-sft-loss) · [single-order and order-averaged distillation](#single-vs-averaged) · [permutation augmentation](#perm-aug)

Statistics: [confidence interval and paired bootstrap](#bootstrap) · [Holm adjustment](#holm)

Method names and baselines: [BSC](#bsc) · [CapCal](#capcal) · [DebiasFirst](#debiasfirst) · [EMA mean-teacher](#ema)

Alphabetical: [answer flip](#answer-flip) · [BSC](#bsc) · [B, M, K, T, N](#symbols) · [calibration](#calibration) · [candidates, pool, first stage](#pool) · [CapCal](#capcal) · [confidence interval](#bootstrap) · [consistency regularization](#consistency) · [contiguous](#window) · [cutoff](#threshold) · [DebiasFirst](#debiasfirst) · [delta](#mu-delta) · [distillation](#distillation) · [EMA mean-teacher](#ema) · [expected grade](#expected-grade) · [frozen consumer](#frozen-consumer) · [grade distribution](#expected-grade) · [Holm adjustment](#holm) · [Jaccard](#jaccard) · [Kendall tau](#kendall-tau) · [listwise](#pointwise) · [logits](#logits) · [LoRA](#lora) · [mu](#mu-delta) · [nDCG](#ndcg) · [OC-SFT loss](#oc-sft-loss) · [order-averaged distillation](#single-vs-averaged) · [pair flip](#pair-flip) · [paired bootstrap](#bootstrap) · [pairwise](#pointwise) · [permutation](#permutation) · [permutation augmentation](#perm-aug) · [pointwise](#pointwise) · [Pool-PSI](#pool-psi) · [readout](#readout) · [retained set](#retained-set) · [round-robin](#window) · [self-distillation](#teacher-student) · [single-order distillation](#single-vs-averaged) · [student](#teacher-student) · [teacher](#teacher-student) · [threshold](#threshold) · [tie-break](#tie-break) · [tau-PSI](#tau-psi) · [verdict flip](#verdict-flip) · [window](#window)

---

## Ranking basics

<a id="pool"></a>
### Candidates, pool and first stage

A candidate is one document (or one response) the scorer has to judge for a query. The pool is the set of candidates for one query. The first stage is the cheap system that builds the pool before the expensive LLM scorer runs. In the paper the first stage is BM25 and the pool is its top 100 documents [Sec 3].

Why it matters here: the paper asks what happens when you keep the pool and the query fixed and only change the order in which the pool is shown to the scorer. If the pool itself changes, that is a different perturbation (see [Pool-PSI](#pool-psi)).

Common mix-up: the pool is not the final answer. The scorer re-orders it, and a threshold or a reader then uses the result.

<a id="pointwise"></a>
### Pointwise, pairwise, listwise, batched pointwise

These describe how many candidates the scorer sees at once and what it returns.

Pointwise: one candidate per call, one score back. Pairwise: two candidates per call, "which is better". Listwise: several candidates per call, and the model writes out a ranked list, with no per-candidate score. Batched pointwise, the paper's setting: several candidates share one prompt, but each still gets its own score. The paper says listwise rerankers "emit a ranked list and no per-candidate score", while batched pointwise "retains both" the shared context and the per-candidate score [Sec 1].

Made-up example: 100 candidates. Pointwise needs 100 calls. All-pairs pairwise needs 100 x 99 / 2 = 4,950 comparisons. Batched pointwise with 20 per prompt needs 100 / 20 = 5 calls.

Common mix-up: "one grade each from a shared prompt" is batched pointwise, not listwise. A listwise model returns a ranking, so it cannot be cut at a score threshold.

<a id="window"></a>
### Window, round-robin vs contiguous

A window is the group of candidates that share one prompt. The paper scores a pool of 100 in five windows of B = 20 [Sec 3]. The partition rule decides which candidates go in which window.

Contiguous: take the pool in first-stage order and cut it into consecutive blocks. Window 1 is ranks 1-20, window 2 is ranks 21-40, and so on. Round-robin: deal candidates out like cards, so each window gets a spread of good and weak ones.

Made-up example: 10 documents ranked 1 to 10, two windows of 5. Contiguous gives {1,2,3,4,5} and {6,7,8,9,10}. Round-robin gives {1,3,5,7,9} and {2,4,6,8,10}. Your ranker's `pool[k::5]` is this round-robin dealing, with 5 batches.

Why it matters: with contiguous windows every window is internally uniform (all strong, or all weak), so a grade of 2 in the top window and a grade of 2 in the bottom window mean different things [Sec 6.2]. Round-robin fixes that and lifts nDCG@10 from 0.370 to 0.422, but leaves retained-set overlap at 0.439 versus 0.443 [Table 1].

Common mix-up: round-robin changes who is in the window. It does not change the order inside the window, which is the thing the paper shuffles.

<a id="permutation"></a>
### Permutation

A permutation is one particular ordering of the same candidates.

Made-up example: three documents A, B, C have 3 x 2 x 1 = 6 orderings. Twenty documents have 20! = 2,432,902,008,176,640,000 orderings, so nobody can test them all. The paper draws M = 10 random ones per query [Sec 3] and treats the differences between them as normal deployment noise, not a worst case.

Common mix-up: shuffling the whole pool before cutting it into windows changes window membership too, not only the order. Shuffling inside windows changes order only. The paper notes its metric shuffles can change companions, so the metric perturbs at least as much as the training penalty does [Sec 4].

<a id="logits"></a>
### Logits

Logits are the raw numbers a language model outputs for each possible next token, before they are turned into probabilities. A softmax turns logits into probabilities that add to 1: probability of token i is e^(logit i) divided by the sum of e^(logit) over all the tokens considered.

Why it matters here: the paper never lets the model write a grade. It reads the logits for the four grade tokens 0, 1, 2, 3 at each candidate's slot and renormalizes over those four [Sec 4]. No sampling, so no temperature.

Made-up example: logits (0, 1, 2, 1) for grades 0, 1, 2, 3. The exponentials are 1, 2.718, 7.389, 2.718, summing to 13.825. Probabilities: 0.072, 0.197, 0.534, 0.197.

<a id="expected-grade"></a>
### Grade distribution and expected grade

The grade distribution is those four probabilities for one candidate. The expected grade is their probability-weighted average: E[g] = sum of g x P(g). The paper divides by 3 to land in [0, 1] and uses that as the score [Sec 4]. Because it is an average, it is near-continuous, so ties are rare: 99.6% of scores within a query and permutation are distinct at B = 20 [Sec B.1].

Made-up example, continuing from above: E[g] = 0 x 0.072 + 1 x 0.197 + 2 x 0.534 + 3 x 0.197 = 1.855. Score = 1.855 / 3 = 0.618. The single most likely grade (the argmax) is 2, which throws away the difference between this candidate and one with E[g] = 2.4. The paper compared the argmax readout with the expected grade and kept the expected grade [Table 2].

Common mix-up: this is a property of reading logits. A judge that writes "7 out of 10" as text has no such distribution.

<a id="calibration"></a>
### Calibration

Calibration means correcting a systematic habit of a scorer, such as a model that leans toward high grades whatever it sees. A common recipe measures what the model outputs for a content-free input and subtracts that from real outputs.

Made-up example, generic illustration of the idea, not the exact recipe of any method: a blank document gets logits (0, 0, 1, 0), a lean toward grade 2. Subtract that from the real document's logits (0, 1, 2, 1) to get (0, 1, 1, 1). Expected grade drops from 1.855 to 1.782.

Why it matters here: a calibration fixes a constant lean, but the paper's problem is that a candidate's score moves with order and companions. The paper tests one calibration method (CapCal) and reports that it improved neither quality nor retained-set overlap measurably [Sec 6.2].

Common mix-up: calibrating scores across windows is a different thing. The paper says rescaling across windows cannot fix the partition effect, since the windows do not differ by an offset [Sec 6.2].

---

## Ranking metrics

<a id="ndcg"></a>
### nDCG

nDCG (normalized discounted cumulative gain) scores a ranked list against human relevance labels. A relevant document near the top counts more than one near the bottom. nDCG@10 looks at the top 10 only. It is divided by the best possible score for that query, so it falls between 0 and 1.

Steps: DCG = sum over positions i of gain / log2(i + 1), where gain is the document's relevance label. Ideal DCG is the DCG of the best possible ordering (labels sorted high to low). nDCG = DCG / ideal DCG. The paper does not state which gain formula it uses; the linear gain below is one common choice, another uses 2^label - 1.

Made-up example: four documents come back in this order with labels 2, 0, 3, 1. DCG = 2/log2(2) + 0/log2(3) + 3/log2(4) + 1/log2(5) = 2 + 0 + 1.5 + 0.431 = 3.931. The ideal order is labels 3, 2, 1, 0: 3 + 2/1.585 + 1/2 + 0 = 3 + 1.262 + 0.5 = 4.762. nDCG = 3.931 / 4.762 = 0.825.

Why it matters here: nDCG reads only the order of the top 10. A threshold reads absolute scores [Sec 1]. So two runs can have the same nDCG and keep different documents.

Made-up example of that: scores in run A are d1 0.80, d2 0.62, d3 0.55, d4 0.40; in run B they are d1 0.80, d2 0.55, d3 0.48, d4 0.40. Both order the documents d1, d2, d3, d4, so nDCG is identical. With a cutoff of 0.5, A keeps {d1, d2, d3} and B keeps {d1, d2}. Same quality score, different decision.

Common mix-up: in response ranking the paper uses nDCG@1, the gain of the single top-ranked response [Sec 5].

<a id="kendall-tau"></a>
### Kendall tau

Kendall tau measures how similar two rankings of the same items are. For every pair of items, check whether both rankings put them in the same order (concordant) or opposite orders (discordant). tau = (concordant - discordant) / total pairs. It is 1 for identical rankings, 0 for unrelated ones and -1 for reversed ones.

Made-up example: rankings A,B,C,D and B,A,D,C. Four items give 6 pairs. The pairs (A,B) and (C,D) are flipped, so 2 are discordant and 4 are concordant. tau = (4 - 2) / 6 = 0.333.

Why it matters here: it is the building block of [tau-PSI](#tau-psi).

Common mix-up: Kendall tau compares full rankings. It is not Jaccard, which compares two sets.

<a id="jaccard"></a>
### Jaccard

Jaccard measures overlap between two sets: size of the intersection divided by size of the union. It is 1 when the sets are identical and 0 when they share nothing.

Made-up example: set one is {a, b, c, d, e}, set two is {a, b, c, f}. Intersection is 3 documents (a, b, c). Union is 6 (a, b, c, d, e, f). Jaccard = 3 / 6 = 0.5.

Why it matters here: the paper averages it over every pair of the M = 10 permutations to get retained-set overlap (see [retained set](#retained-set)). Both sets empty is undefined, so check how an evaluation handles that if you reuse it.

Common mix-up: 0.835 overlap does not mean 16.5% of one set is wrong. It means about one sixth of the union of two sets is not shared.

---

## Stability metrics

<a id="threshold"></a>
### Threshold / cutoff

A threshold (or cutoff) is a score line: keep what scores above it, drop the rest. It is how a review queue or a generation context gets filled from scores. In the paper each collection gets a cutoff tuned for F1, fitted on half of its queries and then measured on the other half, and the cutoff is frozen so reshuffling changes what it admits and not how it was tuned [Sec 5].

Why it matters here: a threshold reads absolute scores. A small shift in one score near the line adds or drops a document, while the same shift barely moves nDCG.

Common mix-up: a threshold on 0 to 1 expected-grade scores is not the same as your ranker's `min_score`, which applies to 0 to 10 judge scores. The idea is the same.

<a id="retained-set"></a>
### Retained set

The retained set is the set of documents a frozen threshold keeps for one query under one permutation. Retained-set overlap is the mean pairwise Jaccard of these sets across permutations. It equals 1 if every order keeps the same documents [Sec F.1].

Made-up example: three permutations keep {a,b,c,d}, {a,b,c,e} and {a,b,e,f}. The three pairwise Jaccards are 3/5 = 0.6, 2/6 = 0.333 and 3/5 = 0.6, whose mean is 0.511. That is the overlap for this query.

Why it matters here: it is the paper's main number for the "threshold" consumer. Single-order distillation has 0.656 and OC-SFT 0.835 [Table 1].

<a id="answer-flip"></a>
### Answer flip

Answer flip is how often a frozen reader gives a different answer when only the order of the scorer's input changes. For each pair of the M permutations, check whether the reader's answers differ, then average over pairs. On QA the reader is fed the scorer's top 5 [Sec 5].

Made-up example: three permutations give the answers "Paris", "Paris", "Lyon". There are 3 pairs; pairs (1,3) and (2,3) disagree. Answer flip = 2 / 3 = 0.667.

Why it matters here: OC-SFT has 0.125 against 0.221 off the shelf and 0.177 for single-order [Table 1, Multi-doc QA, Ans. column]. Lower is better.

<a id="pair-flip"></a>
### Pair flip

A preference-training pipeline picks a chosen response (top-scored) and a rejected one (bottom-scored) for each prompt. Pair flip is how often that chosen/rejected pair differs between two permutations, averaged over pairs of permutations [Sec F.4].

Made-up example: three permutations select (A over D), (A over D), (B over D). Two of the three permutation pairs differ, so pair flip = 2 / 3 = 0.667.

Why it matters here: it shows whether a training label would change with the shuffle. Single-order has 0.869 and OC-SFT 0.661 [Table 1, Response ranking, Pair column].

Common mix-up: a flip does not mean the choice became wrong. It means the choice moved. The paper adds a separate check of whether the top response agrees with the gold label [Table 14].

<a id="verdict-flip"></a>
### Verdict flip

Verdict flip is answer flip for claim verification: the reader decides SUPPORTED, REFUTED or NOT ENOUGH INFO from the scorer's top 5, and verdict flip is how often that label changes across permutations. It is measured on SciFact and Climate-FEVER, the two collections with claim labels, with Granite-4.1-8B as the default reader [Sec 5].

Made-up example: four permutations give SUPPORTED, SUPPORTED, NOT ENOUGH INFO, SUPPORTED. Of 6 pairs, 3 disagree (every pair that includes the odd one). Verdict flip = 3 / 6 = 0.5.

Why it matters here: the Figure 1 example shows one off-the-shelf Qwen3-4B query on Climate-FEVER where both permutations have nDCG@10 0.6131 but the reader says SUPPORTED in one and NOT ENOUGH INFO in the other [Fig 1].

<a id="tau-psi"></a>
### tau-PSI

tau-PSI (presentation-sensitivity index at the ranking level) measures how much a scorer's ranking of the same candidates moves when the order changes. For each query, score the pool under M = 10 random permutations, get M rankings, average the Kendall tau over all pairs of rankings, and convert:

$$\tau\text{-PSI}=\frac{1-\mathrm{mean}_{i<j}\,\tau(r_i,r_j)}{2}$$

It is 0 if every order gives the same ranking, 0.5 if rankings are unrelated, 1 if reversed. Lower is more stable [Sec 3].

Made-up example: three rankings A,B,C,D / B,A,D,C / A,B,D,C. The pairwise taus are 0.333, 0.667 and 0.667; the mean is 0.556. tau-PSI = (1 - 0.556) / 2 = 0.222.

Why it matters here: single-order distillation has 0.209, OC-SFT 0.083, off the shelf 0.298 [Table 1, Passage reranking column].

Common mix-up: it reads rankings, not what a threshold or reader produces. The paper says the two need not rank scorers the same way [Sec 3].

<a id="pool-psi"></a>
### Pool-PSI

Pool-PSI tests a perturbation the training never saw: change which documents are in the pool. The paper picks one document from the top 100, drops it or replaces it with the next first-stage candidate (placed at the end), keeps the order otherwise fixed, and applies the tau-PSI transform (1 - tau) / 2 to the original and perturbed rankings over the documents both pools share [Sec C.1].

Made-up example: original ranking A,B,C,D,E. C is replaced by F at the end. Shared documents: A,B,D,E. Original order of those is A,B,D,E. Perturbed ranking, say, B,A,D,E. One pair is flipped out of 6, so tau = (5 - 1) / 6 = 0.667 and Pool-PSI = (1 - 0.667) / 2 = 0.167.

Why it matters here: it is the answer to "does OC-SFT only fix order?". Single-order has 0.099 and OC-SFT 0.031 [Table 5, Pool-PSI row]. So pool replacement IS tested, and OC-SFT is better on it.

<a id="mu-delta"></a>
### mu and delta (order marginal and residual)

The paper writes the scorer's output for a query x under order pi as f(x, pi) = mu(x) + delta(x, pi) [Sec 3]. Mu is the average score over all orders (the order marginal): the score a perfectly order-proof scorer would give. Delta is what is left: the part that changes only because of the order (the order residual). By construction delta averages to zero across orders.

Made-up example: one document's score under four orders is 0.62, 0.70, 0.58, 0.66. Mu = 0.64. The deltas are -0.02, +0.06, -0.06, +0.02, which add to 0.

Why it matters here: batched self-consistency estimates mu by averaging, at serving time. OC-SFT instead shrinks delta directly, by penalizing its variance in training [Sec 3].

Common mix-up: mu is not the "true relevance". It is the average of the model's own scores, biases included.

<a id="tie-break"></a>
### Tie-break

A tie-break is the rule for ordering candidates with equal scores. It matters when a scorer produces many ties.

Made-up example: scores a 0.9, b 0.7, c 0.7, d 0.5. An order-independent rule (say, by document id) always gives a, b, c, d. A stable sort keeps the input order, so if the input is shuffled to a, c, b, d, the output ranking is a, c, b, d. Kendall tau between those two rankings is (5 - 1) / 6 = 0.667, so tau-PSI = 0.167 from ties alone, with the model doing nothing different.

Why it matters here: GPT-5.4 ties nearly half its candidate pairs. The paper uses an order-independent tie-break and omits its tau-PSI, because tau-PSI would credit the fixed tie order to the model. Under a stable sort GPT-5.4's answer flip goes from 0.094 to 0.200 and pair flip from 0.489 to 0.851 [Table 1 note b]. The authors say the convention they report favours this baseline on those flip columns [App A]. On nDCG@10 the kept rule gives GPT-5.4 0.468 against 0.511 under input-order ties [App A].

---

## The paper's setup

<a id="symbols"></a>
### The symbols B, M, K, T, N

B is the window size: how many candidates share a prompt. Default B = 20 for passage reranking; 10 for QA; 4 for response ranking training [Sec 4]. M is the number of random permutations used to measure instability, M = 10. K is the number of permutations averaged per query at serving time (batched self-consistency), K = 10 in the main comparison. T is the number of shuffled teacher orders averaged into one training label, T = 10 for order-averaged distillation. N is the number of shuffled views per training step in OC-SFT, N = 2 [Sec 4].

Made-up example of cost: five windows per query. One pass is 5 forward passes. K = 10 averaging is 50. OC-SFT serves at K = 1, so 5.

Common mix-up: T and K are independent. T is paid once, offline, in the labels. K is paid on every query, forever [Sec 4].

<a id="readout"></a>
### Fixed answer skeleton and readout

The readout is how a number is pulled out of the model. The paper gives the model a prompt and then a fixed skeleton of text, "[1] Grade: 0 ... [20] Grade: 0", one line per candidate. It makes one forward pass over this text and reads the grade-token probabilities at each slot, never generating a grade [Sec 4, Sec B.1]. The placeholder grades in the skeleton are part of the prompt, so the paper holds them fixed at "Grade: 0", the in-format choice with the best average quality [Sec 6.2]. No other placeholder improved both quality and stability [Sec B.1.1].

Why it matters here: one prompt gives all B scores, the readout cannot skip or repeat a candidate, and there is no sampling noise. It also means results are for this readout, not for a judge that writes scores as text.

<a id="frozen-consumer"></a>
### Frozen consumer

A consumer is whatever uses the scores: a threshold, a reader, a preference model. Frozen means it is held fixed and not retrained for each scorer, so any change in its output comes from the scorer alone [Sec 5]. The paper says a consumer co-adapted to a scorer might absorb some instability, so reported reductions may be smaller in a fully retrained pipeline [App A].

---

## Training ideas

<a id="distillation"></a>
### Distillation

Distillation trains a student model to match the outputs of a teacher model. Instead of a hard label ("relevant / not"), the student gets the teacher's soft score as its target.

Made-up example: the teacher scores three documents 0.9, 0.4, 0.1. The student currently says 0.6, 0.5, 0.2. Squared errors are 0.09, 0.01, 0.01; the mean is 0.0367. Training pushes that number down. The paper's training loss is exactly this kind of mean squared error, averaged over a B = 20 window [Sec 4].

<a id="teacher-student"></a>
### Self-distillation, teacher and student

The student is the model being trained. The teacher produces the target scores. In self-distillation the teacher is the student's own base model (before training) [Sec 5]. The paper's default is self-distillation, so no stronger outside model is needed and gains cannot come from a smarter teacher. They also test larger open teachers and GPT-5.4.

Why it matters here: a stronger teacher buys quality but not stability, so the stability gain comes from the penalty, not the supervision [Sec 6.3].

Common mix-up: the teacher's targets are continuous expected-grade scores under the same readout, not binary relevance labels [Sec 4].

<a id="lora"></a>
### LoRA

LoRA (low-rank adaptation) fine-tunes a model by freezing its weights and training two thin matrices per layer whose product is added to the weight. You train far fewer parameters. The paper trains with LoRA throughout [Sec 5].

Made-up example: one 4096 x 4096 weight has 16,777,216 values. A rank-8 LoRA adds 2 x 4096 x 8 = 65,536 trainable values, about 0.39% of that weight.

You already use LoRA; the only paper-specific point is that the checkpoints and hyperparameters are chosen per model and variant on a held-out split [Sec 5].

<a id="consistency"></a>
### Consistency regularization

Consistency regularization is an old semi-supervised trick: show the model two views of the same input and add a penalty when its outputs on the two views disagree. It needs no extra labels for the penalty. The paper cites Tarvainen and Valpola and Liang et al. [Sec 4].

Why it matters here: the two "views" are two shuffled orders of the same window. The model is told "your score for this candidate should not depend on which order I showed you".

Common mix-up: prior consistency work for permutations stabilized a discrete answer choice. This paper stabilizes a continuous per-document score at the cutoff, which is what a threshold needs [Sec 2].

<a id="oc-sft-loss"></a>
### OC-SFT loss

OC-SFT (order-consistency supervised fine-tuning) adds a consistency penalty to ordinary distillation. In words: score the same window under N shuffled orders. The first view is also compared with the teacher (the relevance anchor). Then every view is pulled toward the average of all views (the order-variance term), weighted by lambda [Sec 4].

$$\mathcal{L}=\underbrace{\mathrm{mean}_d\,(s_1(d)-\tilde y(d))^2}_{\text{relevance anchor}}+\lambda\,\underbrace{\tfrac1N\sum_{i=1}^N\mathrm{mean}_d\,(s_i(d)-\bar s(d))^2}_{\text{order variance}}$$

Here s_i(d) is the student's score for candidate d in view i, the teacher target is y~(d), and s-bar(d) is the mean of the views. The paper uses N = 2. The selected lambda is 5 [Table 10].

Made-up example: a window of 3 candidates, teacher targets (1.0, 0.0, 0.5). View 1 scores (0.9, 0.2, 0.5); view 2 scores (0.7, 0.1, 0.6). View mean is (0.8, 0.15, 0.55). Anchor = (0.01 + 0.04 + 0) / 3 = 0.0167. Order variance: view 1 deviations (0.1, 0.05, -0.05), squared mean 0.005; view 2 has the same squares, 0.005; average 0.005. With lambda = 5 the penalty is 0.025. Total loss = 0.0167 + 0.025 = 0.0417.

Why both terms: without the anchor the model collapses to a consistent but useless scorer. With lambda = 0 the loss is plain single-order distillation [Sec 4].

Common mix-up: only the first view is compared with the teacher, so more views add no teacher supervision. The penalty bounds the score variance. It does not remove it, so the paper's word is "attenuation" [Sec 4].

<a id="single-vs-averaged"></a>
### Single-order and order-averaged distillation

Single-order distillation (plain fine-tuning) trains on the teacher's scores from one teacher order. Order-averaged distillation trains on a label that is the mean of the teacher's scores over T = 10 shuffled orders, computed once, offline [Sec 4].

Made-up example: for one document the teacher scores 0.8, 0.6, 0.7 in three orders. Single-order uses one of them, say 0.8. Order-averaged uses (0.8 + 0.6 + 0.7) / 3 = 0.7.

Why it matters here: they are the two baselines OC-SFT is compared with. Order-averaged needs T = 10 teacher passes against OC-SFT's one, and is less stable on 30K labeled queries than OC-SFT on 1K [Sec 6.3].

<a id="perm-aug"></a>
### Permutation augmentation

Permutation augmentation trains on the same shuffled views as OC-SFT but without the consistency penalty: each view is simply anchored to the teacher target [Sec 5]. As in RankVicuna it feeds shuffled orders as augmented examples [Sec 2, Sec 5].

Made-up example, with the window from the OC-SFT example: view 1 anchor error is 0.0167, view 2's is (0.09 + 0.01 + 0.01) / 3 = 0.0367, so the loss is their mean, 0.0267. Nothing in it asks the two views to agree.

Why it matters here: it closes about two thirds of the tau-PSI gap to OC-SFT [Sec 6.3]. The penalty closes the rest.

---

## Statistics

<a id="bootstrap"></a>
### Confidence intervals and paired bootstrap

A confidence interval is a range that tells you how far to trust a measured difference. If a 95% interval for a gain includes zero, the data does not rule out no gain.

A paired bootstrap builds the interval by resampling. Take the per-query (or per-collection) differences between two systems, draw the same number of them with replacement, compute the mean, repeat thousands of times, and take the 2.5th and 97.5th percentiles of those means. Pairing means each query's difference is computed first, so query difficulty cancels out. The paper uses 20,000 resamples, over collections and then queries [Sec 5, Sec B.4].

Made-up example: per-query differences +0.02, +0.05, -0.01, +0.03, +0.04. Their mean is 0.026. One resample picking items 1, 1, 2, 4, 5 gives mean 0.032; another picking 3, 3, 3, 4, 5 gives 0.008; another picking 2, 2, 4, 5, 5 gives 0.042. Repeat 20,000 times and read the percentiles.

Why it matters here: it is why the paper says "indistinguishable from zero" for the width effect on passage relevance at one permutation [Sec 6.4].

<a id="holm"></a>
### Holm adjustment

When you run several significance tests, some will look significant by luck. Holm's method corrects for that. Sort the p-values from smallest to largest. Compare the smallest with 0.05 / m, the next with 0.05 / (m - 1), and so on. Stop at the first one that fails; it and everything after are not significant.

Made-up example: three tests with p = 0.004, 0.030, 0.040. Thresholds are 0.05 / 3 = 0.0167, 0.05 / 2 = 0.025, 0.05 / 1 = 0.05. The first passes (0.004 < 0.0167). The second fails (0.030 > 0.025), so we stop. Unadjusted, all three would have counted.

Why it matters here: the bold in Table 1 marks OC-SFT leads that pass a Holm-adjusted test against the other trained variants, with adjusted p of at most 0.0013 on all seeds [Sec B.4]. No quality column qualifies [Table 1 caption].

---

## Method names and baselines

<a id="bsc"></a>
### BSC (batched self-consistency)

BSC scores the same pool under K different orders at serving time and averages each candidate's scores. It estimates mu, the order-marginal [Sec 3]. It needs no training, but multiplies serving cost by K.

Made-up example: a candidate scored 0.62, 0.70, 0.58, 0.66 over four orders gets 0.64. With five windows and K = 10 you run 50 passes per query instead of 5.

Why it matters here: BSC at K = 10 on the off-the-shelf scorer has nDCG@10 0.465 and retained-set overlap 0.707 [Table 1]. Its table cells compare four independent ten-permutation ensembles, the unit such a system serves.

<a id="capcal"></a>
### CapCal

CapCal is a content-agnostic logit calibration, applied to the off-the-shelf scorer as a baseline [Sec 5]. In Table 1 it gives nDCG@10 0.372 and retained-set overlap 0.427 against off-the-shelf 0.370 and 0.439 [Table 1]. The paper's summary is that calibration improved neither quality nor retained-set overlap measurably [Sec 6.2]. Its exact recipe is in Lv et al. (2026), not in this paper's main text.

<a id="debiasfirst"></a>
### DebiasFirst

DebiasFirst combines position-aware augmentation (shuffling so the model sees varied positions) with inverse-propensity weighting (IPW). IPW gives more weight to examples that are under-represented in a biased view of the data.

Made-up example of IPW in general: if an example from slot 1 is seen with propensity 0.5 and one from slot 4 with propensity 0.25, their weights are 1 / 0.5 = 2 and 1 / 0.25 = 4.

The paper adapted it to batched score regression. DebiasFirst and permutation augmentation differ only in the weighting and score 0.128 and 0.129 tau-PSI, so the weighting does not measurably help in this port [Sec D.2].

<a id="ema"></a>
### EMA mean-teacher

EMA (exponential moving average) mean-teacher is a generic consistency method: keep a slowly-updated copy of the model as a teacher and pull the student toward it. The teacher's weights are a running average of the student's.

Made-up example: with a decay of 0.9, a teacher weight of 1.0 and a new student weight of 0.6 become 0.9 x 1.0 + 0.1 x 0.6 = 0.96. (The paper's own smoothing setting, alpha = 0.5, is described only as a setting in its Table 10.)

Why it matters here: it closes 71% of the stability gap between single-order and OC-SFT but costs the reader 0.023 exact match on QA [Sec 6.3]. OC-SFT's flip reductions arrive with no measurable accuracy loss [Table 23].
