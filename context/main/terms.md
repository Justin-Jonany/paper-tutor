# Terms and symbols: "Equal Ranking Quality, Different Decisions" (arXiv 2608.26762)
Every example marked "toy example, not from the paper" uses invented numbers.

## Setup terms
- Candidate: one document or response to be scored. [Sec 1]
- Pool: the full set of candidates for one query. For reranking, the BM25 top 100. [Sec 3]
- Window or batch: the group of candidates that share one prompt. Symbol $B$ is its size. [Sec 3]
- Width $B$: candidates per prompt. $B=20$ for reranking. $B=1$ is pointwise scoring. [Sec 3]
- Batched pointwise scoring: several candidates in one prompt, one score each. [Sec 1]
- Presentation: one setting of order, partition rule, slot markers and skeleton wording. [Sec 3]
- Presentation dependence: sensitivity of a score to the presentation. [Sec 3]
- Consumer: a downstream component that acts on scores. Three consumers: threshold, reader, preference model. [Sec 1]

## Batching rules
- Contiguous partition: the rank-sorted top 100 is cut into five blocks of 20 in order. [Sec 3]
- Round-robin partition: consecutive first-stage ranks go to different windows. [Sec 6.2]
- Strided batching: strided is the ranker's word (the user's own pipeline); round-robin is the paper's word. Both mean the same idea. The paper gives no slice formula.
- Toy example, not from the paper, illustrating contiguous versus round-robin partition: 10 candidates, 5 windows. Contiguous windows are ranks 1–2, 3–4, 5–6, 7–8, 9–10. Round-robin windows are ranks {1,6}, {2,7}, {3,8}, {4,9}, {5,10}.
- Why it matters: contiguous windows hold candidates of similar relevance, so equal grades in different windows mean different relevance. [Sec 6.2]

## Readout
- Answer skeleton: fixed text "[i] Grade: 0" per slot appended to the prompt. No text is generated. [App B.1]
- Placeholder: the grade token in the skeleton. The paper uses Grade: 0. [Sec 6.2]
- Grade distribution: probabilities P(0), P(1), P(2), P(3) at one slot, renormalized over four grades. [Sec 4]
- Expected grade: $E[g]=\sum_g g\,P(g)$. The score is $E[g]$ normalized to [0,1]. [Sec 4]
- Toy example, not from the paper, illustrating the expected-grade score: P = (0.1, 0.2, 0.5, 0.2) gives E[g] = 0.2 + 1.0 + 0.6 = 1.8. Score = 1.8 / 3 = 0.6.
- Why expected grade: the score is near-continuous, so ties are rare. 99.6% of scores within a query and permutation are distinct. [App B.1]
- On off-the-shelf Qwen3-4B reranking, the argmax grade readout gives nDCG@10 0.3365 against 0.3694 for the expected grade. [Table 2, rows argmax grade and expected grade, column nDCG@10]

## Order dependence
- Order-marginal $\mu_B(x)$: the score averaged over all orders. [Sec 3]
- Order residual $\delta_B(x,\pi)$: the part of the score that changes with order. Its mean over orders is zero. [Sec 3]
- Decomposition: $f_B(x,\pi)=\mu_B(x)+\delta_B(x,\pi)$. [Sec 3]
- Toy example, not from the paper, illustrating order-marginal and residual: a document scores 0.7, 0.5, 0.6 in three orders. $\mu$ = 0.6. Residuals are +0.1, −0.1, 0.0.
- Width effect: $\mu_B-\mu_1$. The gain or loss from scoring a candidate with companions. [Sec 3]
- Presentation channels: order, partition rule, slot markers, skeleton wording. [Sec 3]

## Metrics
- nDCG@10: ranking quality that reads the discounted order of the top ten. [Sec 6.1]
- nDCG@1: normalized gain of the top-ranked response. Used for response ranking. [Sec 5]
- tau-PSI: $\tau\text{-PSI}=\frac{1-\mathrm{mean}_{i<j}\tau(r_i,r_j)}{2}$ over $M=10$ random permutations. [Sec 3]
- tau-PSI is 0 for identical rankings, 0.5 for uncorrelated, 1 for reversed. Lower is better. [Sec 3]
- Toy example, not from the paper, illustrating tau-PSI: mean pairwise Kendall tau = 0.8 gives tau-PSI = (1 − 0.8) / 2 = 0.1.
- Retained set: documents whose score passes a frozen F1-tuned cutoff. The cutoff is fit on half of a collection's queries. [Sec 5]
- Jaccard of the retained set (table column Jacc.): $|A\cap B|/|A\cup B|$, averaged over all permutation pairs. 1 means every permutation keeps the same set. [App F.1]
- Toy example, not from the paper, illustrating Jaccard of the retained set: order 1 keeps {a,b,c,d}. Order 2 keeps {c,d,e,f}. Overlap is 2, union is 6. Jaccard = 2/6 = 0.33.
- Verdict flip: the rate at which two permutations lead the frozen reader to different claim-verification verdicts, averaged over permutation pairs. Measured on SciFact and Climate-FEVER. [Sec 5]
- Toy example, not from the paper, illustrating verdict flip: one claim, 4 permutations, verdicts SUPPORTED, SUPPORTED, SUPPORTED, NOT ENOUGH INFO. There are 6 permutation pairs. 3 pairs differ (the NOT ENOUGH INFO one against each other one). Verdict flip for that claim = 3/6 = 0.5.
- Answer flip (table column Ans.): rate at which two permutations give different QA answers. [Sec 5]
- Pair flip (table column Pair): rate at which two permutations pick different chosen/rejected responses. [Sec 5]
- Flip metrics are averaged over permutation pairs. Lower is better. [Sec 3]
- Toy example, not from the paper, illustrating answer flip: one question, 3 permutations, answers A, A, B. There are 3 pairs: (1,2) same, (1,3) differ, (2,3) differ. 2 of 3 pairs differ, so answer flip = 2/3 = 0.67. For 4 questions with flips 0, 0, 0.67, 0.33, the mean answer flip = 0.25.
- Toy example, not from the paper, illustrating pair flip: one prompt, 2 permutations. Order 1 picks chosen = response 3, rejected = response 1. Order 2 picks chosen = response 3, rejected = response 2. The pair differs, so pair flip = 1 for that prompt.
- Pool-PSI: the tau-PSI transform applied to a ranking before and after one pool candidate is replaced. [App C.1]
- Silver-beta: how much a teacher's grade shifts with candidate order. Lower means more order-consistent labels. [App H.4]
- Gold crossing: share of queries where the top response is right under some orders and wrong under others. [App D.6]

## Methods and acronyms
- OC-SFT: order-consistency supervised fine-tuning. The paper's method. [Sec 4]
- Loss: $\mathcal{L}=\mathrm{mean}_d(s_1(d)-\tilde y(d))^2+\lambda\frac1N\sum_i \mathrm{mean}_d(s_i(d)-\bar s(d))^2$. [Sec 4]
- First term: relevance anchor to the teacher target $\tilde y$. Second term: variance of the views' scores around their mean. [Sec 4]
- $N$ = number of views, set to 2. $\lambda$ = consistency weight. [Sec 4]
- Toy example, not from the paper, illustrating the OC-SFT loss: a document scores 0.6 in view 1 and 0.4 in view 2. Mean = 0.5. Variance penalty = ((0.1)^2 + (0.1)^2) / 2 = 0.01. Teacher target 0.55 gives anchor (0.6 − 0.55)^2 = 0.0025. In real training the scores are on the 0–3 grade scale.
- Single-order distillation: train on labels from one teacher order. [Sec 4]
- Order-averaged distillation: train on labels averaged over $T=10$ shuffled teacher orders. [Sec 4]
- Permutation augmentation: train on shuffled views, each anchored to the teacher target, no consistency penalty. [Sec 5]
- DebiasFirst: position-aware augmentation with inverse-propensity weighting. [Sec 5]
- EMA mean-teacher: a consistency method with a moving-average teacher. [App D.2]
- CapCal: content-agnostic logit calibration of the off-the-shelf scorer. [Sec 5]
- BSC: batched self-consistency. Average scores over $K$ permutations at serving. [Sec 3]
- Toy example, not from the paper, illustrating shuffle averaging (BSC): a document scores 0.7, 0.5, 0.6 in K = 3 orders. Average = 0.6.
- Averaging cost: serving time multiplies by $K$. [Sec 1]
- Self-distillation: the teacher is the student's own base model. [Sec 5]
- LoRA: low-rank adapters. Rank 16, alpha 32 here. [App B.3]
- Off the shelf: the untrained base model. [Table 1]
- $K$ = permutations averaged per query at serving. $T$ = teacher permutations averaged into one label. $M$ = permutations used for a metric. [Sec 4]
- Tie-break: rule ordering tied scores. GPT-5.4 ties nearly half its pairs. [Table 1, note b]
