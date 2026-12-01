# Section guide: "Equal Ranking Quality, Different Decisions" (arXiv 2608.26762)
Table 1 convention: the base model is Qwen3-4B, M = 10 random permutations. Task names: reranking = passage reranking (18 collections), QA = multi-document QA (3), response = response ranking (5). [Table 1]

## Abstract and Sec 1 Introduction
Claim:
- The paper claims that equal ranking quality does not imply equal decisions for batched pointwise scorers. [Abstract]
- Five trained scorers within 0.010 nDCG@10 on passage reranking retain sets that overlap by only 0.66–0.84 under reordering. [Abstract]
How it works:
- Batched pointwise scoring keeps a per-candidate score and a shared prompt. [Sec 1]
- The shared prompt makes each score depend on the whole prompt. The paper calls this presentation dependence. [Sec 1]
- Three consumers act on scores: a threshold, a frozen reader, a preference-pair selector. [Sec 1]
Key numbers:
- Contribution 2: round-robin partitioning gains 0.052 nDCG@10 on passage reranking. [Sec 1]
- Contribution 3: OC-SFT reader answer flip is 0.125, against 0.149–0.164 for three other order-aware objectives. [Sec 1]
Common confusion:
- The paper does not claim ranking quality is bad. It claims ranking quality does not reveal decision stability.

## Sec 2 Related work
Claim:
- Other order-dependence fixes pay their cost at a different stage: serving, labels, training, or architecture. [Sec 2]
How it works:
- Serving fix: batched self-consistency (Korikov et al., 2025) averages per-document scores over permutations. Its cost repeats on every query. [Sec 2]
- Training fixes: DebiasFirst, RankVicuna-style distillation from shuffled orders, and reinforcement learning. [Sec 2, Sec 5]
- Architectural fixes restrict cross-candidate attention. [Sec 2]
Common confusion:
- Earlier consistency-regularization papers stabilize a discrete answer choice. This paper stabilizes a continuous per-document score at a threshold. [Sec 2]

## Sec 3 Presentation dependence and how it is measured
Claim:
- A candidate's score depends on its window, on the companions in that window, and on its position. [Sec 3]
How it works:
- Four presentation channels: candidate order, partition rule, slot markers, answer-skeleton wording. The paper varies only order unless stated. [Sec 3]
- tau-PSI = (1 − mean pairwise Kendall tau between rankings) / 2, over M = 10 random permutations. [Sec 3]
- Score = order-marginal mu plus order residual delta. Width effect = mu at width B minus mu at width 1. [Sec 3]
- Passage reranking splits the first-stage top 100 into five windows of B = 20. [Sec 3]
Common confusion:
- tau-PSI of 0 means every order gives the same ranking. Lower is better. [Sec 3]
- tau-PSI and decision stability need not rank scorers the same way. [Sec 3]

## Sec 4 Where to address order dependence
Claim:
- Penalizing the order residual during training changes decisions more than it changes ranking quality. [Sec 4]
How it works:
- Readout: a fixed skeleton, one forward pass, and the expected grade normalized to [0,1] as the score. Nothing is sampled. [Sec 4]
- The teacher defaults to the student's own base model (self-distillation). [Sec 4]
- Single-order distillation uses labels from one teacher order. Order-averaged distillation uses labels averaged over T = 10 shuffled teacher orders. [Sec 4]
- OC-SFT uses N = 2 views per step. Only the first view carries the teacher target. [Sec 4]
- With lambda = 0, OC-SFT reduces to single-order distillation. Without the relevance anchor, OC-SFT collapses to a consistent but relevance-free scorer. [Sec 4]
Key numbers:
- OC-SFT's two views roughly double the training step cost. [Sec 4]
- The tenfold saving of OC-SFT over order-averaged distillation is in offline teacher labels, not in training compute. [Sec 4]
Common confusion:
- OC-SFT gives attenuation of order dependence, not invariance. [Sec 4]

## Sec 5 Experimental setup
Claim:
- Three tasks test whether the dependence is specific to reranking. [Sec 5]
How it works:
- Passage reranking trains on MS MARCO at B = 20 with about 30K queries and evaluates on 18 collections. [Sec 5]
- Multi-document QA uses HotpotQA with ten passages and two gold, then zero-shot 2WikiMultiHopQA and MuSiQue. [Sec 5]
- Response ranking trains on about 30.7K UltraFeedback prompts with four candidates each. It has five evaluation collections. [Sec 5]
- The primary base is Qwen3-4B, one of 11 dense bases from 1.7B to 32B. [Sec 5]
- Decision metrics: retained-set Jaccard at a frozen F1-tuned cutoff, verdict flip, answer flip, pair flip. [Sec 5]
- Trained rows average 3 seeds. Intervals use paired 95% bootstraps. [Sec 5]
Key numbers:
- The 18 reranking collections are five TREC DL, 11 BEIR and two legal. [Sec 5]
- Climate-FEVER has 1,381 queries with verdict labels. [Table 3, row Climate-FEVER]

## Sec 6.1 Decisions at matched ranking quality
Claim:
- Ranking quality does not predict how far decisions change under reshuffling. [Sec 6.1]
Key numbers, Qwen3-4B passage reranking:
- The five trained variants differ by at most 0.010 nDCG@10. [Sec 6.1]
- Retained-set overlap is 0.656 for single-order distillation and 0.835 for OC-SFT. [Table 1, column Jacc.]
- GPT-5.4 has nDCG@10 0.468 and Jacc. 0.707. [Table 1, row GPT-5.4, columns nDCG@10 and Jacc.]
- Batched self-consistency over ten permutations also has Jacc. 0.707, with nDCG@10 0.465. [Table 1, row BSC (×10)]
- jina-reranker-v3 has Jacc. 0.667 against OC-SFT 0.835. [Sec 6.1]
- Seven single-permutation systems within 0.022 nDCG@10 have different best-quality and best-overlap systems on 11 of the 18 collections. [Sec 6.1]
Common confusion:
- nDCG@10 reads only the discounted order of the top ten. A threshold reads absolute scores, so a small score change near the cutoff changes the retained set. [Sec 6.1]

## Sec 6.2 Channels fixed at prompt construction
Claim:
- Fixes applied before training do not improve decisions. [Sec 6.2]
Key numbers, Qwen3-4B passage reranking:
- Round-robin partitioning: nDCG@10 0.370 to 0.422, Jacc. 0.439 to 0.443. [Table 1, rows Off the shelf and Round-robin]
- CapCal calibration: nDCG@10 0.372, Jacc. 0.427. [Table 1, row CapCal]
- The skeleton placeholder Grade: 0 is held fixed for all scoring. [Sec 6.2]
Common confusion:
- Round-robin raises ranking quality and does not raise decision stability. The paper reports both facts together.

## Sec 6.3 What training changes for the consumers
Claim:
- The consistency penalty moves what the three consumers decide far more than it moves ranking quality. [Sec 6.3]
Passage reranking, Qwen3-4B:
- tau-PSI is 0.209 for single-order distillation and 0.083 for OC-SFT. [Table 1, column tau-PSI]
- Pool-PSI under pool replacement, which OC-SFT never trained on, is 0.099 for single-order distillation and 0.031 for OC-SFT. [Table 5, row Pool-PSI]
- OC-SFT has lower tau-PSI than order-averaged distillation on all 12 bases (11 dense plus one sparse mixture-of-experts). [Sec 6.3, Table 21]
Reader (frozen Granite-4.1-8B):
- Climate-FEVER verdict flip falls by 0.0263 from single-order distillation to OC-SFT. [Table 23, block a]
- Climate-FEVER verdict accuracy changes by −0.0036 with interval [−0.0111, +0.0038], which covers zero. [Table 23, block d]
- HotpotQA answer flip falls by 0.0487 from single-order distillation to OC-SFT. [Table 23, block b]
Multi-document QA, Qwen3-4B:
- Answer flip is 0.177 for single-order distillation, 0.149 for order-averaged distillation and 0.125 for OC-SFT. [Table 1, column Ans.]
- tau-PSI is 0.159, 0.124 and 0.096 in the same three rows. [Table 1, QA column tau-PSI]
Response ranking, Qwen3-4B:
- Pair flip is 0.869 for single-order distillation and 0.661 for OC-SFT. [Table 1, column Pair]
- On RewardBench-2, pair flip is 0.757 for single-order distillation and 0.356 for OC-SFT. [Table 24]
- Gold crossing, mean over binary-gold collections, is 0.628 for single-order distillation (seed 42) and 0.453 for OC-SFT (mean of seeds 42–44). [Table 14, row Binary-gold mean, columns Single-order and OC-SFT Gold cross.]
- The Table 14 caption says the two trained variants are not matched on seeds, so read the ordering, not the size of the gap. [Table 14 caption, App D.6]
Other:
- The EMA mean-teacher closes 71% of the tau-PSI gap and costs 0.023 QA exact match. [Sec 6.3]
Common confusion:
- Pool replacement is tested in the paper. [Table 5]

## Sec 6.4 Serving width and the choice of design
Claim:
- Shared context helps on multi-document QA, not on passage relevance, and varies on response ranking. [Sec 6.4]
Key numbers:
- Multi-document QA, OC-SFT: nDCG@10 0.918 at B = 1 and 0.961 at training width B = 10, a gain of 0.043. [Table 16]
- Response ranking nDCG@1 width effect: PPE-MATH +0.096, RM-Bench −0.040. [Table 16, column Width effect, One permutation]
- Passage reranking: a pointwise student scores 0.466 and the batched checkpoint 0.459, with an interval covering zero. [Sec 6.4]
- OC-SFT on Qwen3-4B: the median across the 16 public collections of the per-collection latency reduction at B = 20 is 45.4%, interval [42.0, 51.7]. [Table 31, row Public-16 median]
Common confusion:
- Scoring one candidate at a time (B = 1) has no order effect by construction. [Sec 3]

## Sec 7 Conclusion
- The paper concludes that scorers equal on ranking quality can still differ in what their consumers decide. [Sec 7]
- Round-robin partitioning improved ranking quality without making any of the three decisions measurably more reproducible. [Sec 7]
- Logit calibration (CapCal) improved neither ranking quality nor retained-set overlap. [Sec 7]
- OC-SFT made all three decisions more reproducible. [Sec 7]

## Appendix pointers
- GPT-5.4 on passage reranking reaches 0.468 nDCG@10 under the order-independent tie-break the paper keeps, and 0.511 under input-order ties. The kept rule is lower for GPT-5.4 on nDCG@10. [App A]
- The authors say the tie-break convention they report favours GPT-5.4, the comparison baseline, on the flip columns. [App A]
- GPT-5.4 answer flip and pair flip rise from 0.094 and 0.489 to 0.200 and 0.851 under stable sorting. [Table 1, note b]
- The authors say open-weight scorers reproduce 0.985 of the retained set at a fixed candidate order. [App A, Sec C.2]
- Table 26 block b (the table does not name the scorer), 16 public collections, seed 42: changing only engine-call batching at fixed order gives overlap 0.9848 at B = 20 and 0.9797 at B = 1. [Table 26, block b]
- Changing candidate order at B = 20 gives retained-set overlap 0.8353 (16 public collections, seed 42, not Table 1's 18-collection 3-seed 0.835). [Table 26, block b]
- Table 1 gives a Jaccard gap of 0.835 − 0.656 = 0.179 (3-seed means). Table 21 gives +0.169 for OC-SFT over single-order distillation on Qwen3-4B (seed 42). The two use different bases. [Table 1, Table 21]
- In the Qwen3-4B mitigation comparison, order-averaged distillation has tau-PSI 0.153 at T = 3 and 0.161 at T = 5. The values are not monotone in T. The text calls 0.153 the floor over T = 2, 3 and 5. [Table 10, rows Order-avg. T=3 and T=5, column Mean tau-PSI]
- EMA closes 71.4% of the tau-PSI gap, permutation augmentation 63.5%, DebiasFirst 64.3%. [Table 10, column % closed]
- Retained-set overlap at K = 10 is 0.950 for OC-SFT and 0.869 for single-order distillation. [App D.6]
- OC-SFT quality is stable from B = 1 through B = 30. [Table 30]
