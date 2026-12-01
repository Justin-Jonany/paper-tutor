# Numbers from "Equal Ranking Quality, Different Decisions" (arXiv 2608.26762)

How to read this file.
Every paper number has a bracketed location. A line starting "derived:" is arithmetic done for you, not a number printed in the paper.
Method names: "Off the shelf" = untrained Qwen3-4B. "Single-order" = single-order distillation, the plain fine-tuning baseline. "Order-averaged" = order-averaged distillation. "Perm. aug." = permutation augmentation. "OC-SFT" = order-consistency supervised fine-tuning, the paper's method. "BSC" = batched self-consistency, averaging scores over 10 permutations at serving time.
Metric names: nDCG@10 and nDCG@1 are ranking quality (higher is better). $\tau$-PSI is order instability (lower is better). "Jaccard" = retained-set overlap, mean pairwise Jaccard of the sets a score threshold keeps under different permutations (higher is better). "Answer flip" and "pair flip" are rates at which the QA answer or the chosen/rejected response pair changes under reordering (lower is better).
Table 1 has exactly these columns per task. It has NO verdict-flip column.
Passage reranking (18 collections): nDCG@10, $\tau$-PSI, Jaccard.
Multi-document QA (3 collections): nDCG@10, $\tau$-PSI, answer flip.
Response ranking (5 collections): nDCG@1, $\tau$-PSI, pair flip.
Basis for Table 1: Qwen3-4B, 10 random permutations, trained rows are 3-seed means [Table 1].

## Table 1, passage reranking (18 collections): nDCG@10, tau-PSI, Jaccard
- Row Off the shelf: nDCG@10 = 0.370; $\tau$-PSI = 0.298; Jaccard = 0.439 [Table 1].
- Row CapCal: nDCG@10 = 0.372; $\tau$-PSI = 0.293; Jaccard = 0.427 [Table 1].
- Row Round-robin: nDCG@10 = 0.422; $\tau$-PSI = 0.297; Jaccard = 0.443 [Table 1].
- Row BSC (x10): nDCG@10 = 0.465; $\tau$-PSI = 0.180; Jaccard = 0.707 [Table 1].
- Row jina-reranker-v3: nDCG@10 = 0.447; $\tau$-PSI = 0.177; Jaccard = 0.667 [Table 1].
- Row GPT-5.4: nDCG@10 = 0.468; $\tau$-PSI not reported (shown as a dash); Jaccard = 0.707 [Table 1].
- Row Single-order: nDCG@10 = 0.449; $\tau$-PSI = 0.209; Jaccard = 0.656 [Table 1].
- Row Order-averaged: nDCG@10 = 0.455; $\tau$-PSI = 0.130; Jaccard = 0.743 [Table 1].
- Row DebiasFirst: nDCG@10 = 0.454; $\tau$-PSI = 0.128; Jaccard = 0.759 [Table 1].
- Row Perm. aug.: nDCG@10 = 0.455; $\tau$-PSI = 0.129; Jaccard = 0.760 [Table 1].
- Row OC-SFT: nDCG@10 = 0.459; $\tau$-PSI = 0.083; Jaccard = 0.835 [Table 1].

## Table 1, multi-document QA (3 collections): nDCG@10, tau-PSI, answer flip
- Row Off the shelf: nDCG@10 = 0.911; $\tau$-PSI = 0.224; answer flip = 0.221 [Table 1].
- Row CapCal: nDCG@10 = 0.911; $\tau$-PSI = 0.222; answer flip = 0.217 [Table 1].
- Row Round-robin: nDCG@10 = 0.911; $\tau$-PSI = 0.224; answer flip = 0.221 [Table 1].
- Row BSC (x10): nDCG@10 = 0.946; $\tau$-PSI = 0.143; answer flip = 0.157 [Table 1].
- Row jina-reranker-v3: nDCG@10 = 0.949; $\tau$-PSI = 0.163; answer flip = 0.172 [Table 1].
- Row GPT-5.4: nDCG@10 = 0.972; $\tau$-PSI not reported; answer flip = 0.094 [Table 1].
- Row Single-order: nDCG@10 = 0.951; $\tau$-PSI = 0.159; answer flip = 0.177 [Table 1].
- Row Order-averaged: nDCG@10 = 0.956; $\tau$-PSI = 0.124; answer flip = 0.149 [Table 1].
- Row DebiasFirst: nDCG@10 = 0.955; $\tau$-PSI = 0.147; answer flip = 0.164 [Table 1].
- Row Perm. aug.: nDCG@10 = 0.955; $\tau$-PSI = 0.148; answer flip = 0.162 [Table 1].
- Row OC-SFT: nDCG@10 = 0.961; $\tau$-PSI = 0.096; answer flip = 0.125 [Table 1].

## Table 1, response ranking (5 collections): nDCG@1, tau-PSI, pair flip
- Row Off the shelf: nDCG@1 = 0.655; $\tau$-PSI = 0.345; pair flip = 0.877 [Table 1].
- Row CapCal: nDCG@1 = 0.657; $\tau$-PSI = 0.338; pair flip = 0.874 [Table 1].
- Row Round-robin: nDCG@1 = 0.658; $\tau$-PSI = 0.347; pair flip = 0.878 [Table 1].
- Row BSC (x10): nDCG@1 = 0.716; $\tau$-PSI = 0.184; pair flip = 0.636 [Table 1].
- Row jina-reranker-v3: nDCG@1 = 0.479; $\tau$-PSI = 0.226; pair flip = 0.685 [Table 1].
- Row GPT-5.4: nDCG@1 = 0.726; $\tau$-PSI not reported; pair flip = 0.489 [Table 1].
- Row Single-order: nDCG@1 = 0.684; $\tau$-PSI = 0.333; pair flip = 0.869 [Table 1].
- Row Order-averaged: nDCG@1 = 0.693; $\tau$-PSI = 0.228; pair flip = 0.724 [Table 1].
- Row DebiasFirst: nDCG@1 = 0.694; $\tau$-PSI = 0.228; pair flip = 0.718 [Table 1].
- Row Perm. aug.: nDCG@1 = 0.696; $\tau$-PSI = 0.223; pair flip = 0.707 [Table 1].
- Row OC-SFT: nDCG@1 = 0.701; $\tau$-PSI = 0.201; pair flip = 0.661 [Table 1].

## Table 1 footnotes
- BSC row: its $\tau$-PSI and decision cells compare four independent ten-permutation ensembles. Every other row compares single permutations, at a tenth of the inference [Table 1 note a].
- GPT-5.4: nearly half its candidate pairs tie. The paper uses an order-independent tie-break [Table 1 note b].
- GPT-5.4 under a stable sort instead: answer flip rises from 0.094 to 0.200, pair flip rises from 0.489 to 0.851 [Table 1 note b].
- GPT-5.4 nDCG@10 under input-order ties: 0.511, against 0.468 under the rule the paper keeps [App A].
- Bold in Table 1 marks a Holm-adjusted lead of OC-SFT over the other trained variants; adjusted p is at most 0.0013 [Sec B.4].

## Derived from Table 1
- derived: 0.422 − 0.370 = 0.052. Round-robin gain in passage-reranking nDCG@10 over Off the shelf. The paper also states 0.052 [Sec 6.2].
- derived: 0.443 − 0.439 = 0.004. Round-robin gain in Jaccard over Off the shelf. Round-robin makes no measurable change in Jaccard: the paired interval [−0.007, +0.016] covers zero [Table 9 block c].
- derived: 0.459 − 0.449 = 0.010. OC-SFT minus Single-order, nDCG@10. The paper says the five trained variants differ by at most 0.010 [Sec 6.1].
- derived: 0.835 − 0.656 = 0.179. OC-SFT minus Single-order, Jaccard [Fig 1b gives span 0.179].
- derived: 0.209 − 0.083 = 0.126. Drop in $\tau$-PSI from Single-order to OC-SFT.
- derived: 0.465 − 0.370 = 0.095. BSC gain in nDCG@10 over Off the shelf.
- derived: 0.835 − 0.707 = 0.128. OC-SFT minus GPT-5.4, Jaccard.
- derived: 0.835 − 0.667 = 0.168. OC-SFT minus jina-reranker-v3, Jaccard.
- derived: 0.177 − 0.125 = 0.052. Single-order minus OC-SFT, QA answer flip.
- derived: 0.869 − 0.661 = 0.208. Single-order minus OC-SFT, response-ranking pair flip.
- derived: 0.661 − 0.489 = 0.172. OC-SFT pair flip is higher than GPT-5.4 under the order-independent tie-break.
- derived: 0.851 − 0.661 = 0.190. GPT-5.4 pair flip is higher than OC-SFT under a stable sort.
- OC-SFT answer flip 0.125 against 0.149 to 0.164 for the three other order-aware trained variants [Sec 1, Table 1 column Ans.].

## Pool replacement (perturbation the training never saw)
Setup: one document replaced by the next first-stage candidate; Qwen3-4B; 15 reranking collections; up to 100 queries each [Table 5].
- Row Pool-PSI (lower is better): Off the shelf = 0.102; Single-order = 0.099; Order-avg. = 0.063; OC-SFT = 0.031 [Table 5].
- Row Top-10 changed: Off the shelf = 74.6%; Single-order = 65.0%; Order-avg. = 51.5%; OC-SFT = 36.3% [Table 5].
- Row Mean change in nDCG@10: Off the shelf = −0.001; Single-order = +0.001; Order-avg. = +0.001; OC-SFT = +0.001 [Table 5].
- derived: 0.099 − 0.031 = 0.068. Pool-PSI drop from Single-order to OC-SFT.

## Same-order reruns and tie-breaks
- Table 26 block b basis: 16 public collections, seed 42, frozen-threshold retained set. Table 26 does not name the scorer; the main student is Qwen3-4B.
- Candidate order held fixed, only engine-call batching changed, width 20: retained-set overlap 0.9848 [Table 26 block b].
- Candidate order held fixed, only engine-call batching changed, width 1: retained-set overlap 0.9797 [Table 26 block b].
- Candidate order changed, width 20: retained-set overlap 0.8353. This is the 16-collection seed-42 value, not the 18-collection 3-seed 0.835 of Table 1 [Table 26 block b].
- The authors write that "ours reproduce 0.985" of the retained set at fixed order [App A], and that open-weight scorers reproduce 0.985 [Sec C.2].
- GPT-5.4 rescoring the same permutation, on one query each from DL19, FiQA and Climate-FEVER only (3 queries), agrees on 0.963 of grades. Its same-order $\tau$-PSI is 0.023 [Sec C.2]. Its same-order retained-set overlap is not measured [App A].

## Serving width and latency
- Passage reranking, OC-SFT nDCG@10: width 1 = 0.459; width 20 = 0.459; one-permutation width effect +0.000; order-averaged width effect +0.020 [Table 16].
- Multi-document QA, OC-SFT nDCG@10: width 1 = 0.918; width 10 = 0.961; one-permutation width effect +0.043 [Table 16, Sec 6.4].
- Response ranking nDCG@1 width effects (one permutation): RewardBench-2 +0.020; Nectar +0.006; PPE-MATH +0.096; PPE MMLU-Pro +0.074; RM-Bench −0.040 [Table 16].
- Pointwise student trained for width 1, served at width 1: nDCG@10 0.466. Batched checkpoint: 0.459. The interval covers zero [Sec 6.4].
- Batched-teacher labels beat pointwise-teacher labels: +0.0291 nDCG@10 at training width 1; +0.0097 at training width 20 [Table 11]. The main text rounds these to 0.029 and 0.010 [Sec 6.4].
- Latency reduction against width 1: the median across the 16 public collections of each collection's per-collection reduction is 51.3% at width 10 and 45.4% at width 20 [Table 31]. Interval at width 20: [42.0, 51.7]. Primary-18 median at width 20: 45.2%. Basis: one L40S GPU, client concurrency 1.
- Median of the raw per-query latencies, public 16: width 1 = 2.239 seconds; width 10 = 1.101 seconds; width 20 = 1.240 seconds [Table 31]. These medians do not give 45.4% directly, because 45.4% is the median of per-collection reductions.
- OC-SFT quality is stable from width 1 to width 30 (nDCG@10 between 0.453 and 0.461) and degrades at width 34 (0.446), 40 (0.345), 50 (0.263) [Table 30].

## Serving-time averaging (K permutations)
- Retained-set overlap, passage reranking, K=1: OC-SFT 0.832; Single-order 0.663; Order-averaged 0.737 [Sec D.6].
- Retained-set overlap, passage reranking, K=10: OC-SFT 0.950; Single-order 0.869; Order-averaged 0.904 [Sec D.6].
- OC-SFT at K=1 beats BSC at K=10 on two of the three consumers; BSC reaches OC-SFT's K=1 pair flip only near K=8 [Fig 4].
- Averaging from K=1 to K=10 raises Off the shelf nDCG@10 by 0.095 and each trained variant by at most 0.035 [Sec D.4].

## Baselines and controls on tau-PSI (Qwen3-4B, 18 collections)
- EMA mean-teacher: $\tau$-PSI 0.119; closes 71.4% of the Single-order to OC-SFT gap [Table 10].
- Order-averaged T=10: $\tau$-PSI 0.130; closes 62.7% [Table 10]. Perm. aug. closes 63.5%; DebiasFirst closes 64.3% [Table 10].
- LoRA dropout 0.20: $\tau$-PSI 0.208; KL-to-base regularization: 0.231 (worse) [Table 10].
- Round-robin vs contiguous partition changes $\tau$-PSI by at most 0.0053 for any of the six listed variants [Table 9 block b]. Sec 6.2 states the same bound rounded up as 0.006.
- Skeleton placeholder "Grade: 0" (chosen) $\tau$-PSI 0.2983; "Grade: 1" 0.2928; "Grade: 2" 0.3348; "Grade: 3" 0.3857 [Table 2].
- OC-SFT removes 96.8% of the residual score variance that is consistent with companion coupling [Sec C.1].

## Per-base and per-task facts
- OC-SFT retained-set overlap gain over Single-order, Qwen3-4B: +0.169. This is the seed-42 value [Table 21]. The 3-seed means in Table 1 give a gap of 0.179 (see derived line above). The two numbers have different bases; the paper does not explain the gap further. Range over 12 bases: +0.106 (Gemma-26B-A4B MoE) to +0.369 (Qwen3-1.7B) [Table 21].
- Positive collection-level gains in 196 of 198 base-collection cells [Sec F.1].
- Consistency weight $\lambda$: passage reranking 5; multi-document QA 3; response ranking 1 [Table 4].
- Training widths: passage reranking 20; multi-document QA 10; response ranking 4 [Table 4].
- LoRA: rank 16, alpha 32, dropout 0.05 [Sec B.3]. Two views per window (N=2) [Sec 4].
- Training data: MS MARCO about 30K queries; HotpotQA 30K questions; UltraFeedback about 30.7K prompts [Table 4].
- First-stage candidates: BM25 top 100 for 16 public collections [Table 3]. Two private legal collections, Legal-A (97 queries) and Legal-B (175 queries) [Table 3].
- Different first stages, 13-collection mean $\tau$-PSI of OC-SFT: BM25 0.089; BGE dense 0.089; SPLADE learned-sparse 0.090 [Table 15].
- Qwen3-Reranker-4B start: OC-SFT public-16 nDCG@10 0.51, $\tau$-PSI 0.08, against Off the shelf 0.46 and 0.29 [Table 34].
- Quality and decisions disagree: best-quality and best-overlap systems differ on 11 of 18 collections among seven systems within 0.022 nDCG@10 [Sec 6.1, Table 22].
- Readers: Climate-FEVER verdict flip drops by 0.0263 (Single-order to OC-SFT, Granite-4.1-8B reader); reader accuracy change −0.0036, interval covers zero [Table 23].
- Response ranking gold crossing, binary-gold mean: Off the shelf 0.654; Single-order 0.628; OC-SFT 0.453 [Table 14]. Caveat from the caption: Single-order is seed 42 and OC-SFT is the mean of seeds 42 to 44, so read the ordering, not the size of the gap.
- Cost: about 90 GPU-hours to train the primary student; the whole study about 100,000 GPU-hours [Reproducibility Statement].
