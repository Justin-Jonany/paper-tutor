# Map of the paper "Equal Ranking Quality, Different Decisions" (arXiv 2608.26762)

## Problem
- The paper studies batched pointwise LLM scorers: several candidates share one prompt, and each candidate still gets its own score. [Sec 1]
- Reordering the same candidates changes the scores. [Abstract]
- Scorers are chosen on ranking quality (nDCG@10). Their scores drive decisions: a score threshold, a reader's answer, a chosen/rejected training pair. [Sec 1]
- Main claim: equal ranking quality does not imply equal decisions. [Abstract]
- Five trained scorers within 0.010 nDCG@10 retain sets that overlap by only 0.66–0.84 when reordered, on passage reranking. [Abstract]

## Idea
- Prompt-time fixes do not stabilize decisions. [Sec 6.2]
- Evidence, Qwen3-4B passage reranking: round-robin partitioning raises nDCG@10 from 0.370 to 0.422, yet retained-set overlap (Jacc.) moves only from 0.439 to 0.443. [Table 1, rows Off the shelf and Round-robin]
- Evidence, same setting: CapCal calibration gives nDCG@10 0.372 and Jacc. 0.427. [Table 1, row CapCal]
- The authors therefore train the scorer so its own scores do not depend on order. The method is order-consistency SFT (OC-SFT). [Sec 4]
- OC-SFT penalizes disagreement between one candidate's scores under different orderings. [Abstract]

## Method
- Readout: one forward pass over the prompt plus a fixed answer skeleton. The expected grade over grades 0–3 is the score. No text is generated. [Sec 4]
- OC-SFT trains on N = 2 shuffled views of each window. Loss = squared error to the teacher target on view 1, plus lambda times the variance across views. [Sec 4]
- For passage reranking, lambda is 5. [Table 4, row Consistency weight]
- Primary base: Qwen3-4B with LoRA, trained on about 30K MS MARCO queries. [Sec 5]

## Results (Qwen3-4B, passage reranking, 18 collections)
- Single-order distillation: tau-PSI 0.209, Jacc. 0.656. OC-SFT: tau-PSI 0.083, Jacc. 0.835. [Table 1, rows Single-order and OC-SFT]
- Both have nDCG@10 within 0.010: 0.449 and 0.459. [Table 1, column nDCG@10]
- Batched self-consistency over ten permutations has Jacc. 0.707. One OC-SFT permutation has 0.835. [Table 1, row BSC (×10), column Jacc.]
- Pool replacement Pool-PSI: 0.031 for OC-SFT, 0.099 for single-order distillation. [Table 5, row Pool-PSI]

## Limits stated by the authors
- Two of the 18 reranking collections are proprietary legal collections. [Reproducibility Statement]
- OC-SFT attenuates order dependence. It does not remove it. [Sec 4]
- GPT-5.4 ties nearly half its candidate pairs, so its numbers depend on the tie-break. [Table 1, note b]

## Why it matters
- A comparison of scorers should report what a threshold retains and what a reader answers, not ranking quality alone. [Abstract]
