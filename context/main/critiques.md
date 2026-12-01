# Critiques of "Equal Ranking Quality, Different Decisions" (arXiv 2608.26762)

Use this file before saying the paper did not test something. Search the paper text first.
Paper claims and the model's own opinion must be kept apart. Lines marked "Opinion" are judgments, not paper claims.

## Strengths
- The paper measures decisions, not only rankings. It reports what a score threshold retains, what a reader answers, and which chosen/rejected pair is selected [Sec 3, Sec 5].
- Five trained scorers span only 0.010 nDCG@10 (0.449 to 0.459) yet their retained-set overlap runs from 0.656 to 0.835 [Table 1, Sec 6.1].
- The scale is large: 18 reranking collections, 3 QA collections, 5 response-ranking collections, and 12 base models in three families [Sec 5, Sec H.4].
- The paper tests pool replacement, a perturbation the training never saw. Pool-PSI is 0.031 for OC-SFT against 0.099 for single-order distillation [Table 5, Sec 6.3]. Pool replacement IS tested. Saying otherwise is wrong.
- Several controls rule out artifacts: scores are not collapsed, ties are rare (99.6% of scores within a query are distinct), and top-10 instability also falls [Sec B.1, Table 7].
- The default teacher is the student's own base model, so the gain cannot come from a stronger teacher [Sec 5].
- OC-SFT at one permutation has higher retained-set overlap than ten averaged off-the-shelf permutations: 0.835 against 0.707 [Table 1].
- Table 1's OC-SFT leads over the other trained variants are Holm-adjusted (adjusted p at most 0.0013) [Sec B.4]. Intervals elsewhere are paired bootstraps [Sec 5].

## Limits the authors admit
- Consumers are frozen: the threshold, reader and preference model are not refit to each scorer. A co-adapted pipeline might absorb some instability [App A].
- Preference training itself is not run. Whether the instability survives downstream optimization is untested [App A].
- The shuffles are uniform random draws, so the spreads describe typical, not worst-case, presentations [App A].
- Rescoring one fixed order does not return identical grades for any scorer. The authors write that their scorers reproduce 0.985 of the retained set at fixed order; Table 26 measures this as engine-call batching with order fixed, 16 public collections, seed 42, value 0.9848 [App A, Table 26]. GPT-5.4's same-order retained-set overlap is unmeasured, so its overlap is lowered by noise as well as order [App A]. A probe on 3 queries (one each from DL19, FiQA, Climate-FEVER) gave 0.963 grade agreement and a same-order $\tau$-PSI of 0.023 [Sec C.2].
- GPT-5.4 ties nearly half its candidate pairs [Sec 5]. The authors say their tie-break convention favours GPT-5.4, the comparison baseline, on the flip columns: answer flip 0.094 (0.200 under a stable sort) and pair flip 0.489 (0.851 under a stable sort) [Table 1 note b, App A]. On nDCG@10 the kept rule is lower for GPT-5.4: 0.468 against 0.511 under input-order ties [App A].
- OC-SFT attenuates order dependence; it does not remove it [Sec 4, Sec D.6].
- Quality is not the goal. A pointwise scorer trained in the same pipeline matches the students on nDCG@10, and heavily supervised commercial rerankers exceed them [App A].
- No chain-of-thought is used, so reasoning-intensive retrieval is untested. All collections are English [App A].
- Two of the 18 collections, Legal-A and Legal-B, are private. Others cannot score them. App H reports a 16-collection public mean [Reproducibility Statement, Sec H.1].
- One recurring collection-level cost is ArguAna [App A].
- GPT-5.4 results are less reproducible because the closed model's version can be retired [Ethics Statement].
- Marker renaming (changing the slot labels) is not fixed by OC-SFT training [Sec C.1, Table 6].

## Fair critiques
- At one permutation, batching does not measurably help passage relevance. One-at-a-time scoring has no order effect. A pointwise student trained for width 1 scores 0.466 nDCG@10 against 0.459 for the batched checkpoint, on an interval covering zero [Sec 6.4]. Averaging ten permutations of the batched checkpoint adds +0.020 nDCG@10 over width 1 [Table 16]. Batching's benefit for passage reranking is speed: the median per-collection latency reduction at width 20 is 45.4% on 16 public collections, timed on one L40S at concurrency 1 [Sec 6.4, Table 31]. Jaccard and the other decision columns are not claimed to improve from batching.
- Batching does help multi-document QA: +0.043 nDCG@10 against serving the same checkpoint at width 1 [Sec 6.4, Table 16].
- Round-robin partitioning raises nDCG@10 from 0.370 to 0.422 while Jaccard moves only from 0.439 to 0.443 [Table 1].
- The score is read from the logits of a fixed answer skeleton, with no text generated [Sec 4, Sec B.1]. Opinion: a judge that writes out its scores as text is a different readout, so these results may not carry over to it.
- Placeholder choice matters: quality falls from "Grade: 0" to "Grade: 3" [Table 2, Sec B.1.1]. The paper says position-bias numbers are partly a property of the skeleton [Sec 6.2].
- OC-SFT still leaves Jaccard at 0.835 [Table 1]. derived: 1 − 0.835 = 0.165, about one sixth of the union of two retained sets is not shared between two orders. Opinion: that is better, not solved.
- GPT-5.4 beats OC-SFT on nDCG@10 (0.468 against 0.459) and, under the paper's tie-break, on pair flip (0.489 against 0.661) [Table 1]. Under a stable sort GPT-5.4's pair flip is 0.851 [Table 1 note b].
- The comparison is weighted toward the authors' own setup: self-distillation, one primary base (Qwen3-4B), Qwen3-4B and Granite-4.1-8B readers [Sec 5]. Opinion: external validity to other pipelines is open.
- The BSC baseline row uses four independent ten-permutation ensembles; other rows use single permutations [Table 1 note a].
- OC-SFT does not improve reader accuracy: Climate-FEVER verdict accuracy change −0.0036, interval covers zero [Table 23]. The paper reports no measurable accuracy change [Sec 6.3, Table 23 block d]. The gain is stability, not correctness.
- Training width matters: a student trained at width 1 loses 0.050 nDCG@10 when served wide [Sec G.3 text]. Table 28 block b gives 0.466 to 0.415, which is 0.051 before rounding. Serving past width 30 degrades the checkpoint [Table 30].
- PairRM and Skywork comparisons confound architecture, scale and training data [Sec E.2].
- Release status is unclear. The paper's Reproducibility Statement says the silver labels and the LoRA adapters for 11 dense-base students are released. The GitHub README says the release has no datasets, weights, adapters or silver labels. Both statements are reported as found; the paper text does not explain the difference [Reproducibility Statement].
- The 45% latency figure is the median of per-collection reductions, timed on one L40S GPU with client concurrency 1 [Table 31]. Opinion: other hardware or load may differ.

## Unfair critiques to avoid
- "The paper does not test pool replacement." False. It does [Table 5].
- "OC-SFT makes the scorer perfectly order-invariant." False. The paper calls the result attenuation [Sec 4].
- "OC-SFT improves ranking quality a lot." False. nDCG@10 moves 0.449 to 0.459 against single-order distillation [Table 1].
- "The paper only uses one model." False. 12 bases, 11 dense plus one mixture-of-experts [Sec 5, Sec H.4].
- "The paper has no baselines." False. It compares batched self-consistency, CapCal, DebiasFirst, permutation augmentation, order-averaged distillation, jina-reranker-v3, GPT-5.4 and others [Sec 5].
- "It needs a closed teacher." False. The default teacher is the student's own base [Sec 5]. An open teacher recovers most of the GPT-5.4 advantage [Sec H.4].
- "All the data is public." False. Two legal collections are private [Ethics Statement].
- "The paper says batching is always better." False. The paper says the gain varies by task and collection [Sec 6.4, Table 16].
- "OC-SFT costs ten times more at serving." False. It serves one permutation. Two views roughly double training step cost [Sec 4].
- "Random shuffles are unrealistic." Weak. The authors also test first-stage order: it leaves $\tau$-PSI nearly unchanged [App A, Table 6].
