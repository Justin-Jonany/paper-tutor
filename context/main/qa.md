# Questions and answers about "Equal Ranking Quality, Different Decisions" (arXiv 2608.26762)

Each entry stands alone. Numbers are copied from the paper with their location in brackets. The paper's own scorer is called OC-SFT (order-consistency supervised fine-tuning). The paper uses Qwen3-4B as the main model.

## What is the main claim of the paper?
The paper claims that equal ranking quality does not mean equal decisions. Five trained scorers differ by at most 0.010 nDCG@10 (0.449 to 0.459) [Table 1, passage reranking]. Yet the sets of documents that a score threshold keeps overlap only 0.656 to 0.835 when the candidate order changes [Table 1, column Jacc.]. The paper therefore says a comparison should report decision stability, not only ranking quality [Abstract, Sec 6.1].

## What is presentation dependence?
Presentation dependence means a candidate's score changes with how the prompt is built. Candidates share one prompt, so the score of one candidate depends on the others [Sec 1]. Four prompt properties can vary: candidate order, the rule that splits candidates into windows, the slot markers, and the wording of the answer skeleton [Sec 3]. The paper mainly varies the order.

## What does "decision" mean in this paper?
A decision is what a downstream consumer does with the scores. There are three consumers: a threshold that keeps documents above a cutoff, a reader that answers from the top documents, and a preference model that picks a chosen and a rejected response [Sec 1]. The paper measures how often each output changes when only the candidate order changes [Sec 3].

## How does the paper score candidates in one prompt?
The prompt holds a grading instruction, the query, and B candidates, each tagged [i]. The model must give one integer grade from 0 to 3 per candidate. The paper does not generate the grades. It appends a fixed answer skeleton and reads the probabilities of the four grade tokens at each slot. The score is the expected grade, normalized to [0,1] [Sec 4].

## What is the difference between batched pointwise, pointwise, and listwise scoring?
Pointwise scoring gives one candidate per forward pass and returns a score per candidate. Listwise scoring reads several candidates together but returns a ranked list and no per-candidate score. Batched pointwise scoring reads several candidates together and still returns one score per candidate. The paper studies batched pointwise scoring [Sec 1].

## What is OC-SFT?
OC-SFT is order-consistency supervised fine-tuning. The model scores the same window of candidates under N shuffled orders. A penalty pulls each order's scores toward the mean score of that candidate. The paper uses N=2 [Sec 4]. The paper says OC-SFT attenuates order dependence and does not remove it [Sec 4].

## What is the OC-SFT loss?
The loss has a relevance anchor and an order-variance penalty with weight $\lambda$:
$$\mathcal{L}_{\text{OC-SFT}}=\mathrm{mean}_{d}\,(s_{1}(d)-\tilde{y}(d))^{2}+\lambda\,\frac{1}{N}\sum_{i=1}^{N}\mathrm{mean}_{d}\,(s_{i}(d)-\bar{s}(d))^{2}.$$
Here $s_i(d)$ is the score of candidate $d$ under order $i$. The symbol $\tilde{y}(d)$ is the teacher target. The symbol $\bar{s}(d)$ is the mean over orders. Only the first view carries the anchor [Sec 4].

## How is tau-PSI computed?
For each query, the model scores the candidates under M=10 random permutations. The paper takes the Kendall correlation between every pair of resulting rankings and averages them:
$$\tau\text{-PSI}=\frac{1-\mathrm{mean}_{i<j}\,\tau(r_i,r_j)}{2}.$$
A value of 0 means every order gives the same ranking. A value of 0.5 means the rankings are uncorrelated. Lower is better [Sec 3].

## What is retained-set overlap (the Jacc. column)?
A frozen cutoff, tuned per collection, keeps the documents above a score. The kept documents form the retained set. For each query, the paper computes the Jaccard overlap of the retained sets under different permutations and averages over pairs [Sec 5]. Jaccard is the size of the intersection divided by the size of the union. Higher is better.

## What are answer flip and pair flip?
Answer flip is the rate at which the reader's answer changes between two permutations of multi-document QA candidates. Pair flip is the rate at which the chosen and rejected response pair changes between two permutations of response-ranking candidates. Both are averaged over permutation pairs. Lower is better [Sec 3, Table 1].

## Which ranking metric does each task use?
Passage reranking and multi-document QA use nDCG@10. Response ranking uses nDCG@1 [Table 1]. The first counts the top ten with a rank discount. The second is the normalized relevance gain of the top-ranked response [Sec 5].

## Which columns does Table 1 have, and is there a verdict-flip column?
Table 1 has no verdict-flip column. Passage reranking (18 collections) has nDCG@10, $\tau$-PSI, and Jacc. [Table 1]. Multi-doc QA (3 collections) has nDCG@10, $\tau$-PSI, and Ans. [Table 1]. Response ranking (5 collections) has nDCG@1, $\tau$-PSI, and Pair [Table 1]. Verdict flip appears in Table 23 and in the text of Sec 6.2.

## What does the OC-SFT row of Table 1 say for passage reranking?
In Table 1, the OC-SFT row, under Passage reranking (18): nDCG@10 is 0.459, $\tau$-PSI is 0.083, and Jacc. is 0.835 [Table 1]. In the Single-order row, the same three columns are 0.449, 0.209, and 0.656 [Table 1]. So quality moves 0.010, while Jacc. moves from 0.656 to 0.835.

## How do the five trained variants compare in passage reranking?
In Table 1, column Passage reranking nDCG@10: Single-order 0.449, Order-averaged 0.455, DebiasFirst 0.454, Perm. aug. 0.455, OC-SFT 0.459 [Table 1]. In column Passage reranking Jacc.: Single-order 0.656, Order-averaged 0.743, DebiasFirst 0.759, Perm. aug. 0.760, OC-SFT 0.835 [Table 1]. Quality is nearly flat. Decision stability separates them.

## What does Table 1 say about multi-document QA?
In Table 1, column Multi-doc QA Ans. (answer flip, lower is better): OC-SFT 0.125, Single-order 0.177, Order-averaged 0.149, DebiasFirst 0.164, Perm. aug. 0.162 [Table 1]. In column Multi-doc QA nDCG@10: OC-SFT 0.961 and Single-order 0.951 [Table 1]. The paper states 0.125 against 0.149 to 0.164 for three other order-aware variants [Sec 1].

## What does Table 1 say about response ranking?
In Table 1, column Response ranking Pair (lower is better): OC-SFT 0.661, Single-order 0.869, Off the shelf 0.877 [Table 1]. In column Response ranking nDCG@1: OC-SFT 0.701, Single-order 0.684, jina-reranker-v3 0.479 [Table 1]. Pair flip ranges from 0.489 (GPT-5.4) to 0.878 (Round-robin) [Table 1, column Pair].

## Why is the GPT-5.4 tau-PSI cell a dash?
The paper omits $\tau$-PSI for GPT-5.4 because nearly half of its candidate pairs tie. A tie order fixed by the code would be credited to the model [Table 1 note b]. The paper uses an order-independent tie-break for the other GPT-5.4 numbers. Under a stable sort instead, answer flip rises from 0.094 to 0.200 and pair flip from 0.489 to 0.851 [Table 1 note b].

## Does the paper say GPT-5.4 is more stable than OC-SFT?
It depends on the tie-break. Under the paper's rule, GPT-5.4 pair flip is 0.489 against 0.661 for OC-SFT [Table 1, column Response ranking Pair]. Under a stable sort, GPT-5.4 pair flip is 0.851 [Table 1 note b]. The authors say the tie-break convention they report favours GPT-5.4; they name pair flip [App A]. In passage reranking, GPT-5.4 has Jacc. 0.707 against 0.835 for OC-SFT, and nDCG@10 0.468 against 0.459 [Table 1].

## How does OC-SFT compare with jina-reranker-v3?
In Table 1, column Passage reranking Jacc., jina-reranker-v3 has 0.667 and OC-SFT has 0.835. In column Passage reranking nDCG@10, jina-reranker-v3 has 0.447 and OC-SFT has 0.459 [Table 1]. The paper says jina-reranker-v3 leads OC-SFT on retained-set F1 while trailing on nDCG@10 [Sec 6.1].

## What is the BSC row, and is the comparison fair?
BSC is batched self-consistency: the off-the-shelf scorer is run on ten permutations and the scores are averaged. In Table 1, the BSC (x10) row has Passage reranking nDCG@10 0.465, $\tau$-PSI 0.180, Jacc. 0.707 [Table 1]. Its instability cells compare four independent ten-permutation ensembles. Every other row compares single permutations, at a tenth of the inference [Table 1 note a]. One OC-SFT permutation keeps Jacc. 0.835, above BSC's 0.707 [Table 1].

## Does round-robin partitioning make decisions more stable?
No. Round-robin deals consecutive first-stage ranks to different windows. In Table 1, Round-robin row, Passage reranking nDCG@10 is 0.422 against 0.370 for Off the shelf [Table 1]. The same rows have Jacc. 0.443 against 0.439 [Table 1]. Quality rises by 0.052 [Sec 6.2]. Retained-set overlap changes by 0.004, which is derived arithmetic (0.443 minus 0.439). The paper says round-robin leaves decision stability where it was [Sec 6.2].

## Does the paper test replacing a document in the pool?
Yes. Table 5 tests pool replacement: one document is swapped for the next first-stage candidate. It uses Qwen3-4B on 15 reranking collections [Table 5]. In Table 5, row Pool-PSI (lower is better): Off the shelf 0.102, Single-order 0.099, Order-avg. 0.063, OC-SFT 0.031 [Table 5]. Saying the paper does not test pool replacement is wrong.

## What else does Table 5 report?
In Table 5, row Top-10 changed: Off the shelf 74.6%, Single-order 65.0%, Order-avg. 51.5%, OC-SFT 36.3% [Table 5]. In row Mean change in nDCG@10, every variant is within 0.001 of zero [Table 5]. So replacement changes decisions without changing mean quality.

## What happens if the same order is scored twice?
The scores are not identical. In Table 26 block (b), row Engine-call batching with fixed candidate order at B=20, retained-set overlap is 0.9848. At B=1, it is 0.9797. Changing the candidate order at B=20 gives 0.8353 [Table 26]. The paper says its scorers reproduce 0.985 of the retained set at fixed order [App A]. This is a noise floor.

## Does batching make scoring faster?
Yes. The paper reports median per-query latency for 16 public collections. In Table 31, row Public-16 median: B=1 takes 2.239 seconds, B=10 takes 1.101 seconds, B=20 takes 1.240 seconds [Table 31]. The reductions against B=1 are 51.3% at B=10 and 45.4% at B=20. They are medians of per-collection reductions, not computed from the medians above [Table 31 caption]. Timing used one L40S GPU and client concurrency 1 [Table 31].

## Does batching make scoring more accurate?
It depends on the task. On passage relevance, a pointwise student scores 0.466 nDCG@10 and the batched checkpoint scores 0.459, with an interval covering zero [Sec 6.4]. On multi-document QA, serving at the training width instead of B=1 gains 0.043 nDCG@10 [Sec 6.4]. On response ranking the gain varies by collection and RM-Bench loses [Sec 6.4].

## Does OC-SFT improve ranking quality or reader accuracy?
Not much. Against Single-order, OC-SFT passage nDCG@10 goes from 0.449 to 0.459 [Table 1]. In Table 23, block (d), row Climate-FEVER verdict, the change in reader accuracy from Single-order to OC-SFT is −0.0036, with an interval that covers zero [Table 23]. The gain is stability, not correctness.

## Does OC-SFT make the scorer fully order-invariant?
No. The paper calls the effect attenuation [Sec 4]. OC-SFT still has Jacc. 0.835, so about one sixth of the union of two retained sets is not shared between orders (1 - 0.835) [Table 1]. Opinion: that is better, not solved.

## What limits do the authors state?
The threshold, reader, and preference model are frozen and not refit to each scorer [App A]. Preference training itself is not run [App A]. The shuffles are uniform random draws, not worst cases [App A]. The scorer uses no chain-of-thought, and all collections are English [App A]. Two of the 18 collections, Legal-A and Legal-B, are private [Reproducibility Statement].

## Can anyone reproduce the 18-collection means?
Not fully. Legal-A and Legal-B are proprietary, so others cannot score them. App H reports the sixteen-collection public mean alongside every per-collection cell [Reproducibility Statement]. The GPT-5.4 comparisons are also less reproducible because the provider can retire the model version [Ethics Statement].

## Are the adapters released?
The paper's Reproducibility Statement says it releases the silver labels and the LoRA adapters for the 11 dense-base students. The GitHub README, per the project notes, says the release has no datasets, weights, adapters, or silver labels. The two statements differ. The paper text does not explain the difference. The demo does not use the adapters.

## Does the paper test Claude Haiku or a company-ranking task?
No. The only closed model in the paper is GPT-5.4. The paper does not mention Haiku, acquisition search, or company ranking. It tests passage reranking, multi-document QA, and response ranking. It is not in the paper whether the effect holds for Justin's ranker.

## Does the paper test whether preference training suffers from unstable pairs?
No. The paper measures the chosen and rejected pairs that would feed preference training. It does not train on those labels, and says whether the instability survives downstream optimization is untested [App A].

## How is Justin's ranker different from the paper's setup?
The ranker deals the top 50 candidates into 5 strided batches with pool[k::5], which is round-robin assignment. A Haiku judge writes an integer score from 0 to 10 as JSON text. The paper instead reads grade probabilities from a fixed skeleton and uses expected grade, with no sampling. So the paper's numbers do not transfer directly to the ranker [Sec 4; ranker notes].

## What did Justin's Loom slides claim about batching?
The slide called "Tradeoffs (1)", under the heading "In the production design" (the Thema production system, not the demo rebuild), says round-robin batches give each batch an even mix of strong and weak candidates. Its tradeoff line says batched judging is "Better, more consistent and cheaper than one at a time, but slower." The word "consistent" compares batching with one-at-a-time judging. The slides did not claim round-robin itself is more consistent, and gave no measurement of consistency [ranker notes].

## Does the paper support the slide that batching is more consistent?
The paper does not test the slide's claim; it shows batched scoring depends on order. One-at-a-time scoring has no order effect by design [Sec 3]. Batched scoring depends on order: off-the-shelf Jacc. is 0.439 [Table 1, Off the shelf row, Passage reranking]. The paper also shows round-robin raises nDCG@10 from 0.370 to 0.422 while Jacc. goes from 0.439 to 0.443 [Table 1]. Batching helps speed and sometimes accuracy, not consistency.

## What would a fair test of the ranker look like?
Rerun the same candidate order first, to measure model noise. The paper's same-order overlap is 0.9848 at B=20 [Table 26]. Then change only the order and compare the overlap of kept companies. Any drop beyond the noise is the order effect. The paper does not run this on Justin's ranker.

## What are fair critiques of the paper?
The score readout is a fixed skeleton, and Opinion: ranker judges that write scores out probably differ, because the readout cannot omit or repeat a candidate, unlike a generated ranking [Sec 4]. Placeholder choice matters: the paper says position-bias numbers are partly a property of the skeleton [Sec 6.2]. The main model is one base, Qwen3-4B, with self-distillation [Sec 5]. The GPT-5.4 tie-break moves pair flip between 0.489 and 0.851 [Table 1 note b]. The latency timing comes from one GPU [Table 31].

## What critiques of the paper are unfair?
"The paper does not test pool replacement" is false: Table 5 tests it. "OC-SFT is perfectly invariant" is false: the paper says attenuation [Sec 4]. "OC-SFT raises ranking quality a lot" is false: 0.449 to 0.459 [Table 1]. "It needs a closed teacher" is false: the default teacher is the student's own base [Sec 5]. "It uses only one model" is false: 12 base models are trained [Abstract, Sec 6.3, Sec 7].

## How much does OC-SFT help across base models?
OC-SFT stays below order-averaged distillation in $\tau$-PSI on all 12 base models, including one mixture-of-experts model [Sec 6.3]. For the main Qwen3-4B model, retained-set overlap gain over Single-order is +0.169 [Table 21]. The paper reports positive gains in 196 of 198 base-collection cells [Sec F.1].

## Does OC-SFT beat averaging many permutations at serving time?
On two of three consumers, yes. OC-SFT at one permutation beats BSC at ten permutations on passage retained-set overlap and on multi-document answer flip. On response-ranking pair flip, BSC reaches OC-SFT's one-permutation level only near K=8 [Fig 4, Sec 6.3]. The paper says training and averaging compose [Sec 6.3].

## What is the conclusion the paper wants a reader to take?
A comparison of order-sensitive scorers should report what a threshold keeps and what a reader answers, not ranking quality alone [Abstract]. The paper also says the permutations used to measure $\tau$-PSI are enough to run that measurement [Sec 7].
