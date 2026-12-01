# "Equal Ranking Quality, Different Decisions" in plain words (arXiv 2608.26762)

A reading copy of the paper, in the paper's order. Hard terms get a one-line gloss and a link to `terms-easy.md`. Numbers from the paper carry their location in brackets, such as [Table 1] or [Sec 6.4]. Anything I made up for illustration says so.

## The five-sentence version

When an LLM scores several candidate documents in one prompt, each candidate's score depends on the order and the company it keeps, so shuffling the same candidates changes the scores. A ranking metric such as nDCG barely notices this, but a score threshold, a downstream reader and a preference-label picker all act on the absolute scores, so they change their decisions. The authors show that five scorers within 0.010 nDCG@10 of each other keep sets of documents that overlap only 0.66 to 0.84 when the order is reshuffled [Abstract]. Prompt-time fixes (round-robin windows, logit calibration) do not fix that, and averaging many orders at serving time does, but it multiplies the cost per query. Their method, OC-SFT, trains the model so that its own scores agree across shuffled orders, which cuts decision changes at the cost of one serving pass and about twice the training step cost.

## 1. The problem, and why anyone should care

Imagine you build a company-search tool (this is an illustration, not from the paper). A query goes in, 50 candidate companies come out of retrieval, an LLM judge reads them in batches and gives each a score, and you keep the companies at or above a score of 7. Now run the identical query again, but with the 50 candidates handed to the judge in a different order. If five companies near the line flip from 7 to 6, they drop out of your results. Nobody changed the query or the candidates, and the "ranking quality" may look the same because the best companies are still on top, but the set you returned is different.

That is the paper's point. A scorer is rarely the last step. A threshold admits documents to a review queue or a prompt, a reader answers from the top few, and a preference model's scores decide which response becomes "chosen" and which "rejected" in training data [Sec 1]. These consumers act on the scores, so the output is a decision, not a ranking, and the same query over the same candidates should give the same decision.

Scorers are normally compared on ranking quality ([nDCG](terms-easy.md#ndcg)). The paper argues two scorers can be equal on that and still differ in every one of these decisions [Sec 1].

## 2. How batched pointwise scoring works

There are three common designs. Pointwise scoring gives the model one candidate at a time and gets one score back. Listwise scoring shows several candidates and the model writes out a ranked list, with no per-candidate score. Batched pointwise, the paper's setting, shows several candidates in one prompt and still gets one score per candidate [Sec 1]. Glossary entry: [pointwise, pairwise, listwise, batched pointwise](terms-easy.md#pointwise).

Batched pointwise is attractive because the instruction, the query and the grading rubric are encoded once per call rather than once per candidate, which lowers latency per query [Sec 1].

How a score comes out of the model matters for everything that follows. The model is given the instruction, the query and 20 documents tagged [1] to [20], then a fixed answer skeleton: one line per document that reads "[i] Grade: 0". The model does not write grades. In one forward pass the authors read the probability the model gives to each of the four grade tokens 0, 1, 2, 3 at each slot, then take the expected grade and divide by 3 to get a score between 0 and 1 [Sec 4]. Because no text is sampled, no temperature or seed enters, and the model cannot skip a candidate. See [logits](terms-easy.md#logits), [expected grade](terms-easy.md#expected-grade) and [readout](terms-easy.md#readout).

For passage reranking, the first stage (BM25) gives the top 100 candidates, which are scored in five windows of B = 20 [Sec 3]. A [window](terms-easy.md#window) is just the group that shares one prompt.

## 3. What "order dependence" is

Because the 20 candidates share a prompt, the score of one is conditioned on the whole prompt and not on that candidate alone. The paper calls this presentation dependence [Sec 1].

The prompt has four things that can change while the query and candidates stay the same: the order, the rule that splits the pool into windows, the markers that label the slots, and the wording of the answer skeleton [Sec 3]. Most of the paper varies only the order. A candidate's score depends on which window it lands in, who else is in that window, and where in the window it sits [Sec 3].

They split a score into two parts. Mu is the average score a candidate would get over all orders; the residual delta is what is left, which changes only because of the order [Sec 3]. A scorer that treated its input as a set would have zero residual. See [mu and delta](terms-easy.md#mu-delta).

## 4. How they measure it

They use one metric for the ranking and one set of metrics for the decisions.

For the ranking, tau-PSI. Score each query's candidates under M = 10 random orders, get ten rankings, and average how much each pair of rankings disagrees using [Kendall tau](terms-easy.md#kendall-tau). The result is 0 if every order gives the same ranking, 0.5 if the rankings are unrelated, and 1 if reversed; lower is more stable [Sec 3]. Glossary: [tau-PSI](terms-easy.md#tau-psi).

For the decisions, each consumer has its own rate of change, always measured as the share of pairs of orders that disagree [Sec 3]:

The threshold's output is the [retained set](terms-easy.md#retained-set), the documents above a frozen cutoff, and its stability is the average [Jaccard](terms-easy.md#jaccard) overlap between the retained sets of different orders. The cutoff is tuned for F1 on half the queries of each collection and then frozen, so shuffling changes what it admits and not how it was tuned [Sec 5].

The reader's output is a verdict on claim verification ([verdict flip](terms-easy.md#verdict-flip)) or an answer on QA ([answer flip](terms-easy.md#answer-flip)). Two frozen readers get the scorer's top 5 documents; Granite-4.1-8B is the main one [Sec 5].

The preference model's output is the chosen/rejected pair of responses, and its change rate is [pair flip](terms-easy.md#pair-flip) [Sec 5].

A scorer could keep a decision fixed by getting worse, so each consumer's quality is reported next to its change rate [Sec 3].

## 5. Why equal nDCG hides it

nDCG@10 reads the discounted order of the top ten. A threshold reads absolute scores. So a small score change near the cutoff admits or drops a document, while similarly graded candidates trading places hardly moves nDCG@10 [Sec 6.1]. For a small made-up numeric version, see the nDCG entry in the terms file.

The headline evidence: the five trained variants in Table 1 differ by at most 0.010 nDCG@10 on passage reranking, yet their retained sets overlap by 0.656 under single-order distillation and 0.835 under OC-SFT [Sec 6.1]. The quality gap is tiny and the stability gap is more than an order of magnitude larger.

Two outside systems show the same split. GPT-5.4 beats every variant they trained on nDCG@10 but keeps less of its own retained set than OC-SFT, and jina-reranker-v3 overlaps 0.667 against 0.835 for OC-SFT [Sec 6.1]. Among seven single-permutation systems within 0.022 nDCG@10, different systems win on quality and on overlap on 11 of 18 collections [Sec 6.1].

Figure 1 makes it concrete with one query: the same 100 candidates under two permutations, off-the-shelf Qwen3-4B on Climate-FEVER. nDCG@10 is 0.6131 in both, each retained set holds 5 of 100, the sets differ, and the reader says SUPPORTED in one and NOT ENOUGH INFO in the other [Fig 1].

## 6. The fixes that do not work

Before training anything, the authors test the fixes you could apply at prompt time.

Round-robin windows. With contiguous windows (ranks 1-20, 21-40, and so on) every window is internally uniform, so a grade of 2 in one window means something different from a grade of 2 in another. Dealing ranks out round-robin spreads strong and weak documents across windows. This raises nDCG@10 from 0.370 to 0.422 [Table 1]. But retained-set overlap is 0.439 before and 0.443 after [Table 1], and verdict flip and pair flip do not change measurably either [Sec 6.2]. So the fix repairs a quality problem and leaves the decision problem where it was. See [round-robin vs contiguous](terms-easy.md#window).

Logit calibration. The CapCal method corrects the scorer's habitual lean in its logits. The paper says it improved neither quality nor retained-set overlap measurably [Sec 6.2]; in Table 1 its overlap is 0.427 against 0.439 for no fix [Table 1]. The reason it cannot help much: calibration fixes a constant offset, and the instability is that a candidate's score moves with order and companions. Rescaling across windows cannot fix the partition effect either, because windows do not differ by a constant offset [Sec 6.2]. See [calibration](terms-easy.md#calibration) and [CapCal](terms-easy.md#capcal).

Averaging orders at serving time (batched self-consistency). Score the same pool under K different orders and average. This is the established remedy and it works: with K = 10 on the untrained scorer, retained-set overlap rises to 0.707 and tau-PSI falls to 0.180 [Table 1]. The cost is that serving is multiplied by K, on every query [Sec 1]. For your ranker, that would be ten times the judge calls. See [BSC](terms-easy.md#bsc).

Fixing one order (say, first-stage order) does not help either; it just picks one order-dependent output [Sec 1]. Nor does changing the skeleton's placeholder grade [Sec B.1.1].

## 7. How OC-SFT works

Intuition first. If the model's score for a candidate should not depend on order, then train it that way. Show the model the same window in two shuffled orders, and penalize it whenever the two scores for the same candidate disagree. This is [consistency regularization](terms-easy.md#consistency), an old semi-supervised trick, applied here to a continuous per-document score.

The loss has two parts. The first, the relevance anchor, keeps the scores close to a teacher's scores for the first view, exactly as in ordinary [distillation](terms-easy.md#distillation) with a squared error. The second, the order-variance penalty, takes the average of the model's scores across the views and punishes how far each view sits from that average, weighted by a constant lambda. In words: be right, and be the same in both orders. In symbols, with s_i the scores in view i, the teacher target y, and s-bar the mean over the views:

$$\mathcal{L}=\mathrm{mean}\,(s_1-y)^2+\lambda\cdot\tfrac1N\textstyle\sum_i \mathrm{mean}\,(s_i-\bar s)^2$$

[Sec 4]. The paper uses N = 2 views [Sec 4] and lambda = 5 [Table 10]. A worked toy version is in [OC-SFT loss](terms-easy.md#oc-sft-loss).

Three details are worth knowing. The teacher is by default the student's own base model, called [self-distillation](terms-easy.md#teacher-student), so the gains cannot come from a smarter teacher [Sec 5]. Both terms are needed: with no anchor the model collapses to a consistent but relevance-free scorer [Sec 4]. And the penalty attenuates the order dependence; it does not remove it, since it bounds score variance and does not zero it [Sec 4].

Cost: two views roughly double the training step cost; serving stays at one permutation [Sec 4]. The ways to buy stability differ in where the cost lands: serving-time averaging pays on every query, [order-averaged distillation](terms-easy.md#single-vs-averaged) pays in labels, and OC-SFT pays once in training [Sec 6.3].

## 8. The experiment setup

Tasks. Passage reranking is the main one: trained on MS MARCO at B = 20 and tested on 18 collections (five TREC Deep Learning, 11 BEIR and two internal legal ones) [Sec 5]. Two more tasks, multi-document QA and response ranking, test whether this belongs to the shared prompt and not to reranking alone [Sec 5].

Models. The primary base is Qwen3-4B, one of 11 dense bases across Qwen3, Gemma 4 and Granite 4.1, plus two control bases [Sec 5]. Everything is trained with [LoRA](terms-easy.md#lora).

Compared methods. Untrained: off the shelf, CapCal, round-robin and BSC at K = 10. External: jina-reranker-v3 and GPT-5.4. Trained: single-order and order-averaged distillation, [DebiasFirst](terms-easy.md#debiasfirst) and [permutation augmentation](terms-easy.md#perm-aug), next to OC-SFT [Sec 5].

Measurement. Ten random permutations per query and three training seeds for trained rows [Sec 5]. Intervals are paired bootstraps, and OC-SFT's bold leads in Table 1 are Holm-adjusted [Sec B.4]. See [bootstrap](terms-easy.md#bootstrap) and [Holm adjustment](terms-easy.md#holm).

## 9. The key results

All numbers are for Qwen3-4B on passage reranking unless stated, from Table 1.

Quality is flat across trained variants. Single-order distillation scores 0.449 nDCG@10 and OC-SFT 0.459 [Table 1]. Training for stability cost no ranking quality.

Ranking stability improves a lot. tau-PSI falls from 0.209 (single-order) to 0.083 (OC-SFT) [Sec 6.3]. The off-the-shelf model is at 0.298 [Table 1].

The decisions improve too. Retained-set overlap goes from 0.656 to 0.835 [Table 1]. On QA, answer flip is 0.125 for OC-SFT against 0.149 to 0.164 for three other order-aware objectives [Sec 1]. On response ranking, pair flip falls from 0.869 to 0.661 [Table 1]. So the same reshuffled candidates give the same set, answer and training pair far more often.

Not just order. The training never saw pool changes, yet when one document is replaced, the ranking instability is 0.099 for single-order and 0.031 for OC-SFT [Table 5]. So pool replacement is tested, and OC-SFT is better on it. Marker renaming is the exception: the penalty does not carry over to relabelled slot markers, and a separate marker penalty is needed [Sec C.1].

Across models. OC-SFT stays below order-averaged distillation in tau-PSI on all 12 bases, including the sparse mixture-of-experts one [Sec 6.3]. For retained-set overlap, 196 of 198 base-by-collection cells improve over single-order distillation [Sec F.1].

Versus the other ways of getting stability. Permutation augmentation, which uses the same shuffled views without the penalty, closes about two thirds of the tau-PSI gap [Sec 6.3]. An EMA mean-teacher closes 71% of it but costs the reader 0.023 exact match [Sec 6.3]. So shuffled views alone do not match OC-SFT. Order-averaged distillation on 30K labeled queries is less stable than OC-SFT on 1K [Sec 6.3].

Versus averaging at serving time. The abstract says one OC-SFT permutation retains sets that overlap more than ten averaged off-the-shelf permutations; the numbers are 0.835 against 0.707 [Table 1]. The qualifications matter. OC-SFT at K = 1 beats batched self-consistency at K = 10 on two of the three consumers; BSC catches up only on pair flip, near K = 8 [Fig 4]. And averaging the trained models too still helps: at K = 10, OC-SFT reaches 0.950 overlap, and single-order and order-averaged distillation, at 0.869 and 0.904 on a matched K = 10, each exceed OC-SFT at K = 1 [Sec D.6]. Training and averaging compose.

Reader accuracy does not move measurably: verdict accuracy changes by -0.0036, interval covering zero [Table 23]. The lower verdict flips persist among queries where both variants pick the same five documents [Sec 6.3].

Preference labels. Off the shelf, 0.654 of response-ranking queries (the binary-gold mean) agree with the gold answer under some orders and not others; OC-SFT is at 0.453 [Table 14]. The two trained rows use different seeds, so the paper says to read the ordering, not the size of the gap [Sec D.6].

## 10. Batching versus one candidate at a time

Scoring one candidate at a time has no order effect at all, because the prompt holds one candidate [Sec 3]. So why batch?

For speed: at B = 20, batching holds the same quality at 45% lower per-query latency [Sec 6.4]. Table 31 gives a median reduction of 45.2% over the 18 primary collections [Table 31].

For quality, it depends on the task. On multi-document QA, serving a checkpoint at its training width rather than at B = 1 gains 0.043 nDCG@10 [Sec 6.4]. On passage relevance at one permutation, the batched checkpoint and a pointwise student trained for that width are indistinguishable: 0.466 against 0.459 on an interval covering zero [Sec 6.4]. Averaging ten permutations does give batching a +0.020 nDCG@10 gain over one pass at B = 1 [Table 26]. On response ranking the gain is largest on the PPE collections, and RM-Bench loses [Sec 6.4].

Two more points. Batched labels help: a student trained on batched-teacher labels beats one trained on pointwise labels by 0.029 nDCG@10 when trained at B = 1 and by 0.010 at B = 20 [Sec 6.4]. And one batched checkpoint holds quality from 1 to 30 candidates, while the pointwise student degrades at 20 [Sec 6.4]; quality starts to fall at B = 34 [Sec G.4].

## 11. Limits, fair critiques, and critiques that sound right but are false

What the authors say themselves [App A]. The consumers are frozen, so one trained together with the scorer might absorb some instability. They measure the pairs supplied to preference training, not the effect of training on them. The orders are uniform random shuffles, so spreads are typical, not worst-case. The scorer uses no chain of thought, all collections are English, and the case for batching does not cover pools of two. OC-SFT reduces order dependence and does not remove it [Abstract]. Two of the 18 collections are proprietary legal collections others cannot score [Sec 5].

Fair critiques you could raise. Same-order reruns are not identical either: changing only how calls are batched at a fixed order leaves retained-set overlap at 0.9848 [Table 26], so a little of the "instability" is plain numerical noise. GPT-5.4's comparison is noisier: its same-order retained-set overlap is unmeasured [App A], so its overlap is lowered by noise as well as order, and a probe on three queries found grades agree 0.963 of the time [Sec C.2]. Its figures also depend on the tie-break rule. Under the order-independent rule they use, its answer flip is 0.094 and pair flip 0.489; under a stable sort these become 0.200 and 0.851 [Table 1]. The authors say that convention favours the baseline on the flip columns, while on nDCG@10 it costs it (0.468 against 0.511) [App A]. The paper says it releases the silver labels and the LoRA adapters [Sec Reproducibility]; check what is actually available before relying on them. And stability is not correctness, except through the quality and accuracy checks.

Critiques that sound right but are false.

"It only fixes order, so a changed candidate pool would break it." Pool replacement is tested, with a 0.099 to 0.031 improvement [Table 5].

"Round-robin explains the gain." Moving between round-robin and contiguous windows shifts tau-PSI by at most 0.0053 for the variants, and the training gain stays positive under both [Table 9].

"It is stable only because the scores collapsed or tied." The paper checks: ties stay rare and the residual, normalized by score spread, still falls [Sec C.2].

"A stronger teacher is the real reason." The default is self-distillation, and a stronger teacher buys quality but not stability [Sec 6.3].

"It fully solves order dependence." It attenuates it [Abstract].

## 12. How it connects to your ranker

From `context/ranker.md`: your ranker pools the top 50 by RRF over BM25 and embedding rank, deals them into 5 batches with `pool[k::5]`, and has Haiku judges give each candidate an integer 0 to 10, written as JSON text. The final order is judge score first, with RRF breaking ties, and a `min_score` threshold (3 by default in the skill) keeps results.

That is the paper's batched pointwise setting, round-robin windows included, with windows of about 10 rather than 20. Your `min_score` is the threshold consumer, so the paper's question applies directly: if only the candidate order changes, do the same companies stay above the line? Nothing in the ranker's code checks that.

Three differences. Your judge writes scores as text, so it has no grade distribution and ties more often, though your RRF tie-break is order-independent. The training fix needs a model you can fine-tune, which Haiku is not. And your cache keys results by query, candidate and prompt version, so a cached judgment pins one presentation (my inference, not the paper's).

On your slide's line, "Better, more consistent and cheaper than one at a time, but slower": the paper's evidence on order consistency points the other way, since one candidate per call has no order effect [Sec 3]. Its case for batching is speed, with 45% lower latency [Sec 6.4], and in some tasks quality. If you say "more consistent" in the video, say what you mean by it.

## If you only remember five things

One. Equal ranking quality does not mean equal decisions: five trained scorers within 0.010 nDCG@10 have retained-set overlap from 0.66 to 0.84 [Abstract].

Two. The cause is that scores in a shared prompt depend on order and companions, and a threshold or reader acts on absolute scores that nDCG does not read.

Three. Round-robin windows raise quality (0.370 to 0.422) but not decision stability (0.439 to 0.443); calibration does not help either [Table 1].

Four. Averaging orders at serving works but multiplies cost per query by K; OC-SFT trains the model to agree with itself across shuffled orders and serves one pass.

Five. OC-SFT lifts retained-set overlap from 0.656 to 0.835 with no quality loss [Table 1], but it attenuates rather than removes the effect, and it was tested with frozen consumers, so a pipeline that retrains its consumers may see less.
