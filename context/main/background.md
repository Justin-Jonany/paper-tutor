# Background concepts (general knowledge, not from the paper unless a bracket says so)

Every example marked "Toy" is invented for teaching. It is not a paper number.

## Pointwise, pairwise, listwise ranking
Ranking means ordering candidate documents for a query.
Pointwise: the model scores each candidate alone. One candidate per prompt. Sort by score.
Pairwise: the model compares two candidates and picks the better one. Many pairs are combined into an order.
Listwise: the model sees several candidates in one prompt and outputs a ranked list. It gives no per-candidate score [Sec 1].
Batched pointwise: the model sees several candidates in one prompt and outputs one score for each. This is the paper's setting.
Listwise prompts let candidates be compared. They also let the order of candidates change the result.
Toy: query "best pizza". Pointwise scores A=0.9, B=0.4, C=0.7 in three separate prompts. Order: A, C, B.
Toy: pairwise asks "A or C?" then "C or B?" and so on.
Toy: listwise shows A, B, C together and asks for a ranked list, such as C, A, B.
Toy: batched pointwise shows A, B, C together and asks for one grade each.
The paper studies batched pointwise scoring [Sec 1]. The paper's batch size is called width $B$ [Sec 3].

## nDCG
nDCG means normalized discounted cumulative gain.
Each document has a relevance grade. Higher grades are more relevant.
Gain is discounted by position: a relevant document at rank 1 counts more than at rank 5.
$$\mathrm{DCG@k}=\sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)}$$
nDCG@k divides DCG@k by the best possible DCG@k. The result is between 0 and 1.
nDCG@10 reads only the top 10 positions. It reads order, not absolute score values.
Toy: three documents with grades 3, 0, 2 shown in that order. Ideal order is 3, 2, 0.
Toy: DCG = 7/1 + 0/1.585 + 3/2 = 8.5. Ideal DCG = 7/1 + 3/1.585 + 0/2 = 8.893. nDCG@3 = 8.5 / 8.893 = 0.956.
nDCG@1 looks only at the top-ranked item. The paper uses it for response ranking [Table 4].

## Kendall tau
Kendall tau compares two rankings of the same items.
Count pairs of items that both rankings order the same way (concordant) and pairs ordered differently (discordant).
$$\tau=\frac{\text{concordant}-\text{discordant}}{\text{number of pairs}}$$
$\tau=1$ means identical order. $\tau=0$ means unrelated. $\tau=-1$ means reversed.
Toy: ranking 1 is A, B, C, D. Ranking 2 is A, C, B, D. Six pairs. Only the pair (B, C) is discordant. $\tau=(5-1)/6=0.667$.
The paper's $\tau$-PSI is $(1-\text{mean pairwise }\tau)/2$ over 10 random orderings [Sec 3]. It is 0 when all orderings agree and 0.5 when they are unrelated. Lower is more stable.
Toy: mean pairwise $\tau=0.667$ gives $\tau$-PSI $=(1-0.667)/2=0.167$.

## Jaccard overlap
Jaccard compares two sets. It is the size of the intersection divided by the size of the union.
$$J(A,B)=\frac{|A\cap B|}{|A\cup B|}$$
It is 1 when the sets are identical and 0 when they share nothing.
Toy: set A = {d1, d2, d3, d4}. Set B = {d2, d3, d4, d5}. Intersection has 3, union has 5. $J=0.6$.
Retained set: the documents whose score is above a fixed threshold. The paper averages Jaccard over all pairs of permutations [Sec F.1].
A small score shift near the threshold can add or drop a document, even when the top-10 order barely moves.

## LoRA
LoRA means low-rank adaptation.
The big model's weights stay frozen. Small extra matrices are trained instead.
A weight matrix $W$ is updated as $W+\frac{\alpha}{r}BA$, where $B$ and $A$ are small and $r$ is the rank.
Training touches far fewer parameters, so memory and time are lower.
Toy: $W$ is 1000 by 1000, which is 1,000,000 numbers. With rank $r=16$, $B$ is 1000 by 16 and $A$ is 16 by 1000. That is 32,000 trainable numbers.
The paper trains every student with LoRA: rank 16, alpha 32 [Sec B.3].

## Distillation
Distillation trains a student model to copy the scores of a teacher model.
The teacher produces a target for each training example. The student minimizes the squared error to that target.
Self-distillation means the teacher is the student's own untrained base model.
Toy: teacher gives a document 0.8. Student currently gives 0.5. Squared error is 0.09. Training pushes the student toward 0.8.
Order-averaged distillation averages the teacher's targets over several shuffled orders first [Sec 4]. The paper uses 10 teacher orders.

## Consistency regularization
Add a penalty when the model gives different outputs for two views of the same input.
The views are small changes that should not change the answer, such as shuffling candidate order.
A relevance loss keeps the model accurate. The consistency penalty keeps it stable. Both are needed.
Toy: the same document scores 0.8 in one order and 0.4 in another. The mean is 0.6. Penalty = mean of squared gaps to the mean = $(0.2^2+0.2^2)/2=0.04$.
OC-SFT in the paper uses two shuffled views of each window and a weight $\lambda$ on the penalty [Sec 4].
Consistency regularization comes from semi-supervised learning [Sec 4].

## Why threshold decisions differ from ranking quality
A ranking metric reads order. A threshold reads absolute scores.
Toy: threshold 0.50. Order 1 gives scores 0.52, 0.49, 0.30. Order 2 gives 0.48, 0.51, 0.30.
The ranking of the first two swaps. A threshold keeps {doc1} in order 1 and {doc2} in order 2. Jaccard of those retained sets is 0.
Both orders can have nearly the same nDCG, because the swapped documents are similar in relevance.
That is the paper's core point: equal ranking quality does not imply equal decisions [Abstract].
