# SOARS summary (arXiv 2611.32917)

Title: SOARS: System One Assisted Reranking for Agentic Search.
Locations in brackets point to the paper, for example [Table 2] or [Sec 3.2.1].
The paper has no appendix and no limitations section.

## Problem
A deep search agent is an LLM that searches, reads, and reasons in a loop. [Sec 1]
The agent searches many times for one question. [Sec 1]
A reranker reorders the documents that one search step returns. [Sec 2]
A reranker that runs at every search call adds latency and cost. [Abstract]
Existing rerankers typically rank solely by the agent's sub-query. They overlook the original question. [Sec 1]
Existing rerankers also rely on the initial tokens of each document, which may omit evidence. [Sec 1]
A System One model gives a calibrated judgment in one forward pass. It is fast and cheap compared with a generative LLM. [Sec 1]

## Pipeline
SOARS is training-free. [Abstract]
SOARS reranks the top k documents from every search call. [Sec 2]
The first-stage retriever is BM25. [Sec 3.1.4]
Step 1: build the composed query $\tilde{q}_t = Q \oplus q_t$. Q is the original question. $q_t$ is the agent's sub-query. [Sec 2]
Step 2: for each document, pick a passage of $m$ tokens. The passage starts at the earliest non-stopword term of the sub-query $q_t$. [Sec 2]
Step 3: prepend the document title. The document text is $\hat{d} = \mathrm{title}(d) \oplus w$. [Sec 2]
Step 4: send all k documents to the System One reranker in one single call. [Sec 2]
The System One reranker is called Jev, cited as "Jev (TypeSafe AI, 2026)". [Sec 3.1.4]
Jev scores each query-document pair on its own (pointwise). [Sec 2]
Settings: k = 100 BM25 candidates, m = 128 tokens. [Sec 3.1.4]
Settings as printed in the paper: BM25 $k_{1}=25$, $b=1$. [Sec 3.1.4]
Jev costs $0.042 per million input tokens. Output is free. [Sec 3.1.4]
The agent framework is Pi-Serini. Each backbone runs at medium reasoning effort with a 300-second per-query budget. [Sec 3.1.4]

## Scoring formula
Relevance levels: 0 = off-topic, 1 = on a related topic, 2 = partly supplies the information, 3 = fully supplies the information. [Sec 2]
Jev returns a probability for each level: $p^d(rel) = \Pr_{\mathcal{J}}(rel \mid \tilde{q}_t, \hat{d})$. [Sec 2, Eq 3]
The probabilities sum to 1. [Sec 2, Eq 3]
The document score is the expected level: $s(d) = \sum_{rel=0}^{3} rel \cdot p^d(rel)$. [Sec 2, Eq 4]
SOARS sorts the top k documents by $s(d)$, highest first. [Sec 2]
The full distribution gives a finer ranking signal than the single most likely level. [Sec 2]

## Evaluation setup
Benchmark 1: BrowseComp-Plus. It has 830 questions and approximately 100K documents. [Sec 3.1.1]
Benchmark 2: WebShaper. The authors sample 200 questions. The corpus has approximately 1M documents. [Sec 3.1.1]
Six agent backbones: GPT-5.5, GPT-5.4 Mini, Claude Opus 4.7, Claude Haiku 4.5, Gemini 2.5 Pro, Gemini 2.5 Flash. [Sec 3.1.4]
Answer accuracy and calibration error are judged by GPT-4.1. [Sec 3.1.3]
Three recalls: surfaced (returned by searches), previewed (snippet inspected), behavior (opened or cited). [Sec 3.1.3]
The vanilla baseline for GPT-5.5, Opus 4.7, and Haiku 4.5 reuses Pi-Serini's released trajectories. The other three backbones were run under identical settings. [Sec 3.1.4]

## Do the agent experiments compare against other rerankers?
No. This was checked in the text.
The end-to-end agent experiments compare each backbone only with and without SOARS. [Table 2, each model's row and its "+ SOARS" row]
The baseline is the vanilla agent without SOARS. [Sec 3.1.4]
The efficiency results also compare only with and without SOARS. [Sec 3.2.3 text; Figures 1 and 2 were not checked]
The other rerankers appear only in the offline test of Table 1. [Sec 3.1.2, Sec 3.2.1]
Those other rerankers are BM25, GTE-ModernBERT, monoT5, Qwen3-Reranker-4B, gpt-oss-120b, RankGPT, and Oracle. [Table 1]

## Key results: Table 1 (retrieval, offline)
Setup: 50 BrowseComp-Plus questions, 1,044 sub-queries from GPT-5.4 Mini, top 100 BM25 candidates each. [Sec 3.2.1]
Below, query = original question + sub-query, document passage = Overlap. Each line lists Gold R@5, Gold R@10, Evidence R@5, Evidence R@10, latency in ms.
SOARS (Ours), Table 1: Gold R@5 44.0, R@10 47.2; Evidence R@5 39.4, R@10 44.4; latency 254. [Table 1]
RankGPT, Table 1: Gold 43.6, 46.6; Evidence 39.2, 43.6; latency 8,706. [Table 1]
gpt-oss-120b, Table 1: Gold 43.3, 46.0; Evidence 37.8, 42.5; latency 51,427. [Table 1]
Qwen3-Reranker-4B, Table 1: Gold 36.2, 41.3; Evidence 33.3, 39.6; latency 8,236. [Table 1]
GTE-ModernBERT, Table 1: Gold 33.4, 38.7; Evidence 28.4, 34.3; latency 712. [Table 1]
monoT5, Table 1: Gold 27.8, 33.5; Evidence 23.1, 30.1; latency 695. [Table 1]
Oracle (upper bound), Table 1: Gold 46.3, 48.0; Evidence 41.6, 45.5. [Table 1]
The authors say SOARS has the highest recall on all four metrics under the combined setting (original question + sub-query), among the non-oracle rerankers; Oracle is higher. [Sec 3.2.1]
The authors say SOARS is one to two orders of magnitude faster than strong LLM rerankers. [Sec 1]
With the sub-query only, RankGPT beats SOARS on Gold R@5 Lead: 37.8 against 35.8. [Table 1, query: sub-query only]
Adding the original question to the sub-query improves recall for most rerankers. [Sec 3.2.1]
SOARS with sub-query only: Gold R@10 Overlap 41.2, latency 241. [Table 1, query: sub-query only]

## Key results: Table 2 (agents)
Accuracy on BrowseComp-Plus, without SOARS then with SOARS. A dagger means p < 0.05 in a paired two-tailed t-test. [Table 2]
BrowseComp-Plus accuracy, GPT-5.5, without then with SOARS: 82.7 to 91.1 (dagger). [Table 2, Acc.]
BrowseComp-Plus accuracy, GPT-5.4 Mini: 73.9 to 84.7 (dagger). [Table 2, Acc.]
BrowseComp-Plus accuracy, Opus 4.7: 70.4 to 82.7 (dagger). [Table 2, Acc.]
BrowseComp-Plus accuracy, Haiku 4.5: 54.9 to 73.9 (dagger). [Table 2, Acc.]
BrowseComp-Plus accuracy, Gemini 2.5 Pro: 30.1 to 49.3 (dagger). [Table 2, Acc.]
BrowseComp-Plus accuracy, Gemini 2.5 Flash: 31.9 to 47.5 (dagger). [Table 2, Acc.]
Relative accuracy gain: 10.2% for GPT-5.5, 63.8% for Gemini 2.5 Pro. [Sec 3.2.2]
Accuracy on WebShaper, without then with SOARS. [Table 2, WebShaper, Acc.]
WebShaper accuracy, without then with SOARS: GPT-5.5 69.5 to 77.0 (dagger). GPT-5.4 Mini 57.5 to 64.5 (dagger). [Table 2, Acc.]
WebShaper accuracy, without then with SOARS: Haiku 4.5 48.5 to 57.5 (dagger). Gemini 2.5 Flash 27.5 to 35.5 (dagger). [Table 2, Acc.]
WebShaper accuracy, without then with SOARS: Opus 4.7 67.5 to 68.0, no dagger. Gemini 2.5 Pro 38.0 to 44.0, no dagger. [Table 2, Acc.]
GPT-5.5 on BrowseComp-Plus: previewed gold recall 72.9 to 88.7. Behavior gold recall 56.1 to 79.0. [Table 2, GPT-5.5, Previewed / Gold and Behavior / Gold]
GPT-5.5 on BrowseComp-Plus: documents read 5.0 to 7.1. Calibration error 15.4 to 4.3 (lower is better). [Table 2, GPT-5.5, Docs Read and Calib.]
Surfaced gold recall is similar with and without SOARS (no dagger). GPT-5.5 on BrowseComp-Plus: 94.4 to 97.8. Opus 4.7 on BrowseComp-Plus: 86.8 to 85.5. [Table 2, Surfaced / Gold]
So SOARS promotes documents that were already retrieved. [Sec 3.2.2]

## Key results: latency and cost (RQ3)
Results are on BrowseComp-Plus. The numbers appear in the text, not in a table. [Sec 3.2.3]
BrowseComp-Plus search calls, without then with SOARS: GPT-5.4 Mini 23 to 14. Haiku 4.5 32 to 21. [Sec 3.2.3]
BrowseComp-Plus per-query latency, without then with SOARS: GPT-5.4 Mini 113 to 84 seconds. Opus 4.7 100 to 73 seconds. [Sec 3.2.3]
BrowseComp-Plus total cost, without then with SOARS: Opus 4.7 $247 to $119. Haiku 4.5 $194 to $122. [Sec 3.2.3]
On BrowseComp-Plus, cost fell for five of six backbones. GPT-5.5 cost rose modestly. The authors guess GPT-5.5 reads more evidence. [Sec 3.2.3]
On BrowseComp-Plus, latency fell for nearly all backbones. [Sec 3.2.3]

## Limits
The paper has no limitations section. These points come from its own text.
Only one first-stage retriever is used: BM25. [Sec 3.1.4]
The offline reranker test uses 50 questions with sub-queries from one agent, GPT-5.4 Mini. [Sec 3.2.1]
WebShaper uses a 200-question sample. [Sec 3.1.1]
Jev is a model from TypeSafe AI. The paper gives no training details for it. [Sec 3.1.4]
Some WebShaper gains are not significant, for example Opus 4.7 and Gemini 2.5 Pro. [Table 2]
The text does not say whether candidate order changes Jev's scores.

## Link to Justin's work
Wording rule from the job-search skill: say "worked on", never "led".
Fact 1, demo repo copy: the repo's ranker uses BM25 and cosine similarity, merged by reciprocal rank fusion (RRF) into a pool of 50. [README.md, company-ranker]
Fact 2: the pool is split into 5 strided batches. Haiku judges score each batch from 0 to 10. [README.md, company-ranker]
Fact 3: the final order is judge score first. RRF only breaks ties. [README.md, design.md]
Fact 4: judgments are cached by query, candidate, and prompt version. [ranker_SKILL.md, README.md tradeoffs table, design.md]
Fact 5: at Thema AI Justin worked on a multi-agent acquisition ranker. It merged four rankings with RRF: an LLM score against the buyer's thesis, BM25, cosine similarity, and a financial score. Its top-k recovered 95% of the bankers' picks. [resume.md, Thema AI]
Difference: SOARS scores 100 documents in one call, with a probability distribution and an expected grade. The demo repo scores batches with an integer 0 to 10. [Sec 2; README.md]
Difference: SOARS runs inside an agent loop at every search call. The demo repo ranks once per query. [Sec 2; README.md]
The SOARS paper does not test whether candidate order changes scores. That question belongs to the main paper of this set.

## Ten questions and answers
Q1. What does SOARS do?
A1. SOARS reranks the top k documents from every search call of a deep search agent, using one call to a System One model. [Abstract, Sec 2]
Q2. What formula scores a document?
A2. $s(d) = \sum_{rel=0}^{3} rel \cdot p^d(rel)$, the expected relevance level. [Sec 2, Eq 4]
Q3. What are the four relevance levels?
A3. 0 off-topic, 1 related topic, 2 partly supplies, 3 fully supplies the information. [Sec 2]
Q4. How does SOARS pick a document's passage?
A4. It takes $m$ = 128 tokens starting at the earliest non-stopword term of the sub-query, then adds the title. [Sec 2, Sec 3.1.4]
Q5. What is the headline result?
A5. GPT-5.4 Mini accuracy on BrowseComp-Plus rises from 73.9% to 84.7%, and search calls fall from 23 to 14. [Abstract, Table 2]
Q6. Do the agent experiments compare SOARS with other rerankers?
A6. No. They compare each backbone only with and without SOARS. Other rerankers appear in Table 1 only. [Table 2, Sec 3.2.1]
Q7. How fast is SOARS against RankGPT?
A7. SOARS takes 254 ms per query. RankGPT takes 8,706 ms. [Table 1, query: original question + sub-query, Latency]
Q8. Does SOARS find new documents?
A8. No. Surfaced recall is similar with and without SOARS. Previewed and behavior recall rise. [Sec 3.2.2, Table 2]
Q9. Did cost fall for every backbone?
A9. No. Cost fell for five of six. GPT-5.5 cost rose modestly. [Sec 3.2.3]
Q10. Why can latency fall when SOARS adds a reranking call?
A10. Fewer search calls offset the reranker's overhead. GPT-5.4 Mini latency falls from 113 to 84 seconds. [Sec 3.2.3]
