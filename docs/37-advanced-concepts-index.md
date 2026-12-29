# 37. Advanced Concepts and Revision Index

A fast revision map for concepts that are easy to forget, easy to confuse, or frequently mixed together in RAG/LLM system design. This chapter is an index and conceptual correction sheet; the linked chapters remain the deep dives.

## 1. Retrieval and ranking

| Concept | Correct mental model | Where to revise |
|---|---|---|
| Retrieval accuracy gap | The gap between relevant evidence that exists in the corpus and evidence actually surfaced in top-k. Diagnose corpus coverage, query formulation, chunking, embedding alignment, filters, ANN recall, and ranking separately. | [09 Retrieval](09-retrieval-methods.md), [23 Evaluation](23-rag-evaluation.md) |
| HyDE | Hypothetical Document Embeddings: generate a hypothetical passage that could answer the query, embed it, and use it to retrieve real corpus passages. The hypothetical text is a retrieval aid, not evidence. | [12 Query Transformation](12-query-transformation.md) |
| ColBERT / late interaction | Encode query and document into token-level vectors; score token interactions (commonly MaxSim) rather than compressing each side to one vector or jointly encoding every pair like a cross-encoder. | [28 Advanced Retrieval](28-advanced-retrieval-algorithms.md) |
| RRF | Reciprocal Rank Fusion combines ranked lists using rank positions, reducing dependence on incompatible raw score scales. | [10 Hybrid Search](10-hybrid-search.md) |
| Reranking | A second-stage model reorders a retrieved candidate set; it cannot recover evidence that was never retrieved. | [11 Reranking](11-reranking.md) |

## 2. LLM inference and caching

| Concept | Correct mental model | Where to revise |
|---|---|---|
| KV cache | Stores attention keys and values from prior tokens so autoregressive decoding does not recompute the full prefix at every generation step. It consumes memory and is usually associated with a model/session context. | [29 Inference Optimization](29-llm-inference-optimization.md) |
| Prefix caching | Reuses computed prefix state (often KV blocks) across requests that share an identical compatible prefix. It is not the same as caching a final answer. Cache keys, tokenization, model, adapters, and prefix identity matter. | [29 Inference Optimization](29-llm-inference-optimization.md) |
| Speculative decoding | A draft model proposes tokens; a target model verifies them. Accepted tokens can reduce decoding latency while preserving target-model output distribution under the algorithm's conditions. It is not a retrieval-accuracy technique. | [29 Inference Optimization](29-llm-inference-optimization.md) |
| Cache invalidation | Cached retrieval or generation results must account for corpus version, permissions, prompt version, model version, and freshness requirements. | [24 Optimization](24-rag-optimization.md), [29 Inference](29-llm-inference-optimization.md) |

## 3. Distributed systems and resilience

| Concept | Correct mental model | Where to revise |
|---|---|---|
| Backpressure | A downstream consumer signals that it cannot safely accept more work; producers must slow, buffer within bounds, reject, or shed load. An unbounded queue is not a backpressure strategy. | [30 Distributed Systems](30-distributed-systems-patterns.md) |
| Bulkhead pattern | Isolate resource pools or concurrency limits so failure or saturation in one dependency/workload does not exhaust the entire service. | [31 Reliability](31-reliability-and-resilience.md) |
| Fallback chain / fallback strategy | Ordered, policy-governed alternatives when a primary dependency or retrieval path fails (e.g. primary hybrid index → lexical index → graceful abstention). Fallbacks must preserve authorization and expose degraded-mode telemetry. “Default back chain” is not a standard term; if this was intended to mean fallback chain, use this definition. | [31 Reliability](31-reliability-and-resilience.md) |
| Circuit breaker | Stops repeated calls to an unhealthy dependency, transitions through open/half-open/closed states, and limits recovery probes. Different from retry. | [31 Reliability](31-reliability-and-resilience.md) |
| CQRS | Separates command/write models from query/read models. Useful when ingestion and retrieval have different scaling or consistency needs; adds synchronization complexity. | [30 Distributed Systems](30-distributed-systems-patterns.md) |
| Saga pattern | Coordinates a multi-step distributed transaction using local transactions and compensating actions; it is not a global ACID transaction. | [30 Distributed Systems](30-distributed-systems-patterns.md) |

## 4. Evaluation, uncertainty, and privacy

| Concept | Correct mental model | Where to revise |
|---|---|---|
| Calibration | A confidence estimate is calibrated when events assigned confidence (p) occur approximately (p) fraction of the time over the evaluated population. Similarity scores are not automatically calibrated confidence. | [32 Calibration](32-uncertainty-and-calibration.md) |
| Conformal prediction | A framework that uses calibration data to construct prediction sets or uncertainty guarantees under stated assumptions (commonly exchangeability). It does not guarantee correctness under arbitrary distribution shift. | [32 Calibration](32-uncertainty-and-calibration.md) |
| Differential privacy | A formal privacy definition that bounds how much one individual's data can influence an algorithm's output, typically parameterized by ((\varepsilon,\delta)). It requires a mechanism, privacy accounting, and a threat model; it is not a synonym for encryption or access control. | [33 Privacy](33-privacy-preserving-rag.md) |

## 5. Prompt security and release governance

| Concept | Correct mental model | Where to revise |
|---|---|---|
| Prompt injection | Untrusted content attempts to influence model behaviour or tool use. Direct/indirect and source-based categories are useful operational labels, not one universally standardized four-part taxonomy. | [25 Security](25-rag-security.md), [34 Prompt Security](34-prompt-security-and-governance.md) |
| Direct injection | Malicious instructions supplied directly in a user message. | [34 Prompt Security](34-prompt-security-and-governance.md) |
| Indirect injection | Malicious instructions embedded in retrieved documents, webpages, files, or other external content. | [34 Prompt Security](34-prompt-security-and-governance.md) |
| Tool-output-mediated injection | Untrusted tool results attempt to redirect the agent or cause unauthorized actions. | [34 Prompt Security](34-prompt-security-and-governance.md) |
| Persistent / corpus-poisoning injection | Malicious instructions are planted in indexed content so they can affect future retrieval sessions. | [34 Prompt Security](34-prompt-security-and-governance.md) |
| Canary prompt deployment | Release a new prompt to a small controlled traffic cohort, compare guardrail and quality metrics, then expand or roll back. Use versioned prompts and a stable control group. | [35 Prompt Management](35-production-prompt-management.md) |

## 6. Confusion pairs — test yourself

| Do not confuse | Difference |
|---|---|
| KV cache vs prefix cache | KV cache is the underlying reusable attention state; prefix caching is a serving optimization that reuses state for shared prefixes across requests. |
| Speculative decoding vs retrieval augmentation | Speculative decoding optimizes token generation; RAG fetches external evidence before generation. |
| ColBERT vs cross-encoder | ColBERT uses token-level late interaction with separately encoded representations; cross-encoders jointly score a query-document pair. |
| Reranking vs retrieval | Retrieval creates a candidate set; reranking orders that set. |
| Similarity vs confidence | Similarity is a geometric/model score; confidence requires calibration against outcomes. |
| Retry vs circuit breaker | Retry repeats an operation; circuit breaker suppresses calls to a dependency judged unhealthy. |
| Backpressure vs buffering | Backpressure controls producer rate; buffering only absorbs a bounded temporary mismatch. |
| Saga vs two-phase commit | Saga uses local transactions and compensations; 2PC coordinates a prepare/commit protocol with different blocking and availability trade-offs. |
| Encryption vs differential privacy | Encryption protects data confidentiality under key control; differential privacy bounds information leakage from outputs/statistics. |
| Prompt canary vs model canary | Prompt canary rolls out prompt/configuration versions; model canary rolls out a model/runtime version. Both need isolated cohorts and rollback criteria. |

## 7. Rapid-fire recall questions

1. Why can retrieval accuracy remain low even when embedding similarity scores look high?
2. Why must a HyDE-generated passage never be cited as source evidence?
3. What does ColBERT's late interaction preserve that single-vector retrieval compresses?
4. Why can increasing ANN search breadth improve recall but worsen p95 latency?
5. What happens to KV-cache memory as context length and concurrency grow?
6. Under what conditions can prefix caching reuse a cached prefix?
7. Why does speculative decoding not improve factual grounding by itself?
8. What does a bounded queue do when downstream processing is slower than ingestion?
9. How does a bulkhead contain a noisy-neighbour failure?
10. Why is a fallback retrieval path still required to enforce tenant ACLs?
11. How does CQRS affect read-after-write consistency?
12. What compensating action might a Saga need after partial ingestion failure?
13. What evidence is needed to claim that a confidence score is calibrated?
14. Which assumptions underpin a conformal coverage guarantee?
15. What are the privacy parameters in approximate differential privacy?
16. Why is a four-category prompt-injection taxonomy an operational choice rather than a universal standard?
17. Which metrics should block expansion of a prompt canary?
18. How do you roll back a prompt without reverting unrelated application code?

## 8. Final revision rule

For every advanced term, be able to state:

- **Definition:** one precise sentence.
- **Mechanism:** what actually happens internally.
- **Benefit:** which bottleneck or risk it addresses.
- **Cost:** latency, memory, complexity, accuracy, or operational overhead.
- **Failure mode:** when it does not work or creates a new risk.
- **Measurement:** which metric or experiment validates it.
- **Boundary:** what it does *not* solve.

If you can do all seven without looking at the notes, you understand the concept rather than merely recognizing its name.
