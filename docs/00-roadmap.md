# RAG Revision Lab — Complete Learning Roadmap

A structured path from first principles to production-grade Retrieval-Augmented Generation (RAG), advanced retrieval, reliability, security, and system design.

> **How to use this roadmap:** Study in order the first time. On revision, use the topic map and checkpoints. Each chapter should be understood, implemented or experimentally validated where possible, and then recalled without looking at the notes.

## Learning outcomes

By the end, you should be able to:

- design ingestion and indexing pipelines for heterogeneous, versioned corpora;
- choose parsers, chunking policies, embedding models, vector indexes, and retrieval strategies;
- build baseline, hybrid, reranked, graph, multimodal, corrective, self-reflective, and agentic RAG systems;
- evaluate retrieval, generation, grounding, latency, cost, safety, and user outcomes;
- operate RAG services with reliability, security, privacy, observability, and governance;
- explain advanced retrieval and LLM serving concepts in interviews and system-design reviews.

## Recommended study phases

### Phase 0 — Foundations and mental models

| Chapter | File | Focus |
|---|---|---|
| 01 | [RAG Fundamentals](01-rag-fundamentals.md) | Parametric vs non-parametric memory, motivation, lifecycle, limitations |
| 02 | [RAG Architecture](02-rag-architecture.md) | Offline indexing and online query paths, components, data flow |

**Checkpoint:** Draw the end-to-end RAG architecture from memory. Explain what RAG can and cannot guarantee.

### Phase 1 — Data and indexing

| Chapter | File | Focus |
|---|---|---|
| 03 | [Document Ingestion](03-document-ingestion.md) | Connectors, extraction, ingestion orchestration, idempotency |
| 04 | [Document Processing](04-document-processing.md) | Parsing, cleaning, normalization, metadata enrichment |
| 05 | [Chunking Strategies](05-chunking-strategies.md) | Fixed, recursive, semantic, structural, parent-child chunking |
| 06 | [Embedding Models](06-embedding-models.md) | Dense representations, dimensions, normalization, model selection |
| 07 | [Vector Databases](07-vector-databases.md) | Storage, ANN indexes, HNSW/IVF/PQ, filtering, lifecycle |
| 08 | [Similarity Search](08-similarity-search.md) | Cosine, dot product, Euclidean distance, nearest-neighbour ranking |

**Checkpoint:** Build a reproducible indexing pipeline. Record parser, chunker, embedding model, dimensions, metadata schema, and index configuration.

### Phase 2 — Retrieval quality

| Chapter | File | Focus |
|---|---|---|
| 09 | [Retrieval Methods](09-retrieval-methods.md) | Sparse, dense, lexical, query/document retrieval patterns |
| 10 | [Hybrid Search](10-hybrid-search.md) | Sparse+dense fusion, RRF, score normalization |
| 11 | [Reranking](11-reranking.md) | Cross-encoders, late interaction, candidate reranking |
| 12 | [Query Transformation](12-query-transformation.md) | Rewriting, decomposition, multi-query, HyDE |
| 13 | [Prompt Engineering](13-prompt-engineering.md) | Context assembly, grounding, citations, output constraints |

**Checkpoint:** Compare dense, lexical, hybrid, and reranked retrieval on a labelled query set. Report recall@k, MRR/nDCG, latency, and cost.

### Phase 3 — RAG architectures

| Chapter | File | Focus |
|---|---|---|
| 14 | [Naive RAG](14-naive-rag.md) | Baseline retrieve-augment-generate loop |
| 15 | [Advanced RAG](15-advanced-rag.md) | Pre-retrieval, retrieval, post-retrieval improvements |
| 16 | [Modular RAG](16-modular-rag.md) | Composable components and routing |
| 17 | [Graph RAG](17-graph-rag.md) | Entities, relations, graph traversal, community summaries |
| 18 | [Agentic RAG](18-agentic-rag.md) | Tool selection, planning, iterative retrieval |
| 19 | [Corrective RAG](19-corrective-rag.md) | Retrieval grading, correction, fallback |
| 20 | [Self-RAG](20-self-rag.md) | Reflection and adaptive retrieval/generation decisions |
| 21 | [Adaptive RAG](21-adaptive-rag.md) | Routing by query complexity and evidence needs |
| 22 | [Multimodal RAG](22-multimodal-rag.md) | Images, tables, audio/video, cross-modal retrieval |

**Checkpoint:** Given a workload, justify the simplest architecture that meets its requirements. Explain why a more complex agentic or graph approach is or is not warranted.

### Phase 4 — Evaluation, optimization, and release

| Chapter | File | Focus |
|---|---|---|
| 23 | [RAG Evaluation](23-rag-evaluation.md) | Dataset design, retrieval metrics, faithfulness, judges |
| 24 | [RAG Optimization](24-rag-optimization.md) | Quality/latency/cost optimization, caching, context selection |
| 25 | [RAG Security](25-rag-security.md) | Threat modelling, injection, ACLs, data exfiltration |
| 26 | [Production Deployment](26-production-deployment.md) | Serving, CI/CD, monitoring, scaling, rollout |
| 27 | [Interview Preparation](27-interview-preparation.md) | Concept recall, coding, debugging, design questions |

**Checkpoint:** Create an evaluation set with answerable and unanswerable questions, known relevant evidence, adversarial cases, and regression gates.

### Phase 5 — Advanced retrieval and production engineering

| Chapter | File | Focus |
|---|---|---|
| 28 | [Advanced Retrieval Algorithms](28-advanced-retrieval-algorithms.md) | ColBERT/late interaction, advanced fusion and retrieval algorithms |
| 29 | [LLM Inference Optimization](29-llm-inference-optimization.md) | KV cache, prefix caching, speculative decoding, batching |
| 30 | [Distributed Systems Patterns](30-distributed-systems-patterns.md) | Backpressure, CQRS, Saga, queues, consistency |
| 31 | [Reliability and Resilience](31-reliability-and-resilience.md) | Bulkheads, circuit breakers, retries, fallback chains |
| 32 | [Uncertainty and Calibration](32-uncertainty-and-calibration.md) | Confidence, calibration, abstention, conformal prediction |
| 33 | [Privacy-Preserving RAG](33-privacy-preserving-rag.md) | Data minimization, access boundaries, differential privacy |
| 34 | [Prompt Security and Governance](34-prompt-security-and-governance.md) | Prompt injection taxonomy, trust boundaries, policy enforcement |
| 35 | [Production Prompt Management](35-production-prompt-management.md) | Versioning, canary rollout, experiments, rollback |
| 36 | [Advanced RAG System Design](36-advanced-rag-system-design.md) | End-to-end architecture, capacity, SLOs, trade-offs |

**Checkpoint:** Design a multi-tenant RAG platform. Include ingestion, retrieval, inference, authorization, failure isolation, privacy, evaluation, rollout, and operational dashboards.

### Phase 6 — Cross-chapter concept index

| Chapter | File | Focus |
|---|---|---|
| 37 | [Advanced Concepts and Revision Index](37-advanced-concepts-index.md) | Fast lookup for commonly forgotten concepts and links to their deep-dive chapters |

## Suggested revision loop

For each chapter:

1. **Understand:** Read definitions, assumptions, architecture, and formulas.
2. **Recall:** Close the document and explain the concept aloud or on paper.
3. **Implement:** Build a small experiment or trace an implementation.
4. **Measure:** Record quality, latency, memory, and cost where applicable.
5. **Compare:** State alternatives and when each is appropriate.
6. **Debug:** Explain at least two failure modes and how you would detect them.
7. **Interview:** Answer the chapter questions in concise, precise language.

## Mastery checklist

- [ ] I can draw both offline indexing and online query pipelines.
- [ ] I can explain parsing, chunking, embeddings, vector indexing, and versioning.
- [ ] I can compare exact search, ANN, sparse retrieval, dense retrieval, and hybrid retrieval.
- [ ] I can explain reranking and why retrieval scores are not calibrated probabilities.
- [ ] I can choose between Naive, Advanced, Modular, Graph, Agentic, Corrective, Self, Adaptive, and Multimodal RAG.
- [ ] I can build an evaluation set and interpret retrieval and generation metrics.
- [ ] I can threat-model prompt injection, ACL bypass, and data leakage.
- [ ] I can design caching, backpressure, retries, circuit breakers, bulkheads, and fallback behaviour.
- [ ] I can explain KV caching, prefix caching, and speculative decoding without confusing their roles.
- [ ] I can explain calibration and conformal prediction, including their assumptions and limitations.
- [ ] I can design canary prompt releases and safe rollback.
- [ ] I can present an end-to-end production RAG system with SLOs, cost model, and failure analysis.

## Scope and accuracy notes

- RAG terminology and architecture taxonomies are not perfectly standardized. Where a chapter uses a particular taxonomy, treat it as an explanatory model rather than a universal standard.
- Product-specific vector database features, API names, limits, and defaults change. Verify them against the exact deployed version.
- A high similarity score is not automatically a probability of correctness.
- RAG reduces some failure modes but does not guarantee factuality, authorization, privacy, or resistance to prompt injection.
