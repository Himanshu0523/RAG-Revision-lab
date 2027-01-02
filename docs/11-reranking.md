
# 11 — Reranking in RAG

> **File:** `docs/11-reranking.md`
> **Level:** Intermediate → Advanced → Production
> **Prerequisites:** Dense retrieval, BM25, hybrid search, embeddings, similarity search.

---

### 1. Learning Objectives

After completing this chapter, you should understand:

- What reranking is and why RAG systems need it.
- The difference between retrieval and reranking.
- Bi-encoder versus cross-encoder architectures.
- How cross-encoder scoring works.
- How to implement reranking with Sentence Transformers.
- How to use dedicated reranking models and APIs.
- ColBERT and late-interaction retrieval.
- Score normalization and ranking fusion.
- Reranking evaluation metrics.
- Candidate selection and reranking optimization.
- Production reranking architecture.
- Common reranking failures and solutions.

---

### 2. What Is Reranking?

Reranking is the process of taking an initial set of retrieved documents and reorganizing them according to their relevance to a query.

A first-stage retriever identifies possible candidates.

A reranker evaluates those candidates more carefully and produces a refined ranking.

#### Example

User query:

```text
How does refresh token rotation prevent token reuse?
```

Initial retrieval results:

| Initial rank | Document                              |
| -----------: | ------------------------------------- |
|            1 | JWT authentication overview           |
|            2 | Access-token expiration               |
|            3 | Refresh-token reuse detection         |
|            4 | Redis session caching                 |
|            5 | Refresh-token rotation implementation |

The initial retriever may rank a generally related document above the most useful implementation document.

After reranking:

| New rank | Document                              |
| -------: | ------------------------------------- |
|        1 | Refresh-token rotation implementation |
|        2 | Refresh-token reuse detection         |
|        3 | JWT authentication overview           |
|        4 | Access-token expiration               |
|        5 | Redis session caching                 |

The reranker improves the ordering of the candidates.

**Important:** Reranking cannot normally recover a relevant document that the first-stage retrieval system did not retrieve.

---

### 3. Retrieval vs Reranking

| Feature              | Retrieval                                | Reranking                       |
| -------------------- | ---------------------------------------- | ------------------------------- |
| Purpose              | Find candidate documents                 | Refine candidate order          |
| Input                | Query                                    | Query and retrieved candidates  |
| Search space         | Entire index or filtered collection      | Candidate set                   |
| Typical algorithms   | BM25, ANN, dense search                  | Cross-encoder, late interaction |
| Computational cost   | Usually optimized for large-scale search | Often higher per candidate      |
| Output               | Candidate documents                      | Reordered candidates            |
| Main objective       | Candidate recall                         | Ranking relevance               |
| Typical result count | 20–100 candidates                       | 3–10 final results             |

#### Typical pipeline

```text
                  User Query
                      |
                      v
               Initial Retrieval
                      |
                      v
               Candidate Documents
                      |
                      v
                   Reranker
                      |
                      v
                Refined Ranking
                      |
                      v
                 Final Top-K
                      |
                      v
                 Context Builder
                      |
                      v
                     LLM
```

---

### 4. Why Reranking Is Needed

First-stage retrieval systems are designed to search large collections efficiently.

To achieve high search speed, they often use:

- Approximate nearest-neighbor indexes.
- Precomputed document embeddings.
- Inverted indexes.
- Lightweight scoring functions.
- Candidate limits.

These methods are effective at candidate generation, but their scores may not perfectly represent query-document relevance.

#### Problem 1: Semantic similarity is not always relevance

Query:

```text
How do I prevent SQL injection in Node.js?
```

Retrieved documents:

1. SQL injection prevention in PHP.
2. Node.js database connection pooling.
3. Parameterized SQL queries in Node.js.
4. General database security.
5. SQL query optimization.

Some documents are semantically related without directly answering the question.

A reranker can evaluate whether the passage actually addresses the requested topic.

#### Problem 2: Dense embeddings compress information

Bi-encoder models encode queries and documents separately.

This is efficient, but the final similarity score may lose some fine-grained interactions between query terms and document passages.

#### Problem 3: Hybrid results may have imperfect ordering

Dense and sparse search produce complementary candidate sets. Fusion combines their rankings, but a fused ranking is not necessarily the best final ranking.

A reranker provides another relevance-estimation stage.

---

### 5. Reranking Architecture

A typical two-stage retrieval architecture:

```text
                DOCUMENT COLLECTION
                        |
             +----------+----------+
             |                     |
             v                     v
        Dense Index             BM25 Index
             |                     |
             +----------+----------+
                        |
                        v
                    USER QUERY
                        |
             +----------+----------+
             |                     |
             v                     v
        Dense Search           Sparse Search
             |                     |
             v                     v
        Top 50 Results          Top 50 Results
             |                     |
             +----------+----------+
                        |
                        v
                    RRF Fusion
                        |
                        v
               Deduplicate Candidates
                        |
                        v
                 Candidate Top 30
                        |
                        v
                    Reranker
                        |
                        v
                 Final Top 5–10
                        |
                        v
                 Context Builder
                        |
                        v
                       LLM
```

The first stage prioritizes candidate recall.

The second stage prioritizes candidate ranking quality.

The numbers are illustrative and should be tuned using evaluation data.

---

### 6. Main Reranking Methods

| Method              | Architecture                                    | Main characteristic                                             |
| ------------------- | ----------------------------------------------- | --------------------------------------------------------------- |
| Cross-encoder       | Joint query-document encoding                   | Fine-grained relevance scoring                                  |
| Bi-encoder          | Separate query/document encoding                | Fast vector retrieval                                           |
| ColBERT             | Multiple token embeddings with late interaction | Fine-grained matching with precomputed document representations |
| LLM-based reranking | LLM evaluates candidate passages                | Flexible semantic judgment                                      |
| Learning-to-rank    | Trained ranking function                        | Combines multiple ranking features                              |
| Score fusion        | Combines ranking signals                        | Lightweight result refinement                                   |

Not every ranking technique is a neural reranker. Some are statistical or feature-based ranking methods.

---

### 7. Bi-Encoder Architecture

### 7.1 Definition

A bi-encoder independently encodes the query and document into vector representations.

```text
         Query                   Document
           |                         |
           v                         v
      Query Encoder            Document Encoder
           |                         |
           v                         v
      Query Vector             Document Vector
           |                         |
           +------------+------------+
                        |
                        v
                 Similarity Score
```

Mathematically:

```math
q=f_\theta(Q)
```

```math
d=f_\theta(D)
```

```math
Score(Q,D)=sim(q,d)
```

Where:

- $`Q`$ = query.
- $`D`$ = document.
- $`f_\theta`$ = encoder.
- $`sim`$ = similarity function.

### 7.2 Advantages

- Fast query-document comparison.
- Document embeddings can be precomputed.
- Suitable for ANN indexing.
- Scales to large collections.
- Useful for first-stage retrieval.

### 7.3 Limitations

- Query and document interactions are not modeled jointly.
- Semantic similarity may not capture exact relevance.
- Important token-level relationships may be lost in pooled embeddings.

---

### 8. Cross-Encoder Architecture

### 8.1 Definition

A cross-encoder receives the query and document together as one input sequence.

It processes their combined representation and predicts a relevance score.

```text
       Query
         |
         +------------------+
                            |
                            v
                     Pair Construction
                            ^
                            |
         +------------------+
         |
      Document
         |
         v
    Tokenization
         |
         v
  Joint Transformer
         |
         v
   Relevance Head
         |
         v
   Relevance Score
```

The cross-encoder jointly models interactions between query and document tokens.

### 8.2 Mathematical representation

```math
Score(Q,D)=g_\phi([Q;D])
```

Where:

- $`Q`$ = query.
- $`D`$ = candidate document.
- $`g_\phi`$ = cross-encoder model.
- $`[Q;D]`$ = combined input representation.

The output is a relevance score.

Unlike cosine similarity, a cross-encoder score is not necessarily bounded between 0 and 1 or calibrated as a probability.

### 8.3 Why cross-encoders are effective

Consider:

Query:

```text
How can a refresh token be revoked after reuse?
```

Candidate A:

```text
Refresh tokens are stored in Redis and can be rotated.
```

Candidate B:

```text
When a previously consumed refresh token is reused,
the associated token family can be invalidated and
the corresponding session revoked.
```

Both are semantically related.

Candidate B directly addresses the question.

A cross-encoder can evaluate this detailed relationship because it jointly processes the query and passage.

### 8.4 Advantages

- Strong query-document interaction.
- Fine-grained relevance evaluation.
- Useful for improving precision.
- Effective after dense or hybrid candidate generation.

### 8.5 Limitations

- More expensive than simple vector similarity.
- Each query-document pair requires model computation.
- Difficult to apply directly to millions of documents.
- Sequence length limits can truncate content.
- Requires careful batching and latency management.

---

### 9. Bi-Encoder vs Cross-Encoder

| Feature                  | Bi-encoder            | Cross-encoder                 |
| ------------------------ | --------------------- | ----------------------------- |
| Query encoding           | Separate              | Joint with document           |
| Document encoding        | Separate              | Joint with query              |
| Document precomputation  | Yes                   | Not for ordinary pair scoring |
| ANN support              | Yes                   | Not directly                  |
| Candidate retrieval      | Excellent             | Expensive at collection scale |
| Fine-grained interaction | Limited               | Strong                        |
| Inference cost           | Lower per candidate   | Higher per candidate          |
| Common role              | First-stage retrieval | Second-stage reranking        |

#### Recommended architecture

```text
Large Document Collection
          |
          v
Bi-Encoder / BM25
          |
          v
Candidate Generation
          |
          v
Cross-Encoder
          |
          v
Final Ranking
```

Use the bi-encoder to search broadly and the cross-encoder to evaluate a manageable candidate set.

---

### 10. Cross-Encoder Implementation with Python

### 10.1 Install

```bash
pip install sentence-transformers torch
```

### 10.2 Load a reranking model

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
```

This is an example English passage-ranking model. Select a model appropriate for your language, domain, and query distribution.

### 10.3 Prepare candidates

```python
query = "How does refresh token rotation prevent token reuse?"

documents = [
    {
        "id": "doc_1",
        "text": "JWT access tokens expire after a configured duration."
    },
    {
        "id": "doc_2",
        "text": "Refresh token rotation issues a new token after successful use."
    },
    {
        "id": "doc_3",
        "text": "Reuse detection can invalidate the associated token family."
    },
    {
        "id": "doc_4",
        "text": "Redis supports multiple cache eviction policies."
    }
]
```

### 10.4 Calculate relevance scores

```python
pairs = [
    (query, document["text"])
    for document in documents
]

scores = reranker.predict(
    pairs,
    batch_size=16
)
```

### 10.5 Sort results

```python
ranked_results = sorted(
    zip(documents, scores),
    key=lambda item: float(item[1]),
    reverse=True
)

for rank, (document, score) in enumerate(
    ranked_results,
    start=1
):
    print({
        "rank": rank,
        "id": document["id"],
        "score": float(score),
        "text": document["text"]
    })
```

### 10.6 Production-ready function

```python
def rerank_documents(
    query,
    documents,
    top_k=5,
    batch_size=16
):
    if not documents or top_k <= 0:
        return []

    pairs = [
        (query, document["text"])
        for document in documents
    ]

    scores = reranker.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False
    )

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        {
            **document,
            "rerank_score": float(score),
            "rerank_position": rank
        }
        for rank, (document, score) in enumerate(
            ranked[:top_k],
            start=1
        )
    ]
```

---

### 11. Candidate Selection Before Reranking

Reranking quality depends on the candidate set.

Suppose the knowledge base contains:

```math
N=1,000,000
```

documents.

Scoring every document with a cross-encoder for each query is usually too expensive.

Instead:

```text
1,000,000 Documents
        |
        v
Initial Retrieval
        |
        v
100 Candidates
        |
        v
Deduplication
        |
        v
50 Candidates
        |
        v
Cross-Encoder
        |
        v
Final 5–10 Documents
```

## Candidate depth trade-off

| Candidate count | Potential advantage         | Potential disadvantage              |
| --------------: | --------------------------- | ----------------------------------- |
|              10 | Low reranking cost          | Lower candidate coverage            |
|              20 | Moderate candidate coverage | May miss relevant documents         |
|              50 | Broader candidate coverage  | Higher model cost                   |
|             100 | Greater recall opportunity  | More inference and latency          |
|            200+ | Broad candidate pool        | Potentially expensive and redundant |

These are experimental configurations, not universal recommendations.

## Key principle

A reranker cannot compensate for a weak candidate generator that consistently misses relevant documents.

Measure candidate recall before optimizing the reranker.

---

### 12. ColBERT and Late Interaction

### 12.1 What is ColBERT?

ColBERT stands for Contextualized Late Interaction over BERT.

It is a retrieval architecture that represents queries and documents using multiple contextualized token embeddings rather than compressing each entire passage into one vector.

It performs token-level interaction after encoding.

This approach attempts to combine:

- The scalability of precomputed document representations.
- More fine-grained matching than a single-vector bi-encoder.

### 12.2 Architecture

```text
              Query
                |
                v
          Transformer
                |
                v
        Query Token Vectors
                |
                |
                |       Document
                |          |
                |          v
                |     Transformer
                |          |
                |          v
                |    Document Token
                |       Vectors
                |          |
                +----------+
                      |
                      v
                Late Interaction
                      |
                      v
                 Relevance Score
```

### 12.3 MaxSim operation

A central ColBERT scoring operation is MaxSim.

For query token embeddings $`q_i`$ and document token embeddings $`d_j`$:

```math
Score(Q,D)=
\sum_{i=1}^{|Q|}
\max_{j\in D}
sim(q_i,d_j)
```

Interpretation:

1. Take a query token embedding.
2. Compare it with all document token embeddings.
3. Keep the highest similarity.
4. Repeat for each query token.
5. Sum the maximum similarities.

This supports fine-grained token-level matching.

### 12.4 Bi-encoder vs ColBERT vs Cross-encoder

| Feature                    | Bi-encoder                | ColBERT                    | Cross-encoder            |
| -------------------------- | ------------------------- | -------------------------- | ------------------------ |
| Document representation    | Single vector             | Multiple token vectors     | Joint pair input         |
| Token-level matching       | Limited                   | Yes                        | Yes                      |
| Document precomputation    | Yes                       | Yes                        | Not for ordinary scoring |
| ANN candidate search       | Yes                       | Specialized indexing       | No standard direct ANN   |
| Query-document interaction | Similarity after encoding | Late interaction           | Early joint interaction  |
| Storage requirement        | Relatively low            | Higher                     | Candidate-dependent      |
| Typical use                | First-stage retrieval     | Advanced retrieval/ranking | Reranking                |

### 12.5 When to use ColBERT

- Fine-grained passage matching matters.
- The knowledge base is large.
- Single-vector embeddings miss important token interactions.
- The infrastructure can support multiple vectors per document.
- Retrieval quality justifies the added storage and operational complexity.

---

### 13. LLM-Based Reranking

### 13.1 Definition

An LLM-based reranker uses a language model to evaluate candidate passages against a query.

Example instruction:

```text
Evaluate the relevance of each passage to the question.

Question:
How does refresh-token reuse detection work?

Passage:
When a consumed refresh token is presented again,
the associated token family is invalidated.

Return:
A relevance score from 0 to 3 and a short reason.
```

### 13.2 Architecture

```text
User Query
    |
    v
Candidate Retrieval
    |
    v
Top 20 Passages
    |
    v
LLM Relevance Evaluation
    |
    v
Structured Scores
    |
    v
Sort Candidates
    |
    v
Final Context
```

### 13.3 Advantages

- Flexible evaluation criteria.
- Can consider complex semantic relationships.
- Can support domain-specific relevance instructions.
- Useful for difficult or ambiguous queries.

### 13.4 Limitations

- Higher latency and cost.
- Output variability.
- Prompt sensitivity.
- Context-window constraints.
- Structured-output validation requirements.
- Potential prompt injection from retrieved documents.

### 13.5 Example scoring schema

```json
{
  "document_id": "doc_101",
  "relevance": 3,
  "reason": "Directly explains refresh-token reuse detection."
}
```

Use schema validation and treat document content as untrusted input. Retrieved passages must not be allowed to override the reranking system's instructions.

---

### 14. Learning-to-Rank

### 14.1 Definition

Learning-to-rank (LTR) trains a model to order documents according to relevance.

Instead of relying on one score, it can combine multiple features.

Example features:

```text
Dense similarity
BM25 score
Cross-encoder score
Document freshness
Title match
Metadata match
Source quality
```

A ranking model learns how these signals relate to relevance labels.

### 14.2 Basic scoring model

```math
Score(q,d)=
w_1x_1+
w_2x_2+
w_3x_3+\cdots+w_nx_n
```

Where:

- $`x_i`$ = ranking feature.
- $`w_i`$ = learned feature weight.

This linear equation illustrates feature-based ranking. Production LTR can use more sophisticated models and objectives.

### 14.3 Main learning-to-rank approaches

| Approach  | Training objective                                |
| --------- | ------------------------------------------------- |
| Pointwise | Predict individual document relevance             |
| Pairwise  | Learn which of two documents should rank higher   |
| Listwise  | Optimize the ranking of a complete candidate list |

### Pointwise

Predict relevance for each query-document pair.

### Pairwise

Learn that a relevant document should rank above a less relevant document.

### Listwise

Optimize ranking quality across a complete result list.

### 14.4 When to use LTR

- You have a labeled query-document dataset.
- Multiple ranking signals are available.
- Ranking behavior needs to be optimized for a specific domain.
- You can maintain training and evaluation pipelines.

---

### 15. Score Calibration and Ranking

Different ranking systems produce different kinds of scores.

Example:

| System            | Example score |
| ----------------- | ------------: |
| Cosine similarity |          0.82 |
| BM25              |          14.7 |
| Cross-encoder     |           5.4 |
| RRF               |         0.032 |

These scores are not directly comparable.

### 15.1 Ranking versus calibration

Ranking answers:

Which candidate should come first?

Calibration answers:

What does a score mean, and how consistently does it correspond to relevance?

A high cross-encoder score is not automatically an 80% probability of relevance.

### 15.2 Calibration methods

- Min-max normalization.
- Z-score normalization.
- Logistic calibration.
- Platt scaling.
- Isotonic regression.
- Validation-based thresholds.

Calibration requires representative labeled data.

### 15.3 Example: Min-max normalization

```python
def normalize_scores(scores):
    minimum = min(scores)
    maximum = max(scores)

    if minimum == maximum:
        return [1.0] * len(scores)

    return [
        (score - minimum) / (maximum - minimum)
        for score in scores
    ]
```

Normalization changes score scale. It does not guarantee that the resulting scores represent probabilities.

---

### 16. Reranking with Diversity

A relevance-only reranker may still select several nearly identical passages.

Example:

```text
1. Redis LRU eviction policy.
2. Redis LRU memory eviction.
3. Redis least-recently-used strategy.
4. Redis LFU eviction policy.
```

For a broad question about Redis eviction policies, the final context may benefit from different perspectives.

A diversity-aware selection stage can follow reranking.

One option is MMR:

```math
MMR(d)=
\lambda Rel(q,d)
----------------

(1-\lambda)
\max_{d'\in S}Sim(d,d')
```

Possible architecture:

```text
Hybrid Retrieval
      |
      v
Cross-Encoder Reranking
      |
      v
Top 20 Relevant Candidates
      |
      v
MMR Selection
      |
      v
Final Diverse Context
```

Reranking and MMR solve different problems:

- Reranking improves relevance ordering.
- MMR balances relevance and diversity.

Do not use diversity selection if it removes important complementary evidence from a narrow factual query.

---

### 17. Parent-Child Retrieval and Reranking

Reranking can operate on child chunks, parent sections, or both.

### Child-first approach

```text
Query
  |
  v
Retrieve Child Chunks
  |
  v
Rerank Children
  |
  v
Select Best Children
  |
  v
Load Parent Sections
  |
  v
Build Context
```

Advantages:

- Precise matching.
- Lower candidate text length.
- Good for targeted factual questions.

### Parent-first approach

```text
Query
  |
  v
Retrieve Parent Sections
  |
  v
Rerank Parents
  |
  v
Retrieve Relevant Child Passages
  |
  v
Build Context
```

Advantages:

- Section-level relevance.
- Broader context.
- Useful for explanatory questions.

The correct approach depends on document structure and query type.

---

### 18. Reranking Evaluation

A reranker should be evaluated independently from the initial retriever and the final LLM.

### 18.1 Evaluation dataset

Example:

```json
{
  "query": "How does refresh token reuse detection work?",
  "relevant_documents": {
    "auth_101": 3,
    "auth_102": 2,
    "auth_103": 1
  }
}
```

Possible relevance grades:

| Grade | Meaning            |
| ----: | ------------------ |
|     3 | Highly relevant    |
|     2 | Relevant           |
|     1 | Partially relevant |
|     0 | Not relevant       |

### 18.2 MRR

Mean Reciprocal Rank measures the rank of the first relevant result.

```math
MRR=
\frac{1}{N}
\sum_{i=1}^{N}
\frac{1}{rank_i}
```

Higher MRR indicates that relevant results tend to appear earlier.

### 18.3 nDCG

Normalized Discounted Cumulative Gain evaluates ranking quality using graded relevance.

```math
DCG@K=
\sum_{i=1}^{K}
\frac{2^{rel_i}-1}{\log_2(i+1)}
```

```math
nDCG@K=
\frac{DCG@K}{IDCG@K}
```

Higher nDCG indicates better ordering relative to an ideal ranking.

### 18.4 Precision@K

```math
Precision@K=
\frac{RelevantRetrieved@K}{K}
```

Measures how many returned documents are relevant.

### 18.5 Candidate recall

Before evaluating reranking, calculate whether the initial retrieval stage found the relevant documents at all.

```math
CandidateRecall@K=
\frac{RelevantDocumentsInCandidateSet}
{TotalRelevantDocuments}
```

If candidate recall is poor, reranker evaluation alone can be misleading.

### 18.6 Evaluation comparison

| Configuration          | Candidate Recall@50 | MRR     | nDCG@10 | Precision@5 |
| ---------------------- | ------------------- | ------- | ------- | ----------- |
| Dense retrieval        | Measure             | Measure | Measure | Measure     |
| BM25                   | Measure             | Measure | Measure | Measure     |
| Hybrid RRF             | Measure             | Measure | Measure | Measure     |
| Hybrid + cross-encoder | Measure             | Measure | Measure | Measure     |
| Hybrid + ColBERT       | Measure             | Measure | Measure | Measure     |
| Hybrid + LLM reranking | Measure             | Measure | Measure | Measure     |

Use the same evaluation queries and relevance judgments for each configuration.

---

### 19. Production Reranking Architecture

```text
                 USER QUERY
                      |
                      v
               Query Processing
                      |
                      v
              Authorization Filters
                      |
             +--------+--------+
             |                 |
             v                 v
         Dense Search       BM25 Search
             |                 |
             v                 v
         Candidates         Candidates
             |                 |
             +--------+--------+
                      |
                      v
                  RRF Fusion
                      |
                      v
                 Deduplication
                      |
                      v
              Candidate Selection
                      |
                      v
                 Cross-Encoder
                      |
                      v
              Reranked Candidates
                      |
                      v
              Diversity Selection
                      |
                      v
              Parent Context Lookup
                      |
                      v
               Context Validation
                      |
                      v
                  Context Builder
                      |
                      v
                   LLM Answer
```

### 19.1 Candidate generation

Retrieve enough candidates to achieve good recall.

### 19.2 Deduplication

Remove repeated chunks and duplicate document versions.

### 19.3 Reranking

Score candidates against the query.

### 19.4 Context selection

Select the most useful passages according to:

- Relevance.
- Diversity.
- Token budget.
- Source quality.
- Document permissions.
- Parent-child relationships.

### 19.5 Context validation

Check:

- Document is still active.
- User has permission.
- Version is current.
- Source attribution is preserved.
- Context fits the token budget.

---

### 20. Reranking Optimization

### 20.1 Batch inference

Instead of scoring one document at a time, batch query-document pairs.

```python
scores = reranker.predict(
    pairs,
    batch_size=32
)
```

Larger batches can improve throughput, subject to memory and latency constraints.

### 20.2 Candidate filtering

Reduce unnecessary reranking work through:

- Metadata filtering.
- Duplicate removal.
- Source constraints.
- Document-type constraints.
- Preliminary score cutoffs.

Do not remove candidates using weak filters that damage recall.

### 20.3 Model selection

Compare models based on:

- nDCG.
- MRR.
- Precision.
- Recall.
- Latency.
- Throughput.
- Memory.
- Language coverage.
- Domain relevance.

The largest model is not automatically the best production choice.

### 20.4 Sequence length

Cross-encoder models have maximum input lengths.

Long query-document pairs may be truncated.

Possible solutions:

- Use meaningful chunks.
- Preserve query-relevant sections.
- Reduce unnecessary boilerplate.
- Use passage-level reranking.
- Evaluate longer-context rerankers when appropriate.

### 20.5 Caching

Query-document reranking scores may be cached for repeated queries.

Cache keys should account for:

- Query normalization.
- Document ID.
- Document version.
- Reranker model version.
- Relevant configuration.

Invalidate cached scores when the document or model changes.

### 20.6 Latency profiling

Measure:

```text
Candidate generation latency
Candidate fusion latency
Deduplication latency
Reranker model loading time
Reranker inference time
Parent lookup latency
Context assembly latency
Total retrieval latency
```

Optimize the actual bottleneck.

---

### 21. Common Reranking Failures

| Failure                           | Root cause                     | Solution                              |
| --------------------------------- | ------------------------------ | ------------------------------------- |
| Relevant document not found       | Candidate generator missed it  | Improve candidate recall              |
| Wrong document ranks first        | Weak domain relevance model    | Evaluate domain-specific models       |
| High latency                      | Too many candidates            | Tune candidate count and batch size   |
| Truncated passages                | Sequence-length limit          | Improve chunking                      |
| Duplicate context                 | Repeated candidates            | Deduplication and diversity selection |
| Incorrect relevance threshold     | Uncalibrated scores            | Validate threshold on labeled data    |
| Poor multilingual ranking         | Language mismatch              | Use suitable multilingual models      |
| Model memory exhaustion           | Large batches or model         | Tune batching and deployment          |
| Prompt injection in LLM reranking | Untrusted retrieved text       | Isolate and validate document content |
| Inconsistent ranking              | Model or configuration changed | Version and monitor the pipeline      |

---

### 22. Testing Strategy

## Unit tests

- [ ] Correct score-to-document mapping.
- [ ] Correct descending ranking.
- [ ] Empty candidate handling.
- [ ] Top-K limit enforcement.
- [ ] Stable tie handling.
- [ ] Batch processing.
- [ ] Duplicate candidate handling.

## Integration tests

- [ ] Dense retrieval to reranking.
- [ ] BM25 retrieval to reranking.
- [ ] Hybrid retrieval to reranking.
- [ ] Parent context retrieval.
- [ ] Metadata filtering.
- [ ] Model timeout behavior.
- [ ] Model unavailability behavior.

## Security tests

- [ ] Unauthorized documents excluded.
- [ ] Cross-tenant isolation.
- [ ] Retrieved content cannot override model instructions.
- [ ] Cached ranking results respect authorization.
- [ ] Deleted documents are excluded.

## Evaluation tests

- [ ] Candidate Recall@K.
- [ ] MRR before and after reranking.
- [ ] nDCG before and after reranking.
- [ ] Precision@K.
- [ ] Latency regression.
- [ ] Cost regression.

---

### 23. Recommended Project Structure

```text
rag-reranking/
│
├── app/
│   ├── main.py
│   │
│   ├── config/
│   │   └── settings.py
│   │
│   ├── retrieval/
│   │   ├── dense_retriever.py
│   │   ├── sparse_retriever.py
│   │   └── hybrid_retriever.py
│   │
│   ├── reranking/
│   │   ├── base.py
│   │   ├── cross_encoder.py
│   │   ├── colbert_reranker.py
│   │   ├── llm_reranker.py
│   │   ├── score_calibration.py
│   │   └── reranking_service.py
│   │
│   ├── selection/
│   │   ├── deduplicator.py
│   │   ├── mmr_selector.py
│   │   └── context_selector.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── reranking_evaluator.py
│   │
│   └── schemas/
│       └── ranking.py
│
├── tests/
│   ├── test_cross_encoder.py
│   ├── test_colbert.py
│   ├── test_reranking_service.py
│   └── test_ranking_metrics.py
│
├── datasets/
│   └── ranking_eval.json
│
├── requirements.txt
└── README.md
```

---

### 24. Interview Questions and Answers

### Q1. What is reranking in RAG?

Reranking reorders an initial set of retrieved documents using a more detailed relevance evaluation before passing the final evidence to the LLM.

### Q2. Why is reranking needed?

Initial retrieval optimizes efficient candidate generation. Reranking improves the relevance ordering of those candidates.

### Q3. What is a cross-encoder?

A model that jointly processes a query and document and predicts their relevance.

### Q4. What is a bi-encoder?

A model that independently encodes queries and documents into vectors, allowing precomputed document embeddings and efficient similarity search.

### Q5. Why is a cross-encoder usually slower?

It performs joint query-document computation for every candidate rather than comparing precomputed document vectors.

### Q6. Can a reranker recover a missing document?

Not normally. It generally operates only on retrieved candidates. Improving candidate recall is necessary when relevant evidence is missing.

### Q7. What is ColBERT?

ColBERT is a retrieval architecture that uses contextualized token-level embeddings and late interaction to achieve fine-grained query-document matching.

### Q8. What is MaxSim?

MaxSim finds the maximum similarity between each query token embedding and document token embeddings, then aggregates these scores.

### Q9. What is the difference between ColBERT and a cross-encoder?

ColBERT uses separately encoded token representations with late interaction. A cross-encoder jointly processes the query and document.

### Q10. What is learning-to-rank?

Learning-to-rank trains a model to order candidate documents based on relevance labels and ranking features.

### Q11. What is score calibration?

It maps raw scores to a more interpretable or comparable scale. Calibration does not automatically improve ranking order.

### Q12. How do you choose candidate count?

Use a representative evaluation dataset to balance candidate recall, reranking quality, latency, memory, and cost.

### Q13. Why can reranking reduce performance?

A poorly trained or mismatched reranker may push relevant documents down, truncate important passages, or overemphasize certain query terms.

### Q14. How do you evaluate reranking?

Compare MRR, nDCG, Precision@K, and other ranking metrics before and after reranking, while measuring candidate recall and latency separately.

### Q15. When should you use LLM-based reranking?

When the relevance criteria are complex enough to justify the additional inference cost and latency, and the model can reliably produce validated ranking outputs.

### Q16. What is the difference between reranking and MMR?

Reranking estimates query-document relevance. MMR balances relevance with diversity among selected results.

### Q17. How would you deploy a reranker in production?

Use candidate generation, deduplication, batched reranker inference, context selection, timeouts, model versioning, monitoring, and a controlled fallback strategy.

### Q18. How do you prevent retrieved content from manipulating an LLM reranker?

Treat retrieved content as untrusted data, isolate it from system instructions, validate structured outputs, and prevent documents from supplying executable instructions.

---

### 25. Practical Assignments

## Assignment 1 — Build a Cross-Encoder Reranker

- [ ] Install Sentence Transformers.
- [ ] Load a cross-encoder model.
- [ ] Prepare 100 sample query-document pairs.
- [ ] Calculate relevance scores.
- [ ] Sort documents.
- [ ] Return final Top-5.

## Assignment 2 — Compare Bi-Encoder and Cross-Encoder

- [ ] Implement bi-encoder retrieval.
- [ ] Implement cross-encoder reranking.
- [ ] Measure candidate recall.
- [ ] Measure MRR.
- [ ] Measure nDCG.
- [ ] Compare latency.

## Assignment 3 — Build a Hybrid Reranking Pipeline

- [ ] Implement dense retrieval.
- [ ] Implement BM25.
- [ ] Combine using RRF.
- [ ] Deduplicate candidates.
- [ ] Apply cross-encoder reranking.
- [ ] Select final context.

## Assignment 4 — Study ColBERT

- [ ] Understand token-level embeddings.
- [ ] Understand MaxSim.
- [ ] Compare late interaction with single-vector retrieval.
- [ ] Evaluate a supported ColBERT implementation.
- [ ] Record storage and latency trade-offs.

## Assignment 5 — Evaluate Ranking Quality

- [ ] Create 100 labeled queries.
- [ ] Assign relevance grades.
- [ ] Calculate MRR.
- [ ] Calculate nDCG@10.
- [ ] Calculate Precision@5.
- [ ] Compare pre-reranking and post-reranking rankings.

## Assignment 6 — Production Reranking Service

Implement:

```text
User Query
    |
    v
Dense + Sparse Retrieval
    |
    v
RRF Fusion
    |
    v
Deduplication
    |
    v
Candidate Limit
    |
    v
Cross-Encoder Reranking
    |
    v
MMR / Context Selection
    |
    v
Authorization Validation
    |
    v
Context Builder
    |
    v
LLM
```

Requirements:

- [ ] Configurable model.
- [ ] Configurable candidate count.
- [ ] Batched inference.
- [ ] Timeout handling.
- [ ] Structured logging.
- [ ] Model version tracking.
- [ ] Evaluation metrics.
- [ ] Unit and integration tests.

---

### 26. Chapter Completion Checklist

### Fundamentals

- [ ] Understand retrieval versus reranking.
- [ ] Understand two-stage retrieval.
- [ ] Understand candidate recall.

### Models

- [ ] Understand bi-encoders.
- [ ] Understand cross-encoders.
- [ ] Understand ColBERT.
- [ ] Understand late interaction.
- [ ] Understand LLM-based reranking.
- [ ] Understand learning-to-rank.

### Implementation

- [ ] Implement cross-encoder scoring.
- [ ] Implement batched inference.
- [ ] Combine reranking with hybrid search.
- [ ] Handle duplicates.
- [ ] Apply context selection.

### Evaluation

- [ ] Measure candidate recall.
- [ ] Measure MRR.
- [ ] Measure nDCG.
- [ ] Compare precision.
- [ ] Measure latency and cost.

### Production

- [ ] Configure model versions.
- [ ] Handle timeouts.
- [ ] Monitor inference latency.
- [ ] Validate access permissions.
- [ ] Implement fallback behavior.

---

### 27. Recommended References

## Research papers

1. Nogueira and Cho — [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)
2. Khattab and Zaharia — [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832)
3. Santhanam et al. — [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488)
4. Qin et al. — [A Survey on Learning to Rank for Information Retrieval](https://arxiv.org/abs/2401.07626)

## Documentation

- [Sentence Transformers — Cross-Encoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- [Sentence Transformers — Retrieve and Rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
- [ColBERT GitHub](https://github.com/stanford-futuredata/ColBERT)
- [PyTerrier](https://pyterrier.readthedocs.io/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)

---

### 28. Final Summary

Reranking improves the ordering of documents retrieved by the first-stage search system.

| Concept           | Purpose                                                      |
| ----------------- | ------------------------------------------------------------ |
| Bi-encoder        | Efficient candidate retrieval                                |
| Cross-encoder     | Joint query-document relevance scoring                       |
| ColBERT           | Token-level late interaction                                 |
| MaxSim            | ColBERT relevance calculation                                |
| LLM reranking     | Flexible relevance judgment                                  |
| Learning-to-rank  | Train ranking from relevance data                            |
| Score calibration | Interpret or compare ranking scores                          |
| MMR               | Relevance and diversity selection                            |
| Candidate recall  | Measure whether relevant documents entered the candidate set |
| nDCG / MRR        | Measure ranking quality                                      |

**Core engineering principle:** Use efficient retrieval to find a high-recall candidate set, then use a stronger ranking model to select the most relevant evidence for generation.
