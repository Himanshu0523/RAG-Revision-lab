
# 10 — Hybrid Search in RAG

> **File:** `docs/10-hybrid-search.md`
> **Level:** Intermediate → Advanced → Production
> **Prerequisites:** Dense retrieval, sparse retrieval, BM25, embeddings, vector databases, similarity search.

---

## 1. Learning Objectives

After completing this chapter, you should understand:

- What hybrid search is and why it is important.
- Dense versus sparse retrieval.
- Why individual retrieval methods fail.
- How dense and sparse search complement each other.
- Reciprocal Rank Fusion (RRF).
- Weighted score fusion.
- Normalization of retrieval scores.
- Hybrid search architectures.
- Query routing and query expansion.
- Hybrid search with Qdrant.
- Hybrid search with Elasticsearch.
- Hybrid search evaluation and optimization.
- Production deployment considerations.

---

## 2. What Is Hybrid Search?

Hybrid search combines two or more retrieval techniques to improve the relevance of search results.

In RAG, the most common combination is:

1. Dense retrieval — semantic search using embeddings.
2. Sparse retrieval — lexical search using methods such as BM25.

Dense retrieval finds conceptually related content.

Sparse retrieval finds documents containing matching terms.

Combining them helps address the weaknesses of each method.

### Example

User query:

```text
How does JWT refresh token rotation prevent token reuse?
```

Knowledge base:

```text
Document A:
Refresh tokens are rotated after successful authentication.

Document B:
A token family is invalidated when previously used tokens
are presented again.

Document C:
JWT access tokens contain expiration claims.

Document D:
Redis supports LRU and LFU eviction policies.
```

Dense retrieval may find Documents A, B, and C because they are semantically related.

Sparse retrieval may strongly identify Documents A and B because they contain the exact terms.

Hybrid search combines both candidate lists to produce a stronger ranking.

### Basic architecture

```text
                  USER QUERY
                       |
                       v
                Query Processing
                       |
             +---------+---------+
             |                   |
             v                   v
        Dense Search        Sparse Search
             |                   |
             v                   v
       Vector Database      BM25 Index
             |                   |
             v                   v
       Dense Results       Sparse Results
             |                   |
             +---------+---------+
                       |
                       v
                 Result Fusion
                       |
                       v
                  Deduplication
                       |
                       v
                   Reranking
                       |
                       v
                Final Top-K Results
                       |
                       v
                  Context Builder
                       |
                       v
                       LLM
```

---

## 3. Why Hybrid Search Is Needed

No individual retrieval algorithm is optimal for every query.

### 3.1 Dense retrieval limitations

Dense retrieval uses embedding models to represent text as vectors.

It is good at understanding semantic similarity.

Example:

Query:

```text
How can I renew an expired session?
```

Document:

```text
Refresh-token rotation allows a client to obtain
a new access token without requiring another login.
```

These sentences have different words but similar meaning.

However, dense retrieval can struggle with:

- Exact API names.
- Error codes.
- Database identifiers.
- Product codes.
- Rare technical terms.
- Source-code symbols.
- Version-specific terminology.

### 3.2 Sparse retrieval limitations

Sparse retrieval relies on lexical matching and term importance.

Example:

Query:

```text
ERR_CONNECTION_REFUSED
```

A sparse retrieval engine can find documentation containing this exact error identifier.

However, sparse retrieval can struggle with:

- Synonyms.
- Paraphrasing.
- Different terminology for the same concept.
- Conceptual questions.
- Queries that do not share vocabulary with the source.

### 3.3 Comparison

| Feature                    | Dense retrieval   | Sparse retrieval   |
| -------------------------- | ----------------- | ------------------ |
| Semantic understanding     | Strong            | Limited            |
| Exact keyword matching     | Variable          | Strong             |
| Synonyms                   | Stronger          | Limited            |
| Error codes                | Variable          | Strong             |
| API identifiers            | Variable          | Strong             |
| Natural-language questions | Strong            | Depends on wording |
| Vocabulary mismatch        | More tolerant     | More sensitive     |
| Embedding requirement      | Yes               | Not necessarily    |
| Main technique             | Vector similarity | Term-based ranking |
| Typical algorithm          | Cosine similarity | BM25               |

### Core principle

Dense and sparse retrieval are complementary.

Hybrid search uses their different strengths to improve candidate coverage and ranking quality.

---

## 4. Mathematical Foundation

A hybrid search system receives a query $`q`$ and a document $`d`$.

It calculates separate scores:

```math
S_d(q,d)=DenseSimilarity(q,d)
```

```math
S_s(q,d)=SparseSimilarity(q,d)
```

A fusion algorithm combines these scores or their rankings.

The general form is:

```math
S_h(q,d)=F(S_d(q,d),S_s(q,d))
```

Where:

- $`S_h`$ = hybrid score.
- $`S_d`$ = dense retrieval score.
- $`S_s`$ = sparse retrieval score.
- $`F`$ = fusion function.

Common fusion approaches:

1. Reciprocal Rank Fusion.
2. Weighted score fusion.
3. Min-max normalization followed by weighted fusion.
4. Rank-based voting.
5. Learned fusion models.

---

## 5. Reciprocal Rank Fusion (RRF)

### 5.1 Definition

Reciprocal Rank Fusion combines multiple ranked result lists using their positions rather than their original scores.

This is useful because dense and sparse retrieval often produce scores on different scales.

For example:

```text
Dense similarity:
0.91, 0.85, 0.78

BM25:
12.5, 9.8, 6.4
```

Directly adding these scores is not meaningful without calibration.

RRF avoids this problem by using ranks.

### 5.2 Formula

```math
RRF(d)=
\sum_{r\in R}
\frac{1}{k+rank_r(d)}
```

Where:

- $`d`$ = candidate document.
- $`R`$ = collection of ranked result lists.
- $`rank_r(d)`$ = position of document $`d`$ in ranking $`r`$.
- $`k`$ = rank constant.

A commonly used value is:

```math
k=60
```

This is a conventional starting value, not a universally optimal setting.

### 5.3 Example

Dense results:

| Rank | Document |
| ---: | -------- |
|    1 | A        |
|    2 | C        |
|    3 | D        |
|    4 | E        |

Sparse results:

| Rank | Document |
| ---: | -------- |
|    1 | B        |
|    2 | A        |
|    3 | E        |
|    4 | F        |

With $`k=60`$:

Document A:

```math
RRF(A)=\frac{1}{61}+\frac{1}{62}
```

Document E:

```math
RRF(E)=\frac{1}{64}+\frac{1}{63}
```

Document B:

```math
RRF(B)=\frac{1}{61}
```

The fused ranking is:

| Document | Dense rank | Sparse rank | RRF score |
| -------- | ---------: | ----------: | --------: |
| A        |          1 |           2 |  0.032522 |
| E        |          4 |           3 |  0.031498 |
| B        |    Missing |           1 |  0.016393 |
| C        |          2 |     Missing |  0.016129 |
| D        |          3 |     Missing |  0.015873 |
| F        |    Missing |           4 |  0.015625 |

Documents appearing in multiple lists can accumulate evidence from both retrieval systems.

### 5.4 Python implementation

```python
from collections import defaultdict

def reciprocal_rank_fusion(
    ranked_lists,
    k=60,
    limit=10
):
    scores = defaultdict(float)

    for ranked_list in ranked_lists:
        for rank, document_id in enumerate(
            ranked_list,
            start=1
        ):
            scores[document_id] += 1 / (k + rank)

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )[:limit]


dense_results = ["A", "C", "D", "E"]
sparse_results = ["B", "A", "E", "F"]

hybrid_results = reciprocal_rank_fusion(
    [dense_results, sparse_results],
    k=60,
    limit=5
)

print(hybrid_results)
```

### 5.5 Advantages

- Does not require matching score scales.
- Simple to implement.
- Robust baseline for hybrid search.
- Combines multiple ranked lists.
- Supports more than two retrieval methods.

### 5.6 Limitations

- Ignores the magnitude of original retrieval scores.
- Treats rank differences according to a fixed formula.
- Does not learn query-specific fusion weights.
- Results depend on candidate list depth and ranking quality.

### When to use RRF

Use RRF when:

- Dense and sparse scores have incompatible scales.
- You need a simple, reliable fusion baseline.
- Multiple retrieval systems produce ranked lists.
- You want to combine search results without score calibration.

---

## 6. Weighted Score Fusion

### 6.1 Definition

Weighted fusion combines the numerical scores from different retrieval methods.

Formula:

```math
S_h(q,d)=
\alpha S_d(q,d)
+
(1-\alpha)S_s(q,d)
```

Where:

- $`S_d`$ = dense score.
- $`S_s`$ = sparse score.
- $`\alpha`$ = dense retrieval weight.

Example:

```text
alpha = 0.7

Dense weight  = 0.7
Sparse weight = 0.3
```

This configuration prioritizes dense retrieval.

### 6.2 Example

Suppose:

| Document | Dense score | Sparse score |
| -------- | ----------: | -----------: |
| A        |        0.92 |         0.65 |
| B        |        0.78 |         0.90 |
| C        |        0.86 |         0.40 |

With $`\alpha=0.7`$:

Document A:

```math
S_h(A)=0.7(0.92)+0.3(0.65)=0.839
```

Document B:

```math
S_h(B)=0.7(0.78)+0.3(0.90)=0.816
```

Document C:

```math
S_h(C)=0.7(0.86)+0.3(0.40)=0.722
```

Ranking:

```text
1. Document A -> 0.839
2. Document B -> 0.816
3. Document C -> 0.722
```

### 6.3 Important: Score normalization

Dense and sparse retrieval scores may have different distributions.

For example:

```text
Dense scores:
0.80
0.75
0.70

BM25 scores:
18.5
12.2
9.4
```

Adding raw scores directly can make BM25 dominate.

Normalization is often necessary.

#### Min-max normalization

```math
S_{norm}=
\frac{S-S_{min}}{S_{max}-S_{min}}
```

This maps scores to the interval $`[0,1]`$.

If:

```math
S_{min}=10,\quad S_{max}=20
```

And:

```math
S=15
```

Then:

```math
S_{norm}=\frac{15-10}{20-10}=0.5
```

#### Python implementation

```python
def min_max_normalize(scores):
    if not scores:
        return {}

    values = list(scores.values())

    minimum = min(values)
    maximum = max(values)

    if maximum == minimum:
        return {
            key: 1.0
            for key in scores
        }

    return {
        key: (value - minimum) / (maximum - minimum)
        for key, value in scores.items()
    }


def weighted_fusion(
    dense_scores,
    sparse_scores,
    alpha=0.7
):
    dense_normalized = min_max_normalize(
        dense_scores
    )

    sparse_normalized = min_max_normalize(
        sparse_scores
    )

    document_ids = (
        set(dense_scores) | set(sparse_scores)
    )

    fused = {}

    for document_id in document_ids:
        dense = dense_normalized.get(document_id, 0.0)
        sparse = sparse_normalized.get(document_id, 0.0)

        fused[document_id] = (
            alpha * dense
            + (1 - alpha) * sparse
        )

    return sorted(
        fused.items(),
        key=lambda item: item[1],
        reverse=True
    )
```

### 6.4 Normalization limitations

Min-max normalization depends on the candidate set.

If the maximum or minimum score changes significantly, normalized values can change even when a particular document's original score remains unchanged.

Other normalization approaches include:

- Z-score normalization.
- Score calibration using validation data.
- Rank-based normalization.
- Distribution-aware transformations.

Missing results should also be handled carefully. Assigning zero to a missing score is a design choice, not a universal truth.

---

## 7. RRF vs Weighted Fusion

| Feature                  | RRF                | Weighted score fusion       |
| ------------------------ | ------------------ | --------------------------- |
| Uses rank                | Yes                | Not necessarily             |
| Uses raw score           | No                 | Yes                         |
| Score normalization      | Not required       | Often required              |
| Configuration            | Rank constant      | Weights and normalization   |
| Interpretability         | Rank contribution  | Score contribution          |
| Score calibration        | Less dependent     | More dependent              |
| Query-specific weighting | Requires extension | Supported                   |
| Complexity               | Low                | Moderate                    |
| Strong baseline          | Yes                | Yes, with calibrated scores |

#### Which should you choose?

Start with RRF when score distributions differ substantially.

Use weighted fusion when:

- Score distributions are understood.
- You have representative evaluation data.
- You want to control dense versus sparse influence.
- You can calibrate the scoring system reliably.

Benchmark both rather than assuming one is universally superior.

---

## 8. Hybrid Search Query Processing

The retrieval pipeline begins with query processing.

A user query may contain:

- Natural-language concepts.
- Exact identifiers.
- Dates.
- Product names.
- Technical symbols.
- Multiple information requirements.

Example:

```text
Find how Redis handles ERR max number of clients reached
```

The query contains both semantic and lexical information.

A query-processing stage may preserve:

```text
Original query:
Find how Redis handles ERR max number of clients reached

Semantic query:
How does Redis handle client connection limits?

Lexical query:
Redis ERR max number of clients reached
```

The semantic representation is useful for dense retrieval.

The lexical representation preserves exact terminology for BM25.

**Important:** Query rewriting should not discard identifiers, version numbers, or negation.

### Query preprocessing techniques

| Technique          | Purpose                                     |
| ------------------ | ------------------------------------------- |
| Normalization      | Standardize text                            |
| Lowercasing        | Improve lexical consistency                 |
| Tokenization       | Split into searchable terms                 |
| Stop-word handling | Remove uninformative terms when appropriate |
| Query expansion    | Add related terms                           |
| Query rewriting    | Improve search formulation                  |
| Decomposition      | Separate complex information needs          |
| Entity extraction  | Identify names, identifiers, and entities   |

Preprocessing must be compatible with the language and search engine.

---

## 9. Hybrid Search with Query Expansion

### 9.1 Definition

Query expansion adds related terms to improve retrieval coverage.

Example:

Original query:

```text
JWT token renewal
```

Expanded query:

```text
JWT token renewal refresh token access token rotation
```

The expanded terms can improve lexical recall.

### 9.2 Methods

#### Synonym expansion

```text
Database:
DB
Database
Data store
```

#### Domain vocabulary expansion

```text
JWT:
JSON Web Token
Access token
Refresh token
Token rotation
```

#### Model-generated expansion

An LLM can produce related search queries.

Example:

```text
Original:
How does session expiration work?

Expanded:
- access token expiration
- refresh token lifecycle
- session renewal
- token rotation
```

### 9.3 Risks

- Query drift.
- Increased irrelevant matches.
- Additional latency.
- More search operations.
- Loss of original intent.

Preserve the original query and evaluate expansion independently.

---

## 10. Query Routing

Different queries benefit from different retrieval strategies.

A query router classifies the query and selects the appropriate search configuration.

Example:

```text
User Query
    |
    v
Query Classifier
    |
    +------------------+
    |         |        |
    v         v        v
Conceptual  Exact    Structured
Question    Lookup   Query
    |         |        |
    v         v        v
Dense      BM25     Metadata +
Search     Search   Search
    |         |        |
    +---------+--------+
              |
              v
        Result Fusion
```

Example routing:

| Query                                  | Strategy                  |
| -------------------------------------- | ------------------------- |
| Explain Redis caching                  | Dense + sparse            |
| Find `ERR_CONNECTION_RESET`          | Sparse-first              |
| Locate `AuthService.refreshToken()`  | Symbol + lexical          |
| Latest authentication policy           | Metadata + hybrid         |
| Compare JWT and session authentication | Dense + sparse            |
| Find document version 3.2              | Metadata + exact matching |

A production router should have a fallback strategy when classification confidence is low.

---

## 11. Hybrid Search with Qdrant

Qdrant supports hybrid retrieval using named dense and sparse vectors and query fusion.

This allows a single point to contain multiple representations.

### 11.1 Install

```bash
pip install qdrant-client sentence-transformers fastembed
```

For local development, run Qdrant:

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

PowerShell users can use:

```powershell
docker run -p 6333:6333 -p 6334:6334 `
  -v "${PWD}/qdrant_storage:/qdrant/storage" `
  qdrant/qdrant
```

### 11.2 Initialize models

```python
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

client = QdrantClient(
    url="http://localhost:6333"
)

dense_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

COLLECTION = "hybrid_documents"
```

### 11.3 Create a hybrid collection

```python
from qdrant_client import models

client.create_collection(
    collection_name=COLLECTION,
    vectors_config={
        "dense": models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    },
    sparse_vectors_config={
        "sparse": models.SparseVectorParams(
            index=models.SparseIndexParams(
                on_disk=False
            )
        )
    }
)
```

Do not recreate an existing collection without checking its schema and data first.

### 11.4 Index documents

```python
documents = [
    {
        "id": 1,
        "text": "JWT access tokens expire after a configured duration.",
        "category": "authentication"
    },
    {
        "id": 2,
        "text": "Refresh token rotation prevents reuse of previously consumed tokens.",
        "category": "authentication"
    },
    {
        "id": 3,
        "text": "Redis supports LRU and LFU cache eviction policies.",
        "category": "caching"
    }
]

points = []

for document in documents:
    dense_vector = dense_model.encode(
        document["text"],
        normalize_embeddings=True
    ).tolist()

    sparse_embedding = next(
        sparse_model.query_embed(document["text"])
    )

    points.append(
        models.PointStruct(
            id=document["id"],
            vector={
                "dense": dense_vector,
                "sparse": models.SparseVector(
                    indices=sparse_embedding.indices.tolist(),
                    values=sparse_embedding.values.tolist()
                )
            },
            payload={
                "text": document["text"],
                "category": document["category"]
            }
        )
    )

client.upsert(
    collection_name=COLLECTION,
    points=points
)
```

### 11.5 Hybrid query with RRF

```python
def hybrid_search(query: str, limit: int = 5):
    dense_vector = dense_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    sparse_embedding = next(
        sparse_model.query_embed(query)
    )

    results = client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=20
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_embedding.indices.tolist(),
                    values=sparse_embedding.values.tolist()
                ),
                using="sparse",
                limit=20
            )
        ],
        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),
        limit=limit,
        with_payload=True
    )

    return [
        {
            "id": point.id,
            "text": point.payload["text"],
            "score": point.score,
            "metadata": point.payload
        }
        for point in results.points
    ]
```

Usage:

```python
results = hybrid_search(
    "How does JWT refresh token reuse prevention work?"
)

for result in results:
    print(result)
```

**Version note:** Qdrant client APIs evolve. Verify the named-vector, sparse-vector, and query-fusion interfaces against the installed Qdrant client version.

---

## 12. Hybrid Search with Elasticsearch

Elasticsearch supports lexical search through its inverted index and BM25 scoring.

Dense vector search can also be configured using vector fields and kNN search.

A hybrid architecture can combine lexical and vector candidate retrieval.

### 12.1 Example mapping

```json
{
  "mappings": {
    "properties": {
      "content": {
        "type": "text"
      },
      "category": {
        "type": "keyword"
      },
      "embedding": {
        "type": "dense_vector",
        "dims": 384,
        "index": true,
        "similarity": "cosine"
      }
    }
  }
}
```

### 12.2 Lexical search

```json
{
  "query": {
    "match": {
      "content": "JWT refresh token rotation"
    }
  }
}
```

### 12.3 Vector search

```json
{
  "knn": {
    "field": "embedding",
    "query_vector": [0.12, 0.34, 0.56],
    "k": 10,
    "num_candidates": 100
  }
}
```

The example vector is illustrative; a real query must provide the complete embedding with the configured dimension.

### 12.4 Combining search results

A hybrid implementation can use:

- Reciprocal Rank Fusion.
- Elasticsearch retriever composition.
- Application-level fusion.
- Calibrated score combination.

Elasticsearch also provides native retriever capabilities in supported versions. Check the deployed version's documentation before choosing an API.

---

## 13. Hybrid Search with Other Vector Databases

| Database      | Hybrid capabilities                                       |
| ------------- | --------------------------------------------------------- |
| Qdrant        | Dense and sparse vectors with fusion                      |
| Elasticsearch | BM25, vector search, retriever composition                |
| OpenSearch    | Lexical and neural/vector search                          |
| Weaviate      | Hybrid keyword and vector search                          |
| Pinecone      | Dense and sparse vector retrieval                         |
| Milvus        | Dense and sparse search with supported ranking mechanisms |
| Vespa         | Flexible multi-phase ranking and hybrid retrieval         |

The database choice should consider:

- Filtering support.
- Hybrid fusion features.
- Indexing and update performance.
- Deployment model.
- Operational complexity.
- Scalability.
- Query latency.
- Cost.
- Security requirements.

Do not select a vector database solely because it supports hybrid search.

---

## 14. Hybrid Retrieval with Reranking

Hybrid retrieval improves candidate coverage, but its ranking may still contain irrelevant results.

A reranker can improve the final order.

### Architecture

```text
                 User Query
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
                Top 30 Candidates
                      |
                      v
                Cross-Encoder
                  Reranker
                      |
                      v
                Final Top 5
                      |
                      v
                 LLM Context
```

### Bi-encoder vs Cross-encoder

| Feature         | Bi-encoder                    | Cross-encoder                      |
| --------------- | ----------------------------- | ---------------------------------- |
| Encoding        | Query and document separately | Query-document pair together       |
| Search speed    | Faster candidate search       | More expensive per pair            |
| Vector indexing | Supported                     | Not directly used for standard ANN |
| Ranking         | Embedding similarity          | Joint relevance score              |
| Typical use     | Candidate generation          | Candidate reranking                |

A common architecture is:

```text
Bi-encoder / BM25:
Retrieve 50 candidates

Cross-encoder:
Rerank 50 candidates

Context builder:
Select final 5–10 passages
```

### Python example

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

def rerank(query, documents, top_k=5):
    pairs = [
        (query, document["text"])
        for document in documents
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        {
            **document,
            "rerank_score": float(score)
        }
        for document, score in ranked[:top_k]
    ]
```

The model above is an example English relevance model. Select and evaluate a model appropriate for the target language and domain.

---

## 15. Hybrid Search Evaluation

Hybrid search must be evaluated against dense-only and sparse-only baselines.

### 15.1 Evaluation setup

Create a representative query dataset:

```json
[
  {
    "query": "How does refresh token rotation work?",
    "relevant_chunk_ids": [
      "auth_101",
      "auth_102"
    ]
  },
  {
    "query": "ERR_CONNECTION_REFUSED",
    "relevant_chunk_ids": [
      "network_201"
    ]
  }
]
```

For every query:

1. Run dense retrieval.
2. Run BM25 retrieval.
3. Run RRF.
4. Run weighted fusion.
5. Run hybrid retrieval with reranking.
6. Calculate evaluation metrics.
7. Compare latency and cost.

### 15.2 Important metrics

#### Recall@K

```math
Recall@K=
\frac{
RelevantRetrieved@K
}{
TotalRelevant
}
```

Measures whether the system finds relevant evidence.

#### Precision@K

```math
Precision@K=
\frac{
RelevantRetrieved@K
}{
K
}
```

Measures the proportion of returned results that are relevant.

#### MRR

```math
MRR=
\frac{1}{N}
\sum_{i=1}^{N}
\frac{1}{rank_i}
```

Measures the ranking position of the first relevant result.

#### nDCG

```math
DCG@K=
\sum_{i=1}^{K}
\frac{2^{rel_i}-1}{\log_2(i+1)}
```

```math
nDCG@K=
\frac{DCG@K}{IDCG@K}
```

Measures ranking quality using graded relevance.

### 15.3 Experiment table

| Configuration     | Recall@10 | Precision@5 | MRR     | nDCG@10 | Latency |
| ----------------- | --------- | ----------- | ------- | ------- | ------- |
| Dense only        | Measure   | Measure     | Measure | Measure | Measure |
| BM25 only         | Measure   | Measure     | Measure | Measure | Measure |
| Hybrid RRF        | Measure   | Measure     | Measure | Measure | Measure |
| Weighted hybrid   | Measure   | Measure     | Measure | Measure | Measure |
| Hybrid + reranker | Measure   | Measure     | Measure | Measure | Measure |

Never insert fabricated benchmark values. Use your own evaluation dataset.

---

## 16. Hybrid Search Optimization

### 16.1 Tune candidate depth

Example experiments:

```text
Dense candidate count:
10, 20, 50, 100

Sparse candidate count:
10, 20, 50, 100

Final result count:
3, 5, 8, 10
```

A larger candidate pool may improve recall, but increases fusion and reranking work.

### 16.2 Tune fusion weights

For weighted fusion, evaluate:

```text
Dense 0.9 / Sparse 0.1
Dense 0.7 / Sparse 0.3
Dense 0.5 / Sparse 0.5
Dense 0.3 / Sparse 0.7
Dense 0.1 / Sparse 0.9
```

Do not assume one weight is optimal for every query type.

### 16.3 Tune RRF

Evaluate different rank constants:

```text
k = 10
k = 30
k = 60
k = 100
```

The impact depends on candidate depth and ranking distributions.

### 16.4 Tune query routing

Test:

- Dense-first queries.
- Sparse-first queries.
- Hybrid queries.
- Exact identifier queries.
- Long natural-language queries.
- Multilingual queries.

### 16.5 Tune reranking

Measure whether reranking improves:

- nDCG.
- MRR.
- Precision.
- Answer faithfulness.
- End-to-end latency.

Keep the reranker only if the improvement justifies its cost.

---

## 17. Common Hybrid Search Problems

| Problem                      | Cause                               | Solution                                 |
| ---------------------------- | ----------------------------------- | ---------------------------------------- |
| BM25 dominates               | Raw scores have larger scale        | Use RRF or calibrated fusion             |
| Dense search dominates       | Incorrect fusion weights            | Evaluate different weights               |
| Duplicate results            | Same chunks appear in both lists    | Deduplicate by chunk ID                  |
| Relevant result missing      | Candidate depth too small           | Increase retrieval coverage              |
| Incorrect query expansion    | Query drift                         | Preserve original query                  |
| Poor exact identifier search | Weak lexical analysis               | Configure analyzers and exact fields     |
| High latency                 | Multiple expensive retrieval calls  | Profile and optimize stages              |
| Wrong ranking                | Weak fusion strategy                | Evaluate RRF and weighted fusion         |
| Inconsistent scores          | Model or index changes              | Version and monitor retrieval components |
| Cross-tenant leakage         | Missing access filters              | Enforce server-side authorization        |
| Low multilingual quality     | Incompatible models or tokenization | Evaluate multilingual components         |

---

## 18. Production Architecture

A production-grade hybrid RAG system should separate ingestion, retrieval, ranking, and generation.

```text
                   DOCUMENT INGESTION
                           |
                           v
                   Document Processing
                           |
                           v
                     Chunking
                           |
                 +---------+---------+
                 |                   |
                 v                   v
            Dense Embedding      Sparse Indexing
                 |                   |
                 v                   v
            Vector Storage       Search Index
                 |                   |
                 +---------+---------+
                           |
                           v
                     USER QUERY
                           |
                           v
                    Authentication
                           |
                           v
                    Query Processing
                           |
                           v
                 Tenant / Access Filters
                           |
                 +---------+---------+
                 |                   |
                 v                   v
             Dense Search        BM25 Search
                 |                   |
                 v                   v
              Candidates          Candidates
                 |                   |
                 +---------+---------+
                           |
                           v
                     Result Fusion
                           |
                           v
                     Deduplication
                           |
                           v
                       Reranking
                           |
                           v
                    Context Selection
                           |
                           v
                     Evidence Validation
                           |
                           v
                      LLM Generation
                           |
                           v
                      Final Response
```

### Production requirements

#### Reliability

- Search timeout configuration.
- Retry policy for transient failures.
- Graceful degradation when one retrieval backend is unavailable.
- Health checks.
- Structured error handling.

#### Security

- Tenant isolation.
- Server-side access filtering.
- Source-level authorization.
- Safe handling of retrieved content.
- Audit logging.

#### Observability

Track:

- Dense search latency.
- Sparse search latency.
- Fusion latency.
- Reranking latency.
- Candidate counts.
- Final result counts.
- Empty-result rate.
- Retrieval failures.
- Query types.
- Evaluation metrics.

#### Versioning

Track:

- Embedding model version.
- Sparse analyzer configuration.
- Chunking version.
- Index version.
- Fusion configuration.
- Reranker version.

A change to one of these components can alter retrieval behavior.

---

## 19. Graceful Degradation

A hybrid search system should not necessarily fail completely when one retrieval backend becomes unavailable.

Example:

```text
Dense Search Available?
    |
    +-- Yes --> Run Dense Search
    |
    +-- No ---> Record Failure

Sparse Search Available?
    |
    +-- Yes --> Run Sparse Search
    |
    +-- No ---> Record Failure

At least one successful result set?
    |
    +-- Yes --> Continue with available results
    |
    +-- No ---> Return controlled retrieval error
```

Important implementation rules:

- Set independent timeouts.
- Preserve backend health status.
- Avoid silently treating backend failures as empty result sets.
- Record which retrieval paths contributed to each answer.
- Apply authorization filters to every available path.
- Avoid returning stale or unauthorized cached results.

If only one backend succeeds, the system may use its results as a fallback, subject to the application's quality and security requirements.

---

## 20. Testing Strategy

### Unit tests

- [ ] RRF rank calculation.
- [ ] Weighted fusion.
- [ ] Score normalization.
- [ ] Missing candidate handling.
- [ ] Duplicate removal.
- [ ] Stable tie-breaking.

### Integration tests

- [ ] Dense index query.
- [ ] Sparse index query.
- [ ] Hybrid fusion.
- [ ] Metadata filtering.
- [ ] Reranking.
- [ ] Empty-result behavior.
- [ ] Backend timeout behavior.

### Security tests

- [ ] Unauthorized document exclusion.
- [ ] Cross-tenant isolation.
- [ ] Permission changes.
- [ ] Deleted-document exclusion.
- [ ] Cached-result authorization.

### Evaluation tests

- [ ] Recall@K regression.
- [ ] Precision@K regression.
- [ ] MRR regression.
- [ ] nDCG regression.
- [ ] Latency regression.

---

## 21. Recommended Project Structure

```text
hybrid-rag/
│
├── app/
│   ├── main.py
│   │
│   ├── config/
│   │   └── settings.py
│   │
│   ├── embeddings/
│   │   ├── dense_encoder.py
│   │   └── sparse_encoder.py
│   │
│   ├── retrieval/
│   │   ├── dense_retriever.py
│   │   ├── sparse_retriever.py
│   │   ├── hybrid_retriever.py
│   │   ├── query_router.py
│   │   └── query_expansion.py
│   │
│   ├── fusion/
│   │   ├── rrf.py
│   │   ├── weighted_fusion.py
│   │   └── normalization.py
│   │
│   ├── ranking/
│   │   └── reranker.py
│   │
│   ├── security/
│   │   └── access_filter.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── evaluator.py
│   │
│   └── schemas/
│       └── search.py
│
├── tests/
│   ├── test_rrf.py
│   ├── test_weighted_fusion.py
│   ├── test_hybrid_retrieval.py
│   ├── test_query_router.py
│   └── test_access_filter.py
│
├── datasets/
│   └── retrieval_eval.json
│
├── requirements.txt
└── README.md
```

---

## 22. Interview Questions and Answers

#### Q1. What is hybrid search?

Hybrid search combines multiple retrieval approaches, commonly dense vector search and sparse lexical search, to improve evidence retrieval.

#### Q2. Why is hybrid search better than dense retrieval alone?

It can recover exact terms, identifiers, and technical keywords that semantic retrieval may miss while preserving semantic matching capabilities.

#### Q3. What is RRF?

Reciprocal Rank Fusion combines multiple ranked lists using reciprocal rank contributions.

#### Q4. Why does RRF not require score normalization?

It uses document ranks instead of combining the original scores, so incompatible score scales are less problematic.

#### Q5. What is weighted score fusion?

It combines numerical retrieval scores using configurable weights, generally after ensuring the scores are comparable.

#### Q6. What is the difference between RRF and weighted fusion?

RRF combines ranking positions. Weighted fusion combines numerical scores. Weighted fusion requires more careful score calibration.

#### Q7. Why is BM25 useful in technical RAG?

It is effective for exact terminology, function names, identifiers, error codes, and other lexical matches.

#### Q8. Can hybrid search work without an embedding model?

Yes. Multiple lexical or structured search systems can be combined, but the common RAG implementation combines dense embeddings with sparse retrieval.

#### Q9. What is query expansion?

Query expansion adds related terminology or alternative formulations to improve retrieval coverage.

#### Q10. What is query routing?

Query routing selects an appropriate retrieval strategy according to query characteristics.

#### Q11. What is the role of a cross-encoder?

It evaluates query-document pairs jointly and can rerank a candidate set more accurately than a simple embedding similarity score, at greater computational cost.

#### Q12. Why is candidate depth important?

The fusion algorithm cannot recover relevant documents that neither initial retriever returned.

#### Q13. How do you evaluate hybrid search?

Use a labeled retrieval dataset and compare Recall@K, Precision@K, MRR, nDCG, latency, and cost against dense-only and sparse-only baselines.

#### Q14. How do you handle a failed sparse search backend?

Use explicit timeout and health handling. If policy permits, continue with the successful dense results and record the degraded retrieval mode.

#### Q15. What is the main challenge in production hybrid search?

Balancing retrieval quality, latency, operational complexity, access control, and cost while maintaining consistent evaluation.

---

## 23. Practical Assignments

### Assignment 1 — Build Dense and Sparse Retrievers

- [ ] Create 100–500 sample documents.
- [ ] Implement dense embeddings.
- [ ] Implement BM25.
- [ ] Build separate retrieval functions.
- [ ] Return Top-10 results from each.

### Assignment 2 — Implement RRF

- [ ] Implement RRF from scratch.
- [ ] Combine dense and sparse result lists.
- [ ] Handle documents missing from one list.
- [ ] Test tied scores.
- [ ] Test different rank constants.

### Assignment 3 — Implement Weighted Fusion

- [ ] Implement min-max normalization.
- [ ] Implement weighted score fusion.
- [ ] Test missing candidates.
- [ ] Compare multiple dense/sparse weights.
- [ ] Compare with RRF.

### Assignment 4 — Build Hybrid Search with Qdrant

- [ ] Create dense vectors.
- [ ] Create sparse vectors.
- [ ] Store both representations.
- [ ] Implement RRF query fusion.
- [ ] Apply metadata filters.
- [ ] Test exact and semantic queries.

### Assignment 5 — Add Reranking

- [ ] Retrieve 30–50 candidates.
- [ ] Implement cross-encoder reranking.
- [ ] Select final Top-5.
- [ ] Compare nDCG before and after reranking.
- [ ] Measure latency.

### Assignment 6 — Build Evaluation Pipeline

- [ ] Create 50–100 representative queries.
- [ ] Label relevant document IDs.
- [ ] Measure Recall@5 and Recall@10.
- [ ] Measure Precision@5.
- [ ] Calculate MRR.
- [ ] Calculate nDCG@10.
- [ ] Compare all configurations.

### Assignment 7 — Production Hybrid RAG

Implement:

```text
Query
  |
  v
Authentication
  |
  v
Query Router
  |
  +----------+----------+
  |                     |
  v                     v
Dense Search         BM25 Search
  |                     |
  +----------+----------+
             |
             v
          RRF Fusion
             |
             v
        Deduplication
             |
             v
          Reranking
             |
             v
       Access Validation
             |
             v
      Context Construction
             |
             v
             LLM
```

- [ ] Modular architecture.
- [ ] Structured logging.
- [ ] Backend timeouts.
- [ ] Graceful degradation.
- [ ] Tenant isolation.
- [ ] Unit and integration tests.
- [ ] Evaluation report.
- [ ] Latency measurements.

---

## 24. Chapter Completion Checklist

#### Fundamentals

- [ ] Understand dense and sparse retrieval.
- [ ] Understand why hybrid search is needed.
- [ ] Understand score and rank fusion.

#### Fusion algorithms

- [ ] Implement RRF.
- [ ] Implement weighted fusion.
- [ ] Understand score normalization.
- [ ] Compare fusion methods.

#### Query processing

- [ ] Understand query expansion.
- [ ] Understand query rewriting.
- [ ] Understand query routing.
- [ ] Preserve exact identifiers and constraints.

#### Implementation

- [ ] Build hybrid search with Qdrant.
- [ ] Understand Elasticsearch hybrid retrieval.
- [ ] Add a reranker.
- [ ] Add metadata filtering.

#### Production

- [ ] Measure retrieval metrics.
- [ ] Implement graceful degradation.
- [ ] Implement access control.
- [ ] Monitor latency.
- [ ] Version retrieval components.

---

## 25. Recommended References

### Research papers

1. Cormack, Clarke, and Buettcher — [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114)
2. Robertson and Zaragoza — [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
3. Lewis et al. — [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)

### Documentation

- [Qdrant Hybrid Queries](https://qdrant.tech/documentation/search/hybrid-queries/)
- [Qdrant Query API](https://qdrant.tech/documentation/search/)
- [Elasticsearch Hybrid Search](https://www.elastic.co/guide/en/elasticsearch/reference/current/retrievers-overview.html)
- [Elasticsearch Vector Search](https://www.elastic.co/guide/en/elasticsearch/reference/current/knn-search.html)
- [Weaviate Hybrid Search](https://docs.weaviate.io/weaviate/search/hybrid)
- [OpenSearch Neural Search](https://docs.opensearch.org/latest/vector-search/ai-search/hybrid-search/)
- [Sentence Transformers](https://www.sbert.net/)

---

## 26. Final Summary

Hybrid search combines multiple retrieval approaches to improve the relevance and coverage of retrieved evidence.

| Concept          | Purpose                                  |
| ---------------- | ---------------------------------------- |
| Dense retrieval  | Semantic matching                        |
| Sparse retrieval | Exact lexical matching                   |
| BM25             | Probabilistic keyword ranking            |
| RRF              | Rank-based fusion                        |
| Weighted fusion  | Score-based combination                  |
| Normalization    | Make score distributions more comparable |
| Query expansion  | Improve lexical and semantic coverage    |
| Query routing    | Select retrieval strategy                |
| Reranking        | Improve candidate ordering               |
| Evaluation       | Measure actual retrieval performance     |

**Production principle:** Use dense and sparse retrieval as complementary candidate generators, combine them with an evaluated fusion method, and optimize the final evidence set using ranking, filtering, and evaluation.
