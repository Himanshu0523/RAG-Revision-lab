
# 08. Similarity Search in RAG

## 1. What Is Similarity Search?

Similarity search is the process of finding data points that are most similar to a given query based on a distance or similarity function.

In Retrieval-Augmented Generation (RAG), similarity search retrieves document chunks whose embeddings are closest to the query embedding.

Example:

User query:

```text
How does Redis improve backend performance?
```

Document collection:

```text
Document 1: Redis is an in-memory data store used for caching.
Document 2: Docker packages applications into containers.
Document 3: Redis supports caching and fast data access.
Document 4: Gradient descent optimizes machine learning models.
```

The embedding model converts the query and documents into vectors.

Similarity search ranks the document vectors and returns the most relevant candidates.

### Basic architecture

```text
                 User Query
                     |
                     v
              Query Embedding
                     |
                     v
                Query Vector
                     |
                     v
             Similarity Search
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Vector 1   Vector 2   Vector 3
          |          |          |
          +----------+----------+
                     |
                     v
               Score Ranking
                     |
                     v
                 Top-K Results
                     |
                     v
              Relevant Documents
                     |
                     v
                 LLM Context
```

### Why similarity search matters

- Retrieves semantically related documents.
- Supports natural-language queries.
- Finds information without requiring exact keyword matches.
- Enables large-scale semantic retrieval.
- Provides the candidate documents used by downstream RAG components.

---

## 2. Mathematical Foundation

Let the document embeddings be:

```math
D=\{d_1,d_2,\ldots,d_N\}
```

Where each document vector has dimension $`k`$:

```math
d_i \in \mathbb{R}^{k}
```

Let the query embedding be:

```math
q \in \mathbb{R}^{k}
```

The similarity search system calculates a score between the query and each document.

```math
score(q,d_i)=similarity(q,d_i)
```

The system ranks the documents and returns the top $`K`$.

```math
TopK(q)=
\underset{d_i \in D}{argTopK}\ score(q,d_i)
```

For distance-based search, lower values indicate better matches:

```math
TopK(q)=
\underset{d_i \in D}{argTopK}_{smallest}\ distance(q,d_i)
```

### Important terminology

| Term             | Meaning                                |
| ---------------- | -------------------------------------- |
| Query vector     | Embedding of the user's query          |
| Document vector  | Embedding of a document chunk          |
| Similarity score | Measure of vector similarity           |
| Distance         | Measure of vector separation           |
| Nearest neighbor | Closest vector to a query              |
| KNN              | K-Nearest Neighbors                    |
| ANN              | Approximate Nearest Neighbors          |
| Top-K            | Number of results returned             |
| Recall@K         | Fraction of relevant results retrieved |
| Index            | Data structure that accelerates search |

---

## 3. Similarity Metrics

A similarity metric determines how two vectors are compared.

The choice of metric affects retrieval ranking and must be consistent with the embedding model's training objective and vector database configuration.

### 3.1 Cosine Similarity

Cosine similarity measures the angle between two vectors.

```math
Cosine(A,B)=
\frac{A \cdot B}
{\|A\|_2\|B\|_2}
```

Where:

- $`A`$ = First vector.
- $`B`$ = Second vector.
- $`A \cdot B`$ = Dot product.
- $`\|A\|_2`$ = L2 norm.

Interpretation:

| Score | General interpretation |
| ----: | ---------------------- |
|     1 | Same direction         |
|     0 | Orthogonal vectors     |
|    -1 | Opposite direction     |

These are geometric interpretations, not calibrated relevance probabilities.

Python:

```python
import numpy as np

def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        raise ValueError("Zero vector detected")

    return float(np.dot(a, b) / denominator)
```

### 3.2 Dot Product

Dot product measures the alignment and magnitude of two vectors.

```math
A \cdot B =
\sum_{i=1}^{k}A_iB_i
```

Python:

```python
import numpy as np

def dot_product(a, b):
    return float(np.dot(a, b))
```

For L2-normalized vectors:

```math
A \cdot B = Cosine(A,B)
```

For unnormalized vectors, magnitude influences the score.

### 3.3 Euclidean Distance

Euclidean distance measures the straight-line distance between two vectors.

```math
D(A,B)=
\sqrt{
\sum_{i=1}^{k}(A_i-B_i)^2
}
```

Python:

```python
def euclidean_distance(a, b):
    return float(
        np.linalg.norm(
            np.asarray(a) - np.asarray(b)
        )
    )
```

Lower distance indicates closer vectors.

### 3.4 Manhattan Distance

Manhattan distance calculates the sum of absolute differences.

```math
D(A,B)=
\sum_{i=1}^{k}|A_i-B_i|
```

Python:

```python
def manhattan_distance(a, b):
    return float(
        np.sum(
            np.abs(
                np.asarray(a) - np.asarray(b)
            )
        )
    )
```

### Comparison

| Metric             | Type       | Better result |
| ------------------ | ---------- | ------------- |
| Cosine similarity  | Similarity | Higher        |
| Dot product        | Similarity | Higher        |
| Euclidean distance | Distance   | Lower         |
| Manhattan distance | Distance   | Lower         |

**Production rule:** Never change the metric arbitrarily. Check the embedding model's expected scoring behavior and the vector database's index configuration.

---

## 4. Exact Nearest Neighbor Search (KNN)

Exact nearest-neighbor search calculates the distance or similarity between the query and every vector in the collection.

It then returns the best K results.

### Architecture

```text
Query Vector
     |
     v
Compare with Vector 1
     |
     v
Compare with Vector 2
     |
     v
Compare with Vector 3
     |
     v
       ...
     |
     v
Compare with Vector N
     |
     v
Sort All Scores
     |
     v
Return Top-K
```

### Algorithm

1. Receive the query vector.
2. Iterate through all document vectors.
3. Calculate the similarity score.
4. Store document IDs and scores.
5. Sort scores.
6. Return the top K documents.

### Python implementation

```python
import numpy as np

def exact_similarity_search(
    query_vector,
    document_vectors,
    documents,
    top_k=5
):
    query = np.asarray(
        query_vector,
        dtype=np.float32
    )

    vectors = np.asarray(
        document_vectors,
        dtype=np.float32
    )

    if vectors.ndim != 2:
        raise ValueError("Expected a 2D vector matrix")

    if len(vectors) != len(documents):
        raise ValueError("Vector/document count mismatch")

    if vectors.shape[1] != query.shape[0]:
        raise ValueError("Embedding dimension mismatch")

    if not 0 < top_k <= len(documents):
        raise ValueError("Invalid top_k")

    query_norm = np.linalg.norm(query)
    vector_norms = np.linalg.norm(vectors, axis=1)

    if query_norm == 0 or np.any(vector_norms == 0):
        raise ValueError("Zero vectors are not supported")

    scores = (
        vectors @ query
    ) / (
        vector_norms * query_norm
    )

    indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "document": documents[index],
            "score": float(scores[index])
        }
        for index in indices
    ]
```

### Complexity analysis

Let:

- $`N`$ = Number of document vectors.
- $`D`$ = Vector dimension.

Similarity computation:

```math
O(ND)
```

Full sorting:

```math
O(N\log N)
```

Total:

```math
O(ND+N\log N)
```

If a heap is used to maintain only the best K results, ranking can be reduced to approximately:

```math
O(N\log K)
```

The vector comparisons still require:

```math
O(ND)
```

### Advantages

- Exact results.
- Simple implementation.
- Reliable baseline for evaluation.
- No approximation-related recall loss.

### Disadvantages

- Expensive for very large collections.
- Every query requires examining all vectors.
- High latency at scale.

### When to use

- Small datasets.
- Testing and evaluation.
- Ground-truth generation.
- Collections where exact search is affordable.

---

## 5. Approximate Nearest Neighbor Search (ANN)

ANN algorithms retrieve vectors that are likely to be nearest neighbors without necessarily comparing every vector.

They trade some retrieval accuracy for improved search speed and scalability.

### Why ANN is necessary

Consider:

- 10 million documents.
- 768 dimensions per vector.
- Millions of search requests.

A brute-force search repeatedly compares each query against all 10 million vectors.

ANN indexes reduce the number of vectors that must be examined.

### Architecture

```text
             Document Vectors
                    |
                    v
                ANN Index
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Graph    Clusters   Quantized
        Index     Index      Vectors
          |         |         |
          +---------+---------+
                    |
                    v
                Query Vector
                    |
                    v
             Candidate Search
                    |
                    v
             Candidate Ranking
                    |
                    v
                  Top-K
```

### ANN characteristics

| Property    | Exact KNN                | ANN                            |
| ----------- | ------------------------ | ------------------------------ |
| Accuracy    | Exact                    | Approximate                    |
| Search work | Usually all vectors      | Reduced candidate set          |
| Latency     | Can be high              | Usually lower                  |
| Scalability | Expensive at large scale | Designed for large collections |
| Complexity  | Low                      | Higher                         |
| Recall      | Exact baseline           | Depends on index settings      |

### Important metrics

ANN systems should be evaluated using:

- Recall@K against exact nearest neighbors.
- Query latency.
- Throughput.
- Index memory.
- Index build time.
- Update and deletion cost.

---

## 6. HNSW (Hierarchical Navigable Small World)

HNSW is a graph-based approximate nearest-neighbor algorithm.

It creates a hierarchy of navigable proximity graphs.

Each vector becomes a node. Nodes are connected to nearby vectors through graph edges.

Search navigates the graph toward vectors closest to the query.

### Architecture

```text
             Layer 2
          A -------- D
           \        /
            \      /
             \    /
              \  /

             Layer 1
       A ---- B ---- D ---- F
        \     |      |     /
         \    |      |    /
          C --+------E---+

             Layer 0
     A -- B -- C -- D -- E -- F -- G
      \  / \  / \  / \  / \  / \  /
       Additional local connections
```

This is a conceptual illustration. Actual HNSW graphs contain data-dependent connections.

### How HNSW works

1. Vectors are inserted into a multi-layer graph.
2. Higher layers contain fewer nodes.
3. Search begins at an entry point in an upper layer.
4. The algorithm greedily moves toward closer neighbors.
5. It descends through lower layers.
6. The bottom layer performs a broader local search.
7. The best candidates are returned.

### Important parameters

| Parameter       | Meaning                            | Trade-off                       |
| --------------- | ---------------------------------- | ------------------------------- |
| M               | Maximum graph connections per node | Memory versus connectivity      |
| ef_construction | Candidate breadth during indexing  | Build time versus graph quality |
| ef_search       | Candidate breadth during search    | Latency versus recall           |

### Increasing ef_search

Generally:

- Higher ef_search examines more candidates.
- Recall often improves.
- Query latency and computation increase.

### Advantages

- Strong retrieval quality.
- Fast search in many workloads.
- Supports incremental insertion.
- Widely implemented by vector databases.

### Disadvantages

- Graph memory overhead.
- Index construction can be expensive.
- Parameter tuning is necessary.
- Deletion and update behavior varies by implementation.

### When to use

- Medium and large vector collections.
- Low-latency semantic search.
- Frequently queried RAG knowledge bases.

---

## 7. IVF (Inverted File Index)

IVF divides vectors into clusters using a clustering algorithm such as K-means.

Each vector is assigned to a cluster.

At query time, the system identifies the nearest clusters and searches their vectors instead of the entire dataset.

### Architecture

```text
              Document Vectors
                     |
                     v
                 K-Means
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Cluster 1  Cluster 2  Cluster 3
          |          |          |
          v          v          v
        Vectors    Vectors    Vectors
          |          |          |
          +----------+----------+
                     |
                     v
                  Query
                     |
                     v
             Find Nearest Clusters
                     |
                     v
               Probe Selected
                  Clusters
                     |
                     v
              Search Candidates
                     |
                     v
                  Top-K
```

### K-means clustering

K-means assigns each vector to the nearest centroid.

Objective:

```math
J =
\sum_{i=1}^{N}
\|x_i-\mu_{c_i}\|^2
```

Where:

- $`x_i`$ = Data vector.
- $`\mu_{c_i}`$ = Assigned cluster centroid.
- $`c_i`$ = Cluster assignment.

### IVF parameters

| Parameter     | Meaning                               |
| ------------- | ------------------------------------- |
| nlist         | Number of clusters                    |
| nprobe        | Number of clusters searched per query |
| Centroid      | Cluster representative                |
| Inverted list | Vectors assigned to a cluster         |

### nprobe trade-off

Low nprobe:

- Fewer clusters searched.
- Faster retrieval.
- Potentially lower recall.

High nprobe:

- More clusters searched.
- Higher recall in many cases.
- Increased latency.

### Advantages

- Reduces search space.
- Useful for large vector collections.
- Can work with compression techniques.
- Offers configurable search breadth.

### Disadvantages

- Requires clustering.
- Poor clustering can reduce recall.
- Index training and maintenance are necessary.
- Small nprobe can miss relevant vectors.

---

## 8. Product Quantization (PQ)

Product Quantization compresses high-dimensional vectors to reduce memory usage.

It divides a vector into smaller subvectors and quantizes each subvector using a learned codebook.

### Basic idea

Suppose a vector has 8 dimensions:

```text
Original:
[0.2, 0.4, 0.1, 0.8, 0.7, 0.3, 0.5, 0.9]
```

Split into subvectors:

```text
Subvector 1:
[0.2, 0.4]

Subvector 2:
[0.1, 0.8]

Subvector 3:
[0.7, 0.3]

Subvector 4:
[0.5, 0.9]
```

Each subvector is represented by the ID of its nearest codebook centroid.

```text
Original Vector
       |
       v
Split into Subvectors
       |
       v
Quantize Each Subvector
       |
       v
[Code 12, Code 4, Code 21, Code 7]
```

The compressed representation stores compact codes rather than the original floating-point vector.

### Advantages

- Significant memory reduction.
- Faster candidate-distance computation in supported implementations.
- Useful for very large datasets.

### Disadvantages

- Approximation error.
- Requires codebook training.
- More complex indexing.
- May reduce retrieval recall.

### Common combination

IVF-PQ combines:

- IVF for selecting clusters.
- PQ for compressing vectors.

This is useful when memory efficiency is important.

---

## 9. ANN Algorithm Comparison

| Algorithm | Index approach                         | Strength                        | Limitation                            |
| --------- | -------------------------------------- | ------------------------------- | ------------------------------------- |
| Flat      | Brute-force                            | Exact results                   | Expensive at scale                    |
| HNSW      | Graph                                  | Strong latency/recall trade-off | Memory overhead                       |
| IVF       | Clustering                             | Search-space reduction          | Clustering quality                    |
| IVF-PQ    | Clustering + compression               | Memory efficiency               | Approximation error                   |
| ScaNN     | Partitioning and scoring optimizations | Large-scale retrieval           | Configuration and workload dependence |
| DiskANN   | Disk-oriented graph search             | Large datasets beyond RAM       | I/O and hardware considerations       |

The best algorithm depends on dataset size, update frequency, latency requirements, memory budget, and recall targets.

---

## 10. Vector Indexing

A vector index is a data structure that accelerates nearest-neighbor search.

Without an index, the system may need to scan every vector.

With an index, it can search a smaller candidate set.

### Indexing workflow

```text
Document Embeddings
        |
        v
Index Construction
        |
        v
Vector Index
        |
        v
Query Vector
        |
        v
Index Search
        |
        v
Candidate Vectors
        |
        v
Similarity Ranking
        |
        v
Top-K Results
```

### Common index types

- Flat index.
- HNSW index.
- IVF index.
- IVF-PQ index.
- DiskANN index.

### Index configuration considerations

- Vector dimension.
- Similarity metric.
- Number of vectors.
- Expected query rate.
- Recall target.
- Memory availability.
- Insert and update frequency.
- Persistence and recovery.
- Filter requirements.

### Index maintenance

Production systems need a plan for:

- New document insertion.
- Document updates.
- Deletion.
- Index rebuilding.
- Model migration.
- Collection backup.
- Index versioning.

---

## 11. Metadata Filtering

Similarity search can be combined with metadata filters.

Instead of searching every document, the system first restricts the search to records satisfying specified conditions.

### Example

Suppose documents have metadata:

```json
{
  "document_id": "doc_101",
  "department": "engineering",
  "language": "en",
  "access_level": "internal",
  "year": 2026
}
```

Query:

```text
Find backend architecture documents.
```

Filter:

```json
{
  "department": "engineering",
  "language": "en"
}
```

### Filtered retrieval

```text
User Query
    |
    v
Query Embedding
    |
    +----------------------+
    |                      |
    v                      v
Metadata Filter       Vector Index
    |                      |
    +----------+-----------+
               |
               v
         Filtered Search
               |
               v
             Top-K
```

### Types of filtering

| Filter         | Example                          |
| -------------- | -------------------------------- |
| Equality       | department = engineering         |
| Range          | year >= 2025                     |
| Membership     | category IN (...)                |
| Boolean        | is_active = true                 |
| Access control | user has permission              |
| Combined       | department AND year AND language |

### Important security rule

Authorization must be enforced server-side. Never rely on a user-provided metadata filter alone to protect confidential documents.

Apply trusted identity and permission constraints before returning retrieved content.

### Filtering strategies

**Pre-filtering:** Restrict eligible records before vector search.

**Post-filtering:** Retrieve candidates first and then remove records that do not satisfy filters.

**Integrated filtering:** Use an index that supports filtered vector search.

The best approach depends on database implementation, filter selectivity, index structure, and recall requirements.

---

## 12. Hybrid Search

Hybrid search combines dense vector retrieval with sparse keyword retrieval.

Dense retrieval captures semantic relationships.

Sparse retrieval captures lexical relationships and exact terms.

### Why hybrid search?

Consider:

```text
Query:
Find documentation for error code AUTH_403_REFRESH.
```

A dense embedding model may understand the general authentication topic, but exact identifiers can be more reliably matched using keyword retrieval.

Hybrid search combines both.

### Architecture

```text
                   User Query
                       |
             +---------+---------+
             |                   |
             v                   v
        Dense Embedding       Tokenization
             |                   |
             v                   v
        Vector Search        BM25 Search
             |                   |
             v                   v
       Dense Results         Sparse Results
             |                   |
             +---------+---------+
                       |
                       v
                 Result Fusion
                       |
                       v
                    Top-K
                       |
                       v
                   Reranking
                       |
                       v
                Final Documents
```

### BM25

BM25 is a probabilistic ranking function used in information retrieval.

A common form:

```math
BM25(q,D)=
\sum_{t\in q}
IDF(t)
\cdot
\frac{
f(t,D)(k_1+1)
}{
f(t,D)+k_1
\left(
1-b+b\frac{|D|}{avgdl}
\right)
}
```

Where:

- $`q`$ = Query terms.
- $`D`$ = Document.
- $`f(t,D)`$ = Term frequency.
- $`|D|`$ = Document length.
- $`avgdl`$ = Average document length.
- $`k_1,b`$ = Ranking parameters.
- $`IDF(t)`$ = Inverse document frequency.

### Reciprocal Rank Fusion (RRF)

RRF combines rankings from multiple retrieval systems.

```math
RRF(d)=
\sum_{r \in R}
\frac{1}{k+rank_r(d)}
```

Where:

- $`R`$ = Set of ranking systems.
- $`rank_r(d)`$ = Position of document $`d`$ in ranking $`r`$.
- $`k`$ = Smoothing constant.

### Python implementation

```python
def reciprocal_rank_fusion(
    rankings,
    k=60
):
    scores = {}

    for ranking in rankings:
        for rank, document_id in enumerate(
            ranking,
            start=1
        ):
            scores[document_id] = (
                scores.get(document_id, 0.0)
                + 1.0 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )
```

### Advantages

- Combines semantic and lexical relevance.
- Improves retrieval for exact identifiers.
- Useful for technical documentation.
- Often more robust than relying on only one retrieval approach.

---

## 13. Reranking

Reranking is the process of reordering initially retrieved candidates using a more accurate relevance model.

A common RAG architecture:

1. Retrieve 50 candidate chunks.
2. Pass query-document pairs to a reranker.
3. Calculate relevance scores.
4. Sort candidates.
5. Keep the best 5–10 chunks.

### Bi-encoder versus cross-encoder

**Bi-encoder:**

Encodes the query and document independently.

```text
Query ------> Encoder ------> Query Vector

Document --> Encoder ------> Document Vector

                    |
                    v
              Similarity Score
```

Useful for large-scale candidate retrieval.

**Cross-encoder:**

Processes the query and document together.

```text
Query + Document
       |
       v
 Cross-Encoder
       |
       v
 Relevance Score
```

A cross-encoder can model detailed token interactions between the query and document, but it is generally more expensive to run across a large corpus.

### Two-stage retrieval

```text
All Documents
      |
      v
Dense / Hybrid Retrieval
      |
      v
Top 50 Candidates
      |
      v
Cross-Encoder Reranking
      |
      v
Top 5 Results
      |
      v
LLM Context
```

### Example with Sentence Transformers

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

query = "How does Redis improve API performance?"

documents = [
    "Redis provides in-memory caching for frequently accessed data.",
    "Docker packages software into containers.",
    "Redis supports low-latency data access."
]

pairs = [
    [query, document]
    for document in documents
]

scores = reranker.predict(pairs)

ranked = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

for document, score in ranked:
    print(score, document)
```

Reranker scores are model-specific relevance scores, not automatically probabilities.

---

## 14. Search Parameters and Tuning

### Top-K

Top-K controls the number of retrieved candidates.

Example:

```python
top_k = 5
```

Small K:

- Less context.
- Lower downstream processing cost.
- May miss relevant information.

Large K:

- More coverage.
- Higher context consumption.
- May introduce irrelevant documents.

### Search breadth

ANN algorithms expose parameters that control how broadly they search.

Examples:

- HNSW: ef_search.
- IVF: nprobe.
- Other indexes: algorithm-specific candidate limits.

### Candidate pool

A reranker typically receives more candidates than the final number sent to the LLM.

Example:

```text
Initial retrieval: 50
Reranking:         50
Final context:      8
```

These are illustrative values. Tune them using retrieval and answer evaluation.

### Tuning strategy

1. Build a representative query dataset.
2. Generate exact nearest-neighbor results.
3. Configure ANN parameters.
4. Measure recall against exact results.
5. Measure latency and memory.
6. Repeat with different configurations.
7. Select the configuration that meets quality and performance targets.

---

## 15. Similarity Search Evaluation

Search quality must be measured against a labeled evaluation dataset.

### 15.1 Recall@K

Measures how many relevant documents appear in the top K results.

```math
Recall@K =
\frac{
\text{Relevant documents in top K}
}{
\text{All relevant documents}
}
```

### 15.2 Precision@K

```math
Precision@K =
\frac{
\text{Relevant documents in top K}
}{
K
}
```

### 15.3 Mean Reciprocal Rank

```math
MRR =
\frac{1}{|Q|}
\sum_{q \in Q}
\frac{1}{rank_q}
```

### 15.4 nDCG@K

Evaluates ranking quality using graded relevance.

```math
DCG@K =
\sum_{i=1}^{K}
\frac{2^{rel_i}-1}{\log_2(i+1)}
```

```math
nDCG@K =
\frac{DCG@K}{IDCG@K}
```

### 15.5 ANN Recall

ANN recall compares approximate search results with exact nearest-neighbor results.

```math
ANN\ Recall@K =
\frac{
|ANN_K(q)\cap Exact_K(q)|
}{K}
```

This measures how closely the ANN index reproduces exact neighbors. It is different from relevance Recall@K, which uses human-labeled relevant documents.

### Evaluation table

| Configuration | ANN Recall@10 | Relevance Recall@10 | p95 latency |
| ------------- | ------------: | ------------------: | ----------: |
| Exact Flat    |          1.00 |             Measure |     Measure |
| HNSW A        |       Measure |             Measure |     Measure |
| HNSW B        |       Measure |             Measure |     Measure |
| IVF A         |       Measure |             Measure |     Measure |
| IVF-PQ        |       Measure |             Measure |     Measure |

Do not fill performance numbers without running the benchmark.

---

## 16. Similarity Search with FAISS

FAISS is a library for efficient similarity search and clustering of dense vectors.

It supports exact and approximate indexing approaches.

### Installation

```bash
pip install faiss-cpu numpy sentence-transformers
```

### Exact search using IndexFlatIP

For normalized vectors, inner product is equivalent to cosine similarity.

```python
import faiss
import numpy as np

documents = [
    "RAG combines retrieval and generation.",
    "Redis is an in-memory data store.",
    "Docker packages applications into containers.",
    "Vector databases support similarity search."
]

vectors = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(vectors)

query = "How does semantic retrieval work?"

query_vector = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

scores, indices = index.search(
    query_vector,
    k=3
)

for score, idx in zip(scores[0], indices[0]):
    print(
        float(score),
        documents[idx]
    )
```

### HNSW with FAISS

```python
import faiss

dimension = vectors.shape[1]

index = faiss.IndexHNSWFlat(
    dimension,
    32,
    faiss.METRIC_INNER_PRODUCT
)

index.hnsw.efConstruction = 200
index.hnsw.efSearch = 64

index.add(vectors)

scores, indices = index.search(
    query_vector,
    k=5
)
```

Parameter values are illustrative. Benchmark them against your dataset.

### IVF with FAISS

```python
import faiss

dimension = vectors.shape[1]
number_of_clusters = 100

quantizer = faiss.IndexFlatIP(dimension)

index = faiss.IndexIVFFlat(
    quantizer,
    dimension,
    number_of_clusters,
    faiss.METRIC_INNER_PRODUCT
)

index.train(vectors)

index.add(vectors)

index.nprobe = 10

scores, indices = index.search(
    query_vector,
    k=5
)
```

IVF requires enough training vectors to produce meaningful clusters. For a small demonstration dataset, use Flat or HNSW rather than forcing IVF training.

---

## 17. Similarity Search with Qdrant

Qdrant is a vector database that supports similarity search, metadata filtering, and multiple indexing capabilities.

### Installation

```bash
pip install qdrant-client
```

### Connect

```python
from qdrant_client import QdrantClient

client = QdrantClient(
    url="http://localhost:6333"
)
```

### Create collection

```python
from qdrant_client.models import (
    Distance,
    VectorParams
)

collection_name = "rag_similarity"

client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE
    )
)
```

The dimension must match the selected embedding model.

### Insert vectors

```python
from qdrant_client.models import PointStruct

points = [
    PointStruct(
        id=index,
        vector=vector.tolist(),
        payload={
            "text": document,
            "source": "sample"
        }
    )
    for index, (document, vector)
    in enumerate(zip(documents, vectors))
]

client.upsert(
    collection_name=collection_name,
    points=points
)
```

### Search

```python
results = client.query_points(
    collection_name=collection_name,
    query=query_vector[0].tolist(),
    limit=5
).points

for result in results:
    print(
        result.score,
        result.payload["text"]
    )
```

### Metadata filtering

```python
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue
)

results = client.query_points(
    collection_name=collection_name,
    query=query_vector[0].tolist(),
    query_filter=Filter(
        must=[
            FieldCondition(
                key="source",
                match=MatchValue(value="sample")
            )
        ]
    ),
    limit=5
).points
```

Use the Qdrant payload schema and current client documentation when implementing advanced filters or production indexes.

---

## 18. Search Optimization for Production

### 18.1 Use ANN indexing

Avoid full collection scans when the dataset and latency requirements justify an approximate index.

### 18.2 Tune search breadth

Increase candidate exploration when recall is too low, then measure latency.

### 18.3 Use metadata filtering

Reduce the eligible search space using trusted filters.

### 18.4 Combine dense and sparse retrieval

Use hybrid retrieval for semantic queries mixed with exact identifiers.

### 18.5 Rerank candidates

Use a more expensive model on a limited candidate set rather than on the entire corpus.

### 18.6 Cache frequent queries

Cache query results when the corpus version, user permissions, and search configuration are unchanged.

### 18.7 Batch operations

Batch embedding and ingestion work to reduce overhead.

### 18.8 Monitor search performance

Track:

- p50 latency.
- p95 latency.
- p99 latency.
- Recall@K.
- ANN recall.
- Index memory.
- Query throughput.
- Filter selectivity.
- Timeout rate.
- Empty-result rate.

### 18.9 Optimize access patterns

Use pagination or controlled candidate expansion where supported. Avoid returning large payloads when only document IDs and scores are initially required.

---

## 19. Common Similarity Search Problems

| Problem                        | Cause                             | Solution                                |
| ------------------------------ | --------------------------------- | --------------------------------------- |
| Irrelevant results             | Weak embeddings or poor chunking  | Evaluate embeddings and chunking        |
| Missing relevant results       | Low ANN recall                    | Tune index parameters                   |
| High latency                   | Large candidate set               | Optimize index and search breadth       |
| Incorrect score interpretation | Metric mismatch                   | Verify metric configuration             |
| Duplicate results              | Overlapping chunks                | Deduplicate or group results            |
| Wrong department documents     | Missing metadata filters          | Apply trusted filtering                 |
| Exact identifier not found     | Dense-only retrieval              | Add sparse retrieval                    |
| Good candidates in wrong order | Ranking weakness                  | Add reranking                           |
| Empty search results           | Strict filters or threshold       | Inspect filters and score distributions |
| Inconsistent results           | Index/model/configuration changes | Version and monitor retrieval           |

---

## 20. Production RAG Retrieval Architecture

```text
                      User Query
                          |
                          v
                   Query Processing
                          |
                          v
                   Query Embedding
                          |
              +-----------+-----------+
              |                       |
              v                       v
         Dense Search            BM25 Search
              |                       |
              v                       v
          ANN Index              Inverted Index
              |                       |
              +-----------+-----------+
                          |
                          v
                    Result Fusion
                          |
                          v
                     Metadata and
                  Authorization Checks
                          |
                          v
                     Candidate Set
                          |
                          v
                      Reranker
                          |
                          v
                     Final Top-K
                          |
                          v
                   Context Assembly
                          |
                          v
                     LLM Generation
                          |
                          v
                     Final Answer
```

### Recommended retrieval pipeline

1. Accept the user query.
2. Apply query normalization when necessary.
3. Generate a compatible query embedding.
4. Execute dense vector retrieval.
5. Execute sparse retrieval when appropriate.
6. Apply trusted metadata and access-control constraints.
7. Fuse retrieval rankings.
8. Rerank candidate documents.
9. Select context within the LLM token budget.
10. Generate a grounded answer with source references.

---

## 21. Advanced Topics

### 21.1 Multi-vector retrieval

Instead of representing a complete document with one vector, some models generate multiple vectors for different tokens or document regions.

This can preserve finer-grained matching.

Example architecture:

```text
Document
   |
   v
Token Encoder
   |
   v
Multiple Vectors
   |
   v
Late Interaction
   |
   v
Document Ranking
```

ColBERT is a well-known late-interaction retrieval architecture.

### 21.2 Maximum Inner Product Search (MIPS)

Some retrieval models optimize inner-product similarity rather than cosine similarity.

```math
MIPS(q,d)=q\cdot d
```

This matters because vector magnitude can carry information.

Do not automatically normalize vectors when the model expects raw inner-product scoring.

### 21.3 Disk-based ANN

When vector collections exceed available RAM, disk-oriented ANN systems can reduce memory requirements.

DiskANN is an example of this family.

Important considerations:

- Disk I/O.
- SSD performance.
- Index construction.
- Cache behavior.
- Recall and latency.
- Concurrent workloads.

### 21.4 Distributed Vector Search

For very large collections, a vector database may distribute data across shards.

```text
              Query
                |
                v
          Query Coordinator
                |
        +-------+-------+
        |       |       |
        v       v       v
      Shard 1 Shard 2 Shard 3
        |       |       |
        +-------+-------+
                |
                v
          Merge Results
                |
                v
              Top-K
```

Distributed search requires:

- Sharding strategy.
- Replication.
- Consistent collection configuration.
- Result merging.
- Failure handling.
- Capacity planning.

### 21.5 Adaptive Retrieval

Adaptive retrieval changes retrieval behavior based on query characteristics.

Examples:

- Increase K for broad research questions.
- Apply metadata filters for department-specific questions.
- Use hybrid retrieval for exact identifiers.
- Expand parent context for questions spanning sections.
- Avoid unnecessary retrieval for simple conversational requests.

This requires evaluation and explicit decision logic rather than arbitrary query classification.

---

## 22. Practical Project: Similarity Search Engine

### Objective

Build a reusable search engine supporting:

- Exact vector search.
- ANN search.
- HNSW.
- IVF.
- Metadata filtering.
- Hybrid retrieval.
- Reranking.
- Evaluation.

### Folder structure

```text
rag-similarity-search/
│
├── app/
│   ├── main.py
│   │
│   ├── search/
│   │   ├── base.py
│   │   ├── exact_search.py
│   │   ├── ann_search.py
│   │   ├── hnsw.py
│   │   ├── ivf.py
│   │   ├── hybrid.py
│   │   └── reranker.py
│   │
│   ├── embeddings/
│   │   └── provider.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── benchmark.py
│   │
│   ├── filters/
│   │   └── metadata.py
│   │
│   └── config/
│       └── settings.py
│
├── tests/
│   ├── test_exact_search.py
│   ├── test_ann_search.py
│   ├── test_hybrid.py
│   └── test_metrics.py
│
├── data/
│   └── documents.json
│
├── requirements.txt
└── README.md
```

### Requirements

```text
numpy
faiss-cpu
sentence-transformers
qdrant-client
rank-bm25
pytest
```

### Base search interface

```python
from abc import ABC, abstractmethod

class SearchEngine(ABC):

    @abstractmethod
    def search(
        self,
        query_vector,
        top_k=5
    ):
        pass
```

### Exact search implementation

```python
import numpy as np

class ExactSearch(SearchEngine):

    def __init__(self, vectors, documents):
        self.vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        self.documents = documents

    def search(self, query_vector, top_k=5):
        query = np.asarray(
            query_vector,
            dtype=np.float32
        )

        scores = (
            self.vectors @ query
        ) / (
            np.linalg.norm(self.vectors, axis=1)
            * np.linalg.norm(query)
        )

        indices = np.argsort(scores)[::-1][:top_k]

        return [
            {
                "document": self.documents[index],
                "score": float(scores[index])
            }
            for index in indices
        ]
```

This example assumes nonzero vectors and compatible dimensions. Add the validation checks used in the earlier exact-search implementation before production use.

### Evaluation interface

```python
def recall_at_k(
    retrieved_ids,
    relevant_ids,
    k
):
    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return len(
        retrieved.intersection(relevant)
    ) / len(relevant)
```

### Project milestones

**Phase 1: Exact retrieval**

- Implement cosine similarity.
- Implement dot product.
- Implement Euclidean distance.
- Build top-K retrieval.
- Validate against manually calculated examples.

**Phase 2: ANN**

- Implement HNSW.
- Implement IVF.
- Compare approximate and exact neighbors.
- Benchmark latency and recall.

**Phase 3: Hybrid search**

- Implement BM25.
- Implement dense retrieval.
- Combine rankings using RRF.
- Evaluate hybrid retrieval.

**Phase 4: Reranking**

- Integrate a cross-encoder.
- Compare retrieval before and after reranking.
- Measure latency overhead.

**Phase 5: Production**

- Integrate Qdrant.
- Add metadata filtering.
- Add access-control enforcement.
- Implement monitoring and benchmarking.
- Add index migration support.

---

## 23. Interview Questions

### Beginner

1. What is similarity search?
2. What is KNN?
3. What is the difference between similarity and distance?
4. Explain cosine similarity.
5. What is dot product?
6. What is Euclidean distance?
7. What is a vector index?
8. Why is exact search expensive for large datasets?

### Intermediate

9. Explain ANN.
10. Compare exact KNN and ANN.
11. Explain HNSW.
12. What is the role of ef_search?
13. Explain IVF.
14. What are nlist and nprobe?
15. What is Product Quantization?
16. What is metadata filtering?
17. What is hybrid search?
18. Explain BM25.
19. What is Reciprocal Rank Fusion?
20. What is reranking?

### Advanced

21. Compare HNSW and IVF.
22. Explain IVF-PQ.
23. How do you measure ANN recall?
24. How would you select an ANN algorithm for 100 million vectors?
25. Explain the memory and latency trade-offs of HNSW.
26. How does filtered ANN search work?
27. Explain cross-encoder reranking.
28. How would you design a distributed vector search architecture?
29. What is Maximum Inner Product Search?
30. Explain multi-vector retrieval and ColBERT.
31. How would you optimize p99 retrieval latency?
32. How would you migrate a vector index without downtime?

---

## 24. Practical Assignments

### Assignment 1: Similarity metrics

Implement:

- Cosine similarity.
- Dot product.
- Euclidean distance.
- Manhattan distance.

Test them using normalized and unnormalized vectors.

### Assignment 2: Exact KNN

- Generate 10,000 document embeddings.
- Implement brute-force search.
- Return top 10.
- Measure latency.

### Assignment 3: ANN comparison

Build:

- FAISS Flat.
- FAISS HNSW.
- FAISS IVF.

Compare:

- ANN Recall@10.
- p50 latency.
- p95 latency.
- Index build time.
- Memory usage.

### Assignment 4: Hybrid retrieval

Combine:

- Dense retrieval.
- BM25.
- RRF.

Test exact identifiers, natural-language questions, and mixed queries.

### Assignment 5: Reranking

Retrieve 50 candidates and rerank them using a cross-encoder.

Compare relevance ranking before and after reranking.

### Assignment 6: Production search

Build a Qdrant-based retrieval API with:

- Query embeddings.
- Vector search.
- Metadata filters.
- Access control.
- Result ranking.
- Monitoring.

---

## 25. Final Revision Checklist

- [ ] Understand similarity search.
- [ ] Understand vector similarity mathematics.
- [ ] Implement cosine similarity.
- [ ] Implement dot product.
- [ ] Implement Euclidean distance.
- [ ] Understand exact KNN.
- [ ] Understand ANN.
- [ ] Understand HNSW.
- [ ] Understand IVF.
- [ ] Understand Product Quantization.
- [ ] Compare ANN indexing algorithms.
- [ ] Understand vector indexing.
- [ ] Implement metadata filtering.
- [ ] Understand BM25.
- [ ] Implement hybrid search.
- [ ] Understand Reciprocal Rank Fusion.
- [ ] Understand cross-encoder reranking.
- [ ] Understand ANN Recall@K.
- [ ] Benchmark latency and memory.
- [ ] Integrate FAISS.
- [ ] Integrate Qdrant.
- [ ] Understand distributed vector search.
- [ ] Understand production retrieval architecture.

---

## 26. References and Further Reading

### Research papers

- [HNSW: Efficient and Robust Approximate Nearest Neighbor Search](https://arxiv.org/abs/1603.09320)
- [Product Quantization for Nearest Neighbor Search](https://hal.science/inria-00514462)
- [DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node](https://arxiv.org/abs/1907.05740)
- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction](https://arxiv.org/abs/2004.12832)
- [ScaNN: Efficient Vector Similarity Search](https://arxiv.org/abs/1908.10396)

### Documentation

- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Milvus Documentation](https://milvus.io/docs)
- [Weaviate Documentation](https://docs.weaviate.io/)
- [Pinecone Documentation](https://docs.pinecone.io/)
- [Elasticsearch Vector Search](https://www.elastic.co/guide/en/elasticsearch/reference/current/knn-search.html)
- [Sentence Transformers](https://sbert.net/)

---

## 27. Final Takeaway

Similarity search is the retrieval engine of a vector-based RAG system.

A production-quality implementation requires more than calculating cosine similarity. It involves selecting an appropriate metric, choosing exact or approximate indexing, tuning search parameters, applying metadata and authorization filters, combining dense and sparse retrieval, reranking candidates, and measuring retrieval quality.

**Remember the distinction:**

- Embedding models convert information into vectors.
- Vector databases store and index those vectors.
- Similarity search finds the nearest candidates.
- Hybrid retrieval combines semantic and keyword-based search.
- Reranking improves the ordering of retrieved candidates.

Together, these components determine how effectively a RAG system finds the information needed to answer a user's question.
