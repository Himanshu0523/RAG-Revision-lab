# 09 — Retrieval Methods in RAG

> **File:** `docs/09-retrieval-methods.md`
> **Level:** Intermediate → Advanced → Production
> **Prerequisites:** RAG fundamentals, document processing, chunking strategies, embedding models, vector databases, similarity search.

---

## 1. Learning Objectives

By the end of this chapter, you should understand:

- What retrieval means in a RAG pipeline.
- How retrieval differs from similarity search.
- Different retrieval methods and their trade-offs.
- Dense, sparse, lexical, and metadata-based retrieval.
- Top-K retrieval and similarity thresholding.
- Maximum Marginal Relevance (MMR).
- Parent-child and hierarchical retrieval.
- Multi-stage and multi-vector retrieval.
- Query-to-document retrieval and document-to-document retrieval.
- How to combine retrieval strategies.
- How to implement retrieval using Python and vector databases.
- How to evaluate, optimize, and monitor retrieval quality.

---

## 2. What Is Retrieval?

Retrieval is the process of finding relevant information from a knowledge base in response to a user query.

In a RAG system, the language model does not need to generate an answer entirely from its internal knowledge. Instead, the system retrieves relevant evidence and supplies it to the LLM as context.

#### Basic workflow

```text
User Query
    |
    v
Query Processing
    |
    v
Retrieval Strategy
    |
    v
Knowledge Base Search
    |
    v
Candidate Documents
    |
    v
Candidate Selection
    |
    v
Retrieved Context
    |
    v
LLM Generation
    |
    v
Final Answer
```

#### Example

User query:

"What happens when a JWT access token expires?"

Knowledge base:

- Document A: JWT authentication architecture.
- Document B: Access-token expiration and refresh-token rotation.
- Document C: Password hashing with bcrypt.
- Document D: Database connection pooling.

The retrieval system should prioritize Document B and possibly Document A.

Documents C and D are unrelated, even though they may contain technical terminology.

The objective is not simply to retrieve documents with similar words. It is to retrieve the most useful evidence for answering the query.

---

## 3. Retrieval vs Similarity Search

These concepts are related but not identical.

| Aspect         | Similarity Search                       | Retrieval                                 |
| -------------- | --------------------------------------- | ----------------------------------------- |
| Main purpose   | Find similar vectors                    | Find useful evidence                      |
| Input          | Query vector                            | User query and retrieval configuration    |
| Output         | Similar vectors or records              | Selected documents or passages            |
| Core operation | Distance or similarity calculation      | Search, filtering, selection, and ranking |
| Methods        | Cosine, dot product, Euclidean distance | Dense, sparse, hybrid, MMR, hierarchical  |
| Context        | Mathematical search operation           | Complete information-access process       |
| Objective      | Similarity                              | Relevance and usefulness                  |

Similarity search can be one component of a retrieval pipeline.

A production retrieval system may combine:

1. Query preprocessing.
2. Query embedding.
3. Dense retrieval.
4. Sparse retrieval.
5. Metadata filtering.
6. Candidate fusion.
7. Diversity selection.
8. Reranking.
9. Context assembly.

**Important:** Similarity search is not equivalent to complete retrieval.

---

## 4. Main Categories of Retrieval Methods

The major retrieval categories are:

| Method                 | Search principle                           | Best suited for                             |
| ---------------------- | ------------------------------------------ | ------------------------------------------- |
| Dense retrieval        | Semantic vector similarity                 | Conceptual and natural-language questions   |
| Sparse retrieval       | Sparse term vectors                        | Vocabulary and keyword matching             |
| Lexical retrieval      | Exact or statistical term matching         | Names, identifiers, technical terms         |
| Metadata retrieval     | Structured attribute filtering             | Access control, categories, dates           |
| Hybrid retrieval       | Combination of dense and sparse search     | General-purpose production RAG              |
| MMR retrieval          | Relevance plus diversity                   | Reducing redundant context                  |
| Parent-child retrieval | Small chunks linked to larger sections     | Precise matching with broader context       |
| Hierarchical retrieval | Search across multiple levels              | Large document collections                  |
| Multi-stage retrieval  | Candidate generation followed by selection | High-quality production search              |
| Multi-vector retrieval | Multiple representations per document      | Complex documents and multi-faceted content |

These methods can be combined. They are not mutually exclusive.

---

## 5. Dense Retrieval

### 5.1 Definition

Dense retrieval uses embedding models to represent queries and documents as dense numerical vectors.

The query vector is compared with document vectors to find semantically related content.

Example:

Query:

"How can I renew an expired login session?"

Relevant document:

"Refresh-token rotation allows clients to obtain new access tokens without requiring users to authenticate again."

The wording is different, but the meaning is related.

Dense retrieval can identify this relationship through embedding similarity.

### 5.2 Architecture

```text
                  User Query
                      |
                      v
                Embedding Model
                      |
                      v
                 Query Vector
                      |
                      v
              Vector Database
                      |
             Similarity Search
                      |
                      v
              Ranked Candidates
                      |
                      v
               Retrieved Text
```

### 5.3 Mathematical foundation

Let:

- $`q`$ = query embedding.
- $`d_i`$ = embedding of document $`i`$.
- $`s(q,d_i)`$ = similarity score.

For cosine similarity:

```math
s(q,d_i)=
\frac{q \cdot d_i}
{\|q\|\|d_i\|}
```

The system ranks documents according to their similarity scores.

For normalized vectors:

```math
\|q\|=\|d_i\|=1
```

Therefore:

```math
s(q,d_i)=q\cdot d_i
```

### 5.4 Advantages

- Understands semantic relationships.
- Handles synonyms and paraphrasing.
- Useful for natural-language questions.
- Can retrieve relevant information without exact keyword overlap.
- Works well with large knowledge bases and ANN indexes.

### 5.5 Limitations

- May miss exact identifiers.
- Can retrieve conceptually related but incorrect content.
- Depends on embedding-model quality.
- Domain-specific terminology may require specialized embeddings.
- Poor chunking can reduce retrieval quality.
- Similarity does not guarantee factual relevance.

### 5.6 Python implementation

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

documents = [
    "JWT access tokens expire after a configured duration.",
    "Refresh token rotation generates a new access token.",
    "bcrypt is used for password hashing."
]

document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

def dense_retrieve(query: str, top_k: int = 3):
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    scores = document_embeddings @ query_embedding

    ranked_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "document": documents[index],
            "score": float(scores[index])
        }
        for index in ranked_indices
    ]

results = dense_retrieve(
    "How can I renew an expired access token?"
)

for result in results:
    print(result)
```

**Production consideration:** Persist embeddings in a vector database rather than recomputing document embeddings for every request.

---

## 6. Sparse Retrieval

### 6.1 Definition

Sparse retrieval represents documents and queries using sparse term-weight vectors.

Unlike dense embeddings, sparse representations primarily capture the importance of individual terms.

A document may have thousands of possible vocabulary dimensions, but only a small number of dimensions are nonzero.

Example vocabulary:

```text
["JWT", "token", "database", "refresh", "password"]
```

Document:

"JWT refresh token rotation"

Sparse representation:

```text
JWT       -> non-zero
token     -> non-zero
database  -> zero
refresh   -> non-zero
password  -> zero
```

### 6.2 TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It assigns importance to terms based on:

- How frequently a term appears in a document.
- How rare the term is across the collection.

#### Term Frequency

```math
TF(t,d)=\frac{f_{t,d}}{\sum_{t'}f_{t',d}}
```

Where:

- $`f_{t,d}`$ = frequency of term $`t`$ in document $`d`$.

#### Inverse Document Frequency

A common smoothed IDF definition is:

```math
IDF(t)=\log\left(\frac{N+1}{DF(t)+1}\right)+1
```

Where:

- $`N`$ = total number of documents.
- $`DF(t)`$ = number of documents containing term $`t`$.

#### TF-IDF

```math
TFIDF(t,d)=TF(t,d)\times IDF(t)
```

Rare and informative terms receive greater weight than common terms.

### 6.3 Example

Consider three documents:

```text
D1: JWT authentication and refresh tokens
D2: JWT access token expiration
D3: Database indexing and query optimization
```

For the query:

```text
JWT token expiration
```

TF-IDF retrieval gives importance to the matching query terms.

Documents D1 and D2 should rank above D3.

### 6.4 Python implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "JWT authentication and refresh tokens",
    "JWT access token expiration",
    "Database indexing and query optimization"
]

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    sublinear_tf=True
)

document_matrix = vectorizer.fit_transform(documents)

def sparse_retrieve(query: str, top_k: int = 3):
    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        document_matrix
    ).flatten()

    indices = scores.argsort()[::-1][:top_k]

    return [
        {
            "document": documents[index],
            "score": float(scores[index])
        }
        for index in indices
    ]

print(sparse_retrieve("JWT token expiration"))
```

### 6.5 Advantages

- Good at exact vocabulary matching.
- Interpretable term-level scoring.
- Useful for identifiers and domain-specific terms.
- Efficient for many text-search workloads.
- Does not require dense embedding generation.

### 6.6 Limitations

- Weak semantic understanding.
- Vocabulary mismatch can cause missed results.
- Synonyms may not match.
- Tokenization and stemming choices affect performance.

---

## 7. BM25 Retrieval

### 7.1 Definition

BM25, or Best Matching 25, is a probabilistic lexical ranking function.

It is a widely used information-retrieval algorithm and a strong baseline for RAG systems.

BM25 improves on simple term-frequency approaches by accounting for:

- Term frequency saturation.
- Inverse document frequency.
- Document length normalization.

### 7.2 Formula

```math
BM25(D,Q)=
\sum_{t\in Q}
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

| Variable   | Meaning                                 |
| ---------- | --------------------------------------- |
| $`D`$      | Document                                |
| $`Q`$      | Query                                   |
| $`t`$      | Query term                              |
| $`f(t,D)`$ | Frequency of term in document           |
| # 09 — Retrieval Methods in RAG

> **File:** `docs/09-retrieval-methods.md`
> **Level:** Intermediate → Advanced → Production
> **Prerequisites:** RAG fundamentals, document processing, chunking strategies, embedding models, vector databases, similarity search.

---

## 1. Learning Objectives

By the end of this chapter, you should understand:

- What retrieval means in a RAG pipeline.
- How retrieval differs from similarity search.
- Different retrieval methods and their trade-offs.
- Dense, sparse, lexical, and metadata-based retrieval.
- Top-K retrieval and similarity thresholding.
- Maximum Marginal Relevance (MMR).
- Parent-child and hierarchical retrieval.
- Multi-stage and multi-vector retrieval.
- Query-to-document retrieval and document-to-document retrieval.
- How to combine retrieval strategies.
- How to implement retrieval using Python and vector databases.
- How to evaluate, optimize, and monitor retrieval quality.

---

## 2. What Is Retrieval?

Retrieval is the process of finding relevant information from a knowledge base in response to a user query.

In a RAG system, the language model does not need to generate an answer entirely from its internal knowledge. Instead, the system retrieves relevant evidence and supplies it to the LLM as context.

#### Basic workflow

```text
User Query
    |
    v
Query Processing
    |
    v
Retrieval Strategy
    |
    v
Knowledge Base Search
    |
    v
Candidate Documents
    |
    v
Candidate Selection
    |
    v
Retrieved Context
    |
    v
LLM Generation
    |
    v
Final Answer
```

#### Example

User query:

"What happens when a JWT access token expires?"

Knowledge base:

- Document A: JWT authentication architecture.
- Document B: Access-token expiration and refresh-token rotation.
- Document C: Password hashing with bcrypt.
- Document D: Database connection pooling.

The retrieval system should prioritize Document B and possibly Document A.

Documents C and D are unrelated, even though they may contain technical terminology.

The objective is not simply to retrieve documents with similar words. It is to retrieve the most useful evidence for answering the query.

---

## 3. Retrieval vs Similarity Search

These concepts are related but not identical.

| Aspect         | Similarity Search                       | Retrieval                                 |
| -------------- | --------------------------------------- | ----------------------------------------- |
| Main purpose   | Find similar vectors                    | Find useful evidence                      |
| Input          | Query vector                            | User query and retrieval configuration    |
| Output         | Similar vectors or records              | Selected documents or passages            |
| Core operation | Distance or similarity calculation      | Search, filtering, selection, and ranking |
| Methods        | Cosine, dot product, Euclidean distance | Dense, sparse, hybrid, MMR, hierarchical  |
| Context        | Mathematical search operation           | Complete information-access process       |
| Objective      | Similarity                              | Relevance and usefulness                  |

Similarity search can be one component of a retrieval pipeline.

A production retrieval system may combine:

1. Query preprocessing.
2. Query embedding.
3. Dense retrieval.
4. Sparse retrieval.
5. Metadata filtering.
6. Candidate fusion.
7. Diversity selection.
8. Reranking.
9. Context assembly.

**Important:** Similarity search is not equivalent to complete retrieval.

---

## 4. Main Categories of Retrieval Methods

The major retrieval categories are:

| Method                 | Search principle                           | Best suited for                             |
| ---------------------- | ------------------------------------------ | ------------------------------------------- |
| Dense retrieval        | Semantic vector similarity                 | Conceptual and natural-language questions   |
| Sparse retrieval       | Sparse term vectors                        | Vocabulary and keyword matching             |
| Lexical retrieval      | Exact or statistical term matching         | Names, identifiers, technical terms         |
| Metadata retrieval     | Structured attribute filtering             | Access control, categories, dates           |
| Hybrid retrieval       | Combination of dense and sparse search     | General-purpose production RAG              |
| MMR retrieval          | Relevance plus diversity                   | Reducing redundant context                  |
| Parent-child retrieval | Small chunks linked to larger sections     | Precise matching with broader context       |
| Hierarchical retrieval | Search across multiple levels              | Large document collections                  |
| Multi-stage retrieval  | Candidate generation followed by selection | High-quality production search              |
| Multi-vector retrieval | Multiple representations per document      | Complex documents and multi-faceted content |

These methods can be combined. They are not mutually exclusive.

---

## 5. Dense Retrieval

### 5.1 Definition

Dense retrieval uses embedding models to represent queries and documents as dense numerical vectors.

The query vector is compared with document vectors to find semantically related content.

Example:

Query:

"How can I renew an expired login session?"

Relevant document:

"Refresh-token rotation allows clients to obtain new access tokens without requiring users to authenticate again."

The wording is different, but the meaning is related.

Dense retrieval can identify this relationship through embedding similarity.

### 5.2 Architecture

```text
                  User Query
                      |
                      v
                Embedding Model
                      |
                      v
                 Query Vector
                      |
                      v
              Vector Database
                      |
             Similarity Search
                      |
                      v
              Ranked Candidates
                      |
                      v
               Retrieved Text
```

### 5.3 Mathematical foundation

Let:

- $`q`$ = query embedding.
- $`d_i`$ = embedding of document $`i`$.
- $`s(q,d_i)`$ = similarity score.

For cosine similarity:

```math
s(q,d_i)=
\frac{q \cdot d_i}
{\|q\|\|d_i\|}
```

The system ranks documents according to their similarity scores.

For normalized vectors:

```math
\|q\|=\|d_i\|=1
```

Therefore:

```math
s(q,d_i)=q\cdot d_i
```

### 5.4 Advantages

- Understands semantic relationships.
- Handles synonyms and paraphrasing.
- Useful for natural-language questions.
- Can retrieve relevant information without exact keyword overlap.
- Works well with large knowledge bases and ANN indexes.

### 5.5 Limitations

- May miss exact identifiers.
- Can retrieve conceptually related but incorrect content.
- Depends on embedding-model quality.
- Domain-specific terminology may require specialized embeddings.
- Poor chunking can reduce retrieval quality.
- Similarity does not guarantee factual relevance.

### 5.6 Python implementation

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

documents = [
    "JWT access tokens expire after a configured duration.",
    "Refresh token rotation generates a new access token.",
    "bcrypt is used for password hashing."
]

document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

def dense_retrieve(query: str, top_k: int = 3):
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    scores = document_embeddings @ query_embedding

    ranked_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "document": documents[index],
            "score": float(scores[index])
        }
        for index in ranked_indices
    ]

results = dense_retrieve(
    "How can I renew an expired access token?"
)

for result in results:
    print(result)
```

**Production consideration:** Persist embeddings in a vector database rather than recomputing document embeddings for every request.

---

## 6. Sparse Retrieval

### 6.1 Definition

Sparse retrieval represents documents and queries using sparse term-weight vectors.

Unlike dense embeddings, sparse representations primarily capture the importance of individual terms.

A document may have thousands of possible vocabulary dimensions, but only a small number of dimensions are nonzero.

Example vocabulary:

```text
["JWT", "token", "database", "refresh", "password"]
```

Document:

"JWT refresh token rotation"

Sparse representation:

```text
JWT       -> non-zero
token     -> non-zero
database  -> zero
refresh   -> non-zero
password  -> zero
```

### 6.2 TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It assigns importance to terms based on:

- How frequently a term appears in a document.
- How rare the term is across the collection.

#### Term Frequency

```math
TF(t,d)=\frac{f_{t,d}}{\sum_{t'}f_{t',d}}
```

Where:

- $`f_{t,d}`$ = frequency of term $`t`$ in document $`d`$.

#### Inverse Document Frequency

A common smoothed IDF definition is:

```math
IDF(t)=\log\left(\frac{N+1}{DF(t)+1}\right)+1
```

Where:

- $`N`$ = total number of documents.
- $`DF(t)`$ = number of documents containing term $`t`$.

#### TF-IDF

```math
TFIDF(t,d)=TF(t,d)\times IDF(t)
```

Rare and informative terms receive greater weight than common terms.

### 6.3 Example

Consider three documents:

```text
D1: JWT authentication and refresh tokens
D2: JWT access token expiration
D3: Database indexing and query optimization
```

For the query:

```text
JWT token expiration
```

TF-IDF retrieval gives importance to the matching query terms.

Documents D1 and D2 should rank above D3.

### 6.4 Python implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "JWT authentication and refresh tokens",
    "JWT access token expiration",
    "Database indexing and query optimization"
]

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    sublinear_tf=True
)

document_matrix = vectorizer.fit_transform(documents)

def sparse_retrieve(query: str, top_k: int = 3):
    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        document_matrix
    ).flatten()

    indices = scores.argsort()[::-1][:top_k]

    return [
        {
            "document": documents[index],
            "score": float(scores[index])
        }
        for index in indices
    ]

print(sparse_retrieve("JWT token expiration"))
```

### 6.5 Advantages

- Good at exact vocabulary matching.
- Interpretable term-level scoring.
- Useful for identifiers and domain-specific terms.
- Efficient for many text-search workloads.
- Does not require dense embedding generation.

### 6.6 Limitations

- Weak semantic understanding.
- Vocabulary mismatch can cause missed results.
- Synonyms may not match.
- Tokenization and stemming choices affect performance.

---

## 7. BM25 Retrieval

### 7.1 Definition

BM25, or Best Matching 25, is a probabilistic lexical ranking function.

It is a widely used information-retrieval algorithm and a strong baseline for RAG systems.

BM25 improves on simple term-frequency approaches by accounting for:

- Term frequency saturation.
- Inverse document frequency.
- Document length normalization.

### 7.2 Formula

```math
BM25(D,Q)=
\sum_{t\in Q}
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

| Variable   | Meaning                                 |
| ---------- | --------------------------------------- |
| $`D`$      | Document                                |
| $`Q`$      | Query                                   |
| $`t`$      | Query term                              |
| $`f(t,D)`$ | Frequency of term in document           |
|D|`$ | Document length |
| $`avgdl`$  | Average document length                 |
| $`k_1`$    | Term-frequency saturation parameter     |
| $`b`$      | Document-length normalization parameter |

Typical starting values:

```text
k1 = 1.2 to 2.0
b  = 0.75
```

These are common defaults, not universal optimal values.

### 7.3 Why BM25 is effective

Suppose the query is:

```text
Redis connection pool configuration
```

A document containing those exact technical terms may be highly relevant even if its semantic embedding is not especially close to the query vector.

BM25 is particularly useful for:

- API names.
- Error codes.
- Product identifiers.
- Programming language symbols.
- Technical documentation.
- Exact terminology.

### 7.4 Python implementation

```python
from rank_bm25 import BM25Okapi

documents = [
    "Redis connection pool configuration",
    "JWT refresh token rotation",
    "PostgreSQL query optimization",
    "Redis caching and eviction policies"
]

tokenized_documents = [
    document.lower().split()
    for document in documents
]

bm25 = BM25Okapi(tokenized_documents)

def bm25_retrieve(query: str, top_k: int = 3):
    query_tokens = query.lower().split()

    scores = bm25.get_scores(query_tokens)

    indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    return [
        {
            "document": documents[index],
            "score": float(scores[index])
        }
        for index in indices
    ]

print(
    bm25_retrieve(
        "Redis connection pool configuration"
    )
)
```

Install:

```bash
pip install rank-bm25
```

**Production note:** Use a proper analyzer and tokenizer for your language and domain. Naive whitespace tokenization is only a teaching example.

---

## 8. Metadata-Based Retrieval

### 8.1 Definition

Metadata-based retrieval uses structured document attributes to restrict or prioritize the search space.

Metadata describes a document rather than its semantic content.

Example:

```json
{
  "document_id": "doc_101",
  "title": "JWT Authentication",
  "category": "backend",
  "language": "en",
  "source": "internal_documentation",
  "department": "engineering",
  "created_at": "2026-12-01",
  "access_level": "internal"
}
```

### 8.2 Why metadata matters

Suppose the user asks:

"Show me the latest backend authentication documentation."

A semantic search alone may retrieve old documents or unrelated authentication material.

Metadata filters can restrict the search to:

```text
category = backend
created_at >= requested_date
topic = authentication
```

### 8.3 Common metadata fields

| Field        | Purpose                   |
| ------------ | ------------------------- |
| document_id  | Unique document identity  |
| chunk_id     | Unique chunk identity     |
| source       | Original source           |
| title        | Document title            |
| category     | Document classification   |
| language     | Language filtering        |
| author       | Ownership or attribution  |
| created_at   | Date-based filtering      |
| version      | Document version          |
| tenant_id    | Tenant isolation          |
| access_level | Authorization             |
| parent_id    | Parent-child relationship |

### 8.4 Filtered retrieval

```python
def metadata_filter(
    records,
    category=None,
    language=None,
    source=None
):
    results = []

    for record in records:
        metadata = record["metadata"]

        if category and metadata["category"] != category:
            continue

        if language and metadata["language"] != language:
            continue

        if source and metadata["source"] != source:
            continue

        results.append(record)

    return results
```

### 8.5 Pre-filtering vs post-filtering

#### Pre-filtering

Apply metadata filters before or during vector search.

```text
Query
  |
  v
Metadata Filter
  |
  v
Vector Search
  |
  v
Results
```

Advantages:

- Restricts the candidate search space.
- Can enforce tenant boundaries.
- May reduce irrelevant candidates.

Disadvantages:

- Selective filters can leave too few candidates.
- Performance depends on database indexing and filter implementation.
- Filtered ANN search can behave differently from unfiltered search.

#### Post-filtering

Perform vector search first, then remove records that fail the filters.

```text
Query
  |
  v
Vector Search
  |
  v
Candidate Results
  |
  v
Metadata Filter
  |
  v
Final Results
```

Advantages:

- Simple to implement.
- Can be useful for non-security preferences.

Disadvantages:

- May return fewer than the requested number of results.
- Can waste retrieval capacity on documents that will be discarded.
- Must not be used as the only security boundary.

**Security requirement:** Enforce authorization at retrieval time. Never rely on the LLM prompt to prevent access to unauthorized documents.

---

## 9. Top-K Retrieval

### 9.1 Definition

Top-K retrieval selects the K highest-ranked results from the search operation.

If:

```text
K = 5
```

The system returns the five highest-ranked candidates.

Example:

```text
Query: Explain JWT refresh-token rotation

Rank 1: Refresh-token rotation architecture
Rank 2: JWT authentication lifecycle
Rank 3: Access-token expiration
Rank 4: Secure session management
Rank 5: OAuth token management
```

### 9.2 Mathematical definition

Let the candidate collection be:

```math
D=\{d_1,d_2,\ldots,d_n\}
```

Let $`s(q,d_i)`$ be the relevance score.

Top-K retrieval selects:

```math
TopK(q)=
\underset{d_i\in D}{\mathrm{arg\,topK}}
\ s(q,d_i)
```

### 9.3 Choosing K

| K      | Behavior                        | Risk                          |
| ------ | ------------------------------- | ----------------------------- |
| 1–2   | Very narrow context             | Missing supporting evidence   |
| 3–5   | Focused context                 | May miss broader coverage     |
| 5–10  | Broader context                 | More irrelevant candidates    |
| 10–20 | High candidate recall potential | Greater processing cost       |
| 20+    | Large candidate pool            | Context pollution and latency |

These are starting ranges, not fixed rules.

The best K depends on:

- Chunk size.
- Document structure.
- Query complexity.
- Embedding quality.
- Reranking quality.
- LLM context budget.
- Retrieval evaluation results.

### 9.4 Python example

```python
def top_k_retrieval(scored_documents, k=5):
    ranked = sorted(
        scored_documents,
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked[:k]
```

### 9.5 Common mistake

A larger K does not automatically produce better answers.

Increasing K can:

- Increase irrelevant context.
- Duplicate the same information.
- Consume more tokens.
- Increase latency.
- Distract the generator from relevant evidence.

Tune K using evaluation data rather than intuition alone.

---

## 10. Similarity Threshold Retrieval

### 10.1 Definition

Threshold retrieval returns only candidates whose scores satisfy a configured relevance threshold.

Example:

```text
Threshold = 0.70

Document A = 0.91  -> Accept
Document B = 0.83  -> Accept
Document C = 0.62  -> Reject
Document D = 0.41  -> Reject
```

### 10.2 Mathematical definition

For similarity score $`s(q,d)`$:

```math
R(q)=\{d\in D \mid s(q,d)\geq \tau\}
```

Where:

- $`\tau`$ = configured threshold.

### 10.3 Why thresholds are useful

Top-K always attempts to return K results, even when no candidate is sufficiently relevant.

Thresholding allows the system to return fewer documents or no documents.

This supports abstention:

```text
If relevant evidence exists:
    Generate answer from retrieved evidence.
Else:
    Say that sufficient evidence was not found.
```

### 10.4 Threshold limitations

A threshold such as `0.70` is not universally meaningful.

Scores vary according to:

- Embedding model.
- Distance metric.
- Vector normalization.
- Database score conventions.
- Query distribution.
- Domain and language.

Some vector databases expose distance, while others expose similarity or transformed scores. Confirm the exact semantics before applying a threshold.

### 10.5 Combined Top-K and threshold

```python
def retrieve_with_threshold(
    results,
    top_k=5,
    threshold=0.70
):
    accepted = [
        result
        for result in results
        if result["score"] >= threshold
    ]

    accepted.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return accepted[:top_k]
```

This approach provides both a maximum result count and a minimum acceptance score.

---

## 11. Maximum Marginal Relevance (MMR)

### 11.1 Problem: Redundant retrieval

Suppose a query asks:

"Explain Redis caching strategies."

The search returns:

1. Redis cache eviction policies.
2. Redis LRU eviction.
3. Redis LFU eviction.
4. Redis cache memory management.
5. Redis caching architecture.

These documents may all be relevant, but several contain overlapping information.

A context containing five nearly identical passages may be less useful than one containing complementary evidence.

### 11.2 Definition

Maximum Marginal Relevance selects documents that balance:

- Relevance to the query.
- Diversity relative to documents already selected.

MMR is a selection method, not simply another similarity metric.

### 11.3 Formula

```math
MMR(d)=
\lambda \cdot Sim(q,d)
----------------------

(1-\lambda)
\cdot
\max_{d'\in S}Sim(d,d')
```

Where:

| Symbol        | Meaning                      |
| ------------- | ---------------------------- |
| $`q`$         | Query                        |
| $`d`$         | Candidate document           |
| $`S`$         | Already selected documents   |
| $`Sim(q,d)`$  | Query-document relevance     |
| $`Sim(d,d')`$ | Document-document similarity |
| $`\lambda`$   | Relevance-diversity balance  |

Typical interpretation:

```text
lambda = 1.0  -> Prioritize relevance
lambda = 0.5  -> Balance relevance and diversity
lambda = 0.0  -> Prioritize diversity
```

The best value should be evaluated on the target dataset.

### 11.4 MMR algorithm

```text
Input:
    Query q
    Candidate set D
    Output count K
    Lambda λ

Initialize:
    Selected set S = []

Repeat K times:
    For every candidate d not in S:
        Calculate relevance to q
        Calculate maximum similarity to S
        Calculate MMR score

    Select candidate with highest MMR score
    Add it to S

Return S
```

### 11.5 Python implementation

```python
import numpy as np

def cosine_similarity(a, b):
    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def mmr(
    query_embedding,
    document_embeddings,
    k=5,
    lambda_mult=0.5
):
    if len(document_embeddings) == 0 or k <= 0:
        return []

    k = min(k, len(document_embeddings))

    selected = []
    candidates = list(range(len(document_embeddings)))

    relevance = [
        cosine_similarity(query_embedding, embedding)
        for embedding in document_embeddings
    ]

    while candidates and len(selected) < k:
        best_index = None
        best_score = float("-inf")

        for index in candidates:
            if selected:
                redundancy = max(
                    cosine_similarity(
                        document_embeddings[index],
                        document_embeddings[selected_index]
                    )
                    for selected_index in selected
                )
            else:
                redundancy = 0.0

            score = (
                lambda_mult * relevance[index]
                - (1 - lambda_mult) * redundancy
            )

            if score > best_score:
                best_score = score
                best_index = index

        selected.append(best_index)
        candidates.remove(best_index)

    return selected
```

### 11.6 When to use MMR

Use MMR when:

- Documents contain repeated information.
- Multiple chunks originate from the same section.
- Broad questions need different perspectives.
- The context window is limited.
- You want a diverse evidence set.

Avoid assuming MMR is always better. For narrow factual queries, the highest-relevance documents may be exactly what the model needs.

---

## 12. Parent-Child Retrieval

### 12.1 Problem

Small chunks improve matching precision, but they can lose surrounding context.

Example source document:

```text
Chapter: Database Indexing

Section: B-Tree Index

A B-Tree index stores keys in a balanced tree structure.

It supports efficient search, insertion, and deletion.

The tree remains balanced as records are added or removed.
```

Suppose the chunking system creates:

```text
Chunk 1: A B-Tree index stores keys.
Chunk 2: It supports efficient search.
Chunk 3: The tree remains balanced.
```

Chunk 2 is difficult to interpret without its surrounding section.

### 12.2 Definition

Parent-child retrieval indexes smaller child chunks but retrieves their larger parent section when a child matches.

```text
Original Document
       |
       v
 Parent Sections
       |
       v
  Child Chunks
       |
       v
 Vector Index
       |
       v
 Relevant Child
       |
       v
 Parent Lookup
       |
       v
 Larger Context
```

### 12.3 Example data model

Child chunk:

```json
{
  "chunk_id": "child_101",
  "parent_id": "parent_10",
  "text": "It supports efficient search, insertion, and deletion.",
  "metadata": {
    "section": "B-Tree Index"
  }
}
```

Parent:

```json
{
  "parent_id": "parent_10",
  "text": "A B-Tree index stores keys in a balanced tree structure. It supports efficient search, insertion, and deletion. The tree remains balanced as records are added or removed."
}
```

### 12.4 Retrieval workflow

1. Embed and index child chunks.
2. Search the vector index.
3. Retrieve the best matching child chunks.
4. Extract their parent IDs.
5. Load the corresponding parent sections.
6. Deduplicate parents.
7. Assemble the context.

### 12.5 Advantages

- Fine-grained retrieval.
- Better contextual completeness.
- Preserves document structure.
- Useful for manuals, technical documentation, and books.

### 12.6 Disadvantages

- Parent sections may be too large.
- Multiple child matches may resolve to the same parent.
- Parent storage and lookup add complexity.
- Large parent sections can consume the context budget.

### 12.7 Implementation concept

```python
def retrieve_parent_context(
    child_results,
    parent_store
):
    parent_ids = []

    for child in child_results:
        parent_id = child["metadata"]["parent_id"]

        if parent_id not in parent_ids:
            parent_ids.append(parent_id)

    return [
        parent_store[parent_id]
        for parent_id in parent_ids
        if parent_id in parent_store
    ]
```

A production implementation should also enforce document permissions, context limits, and version consistency during parent lookup.

---

## 13. Hierarchical Retrieval

### 13.1 Definition

Hierarchical retrieval organizes information at multiple levels and progressively narrows the search.

Example hierarchy:

```text
Knowledge Base
    |
    +-- Document
          |
          +-- Chapter
                 |
                 +-- Section
                        |
                        +-- Paragraph
                               |
                               +-- Chunk
```

### 13.2 Retrieval process

```text
User Query
    |
    v
Document-Level Retrieval
    |
    v
Relevant Documents
    |
    v
Section-Level Retrieval
    |
    v
Relevant Sections
    |
    v
Chunk-Level Retrieval
    |
    v
Final Evidence
```

### 13.3 Example

User query:

"Explain how refresh-token reuse is detected."

First stage:

```text
Authentication Documentation
Security Documentation
Database Documentation
```

Second stage:

```text
Authentication Documentation
    |
    +-- Access Token
    +-- Refresh Token
    +-- Token Rotation
    +-- Token Reuse Detection
```

Third stage:

```text
Token Reuse Detection
    |
    +-- Token-family identifier
    +-- Token invalidation
    +-- Session termination
```

The system retrieves specific evidence from the most relevant branch.

### 13.4 Advantages

- Efficient navigation of large document collections.
- Preserves relationships between sections.
- Useful for large books and documentation repositories.
- Can reduce irrelevant search space.

### 13.5 Limitations

- Requires reliable document structure.
- Errors at an upper level can exclude relevant lower-level chunks.
- More retrieval stages increase complexity and latency.
- Hierarchical indexes require maintenance when documents change.

---

## 14. Multi-Stage Retrieval

### 14.1 Definition

Multi-stage retrieval uses multiple retrieval and selection stages.

A common architecture separates candidate generation from candidate refinement.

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
            Candidate Filtering
                    |
                    v
              Reranking
                    |
                    v
             Top Final Results
                    |
                    v
              Context Builder
```

### 14.2 Stage 1: Candidate generation

Retrieve a relatively broad candidate set.

Example:

```text
Initial retrieval K = 50
```

The purpose is to avoid missing relevant evidence.

### 14.3 Stage 2: Candidate refinement

Apply additional selection:

- Metadata constraints.
- Deduplication.
- Document-level limits.
- MMR.
- Cross-encoder reranking.

Example:

```text
50 initial candidates
        |
        v
Remove duplicates
        |
        v
Rerank candidates
        |
        v
Select 8 final chunks
```

### 14.4 Why separate stages?

The first stage optimizes candidate recall.

The later stage improves the precision and usefulness of the selected context.

An inexpensive retrieval algorithm can identify candidates, while a more expensive model can evaluate a smaller candidate set.

### 14.5 Example configuration

```python
RETRIEVAL_CONFIG = {
    "candidate_k": 50,
    "rerank_k": 20,
    "final_k": 8,
    "deduplicate": True,
    "use_mmr": True
}
```

These values are illustrative. Benchmark them against the actual workload.

---

## 15. Multi-Vector Retrieval

### 15.1 Definition

Multi-vector retrieval represents a document using multiple vectors instead of a single document embedding.

A document can contain several types of information:

- Title.
- Summary.
- Individual passages.
- Tables.
- Images.
- Code blocks.
- Different semantic sections.

A single vector may not represent every aspect equally well.

### 15.2 Architecture

```text
                  Document
                     |
          +----------+----------+
          |          |          |
          v          v          v
        Title     Summary     Content
          |          |          |
          v          v          v
      Vector 1   Vector 2   Vector 3
          |          |          |
          +----------+----------+
                     |
                     v
               Vector Index
```

### 15.3 Example

A software manual contains:

```text
Title:
Redis Caching Guide

Summary:
Explains Redis caching and eviction strategies.

Code:
redis.set("session:101", value, ex=3600)

Section:
Redis memory eviction policies.
```

Separate representations may help retrieve the document for different kinds of queries.

### 15.4 Common strategies

| Strategy         | Description                                      |
| ---------------- | ------------------------------------------------ |
| Title + content  | Separate title and passage vectors               |
| Summary + chunks | Search summaries and detailed passages           |
| Multi-passage    | Store several passage vectors per document       |
| Image + text     | Index visual and textual representations         |
| Late interaction | Compare token-level or multiple document vectors |
| Field-based      | Search different semantic fields separately      |

### 15.5 Challenges

- Increased storage.
- More complex indexing.
- Duplicate document results.
- Score normalization across fields.
- More complex result aggregation.
- Additional index maintenance.

Use multi-vector retrieval when the document structure or retrieval requirements justify the extra complexity.

---

## 16. Retrieval by Document Type

Different data types require different retrieval strategies.

| Document type           | Useful retrieval approach             |
| ----------------------- | ------------------------------------- |
| Technical documentation | Dense + BM25                          |
| Source code             | Lexical + symbol search + dense       |
| Legal documents         | Metadata + lexical + dense            |
| Research papers         | Dense + citation and section metadata |
| Product catalogs        | Metadata + keyword + dense            |
| Financial reports       | Structured filters + lexical + dense  |
| Tables                  | Schema-aware and row-level retrieval  |
| Images                  | Multimodal embeddings                 |
| Audio transcripts       | Dense + lexical                       |
| API documentation       | Exact identifier search + dense       |

#### Example: Source-code retrieval

Query:

```text
Where is refresh token rotation implemented?
```

A useful retrieval system can combine:

1. Exact symbol search for `refreshToken`.
2. Filename and module metadata.
3. Dense search for related implementation concepts.
4. Parent retrieval for the surrounding function or file context.

Pure vector search is often insufficient for source code because exact symbols, paths, and identifiers are important.

---

## 17. Retrieval Strategy Selection

A retrieval system should choose methods according to the query and data characteristics.

| Query type                                 | Recommended starting approach         |
| ------------------------------------------ | ------------------------------------- |
| Conceptual question                        | Dense retrieval                       |
| Exact error code                           | BM25 or lexical retrieval             |
| API function lookup                        | Symbol or exact keyword search        |
| Date-specific question                     | Metadata filtering + retrieval        |
| Broad explanatory question                 | Dense + MMR                           |
| Large document collection                  | Hierarchical or multi-stage retrieval |
| Context-sensitive paragraph                | Parent-child retrieval                |
| Mixed technical and natural-language query | Hybrid retrieval                      |
| Table-specific question                    | Structured table retrieval            |
| Permission-sensitive query                 | Authorization filtering + retrieval   |

These are starting recommendations. The actual choice should be determined by retrieval evaluation.

---

## 18. Candidate Deduplication

### 18.1 Why deduplication is necessary

A retrieval system may return:

- The same chunk more than once.
- Multiple chunks containing nearly identical text.
- Multiple versions of the same document.
- Child chunks that resolve to the same parent.

Duplicate context wastes tokens and can distort answer generation.

### 18.2 Exact deduplication

```python
def deduplicate_by_id(results):
    seen = set()
    output = []

    for result in results:
        chunk_id = result["chunk_id"]

        if chunk_id in seen:
            continue

        seen.add(chunk_id)
        output.append(result)

    return output
```

### 18.3 Content-based deduplication

```python
import hashlib

def content_hash(text):
    normalized = " ".join(text.lower().split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def deduplicate_by_content(results):
    seen = set()
    output = []

    for result in results:
        digest = content_hash(result["text"])

        if digest in seen:
            continue

        seen.add(digest)
        output.append(result)

    return output
```

Exact deduplication does not remove near-duplicates. Semantic deduplication requires an additional similarity-based rule and should be calibrated to avoid removing complementary evidence.

---

## 19. Retrieval Result Fusion

When multiple retrieval methods produce candidate lists, their results need to be combined.

For example:

```text
Dense retrieval:
A, C, D, E

BM25 retrieval:
B, A, E, F
```

A fusion method can combine their rankings.

One common method is Reciprocal Rank Fusion (RRF).

### 19.1 RRF formula

```math
RRF(d)=
\sum_{r\in R}
\frac{1}{k+rank_r(d)}
```

Where:

- $`R`$ = set of ranking lists.
- $`rank_r(d)`$ = rank of document $`d`$ in list $`r`$.
- $`k`$ = rank constant.

RRF uses ranks instead of requiring raw scores from different systems to share the same scale.

### 19.2 Python implementation

```python
from collections import defaultdict

def reciprocal_rank_fusion(
    ranked_lists,
    k=60
):
    fused_scores = defaultdict(float)

    for ranked_list in ranked_lists:
        for rank, document_id in enumerate(
            ranked_list,
            start=1
        ):
            fused_scores[document_id] += (
                1.0 / (k + rank)
            )

    return sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )
```

Example:

```python
dense_results = ["A", "C", "D", "E"]
bm25_results = ["B", "A", "E", "F"]

fused = reciprocal_rank_fusion(
    [dense_results, bm25_results]
)

print(fused)
```

RRF is a fusion algorithm. It is not itself a dense or sparse retrieval method.

---

## 20. Production Retrieval Architecture

A robust retrieval pipeline can look like this:

```text
                       USER QUERY
                            |
                            v
                    Query Validation
                            |
                            v
                   Identity / Permissions
                            |
                            v
                    Query Embedding
                            |
                 +----------+----------+
                 |                     |
                 v                     v
           Dense Retrieval        BM25 Retrieval
                 |                     |
                 v                     v
           Dense Candidates       Sparse Candidates
                 |                     |
                 +----------+----------+
                            |
                            v
                     Result Fusion
                            |
                            v
                   Metadata Validation
                            |
                            v
                       Deduplication
                            |
                            v
                     Candidate Ranking
                            |
                            v
                    Parent Context Lookup
                            |
                            v
                    Context Optimization
                            |
                            v
                     Final Evidence
                            |
                            v
                      LLM Generation
```

A cross-encoder reranker can be inserted after candidate generation and before final evidence selection.

Authorization must be enforced before any unauthorized content can enter the generation context.

---

## 21. Production Implementation Using Qdrant

Install dependencies:

```bash
pip install qdrant-client sentence-transformers
```

### 21.1 Initialize the vector database

```python
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

client = QdrantClient(
    url="http://localhost:6333"
)

embedding_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

COLLECTION_NAME = "rag_documents"

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE
    )
)
```

For a persistent deployment, configure Qdrant storage, authentication, networking, and backups appropriately. Do not recreate an existing collection blindly.

### 21.2 Index documents

```python
from qdrant_client import models

documents = [
    {
        "id": 1,
        "text": "JWT access tokens expire after a configured duration.",
        "category": "authentication",
        "source": "security_docs"
    },
    {
        "id": 2,
        "text": "Refresh token rotation issues a new access token.",
        "category": "authentication",
        "source": "security_docs"
    },
    {
        "id": 3,
        "text": "Redis supports multiple eviction policies.",
        "category": "caching",
        "source": "backend_docs"
    }
]

points = []

for document in documents:
    vector = embedding_model.encode(
        document["text"],
        normalize_embeddings=True
    ).tolist()

    points.append(
        models.PointStruct(
            id=document["id"],
            vector=vector,
            payload={
                "text": document["text"],
                "category": document["category"],
                "source": document["source"]
            }
        )
    )

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)
```

### 21.3 Dense retrieval with filtering

```python
def retrieve_qdrant(
    query,
    category=None,
    top_k=5
):
    query_vector = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    query_filter = None

    if category:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(
                        value=category
                    )
                )
            ]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    ).points

    return [
        {
            "id": point.id,
            "text": point.payload["text"],
            "score": point.score,
            "metadata": point.payload
        }
        for point in results
    ]
```

Usage:

```python
results = retrieve_qdrant(
    query="How do I renew an expired JWT?",
    category="authentication",
    top_k=5
)

for result in results:
    print(result)
```

For a real application, create payload indexes for frequently filtered fields and validate the exact API against the Qdrant version you deploy.

---

## 22. Retrieval Quality Evaluation

Retrieval quality must be measured independently from final answer quality.

A good LLM cannot reliably answer from evidence that the retrieval system failed to find.

### 22.1 Recall@K

Measures the proportion of relevant documents found within the first K results.

```math
Recall@K=
\frac{
\text{Relevant documents retrieved in top K}
}{
\text{Total relevant documents}
}
```

Example:

```text
Relevant documents = 10
Relevant documents found in top 5 = 4

Recall@5 = 4 / 10 = 0.40
```

### 22.2 Precision@K

Measures the proportion of the first K retrieved documents that are relevant.

```math
Precision@K=
\frac{
\text{Relevant documents in top K}
}{
K
}
```

Example:

```text
Retrieved documents = 5
Relevant documents = 3

Precision@5 = 3 / 5 = 0.60
```

### 22.3 Mean Reciprocal Rank (MRR)

MRR evaluates how early the first relevant result appears.

```math
MRR=
\frac{1}{N}
\sum_{i=1}^{N}
\frac{1}{rank_i}
```

Here, $`rank_i`$ is the position of the first relevant result for query $`i`$.

### 22.4 nDCG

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

Where:

- $`rel_i`$ = relevance grade at position $`i`$.
- $`IDCG`$ = ideal DCG.

### 22.5 Context coverage

Measures whether the retrieved context contains the evidence necessary to answer the question.

This is particularly useful for RAG because a document can be semantically relevant without containing the actual answer.

### 22.6 Retrieval evaluation dataset

Build a dataset containing:

```json
{
  "query": "How does refresh-token rotation work?",
  "relevant_chunk_ids": [
    "auth_101",
    "auth_102"
  ],
  "relevance_grades": {
    "auth_101": 3,
    "auth_102": 2
  }
}
```

Use this dataset to compare retrieval methods consistently.

### 22.7 Evaluation comparison

| Method             | Recall@K | Precision@K | MRR     | nDCG    |
| ------------------ | -------- | ----------- | ------- | ------- |
| Dense              | Measure  | Measure     | Measure | Measure |
| BM25               | Measure  | Measure     | Measure | Measure |
| Hybrid             | Measure  | Measure     | Measure | Measure |
| Hybrid + MMR       | Measure  | Measure     | Measure | Measure |
| Hybrid + reranking | Measure  | Measure     | Measure | Measure |

Do not assume a method is superior without testing it on representative queries.

---

## 23. Retrieval Optimization

### 23.1 Optimize candidate count

Use a broad enough candidate set to capture relevant evidence, but not an unnecessarily large one.

Benchmark:

```text
Candidate K = 10
Candidate K = 20
Candidate K = 50
Candidate K = 100
```

Compare recall, latency, and downstream ranking quality.

### 23.2 Optimize metadata indexes

Frequently used filter fields should have appropriate indexes in the database.

Examples:

- tenant_id
- document_type
- category
- source
- created_at

### 23.3 Optimize embedding generation

- Batch document embedding.
- Cache repeated query embeddings where appropriate.
- Use asynchronous ingestion.
- Avoid embedding unchanged documents repeatedly.
- Track embedding model versions.
- Re-embed when changing incompatible embedding models.

### 23.4 Optimize result selection

- Deduplicate repeated chunks.
- Limit results per parent document.
- Use MMR when diversity is useful.
- Use reranking for difficult queries.
- Enforce context-token budgets.
- Preserve source and chunk references.

### 23.5 Optimize latency

Measure:

```text
Query embedding latency
Dense search latency
Sparse search latency
Fusion latency
Reranking latency
Parent lookup latency
Context assembly latency
Total retrieval latency
```

Optimize the actual bottleneck rather than assuming vector search is always the slowest stage.

---

## 24. Common Retrieval Failures

| Failure                        | Root cause                             | Possible solution                  |
| ------------------------------ | -------------------------------------- | ---------------------------------- |
| Relevant document missing      | Poor embedding or query mismatch       | Evaluate dense and lexical methods |
| Wrong document retrieved       | Similar wording, different meaning     | Improve candidate ranking          |
| Too many duplicates            | Overlapping chunks                     | Deduplication or MMR               |
| Exact code not found           | Dense retrieval misses identifiers     | Symbol and lexical search          |
| Relevant context incomplete    | Small isolated chunks                  | Parent-child retrieval             |
| Old information retrieved      | Version and date not filtered          | Metadata filtering                 |
| Unauthorized content retrieved | Weak access control                    | Enforce permissions at retrieval   |
| Too many irrelevant results    | K too large or weak threshold          | Tune K and relevance filtering     |
| Low recall                     | Candidate set too narrow               | Increase candidate coverage        |
| High latency                   | Too many stages or unoptimized indexes | Profile each stage                 |
| Wrong tenant data              | Missing tenant constraints             | Mandatory tenant isolation         |

---

## 25. Advanced Retrieval Concepts

### 25.1 Query-adaptive retrieval

Different questions may need different retrieval strategies.

Example:

```text
"Explain JWT authentication"
    -> Dense or hybrid retrieval

"Find error code E_CONN_1001"
    -> Exact lexical retrieval

"Show authentication documents updated recently"
    -> Metadata filtering + retrieval

"Compare Redis LRU and LFU"
    -> Dense + lexical + diversity-aware selection
```

A query classifier can select a retrieval configuration, but it should be evaluated for routing errors and fallback behavior.

### 25.2 Multi-hop retrieval

Some questions require evidence from multiple documents.

Example:

"How does the authentication service revoke a refresh-token family when token reuse is detected?"

The system may need to retrieve:

1. Refresh-token rotation behavior.
2. Token-family storage.
3. Reuse detection.
4. Session invalidation.

A multi-hop pipeline retrieves additional evidence based on what is missing from the initial result set.

```text
Initial Query
     |
     v
First Retrieval
     |
     v
Evidence Analysis
     |
     v
Identify Missing Evidence
     |
     v
Follow-up Retrieval
     |
     v
Combined Evidence
```

Multi-hop retrieval should have a maximum iteration count, latency budget, and safeguards against repeated searches.

### 25.3 Query decomposition

Complex questions can be split into smaller information needs.

Example:

"Explain the architecture, security risks, and performance trade-offs of refresh-token rotation."

Decomposition:

```text
Query 1: Refresh-token rotation architecture
Query 2: Refresh-token security risks
Query 3: Performance and storage trade-offs
```

Retrieve evidence for each part and combine it while preserving source attribution.

Query decomposition is a retrieval orchestration technique. More advanced query transformation methods are covered in Chapter 12.

### 25.4 Context-aware retrieval

Retrieval can use conversation context to resolve references.

Example:

User:

"What is Redis?"

Follow-up:

"How does its eviction policy work?"

The second query should be interpreted with Redis as the subject.

The system can use conversation state to resolve the query without blindly appending the entire conversation history to the search string.

### 25.5 Retrieval with access control

For multi-tenant systems, retrieval must enforce:

```text
Authenticated User
       |
       v
Resolve Tenant
       |
       v
Resolve Permissions
       |
       v
Apply Mandatory Filters
       |
       v
Search Authorized Documents
       |
       v
Validate Returned Evidence
```

Never accept a client-supplied tenant identifier as sufficient authorization.

---

## 26. Suggested Project Structure

```text
rag-retrieval/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   │
│   ├── config/
│   │   └── settings.py
│   │
│   ├── embeddings/
│   │   └── embedding_service.py
│   │
│   ├── retrieval/
│   │   ├── base.py
│   │   ├── dense_retriever.py
│   │   ├── bm25_retriever.py
│   │   ├── metadata_filter.py
│   │   ├── hybrid_retriever.py
│   │   ├── mmr_selector.py
│   │   ├── parent_retriever.py
│   │   ├── deduplicator.py
│   │   └── context_builder.py
│   │
│   ├── vector_store/
│   │   └── qdrant_store.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── retrieval_evaluator.py
│   │
│   └── schemas/
│       └── retrieval.py
│
├── tests/
│   ├── test_dense_retrieval.py
│   ├── test_bm25_retrieval.py
│   ├── test_mmr.py
│   ├── test_metadata_filter.py
│   └── test_retrieval_pipeline.py
│
├── datasets/
│   └── retrieval_eval.json
│
├── requirements.txt
└── README.md
```

#### Module responsibilities

| Module                 | Responsibility              |
| ---------------------- | --------------------------- |
| dense_retriever.py     | Semantic vector retrieval   |
| bm25_retriever.py      | Lexical candidate retrieval |
| metadata_filter.py     | Structured filtering        |
| hybrid_retriever.py    | Combine retrieval sources   |
| mmr_selector.py        | Diversity-based selection   |
| parent_retriever.py    | Retrieve parent context     |
| deduplicator.py        | Remove duplicate evidence   |
| context_builder.py     | Assemble final evidence     |
| metrics.py             | Calculate retrieval metrics |
| retrieval_evaluator.py | Run evaluation datasets     |

---

## 27. Interview Questions and Answers

#### Q1. What is retrieval in RAG?

Retrieval is the process of identifying and selecting relevant evidence from an external knowledge base to provide context for LLM generation.

#### Q2. What is the difference between dense and sparse retrieval?

Dense retrieval uses semantic vector representations. Sparse retrieval uses term-based representations, such as TF-IDF or BM25. Dense search handles semantic similarity, while sparse search is strong at matching exact terminology.

#### Q3. Why is BM25 important in RAG?

BM25 provides strong lexical retrieval, particularly for exact terms, identifiers, technical vocabulary, and cases where semantic embeddings may miss important words.

#### Q4. What is Top-K retrieval?

It returns the K highest-ranked candidates from a search operation.

#### Q5. What is similarity thresholding?

It removes candidates that fail a configured relevance-score threshold. Unlike Top-K alone, it can return fewer than K results.

#### Q6. What is MMR?

Maximum Marginal Relevance balances query relevance with diversity among selected documents, helping reduce redundant context.

#### Q7. What is parent-child retrieval?

It indexes smaller child chunks for precise matching and retrieves their larger parent sections to preserve context.

#### Q8. What is hierarchical retrieval?

It searches information at multiple levels, such as document, chapter, section, and paragraph, progressively narrowing the search.

#### Q9. What is multi-stage retrieval?

It separates broad candidate generation from later refinement and ranking, often using a cheaper retriever followed by a more expensive ranking model.

#### Q10. What is multi-vector retrieval?

It represents different aspects of a document using multiple vectors, such as title, summary, passages, or multimodal content.

#### Q11. Why combine dense and sparse retrieval?

The two approaches have complementary strengths. Dense retrieval captures semantic relationships, while sparse retrieval captures exact vocabulary and identifiers.

#### Q12. Why is deduplication important?

Duplicate passages waste context tokens, increase redundancy, and can reduce the quality of the evidence presented to the LLM.

#### Q13. What is the difference between pre-filtering and post-filtering?

Pre-filtering applies constraints before or during search. Post-filtering removes candidates after retrieval. Pre-filtering is often more efficient and is important for authorization enforcement.

#### Q14. What is Recall@K?

The fraction of all known relevant documents retrieved in the first K results.

#### Q15. What is Precision@K?

The fraction of the first K retrieved documents that are relevant.

#### Q16. Why can increasing K reduce answer quality?

A larger candidate set can introduce irrelevant or repetitive context, consume more tokens, and distract the LLM.

#### Q17. What is multi-hop retrieval?

It performs additional retrieval steps when answering a question requires evidence from multiple documents or different information sources.

#### Q18. How do you secure a multi-tenant RAG retrieval system?

Resolve the authenticated user's tenant and permissions on the server, apply mandatory access filters during retrieval, and validate the returned evidence before passing it to the LLM.

#### Q19. Is MMR a replacement for reranking?

No. MMR selects a diverse set of results based on relevance and redundancy. A reranker evaluates query-document relevance using a more expressive ranking model. They solve related but different problems.

#### Q20. How would you optimize retrieval for a production RAG system?

Build a representative evaluation dataset, measure recall and ranking quality, compare dense and sparse retrieval, tune candidate counts and filters, reduce duplication, profile latency, and add reranking where it produces measurable improvements.

---

## 28. Practical Assignments

### Assignment 1 — Dense Retrieval

- [ ] Build a document collection of at least 100 passages.
- [ ] Generate document embeddings.
- [ ] Implement cosine-similarity retrieval.
- [ ] Return Top-5 results.
- [ ] Save query, result, and score.

### Assignment 2 — BM25

- [ ] Implement BM25.
- [ ] Test exact keyword queries.
- [ ] Test identifiers and technical terms.
- [ ] Compare against dense retrieval.

### Assignment 3 — Metadata Filtering

- [ ] Add category metadata.
- [ ] Add document-source metadata.
- [ ] Implement date filtering.
- [ ] Implement tenant-based filtering.
- [ ] Write tests for unauthorized access attempts.

### Assignment 4 — MMR

- [ ] Implement MMR.
- [ ] Compare it with ordinary Top-K.
- [ ] Measure duplicate reduction.
- [ ] Evaluate relevance loss, if any.

### Assignment 5 — Parent-Child Retrieval

- [ ] Split documents into parent sections.
- [ ] Create smaller child chunks.
- [ ] Store parent IDs.
- [ ] Retrieve child chunks.
- [ ] Fetch parent context.
- [ ] Compare answer quality.

### Assignment 6 — Retrieval Evaluation

- [ ] Create 50 representative queries.
- [ ] Label relevant chunk IDs.
- [ ] Calculate Recall@5.
- [ ] Calculate Precision@5.
- [ ] Calculate MRR.
- [ ] Calculate nDCG.
- [ ] Compare all retrieval configurations.

### Assignment 7 — Production Pipeline

Build:

```text
User Query
    |
    v
Authentication
    |
    v
Metadata Constraints
    |
    v
Dense + BM25 Retrieval
    |
    v
Result Fusion
    |
    v
Deduplication
    |
    v
MMR / Reranking
    |
    v
Parent Context
    |
    v
Context Builder
    |
    v
LLM
```

Requirements:

- [ ] Modular implementation.
- [ ] Environment-based configuration.
- [ ] Structured logging.
- [ ] Retrieval latency measurement.
- [ ] Error handling.
- [ ] Authorization checks.
- [ ] Unit and integration tests.
- [ ] Evaluation report.

---

## 29. Chapter Completion Checklist

#### Fundamentals

- [ ] Understand retrieval architecture.
- [ ] Distinguish retrieval from similarity search.
- [ ] Understand dense and sparse retrieval.
- [ ] Understand BM25 and TF-IDF.

#### Selection methods

- [ ] Implement Top-K.
- [ ] Implement similarity thresholds.
- [ ] Understand MMR.
- [ ] Implement deduplication.

#### Advanced retrieval

- [ ] Understand parent-child retrieval.
- [ ] Understand hierarchical retrieval.
- [ ] Understand multi-stage retrieval.
- [ ] Understand multi-vector retrieval.
- [ ] Understand multi-hop retrieval.

#### Production

- [ ] Implement metadata filters.
- [ ] Implement tenant-aware authorization.
- [ ] Combine retrieval methods.
- [ ] Build a Qdrant retrieval pipeline.
- [ ] Measure retrieval quality.
- [ ] Optimize latency and context size.

---

## 30. Recommended References

### Research papers

1. Robertson and Zaragoza — [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
2. Carbonell and Goldstein — [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025)
3. Lewis et al. — [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)

### Documentation

- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Qdrant Query API](https://qdrant.tech/documentation/search/)
- [Sentence Transformers](https://www.sbert.net/)
- [Elasticsearch BM25](https://www.elastic.co/guide/en/elasticsearch/reference/current/index-modules-similarity.html)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25)
- [scikit-learn Feature Extraction](https://scikit-learn.org/stable/modules/feature_extraction.html)

---

## 31. Final Summary

Retrieval is the evidence-selection layer of a RAG system.

The most important methods and their purposes are:

| Method                 | Main purpose                             |
| ---------------------- | ---------------------------------------- |
| Dense retrieval        | Semantic matching                        |
| Sparse retrieval       | Term-based matching                      |
| BM25                   | Probabilistic lexical ranking            |
| Metadata filtering     | Structured constraints                   |
| Top-K                  | Candidate selection                      |
| Threshold retrieval    | Minimum relevance control                |
| MMR                    | Relevance and diversity                  |
| Parent-child retrieval | Precise matching with broader context    |
| Hierarchical retrieval | Multi-level document navigation          |
| Multi-stage retrieval  | Candidate generation and refinement      |
| Multi-vector retrieval | Multiple document representations        |
| Multi-hop retrieval    | Gathering evidence across multiple steps |

A strong production retrieval system does not depend on one algorithm. It combines appropriate retrieval strategies, access controls, ranking, context selection, and continuous evaluation.

**Core engineering principle:** Optimize for the quality and completeness of the evidence delivered to the LLM—not merely the number of documents returned.
