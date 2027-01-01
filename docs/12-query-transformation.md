
# 12. Query Transformation in RAG

## 1. Introduction

Query transformation is the process of modifying, expanding, decomposing, or enriching a user's original query before sending it to the retrieval system.

A user's question is not always expressed in the same language, terminology, structure, or level of detail as the documents stored in the knowledge base.

For example:

**Original query:**

```text
How can I make my RAG application faster?
```

**Potential retrieval queries:**

```text
1. How to reduce RAG retrieval latency?
2. Vector database indexing optimization techniques.
3. Techniques for optimizing LLM inference latency.
4. RAG pipeline caching and parallelization strategies.
5. Methods for reducing end-to-end RAG response time.
```

The transformed queries can retrieve relevant information that a single query might miss.

### Query transformation pipeline

```text
             User Question
                   |
                   v
          Query Understanding
                   |
                   v
          Intent Identification
                   |
                   v
          Query Transformation
                   |
        +----------+-----------+
        |          |           |
        v          v           v
     Rewrite    Expansion   Decompose
        |          |           |
        +----------+-----------+
                   |
                   v
          Multiple Retrieval Queries
                   |
                   v
          Vector / Keyword / Hybrid Search
                   |
                   v
          Result Aggregation
                   |
                   v
             Reranking
                   |
                   v
          Context Construction
                   |
                   v
             LLM Generation
```

---

## 2. Why Query Transformation Is Necessary

Traditional retrieval systems use the original query directly.

```python
results = vector_db.similarity_search(
    query=user_query,
    k=5
)
```

This approach works when the user's query closely matches the vocabulary and meaning of the stored documents.

However, it can fail in several situations.

| Problem                    | Example                                               | Solution              |
| -------------------------- | ----------------------------------------------------- | --------------------- |
| Vocabulary mismatch        | "Make RAG faster" vs "retrieval latency optimization" | Query rewriting       |
| Missing terminology        | "How does search work?"                               | Query expansion       |
| Ambiguous question         | "Explain indexing"                                    | Query clarification   |
| Complex question           | "Compare vector and hybrid search and recommend one"  | Query decomposition   |
| Conversational reference   | "What about its limitations?"                         | Contextual rewriting  |
| Missing conceptual context | "Why does HNSW improve search?"                       | Step-back prompting   |
| Sparse retrieval coverage  | One query retrieves only one perspective              | Multi-query retrieval |

### Main objectives

- Improve retrieval recall.
- Improve semantic alignment.
- Resolve ambiguous references.
- Retrieve information using alternative terminology.
- Break complex questions into manageable retrieval tasks.
- Reduce irrelevant retrieval results.
- Improve downstream answer quality.

---

## 3. Query Rewriting

Query rewriting converts the original user question into a clearer, more retrieval-friendly question without changing its intended meaning.

### Example

Original:

```text
What happens when vectors are stored?
```

Rewritten:

```text
How are embedding vectors stored and indexed in a vector database?
```

### Rewriting strategies

| Strategy                  | Purpose                                     |
| ------------------------- | ------------------------------------------- |
| Grammar correction        | Fix unclear or incomplete wording           |
| Semantic rewriting        | Express the same meaning differently        |
| Terminology normalization | Replace informal words with technical terms |
| Intent-aware rewriting    | Preserve the user's actual objective        |
| Contextual rewriting      | Include missing conversational context      |
| Domain-specific rewriting | Use terminology from the target domain      |

### Implementation

```python
from openai import OpenAI

client = OpenAI()


def rewrite_query(query: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Rewrite the user's query for a RAG retrieval system.

                Rules:
                - Preserve the original intent.
                - Do not answer the question.
                - Do not introduce unsupported assumptions.
                - Use precise technical terminology.
                - Return only the rewritten query.
                """
            },
            {
                "role": "user",
                "content": query
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()
```

### Important consideration

Query rewriting can introduce semantic drift.

Original:

```text
Compare FAISS and Qdrant.
```

Incorrect rewritten query:

```text
Explain why Qdrant is better than FAISS.
```

The rewritten query introduces a preference that the user never expressed.

**Rule:** Rewriting must preserve intent, constraints, entities, and comparison direction.

---

## 4. Query Expansion

Query expansion generates additional search terms, synonyms, related concepts, or technical phrases to improve retrieval coverage.

### Example

Original:

```text
Vector database performance
```

Expanded terms:

```text
- Vector database query latency
- Approximate nearest neighbor search
- HNSW indexing performance
- Vector indexing optimization
- Memory consumption in vector databases
- Similarity search throughput
```

### Types of query expansion

#### 4.1 Synonym expansion

Adds words with similar meanings.

```text
Original:
Document retrieval

Expanded:
Document search, information retrieval,
semantic search, passage retrieval
```

#### 4.2 Terminology expansion

Adds domain-specific technical terms.

```text
Original:
Find similar documents

Expanded:
Embedding similarity, cosine similarity,
nearest-neighbor search, vector retrieval
```

#### 4.3 Acronym expansion

```text
Original:
ANN search

Expanded:
Approximate Nearest Neighbor search
```

#### 4.4 Conceptual expansion

Adds closely related concepts.

```text
Original:
RAG optimization

Expanded:
Retrieval optimization, chunking,
embedding quality, reranking,
context compression, caching
```

### Implementation

```python
import json
from openai import OpenAI

client = OpenAI()


def expand_query(query: str) -> list[str]:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Generate five alternative retrieval queries.

                Rules:
                - Preserve the user's intent.
                - Include relevant synonyms and technical terms.
                - Cover different relevant aspects.
                - Avoid unrelated concepts.
                - Return valid JSON:
                  {"queries": ["...", "..."]}
                """
            },
            {
                "role": "user",
                "content": query
            }
        ],
        response_format={"type": "json_object"},
        temperature=0
    )

    data = json.loads(
        response.choices[0].message.content
    )

    return data["queries"]
```

### Risks

- Too many expanded terms can introduce noise.
- Related concepts may not actually answer the question.
- Repeated queries increase retrieval cost.
- Expansion can change the original intent.

---

## 5. Multi-Query Retrieval

Multi-query retrieval generates multiple alternative queries from a single user question, retrieves documents for each query, and combines the results.

It is particularly useful when a question has several semantic interpretations or requires information from different parts of a knowledge base.

### Architecture

```text
              Original Query
                    |
                    v
              Query Generator
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
      Query 1     Query 2     Query 3
        |           |           |
        v           v           v
      Search      Search      Search
        |           |           |
        v           v           v
      Docs 1      Docs 2      Docs 3
        |           |           |
        +-----------+-----------+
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
              Final Documents
```

### Example

Original question:

```text
How does RAG improve factual accuracy?
```

Generated queries:

```text
1. How does retrieval-augmented generation reduce hallucinations?
2. How does external knowledge retrieval improve LLM responses?
3. What role does retrieved context play in factual grounding?
4. How does RAG compare with parametric-only LLM generation?
```

### Implementation

```python
from collections import defaultdict


def multi_query_retrieval(
    query: str,
    vector_store,
    top_k: int = 5
):
    queries = [query] + expand_query(query)

    candidates = defaultdict(list)

    for search_query in queries:
        results = vector_store.similarity_search_with_score(
            search_query,
            k=top_k
        )

        for document, score in results:
            candidates[document.page_content].append({
                "document": document,
                "score": score,
                "query": search_query
            })

    return candidates
```

This example collects matching documents and their scores. It does not yet perform calibrated score fusion or reranking.

### Advantages

- Better retrieval coverage.
- Handles vocabulary differences.
- Finds complementary evidence.
- Useful for complex technical questions.

### Disadvantages

- More embedding and retrieval operations.
- Increased latency.
- More duplicate documents.
- Potentially lower precision if expansion is poorly controlled.

---

## 6. Hypothetical Document Embeddings (HyDE)

HyDE stands for **Hypothetical Document Embeddings**.

It is a query transformation technique in which an LLM generates a hypothetical answer or document based on the user's query.

The hypothetical document is embedded and used to retrieve real documents.

### Core idea

A user's short question may have a very different linguistic structure from the detailed documents in a knowledge base.

Instead of embedding the short query directly, HyDE generates a hypothetical document with language closer to the expected retrieved content.

### Architecture

```text
              User Query
                   |
                   v
            LLM Generation
                   |
                   v
         Hypothetical Document
                   |
                   v
             Embedding Model
                   |
                   v
            Vector Database
                   |
                   v
          Actual Relevant Documents
                   |
                   v
               Reranking
                   |
                   v
             Final Context
```

### Example

User query:

```text
What is HNSW in vector databases?
```

Hypothetical document:

```text
Hierarchical Navigable Small World (HNSW) is an
approximate nearest neighbor search algorithm.

It organizes vectors into a multilayer graph.
Higher layers provide long-distance navigation,
while lower layers support more precise local search.

The algorithm improves search efficiency by
reducing the number of vector comparisons.
```

The generated text is not treated as evidence. It is only a retrieval representation.

### Implementation

```python
from openai import OpenAI

client = OpenAI()


def generate_hypothetical_document(query: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Generate a hypothetical technical document
                that would answer the user's question.

                Do not claim the generated content is verified.
                Focus on relevant terminology and concepts.
                """
            },
            {
                "role": "user",
                "content": query
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()
```

### Retrieval using HyDE

```python
def hyde_retrieval(
    query: str,
    vector_store,
    embedding_model,
    top_k: int = 5
):
    hypothetical_doc = generate_hypothetical_document(query)

    hypothetical_vector = embedding_model.embed_query(
        hypothetical_doc
    )

    results = vector_store.similarity_search_by_vector(
        hypothetical_vector,
        k=top_k
    )

    return results
```

### Why HyDE works

The hypothetical document can contain:

- Domain-specific vocabulary.
- Technical terminology.
- Expected concepts.
- Explanatory language.
- Relevant semantic relationships.

These features can make its embedding more similar to real documents containing the answer.

### Limitations

1. The LLM can generate incorrect hypothetical information.
2. The hypothetical document may introduce false assumptions.
3. Generation increases latency and cost.
4. A poor hypothetical answer can move retrieval away from relevant documents.
5. HyDE does not validate the generated document.

**Important:** Never use the hypothetical document as the factual context for final answer generation. Retrieve actual source documents and ground the answer in them.

---

## 7. Query Decomposition

Query decomposition breaks a complex question into smaller, independently retrievable subqueries.

It is useful when one question contains multiple information requirements.

### Example

Original:

```text
Compare FAISS and Qdrant in terms of architecture,
indexing, filtering, scalability, and production deployment.
```

Decomposed queries:

```text
Q1: What is the architecture of FAISS?

Q2: What is the architecture of Qdrant?

Q3: How do FAISS and Qdrant implement vector indexing?

Q4: How do their metadata filtering capabilities compare?

Q5: How do they scale in production environments?

Q6: What are their deployment and operational tradeoffs?
```

### Architecture

```text
             Complex Question
                    |
                    v
             Decomposition LLM
                    |
                    v
             Subquery Generation
                    |
          +---------+---------+
          |         |         |
          v         v         v
         Q1        Q2        Q3
          |         |         |
          v         v         v
        Search    Search    Search
          |         |         |
          +---------+---------+
                    |
                    v
              Result Merging
                    |
                    v
              Evidence Grouping
                    |
                    v
             Final Answer LLM
```

### Implementation

```python
import json
from openai import OpenAI

client = OpenAI()


def decompose_query(query: str) -> list[str]:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Decompose complex questions into independent
                retrieval questions.

                Rules:
                - Preserve every requested requirement.
                - Avoid redundant subqueries.
                - Keep each query independently searchable.
                - Do not answer the question.
                - Return JSON:
                  {"subqueries": ["...", "..."]}
                """
            },
            {
                "role": "user",
                "content": query
            }
        ],
        response_format={"type": "json_object"},
        temperature=0
    )

    return json.loads(
        response.choices[0].message.content
    )["subqueries"]
```

### Parallel retrieval

```python
from concurrent.futures import ThreadPoolExecutor


def retrieve_subqueries(
    subqueries: list[str],
    vector_store,
    top_k: int = 5
):
    def retrieve(query):
        return {
            "query": query,
            "documents": vector_store.similarity_search(
                query,
                k=top_k
            )
        }

    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(
            executor.map(retrieve, subqueries)
        )

    return results
```

### Advantages

- Better handling of multi-part questions.
- Independent evidence collection.
- Easier evidence traceability.
- Supports complex comparisons and analytical questions.

### Challenges

- Subqueries may overlap.
- Some subqueries depend on previous results.
- Parallel retrieval increases resource usage.
- The final answer must synthesize evidence without losing relationships.

---

## 8. Step-Back Prompting

Step-back prompting asks a broader, more fundamental question before retrieving information for the original question.

Instead of immediately searching for a narrow answer, the system identifies the underlying concepts needed to answer it correctly.

### Example

Original query:

```text
Why does increasing HNSW efSearch improve recall
but also increase query latency?
```

Step-back query:

```text
What is the relationship between search breadth,
nearest-neighbor recall, and computational cost
in graph-based ANN algorithms?
```

The broader query retrieves foundational knowledge. The original query retrieves specific information.

### Architecture

```text
              Original Question
                     |
                     v
               Step-Back LLM
                     |
                     v
              Broader Question
                     |
              +------+------+
              |             |
              v             v
        Retrieve A     Retrieve B
        (General)      (Specific)
              |             |
              +------+------+
                     |
                     v
                Merge Evidence
                     |
                     v
               Final Generation
```

### Implementation

```python
def generate_step_back_query(query: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Convert the question into a broader,
                foundational question.

                Preserve its underlying topic.
                Ask about the principles needed to
                understand the original question.
                Do not answer either question.
                """
            },
            {
                "role": "user",
                "content": query
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()
```

### When to use

- Deep technical questions.
- Scientific reasoning.
- Questions requiring foundational concepts.
- Questions where the original wording is too narrow.
- Complex cause-and-effect questions.

---

## 9. Conversational Query Rewriting

In conversational RAG, a user's current message may depend on earlier messages.

Example:

```text
User: Explain vector databases.

Assistant: A vector database stores and retrieves
embedding vectors.

User: What are their indexing methods?
```

The latest question contains an ambiguous reference: "their".

A retrieval system that searches only the latest message may fail.

### Contextual rewriting

```text
Original:
What are their indexing methods?

Rewritten:
What indexing methods are used by vector databases?
```

### Architecture

```text
           Conversation History
                    |
                    v
              Context Resolver
                    |
                    v
             Latest User Query
                    |
                    v
           Standalone Query Rewrite
                    |
                    v
              Retrieval System
                    |
                    v
                RAG Answer
```

### Implementation

```python
def contextualize_query(
    conversation_history: list[dict],
    latest_query: str
) -> str:

    messages = [
        {
            "role": "system",
            "content": """
            Rewrite the latest user question as a
            standalone retrieval query.

            Use conversation history only to resolve
            references and missing context.

            Preserve the latest question's intent.
            Do not answer it.
            If it is already standalone, return it unchanged.
            """
        }
    ]

    messages.extend(conversation_history)

    messages.append({
        "role": "user",
        "content": latest_query
    })

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=messages,
        temperature=0
    )

    return response.choices[0].message.content.strip()
```

### Production considerations

- Limit conversation history to relevant turns.
- Preserve named entities and user constraints.
- Avoid using stale context.
- Do not rewrite a new, unrelated question using previous topics.
- Preserve references such as "the second approach" only when the antecedent is available.
- Maintain tenant and authorization boundaries when using conversational memory.

---

## 10. Query Routing and Intent Classification

Not every question needs the same retrieval strategy.

A query router identifies the query type and selects the appropriate transformation and retrieval pipeline.

### Example routing table

| Query type                        | Strategy                         |
| --------------------------------- | -------------------------------- |
| Simple factual question           | Direct retrieval                 |
| Ambiguous question                | Clarification or rewriting       |
| Broad conceptual question         | Expansion or step-back           |
| Multi-part comparison             | Decomposition                    |
| Conversational follow-up          | Contextual rewriting             |
| Vocabulary mismatch               | Query expansion                  |
| Domain-specific semantic mismatch | HyDE                             |
| Exact identifier or error code    | Keyword or exact-match retrieval |

### Architecture

```text
                User Query
                     |
                     v
               Intent Classifier
                     |
       +-------------+-------------+
       |             |             |
       v             v             v
    Simple       Complex       Conversational
       |             |             |
       v             v             v
    Direct      Decompose      Rewrite
    Search           |             |
       |             v             |
       |        Multi-query         |
       |             |             |
       +-------------+-------------+
                     |
                     v
                Retrieval
```

### Basic rule-based router

```python
def route_query(query: str) -> str:
    q = query.lower()

    comparison_terms = [
        "compare",
        "difference between",
        "versus",
        "vs"
    ]

    complex_terms = [
        "and",
        "also",
        "advantages and disadvantages",
        "architecture and implementation"
    ]

    if any(term in q for term in comparison_terms):
        return "decomposition"

    if any(term in q for term in complex_terms):
        return "decomposition"

    if any(word in q for word in [
        "their",
        "it",
        "that",
        "those"
    ]):
        return "contextual_rewrite"

    return "direct_retrieval"
```

This is a basic demonstration, not a reliable production classifier. A production router should use structured model output, confidence thresholds, and a fallback path.

---

## 11. Result Fusion After Query Transformation

Multi-query retrieval may return overlapping documents.

The system needs a method to combine results from different queries.

### 11.1 Simple deduplication

```python
def deduplicate_documents(documents):
    unique = {}

    for doc in documents:
        key = doc.metadata.get(
            "document_id",
            doc.page_content
        )

        if key not in unique:
            unique[key] = doc

    return list(unique.values())
```

### 11.2 Reciprocal Rank Fusion (RRF)

RRF combines rankings from multiple retrieval result lists.

Formula:

```math
RRF(d) =
\sum_{r \in R}
\frac{1}{k + rank_r(d)}
```

Where:

- $`d`$: Document.
- $`R`$: Collection of ranked result lists.
- $`rank_r(d)`$: Rank of document $`d`$ in result list $`r`$.
- $`k`$: Smoothing constant, commonly 60.

### Implementation

```python
from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: list[list],
    k: int = 60
):
    scores = defaultdict(float)
    documents = {}

    for ranked_docs in ranked_lists:
        for rank, doc in enumerate(ranked_docs, start=1):
            doc_id = doc.metadata["document_id"]

            scores[doc_id] += 1 / (k + rank)
            documents[doc_id] = doc

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        {
            "document": documents[doc_id],
            "rrf_score": scores[doc_id]
        }
        for doc_id in ranked_ids
    ]
```

RRF is useful because it combines rankings without requiring different retrieval systems' raw similarity scores to be directly comparable.

### 11.3 Weighted RRF

Some query variants may be more important than others.

```math
WRRF(d) =
\sum_{i=1}^{n}
\frac{w_i}{k + rank_i(d)}
```

Where $`w_i`$ is the weight assigned to retrieval list $`i`$.

Use weights only when supported by evaluation data or a justified retrieval policy.

---

## 12. Query Transformation and Hybrid Search

Query transformation can work with:

- Dense vector retrieval.
- Sparse keyword retrieval.
- BM25.
- Hybrid retrieval.
- Metadata filtering.
- Reranking.

Example:

```text
Original Query
      |
      v
Query Transformation
      |
      +------------------+
      |                  |
      v                  v
Dense Retrieval     BM25 Retrieval
      |                  |
      +--------+---------+
               |
               v
          RRF Fusion
               |
               v
            Reranker
               |
               v
          Final Context
```

### Important distinction

Query transformation improves the search input. Hybrid retrieval combines retrieval methods. Reranking improves the ordering of retrieved candidates.

These are complementary techniques, not substitutes for one another.

---

## 13. Query Transformation Evaluation

Query transformation should be evaluated using retrieval metrics and end-to-end RAG quality metrics.

### Retrieval metrics

| Metric      | What it measures                                    |
| ----------- | --------------------------------------------------- |
| Recall@K    | Whether relevant documents appear in top K          |
| Precision@K | Proportion of retrieved documents that are relevant |
| MRR         | Rank of the first relevant document                 |
| nDCG@K      | Quality of ranking with graded relevance            |
| Hit Rate@K  | Whether at least one relevant result is retrieved   |

### RAG metrics

| Metric             | What it measures                                     |
| ------------------ | ---------------------------------------------------- |
| Faithfulness       | Whether the answer is supported by retrieved context |
| Answer relevance   | Whether the answer addresses the query               |
| Context precision  | Whether retrieved context is relevant                |
| Context recall     | Whether required evidence was retrieved              |
| Answer correctness | Whether the final answer is correct                  |

### Evaluation experiment

Compare these configurations:

| Experiment | Retrieval strategy             |
| ---------- | ------------------------------ |
| A          | Original query                 |
| B          | Query rewriting                |
| C          | Query expansion                |
| D          | Multi-query retrieval          |
| E          | HyDE                           |
| F          | Query decomposition            |
| G          | Step-back + original query     |
| H          | Hybrid search + transformation |

Keep the following constant:

- Dataset.
- Embedding model.
- Vector index.
- Retrieval depth.
- Reranker.
- LLM generation model.
- Evaluation questions.

Measure:

1. Recall@5 and Recall@10.
2. MRR and nDCG.
3. End-to-end answer correctness.
4. Faithfulness.
5. Retrieval latency.
6. Total token usage.
7. Cost per query.

Do not assume that more queries always produce better results. Select strategies based on measured quality and operational cost.

---

## 14. Production Optimization

### 14.1 Adaptive query transformation

Use transformation only when necessary.

```text
                  Incoming Query
                         |
                         v
                  Query Classifier
                         |
               +---------+---------+
               |                   |
               v                   v
          Simple Query         Complex Query
               |                   |
               v                   v
         Direct Search       Transform Query
               |                   |
               +---------+---------+
                         |
                         v
                      Retrieve
```

### 14.2 Query caching

Cache transformations for repeated queries.

Possible cache key:

```python
import hashlib


def query_cache_key(
    query: str,
    model_version: str,
    strategy: str
) -> str:
    value = (
        f"{query.strip().lower()}:"
        f"{model_version}:"
        f"{strategy}"
    )

    return hashlib.sha256(
        value.encode()
    ).hexdigest()
```

Cache invalidation should account for prompt versions, model versions, tenant boundaries, and relevant context changes.

### 14.3 Parallel execution

Independent query variants can be processed concurrently.

```python
from concurrent.futures import ThreadPoolExecutor


def parallel_transform_and_retrieve(
    queries,
    vector_store
):
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [
            executor.submit(
                vector_store.similarity_search,
                query,
                5
            )
            for query in queries
        ]

        return [
            future.result()
            for future in futures
        ]
```

### 14.4 Limit query explosion

If one query generates 10 variants and each retrieves 10 documents, the system may process up to 100 candidate results before deduplication.

Use:

- Maximum query-variant count.
- Maximum retrieval depth.
- Duplicate removal.
- Query similarity checks.
- Timeouts.
- Per-user and per-tenant quotas.
- Adaptive strategy selection.

### 14.5 Observability

Log:

```json
{
  "original_query": "How to optimize RAG?",
  "strategy": "multi_query",
  "generated_query_count": 4,
  "retrieval_latency_ms": 120,
  "reranking_latency_ms": 80,
  "candidate_count": 17,
  "final_context_count": 5,
  "cache_hit": false
}
```

Avoid logging sensitive user content unnecessarily. Apply retention limits and access controls.

---

## 15. Common Failure Modes

| Failure                 | Cause                                   | Mitigation                                 |
| ----------------------- | --------------------------------------- | ------------------------------------------ |
| Semantic drift          | Rewrite changes user intent             | Validate constraints and entities          |
| Query explosion         | Too many generated variants             | Limit expansion                            |
| Retrieval noise         | Broad or irrelevant queries             | Use intent-aware generation                |
| Duplicate results       | Similar queries retrieve same documents | Deduplicate before reranking               |
| Hallucinated HyDE text  | LLM invents facts                       | Use generated text only as a search signal |
| Context loss            | Conversational history is incomplete    | Resolve references carefully               |
| High latency            | Sequential transformations              | Parallelize independent work               |
| Increased cost          | Too many LLM calls                      | Adaptive routing and caching               |
| Incorrect decomposition | Missing a requirement                   | Check subquery coverage                    |
| Poor fusion             | Raw scores are incomparable             | Use rank-based fusion                      |

---

## 16. Complete Query Transformation Pipeline

```python
def rag_query_pipeline(
    user_query: str,
    vector_store
):
    # 1. Classify the query.
    strategy = route_query(user_query)

    # 2. Generate retrieval queries.
    if strategy == "decomposition":
        queries = decompose_query(user_query)

    elif strategy == "contextual_rewrite":
        # This simplified example has no history argument.
        # Production implementation should receive conversation history.
        queries = [user_query]

    else:
        queries = [user_query]

    # 3. Retrieve candidates.
    ranked_lists = []

    for query in queries:
        results = vector_store.similarity_search(
            query,
            k=5
        )
        ranked_lists.append(results)

    # 4. Fuse results.
    if len(ranked_lists) > 1:
        fused = reciprocal_rank_fusion(ranked_lists)
        documents = [
            item["document"]
            for item in fused
        ]
    else:
        documents = ranked_lists[0]

    # 5. Return unique candidates.
    return deduplicate_documents(documents)
```

This is an educational orchestration example. A production implementation should add authorization filters, tenant isolation, structured query outputs, timeouts, reranking, error handling, telemetry, and grounded generation.

---

## 17. Strategy Comparison

| Technique                | Main purpose                    | Best use case                                  | Cost         |
| ------------------------ | ------------------------------- | ---------------------------------------------- | ------------ |
| Query rewriting          | Improve clarity                 | Informal or poorly structured queries          | Low          |
| Query expansion          | Add terminology                 | Vocabulary mismatch                            | Low–Medium  |
| Multi-query retrieval    | Increase coverage               | Broad semantic questions                       | Medium       |
| HyDE                     | Match document-style semantics  | Short questions with detailed source documents | Medium–High |
| Decomposition            | Split complex requirements      | Comparisons and multi-part questions           | Medium–High |
| Step-back prompting      | Retrieve foundational knowledge | Deep reasoning questions                       | Medium       |
| Conversational rewriting | Resolve references              | Follow-up questions                            | Low–Medium  |
| Query routing            | Select a strategy               | Production RAG systems                         | Low–Medium  |

---

## 18. Interview Questions and Answers

### Q1. What is query transformation in RAG?

Query transformation modifies the original user query into one or more retrieval-friendly queries to improve the quality and coverage of retrieved documents.

### Q2. What is the difference between query rewriting and query expansion?

- Rewriting produces a clearer version of the original query.
- Expansion adds alternative terminology, synonyms, or related concepts.

### Q3. What is multi-query retrieval?

It generates several alternative queries, retrieves documents for each, and combines their results.

### Q4. What is HyDE?

HyDE generates a hypothetical document from the user's question, embeds that document, and uses its embedding to retrieve actual documents.

### Q5. Why is the hypothetical document not used as final evidence?

It is generated by an LLM and may contain fabricated or inaccurate information. Actual retrieved source documents must ground the final answer.

### Q6. What is query decomposition?

It breaks a complex question into smaller retrieval tasks so each requirement can be addressed independently.

### Q7. What is step-back prompting?

It transforms a narrow question into a broader foundational question to retrieve the principles needed to answer the original question.

### Q8. What problem does conversational query rewriting solve?

It resolves references and omitted context in follow-up questions so the retrieval system receives a standalone query.

### Q9. How do you combine multiple retrieval results?

Use deduplication, rank fusion such as RRF, and optionally a reranker.

### Q10. What is the difference between RRF and score fusion?

RRF combines ranking positions without requiring comparable raw scores. Score fusion combines numerical retrieval scores and may require normalization or calibration.

### Q11. Does query transformation always improve retrieval?

No. It can introduce semantic drift, irrelevant results, latency, and additional cost. It must be evaluated against direct retrieval.

### Q12. How do you optimize query transformation in production?

Use adaptive routing, caching, limited query generation, parallel retrieval, deduplication, reranking, timeouts, and evaluation-driven strategy selection.

---

## 19. Practical Assignments

### Assignment 1 — Query Rewriting

Create a function that accepts an informal query and returns a technically precise standalone retrieval query.

Test at least 20 queries.

### Assignment 2 — Query Expansion

Generate five relevant alternative queries for each input query.

Measure how many additional relevant documents are retrieved.

### Assignment 3 — Multi-Query Retrieval

Implement:

- Query generation.
- Parallel retrieval.
- Deduplication.
- RRF.
- Reranking.

Compare Recall@5 with direct retrieval.

### Assignment 4 — HyDE

Build a HyDE pipeline.

Compare:

1. Original query embedding.
2. Hypothetical document embedding.
3. Hybrid combination of both.

Evaluate recall and latency.

### Assignment 5 — Query Decomposition

Create a system that decomposes comparison questions into independent subqueries.

Verify that every requested comparison dimension is covered.

### Assignment 6 — Conversational RAG

Implement follow-up query rewriting using conversation history.

Test:

- Pronouns.
- Missing subjects.
- Topic changes.
- References to previous alternatives.
- Ambiguous follow-ups.

### Assignment 7 — Adaptive Router

Build a query router that selects among direct retrieval, rewriting, expansion, HyDE, and decomposition.

Evaluate routing accuracy and end-to-end cost.

---

## 20. Recommended Repository Structure

```text
rag-system/
│
├── src/
│   ├── query_transformation/
│   │   ├── __init__.py
│   │   ├── rewriting.py
│   │   ├── expansion.py
│   │   ├── multi_query.py
│   │   ├── hyde.py
│   │   ├── decomposition.py
│   │   ├── step_back.py
│   │   ├── conversational.py
│   │   ├── router.py
│   │   ├── fusion.py
│   │   └── schemas.py
│   │
│   ├── retrieval/
│   │   ├── dense_search.py
│   │   ├── sparse_search.py
│   │   └── hybrid_search.py
│   │
│   └── evaluation/
│       ├── retrieval_metrics.py
│       └── query_transform_eval.py
│
├── tests/
│   ├── test_rewriting.py
│   ├── test_expansion.py
│   ├── test_hyde.py
│   ├── test_decomposition.py
│   ├── test_router.py
│   └── test_fusion.py
│
├── datasets/
│   └── evaluation_queries.json
│
├── docs/
│   └── 12-query-transformation.md
│
├── .env.example
├── requirements.txt
└── README.md
```

---

## 21. Final Revision Checklist

- [ ] Understand query transformation.
- [ ] Understand query rewriting.
- [ ] Understand query expansion.
- [ ] Understand synonym and terminology expansion.
- [ ] Understand multi-query retrieval.
- [ ] Understand HyDE architecture.
- [ ] Understand hypothetical document embeddings.
- [ ] Understand query decomposition.
- [ ] Understand step-back prompting.
- [ ] Understand conversational query rewriting.
- [ ] Understand query routing.
- [ ] Implement RRF.
- [ ] Implement deduplication.
- [ ] Understand hybrid retrieval integration.
- [ ] Evaluate Recall@K, MRR, and nDCG.
- [ ] Measure latency and token cost.
- [ ] Implement adaptive query transformation.

---

## 22. References and Further Reading

1. [Precise Retrieval with Hypothetical Document Embeddings (HyDE)](https://arxiv.org/abs/2212.10496)
2. [LangChain — Multi-Query Retriever](https://python.langchain.com/docs/how_to/MultiQueryRetriever/)
3. [LangChain — Contextual Compression](https://python.langchain.com/docs/how_to/contextual_compression/)
4. [LangChain — Retrieval Concepts](https://python.langchain.com/docs/concepts/retrieval/)
5. [RAGAS — Evaluation Framework](https://docs.ragas.io/)
6. [Sentence Transformers — Retrieve and Rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
7. [Reciprocal Rank Fusion — Original Research](https://dl.acm.org/doi/10.1145/1571941.1572114)
