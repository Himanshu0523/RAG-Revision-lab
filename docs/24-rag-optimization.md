
# 24. RAG Optimization

## 1. Introduction

RAG optimization is the process of improving a Retrieval-Augmented Generation system across multiple dimensions:

- Retrieval accuracy
- Answer quality
- Retrieval latency
- Generation latency
- Throughput
- Memory consumption
- Token consumption
- Infrastructure cost
- Reliability
- Scalability

A RAG system can produce incorrect answers even when its LLM is powerful. Common causes include poor chunking, weak embeddings, inefficient retrieval, irrelevant context, excessive prompt tokens, and slow infrastructure.

Optimization must therefore consider the complete pipeline rather than focusing only on the LLM.

### 1.1 Optimization objectives

| Objective          | Meaning                             | Typical measurement       |
| ------------------ | ----------------------------------- | ------------------------- |
| Retrieval quality  | Retrieve relevant documents         | Recall@K, NDCG@K          |
| Generation quality | Produce correct answers             | Faithfulness, correctness |
| Latency            | Reduce response time                | p50, p95, p99             |
| Throughput         | Handle more concurrent requests     | Requests/sec              |
| Token efficiency   | Reduce unnecessary tokens           | Tokens/request            |
| Cost efficiency    | Reduce infrastructure and API costs | Cost/query                |
| Reliability        | Maintain service under failures     | Availability, error rate  |
| Scalability        | Support increasing workloads        | Throughput under load     |

### 1.2 RAG pipeline optimization map

\`\`\`text
                 USER QUERY
                     |
                     v
             Query Optimization
                     |
                     v
             Query Embedding
                     |
                     v
             Retrieval Optimization
                     |
                     v
             Candidate Filtering
                     |
                     v
                Reranking
                     |
                     v
             Context Optimization
                     |
                     v
              Prompt Assembly
                     |
                     v
             LLM Generation
                     |
                     v
              Output Validation
                     |
                     v
                FINAL ANSWER

       Observability + Evaluation + Feedback
                 across all stages
\`\`\`

---

## 2. RAG Performance Bottlenecks

Before optimization, identify where time, cost, and quality are being lost.

### 2.1 Common bottlenecks

| Component            | Bottleneck                | Consequence             |
| -------------------- | ------------------------- | ----------------------- |
| Document ingestion   | Sequential processing     | Slow indexing           |
| Parsing              | Expensive PDF extraction  | High ingestion latency  |
| Chunking             | Incorrect chunk size      | Poor retrieval          |
| Embedding            | Large embedding model     | High cost               |
| Vector database      | Poor index configuration  | Slow search             |
| Retrieval            | Too many candidates       | Increased latency       |
| Reranking            | Expensive cross-encoder   | Slow retrieval          |
| Context construction | Excessive chunks          | Token waste             |
| Prompt               | Large system instructions | High input cost         |
| LLM                  | Large model               | High generation latency |
| Output processing    | Complex validation        | Increased response time |

### 2.2 Measure before optimizing

Collect baseline metrics:

- Query latency.
- Embedding latency.
- Vector search latency.
- Reranking latency.
- Prompt token count.
- Completion token count.
- Retrieval recall.
- Answer correctness.
- Cost per request.
- Error and timeout rates.

Do not optimize based on assumptions. Establish a reproducible workload and baseline first.

### 2.3 Latency decomposition

For a sequential request:

```math
T_{total} =
T_{query} +
T_{embedding} +
T_{retrieval} +
T_{reranking} +
T_{context} +
T_{generation} +
T_{postprocess}
```

Some independent operations can execute concurrently.

For example:

```math
T_{parallel} \approx \max(T_1,T_2,\ldots,T_n)
```

rather than their sum, assuming sufficient resources and no dependency between operations.

---

## 3. Retrieval Optimization

Retrieval quality is one of the most important factors affecting RAG answer quality.

### 3.1 Optimize top-K retrieval

The K parameter determines how many candidates are retrieved.

- Small K: lower latency and less noise, but potentially lower recall.
- Large K: potentially higher recall, but more irrelevant candidates and downstream cost.

Example:

|  K | Recall tendency    | Latency  | Context noise |
| -: | ------------------ | -------- | ------------- |
|  3 | Lower              | Low      | Low           |
|  5 | Moderate           | Low      | Moderate      |
| 10 | Higher             | Moderate | Moderate      |
| 20 | Potentially higher | Higher   | Higher        |

These are tendencies, not guaranteed results. The optimal K depends on corpus size, query distribution, embedding quality, and downstream reranking.

**Recommended strategy:**

1. Retrieve a reasonably broad candidate set.
2. Apply metadata filtering.
3. Remove duplicates.
4. Rerank candidates.
5. Select a smaller final context set.

Example:

\`\`\`python
candidates = vector_store.similarity_search(
    query=query,
    k=20
)

ranked = reranker.rank(
    query=query,
    documents=candidates
)

final_context = ranked[:5]
\`\`\`

### 3.2 Metadata filtering

Metadata filtering reduces the search space.

Example document metadata:

\`\`\`json
{
  "tenant_id": "tenant_101",
  "department": "engineering",
  "document_type": "technical",
  "created_at": "2026-10-12",
  "access_level": "internal"
}
\`\`\`

Example:

\`\`\`python
results = vector_store.similarity_search(
    query=query,
    k=10,
    filter={
        "tenant_id": "tenant_101",
        "department": "engineering"
    }
)
\`\`\`

Benefits:

- Smaller candidate space.
- Improved relevance.
- Lower retrieval latency in suitable indexes.
- Better access isolation when enforced correctly.

**Security requirement:** Tenant and authorization filters must be derived from trusted authenticated identity and server-side policy, not arbitrary user-provided metadata.

### 3.3 Approximate nearest-neighbor optimization

Exact nearest-neighbor search compares a query against every vector.

For N vectors of dimension d, a brute-force comparison generally costs:

```math
O(Nd)
```

Approximate nearest-neighbor (ANN) indexes trade some search accuracy for lower search latency.

Common approaches:

| Algorithm | Core idea                       | Typical use                        |
| --------- | ------------------------------- | ---------------------------------- |
| HNSW      | Hierarchical proximity graph    | High-quality low-latency retrieval |
| IVF       | Cluster vectors into partitions | Large vector collections           |
| IVF-PQ    | Partitioning plus compression   | Memory-constrained retrieval       |
| ScaNN     | Optimized vector search         | Large-scale dense retrieval        |
| Flat      | Exact distance calculation      | Small datasets and ground truth    |

Tune indexes using measured recall and latency, not default configurations alone.

### 3.4 HNSW optimization

HNSW parameters commonly include:

- `M`: graph connectivity.
- `efConstruction`: search breadth during index construction.
- `efSearch`: search breadth during querying.

General tendencies:

| Parameter      | Increasing it generally does                             |
| -------------- | -------------------------------------------------------- |
| M              | Increases graph connectivity and memory                  |
| efConstruction | Improves index construction quality at higher build cost |
| efSearch       | Improves recall at higher query cost                     |

Example conceptual configuration:

\`\`\`python
index_config = {
    "M": 16,
    "efConstruction": 200,
    "efSearch": 64
}
\`\`\`

The actual API and supported ranges depend on the vector database.

### 3.5 Query expansion

A single query may not express all relevant concepts.

Example:

Original query:

\`\`\`text
How does Redis handle expiration?
\`\`\`

Expanded queries:

\`\`\`text
Redis key expiration mechanism
Redis TTL implementation
Redis expiration cycle
Redis lazy and active expiration
\`\`\`

Retrieve across multiple formulations and merge candidates.

Important: Query expansion can increase recall but also introduce irrelevant results and additional latency.

### 3.6 Hybrid retrieval optimization

Combine dense retrieval with sparse retrieval.

```math
S(d,q)=
\alpha S_{dense}(d,q)+
\beta S_{sparse}(d,q)
```

Where:

- $`S_{dense}`$: semantic similarity.
- $`S_{sparse}`$: lexical relevance, such as BM25.
- $`\alpha,\beta`$: combination weights.

Example:

\`\`\`python
dense_results = dense_retriever.search(query, k=20)
sparse_results = bm25_retriever.search(query, k=20)

merged = reciprocal_rank_fusion(
    dense_results,
    sparse_results
)
\`\`\`

Reciprocal Rank Fusion:

```math
RRF(d)=
\sum_{r \in R}
\frac{1}{k_0+rank_r(d)}
```

RRF is useful when the component retrievers produce scores on incompatible scales.

### 3.7 Retrieval deduplication

Overlapping chunks may contain nearly identical information.

Deduplication strategies:

- Document ID deduplication.
- Chunk ID deduplication.
- Text hash deduplication.
- Similarity-based deduplication.
- Parent-document grouping.

Example:

\`\`\`python
def deduplicate(results):
    seen = set()
    unique = []

    for item in results:
        key = (
            item.metadata["document_id"],
            item.metadata["chunk_id"]
        )

        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique
\`\`\`

Avoid removing genuinely complementary chunks merely because they have similar text.

---

## 4. Embedding Optimization

Embedding quality influences semantic retrieval performance.

### 4.1 Embedding model selection

Consider:

- Retrieval benchmark performance.
- Embedding dimensionality.
- Maximum input length.
- Multilingual support.
- Domain-specific performance.
- Throughput.
- Inference cost.
- Licensing and deployment constraints.

A larger model is not automatically better for every corpus.

### 4.2 Embedding dimensionality

For N vectors with dimension d and b bytes per element:

```math
Memory=N\times d\times b
```

For one million vectors with 768 dimensions using float32:

```math
1,000,000\times768\times4
=3.072\text{ GB}
```

This excludes index structures, metadata, replicas, and database overhead.

Reducing dimensions can reduce storage and search cost, but may degrade retrieval quality.

Use model-supported dimension reduction or validated projection methods. Do not arbitrarily truncate embeddings without checking model compatibility.

### 4.3 Batch embedding

Embedding documents individually creates repeated request overhead.

Less efficient:

\`\`\`python
for document in documents:
    embedding = model.embed(document)
\`\`\`

More efficient:

\`\`\`python
BATCH_SIZE = 64

for start in range(0, len(documents), BATCH_SIZE):
    batch = documents[start:start + BATCH_SIZE]

    vectors = model.embed_documents(batch)

    vector_store.add_embeddings(
        texts=batch,
        embeddings=vectors
    )
\`\`\`

Choose batch size based on:

- Model input limits.
- GPU memory.
- Provider request limits.
- Network payload size.
- Throughput measurements.

### 4.4 Embedding caching

Repeated queries may require identical query embeddings.

Use a cache keyed by:

\`\`\`text
hash(
    normalized_query
    + embedding_model_version
    + embedding_configuration
)
\`\`\`

Example:

\`\`\`python
import hashlib

def embedding_cache_key(query, model_version):
    raw = f"{model_version}:{query.strip()}"
    return hashlib.sha256(raw.encode()).hexdigest()
\`\`\`

Cache invalidation is essential when changing models, dimensions, normalization, or preprocessing.

### 4.5 Embedding normalization

For cosine similarity:

```math
\operatorname{cos}(A,B)=\frac{A\cdot B}{\|A\|_2\|B\|_2}
```

For normalized vectors:

```math
\|A\|_2=\|B\|_2=1
```

Therefore:

```math
cos(A,B)=A\cdot B
```

Some databases support inner-product search on normalized vectors. Ensure query and document vectors use compatible normalization and distance semantics.

### 4.6 Domain adaptation

Generic embeddings may perform poorly on specialized terminology.

Potential approaches:

- Domain-specific embedding models.
- Fine-tuning on query-positive and query-negative document pairs.
- Hard-negative mining.
- Domain-specific evaluation datasets.
- Query/document instruction prefixes when required by the model.

Validate improvement on held-out queries. Fine-tuning can improve one domain while harming general retrieval.

---

## 5. Context Optimization

Retrieving relevant documents is insufficient if the final prompt contains too much irrelevant information.

Context optimization aims to preserve useful evidence while minimizing token consumption.

### 5.1 Context selection

A practical selection pipeline:

\`\`\`text
Retrieved Candidates
        |
        v
Metadata Filtering
        |
        v
Deduplication
        |
        v
Reranking
        |
        v
Relevance Threshold
        |
        v
Token Budget Selection
        |
        v
Final Context
\`\`\`

### 5.2 Context window budgeting

The model context window must accommodate:

- System instructions.
- User query.
- Retrieved documents.
- Conversation history.
- Tool outputs.
- Expected completion tokens.

```math
T_{input}+T_{output}\leq T_{window}
```

Example budget:

| Component            | Token budget |
| -------------------- | -----------: |
| System prompt        |          500 |
| User query           |          150 |
| Retrieved context    |        5,000 |
| Conversation history |        1,000 |
| Output reserve       |        1,500 |
| Total                |        8,150 |

This is an illustrative allocation, not a universal recommendation.

### 5.3 Context compression

Context compression removes redundant or irrelevant information.

Methods:

1. Extractive compression.
2. Abstractive summarization.
3. Sentence-level relevance filtering.
4. Token-aware truncation.
5. Parent-child retrieval.
6. Structured information extraction.

**Extractive compression** retains original evidence.

**Abstractive compression** rewrites evidence into shorter text, which may introduce omissions or distortions.

For high-stakes factual systems, preserve original source references and validate compressed claims against source passages.

### 5.4 Token-aware context selection

A useful optimization is to select chunks under a token budget.

Conceptually:

```math
\max \sum_i relevance_i x_i
```

Subject to:

```math
\sum_i tokens_i x_i \leq B
```

Where:

- $`x_i\in\{0,1\}`$.
- $`relevance_i`$ is the chunk relevance score.
- $`tokens_i`$ is its token count.
- $`B`$ is the context budget.

This resembles a knapsack optimization problem.

Simple greedy implementation:

\`\`\`python
def select_context(chunks, token_budget):
    ranked = sorted(
        chunks,
        key=lambda x: x["relevance"],
        reverse=True
    )

    selected = []
    used_tokens = 0

    for chunk in ranked:
        cost = chunk["token_count"]

        if used_tokens + cost <= token_budget:
            selected.append(chunk)
            used_tokens += cost

    return selected
\`\`\`

This greedy method is fast but does not guarantee the globally optimal selection. It also does not account for redundancy unless an additional diversity or deduplication step is applied.

### 5.5 Context diversity

Selecting five chunks from the same paragraph may be less useful than selecting complementary evidence.

Maximal Marginal Relevance (MMR):

```math
MMR=
\arg\max_
\left[
\lambda Sim(d,q)
----------------

(1-\lambda)\max_{s\in S}Sim(d,s)
\right]
```

Where:

- $`D`$: candidate documents.
- $`S`$: selected documents.
- $`q`$: query.
- $`\lambda`$: relevance-diversity balance.

MMR helps reduce redundant context.

### 5.6 Lost-in-the-middle consideration

Models may not use every portion of long contexts equally effectively.

Practical strategies:

- Put the most relevant evidence in prominent positions.
- Avoid unnecessarily long contexts.
- Group related evidence.
- Use clear document boundaries.
- Test evidence placement empirically with the target model.

Do not assume a single ordering works best for every model.

---

## 6. Reranking Optimization

Reranking improves candidate ordering after initial retrieval.

### 6.1 Two-stage retrieval

\`\`\`text
Query
  |
  v
Fast Retriever
  |
  v
Top 50 Candidates
  |
  v
Cross-Encoder Reranker
  |
  v
Top 5 Relevant Chunks
  |
  v
LLM
\`\`\`

The first stage prioritizes recall and speed. The second stage prioritizes precision.

### 6.2 Reranker trade-offs

| Reranker               | Strength                          | Limitation                      |
| ---------------------- | --------------------------------- | ------------------------------- |
| Cross-encoder          | Strong query-document interaction | Higher inference cost           |
| Bi-encoder             | Efficient independent embeddings  | Less precise pairwise ranking   |
| LLM reranker           | Flexible semantic reasoning       | Expensive and potentially slow  |
| Lightweight classifier | Low overhead                      | Requires suitable training data |

### 6.3 Optimize reranking candidate count

Reranking 1,000 candidates may be unnecessarily expensive.

Evaluate:

- Initial candidate recall.
- Reranker latency.
- Final Recall@K.
- Final NDCG@K.
- Total request cost.

Choose a candidate count that balances relevance and latency.

### 6.4 Cascaded reranking

For larger workloads:

\`\`\`text
ANN Retrieval
    |
    v
Lightweight Filtering
    |
    v
Bi-encoder Ranking
    |
    v
Cross-encoder Reranking
    |
    v
Final Context
\`\`\`

A cascade uses inexpensive operations to eliminate weak candidates before expensive ranking.

---

## 7. Caching Strategies

Caching can substantially reduce repeated computation.

### 7.1 RAG caching layers

| Cache            | Cached object          | Benefit                    |
| ---------------- | ---------------------- | -------------------------- |
| Query cache      | Query response         | Avoid repeated generation  |
| Embedding cache  | Query vector           | Avoid repeated embedding   |
| Retrieval cache  | Candidate document IDs | Avoid repeated search      |
| Reranking cache  | Ranked candidate list  | Avoid repeated ranking     |
| Context cache    | Assembled context      | Avoid repeated processing  |
| LLM prefix cache | Shared prompt prefix   | Reduce prefill computation |
| Document cache   | Parsed document        | Avoid repeated parsing     |

### 7.2 Cache-aside pattern

\`\`\`text
Request
  |
  v
Check Cache
  |
  +---- Hit ----> Return Cached Result
  |
  +---- Miss
          |
          v
      Compute Result
          |
          v
      Store in Cache
          |
          v
        Return
\`\`\`

Example:

\`\`\`python
async def get_answer(query, cache, rag):
    key = f"rag:answer:{hash_query(query)}"

    cached = await cache.get(key)

    if cached is not None:
        return cached

    answer = await rag.answer(query)

    await cache.set(
        key,
        answer,
        ex=300
    )

    return answer
\`\`\`

Production systems should use a stable cryptographic hash rather than Python's process-dependent `hash()` for persistent cache keys.

### 7.3 Cache invalidation

Cached answers may become stale when:

- Documents are updated.
- Documents are deleted.
- Permissions change.
- Embedding models change.
- Retrieval configuration changes.
- Prompts change.
- LLM versions change.

Include relevant version information in cache keys.

Example:

\`\`\`text
tenant_id

+ normalized_query
+ corpus_version
+ embedding_version
+ prompt_version
+ model_version
+ authorization_scope
  \`\`\`

### 7.4 Semantic caching

Exact-match caching misses paraphrased queries.

Semantic caching:

1. Embed the incoming query.
2. Search previously cached query embeddings.
3. Find a sufficiently similar query.
4. Check tenant, authorization, and corpus version.
5. Reuse the answer only if the reuse policy permits it.

A semantic similarity threshold alone is insufficient to establish answer equivalence.

For example:

- "How do I reset my password?"
- "How do I reset another employee's password?"

These queries may be semantically similar but have different authorization implications.

### 7.5 Cache stampede prevention

A cache stampede occurs when many requests simultaneously miss the same key and trigger duplicate expensive work.

Solutions:

- Distributed locks.
- Request coalescing.
- Single-flight execution.
- Stale-while-revalidate.
- Randomized TTL expiration.

Use bounded lock durations and ensure lock failure does not permanently block requests.

---

## 8. Latency Optimization

### 8.1 Parallelize independent tasks

Suppose a request requires:

- Query classification.
- Conversation metadata lookup.
- User preference lookup.

If independent, these can execute concurrently.

\`\`\`python
import asyncio

async def prepare_request(query):
    classification, metadata, preferences = (
        await asyncio.gather(
            classify_query(query),
            get_metadata(),
            get_preferences()
        )
    )

    return classification, metadata, preferences
\`\`\`

Use concurrency limits and timeouts. Unbounded parallelism can overload dependencies.

### 8.2 Reduce sequential network calls

Avoid:

\`\`\`text
Application
  -> Embedding API
  -> Vector DB
  -> Reranker API
  -> LLM API
  -> Validation API
\`\`\`

where each stage introduces unnecessary round trips.

Improvements:

- Deploy services in nearby regions.
- Reuse HTTP connections.
- Batch operations.
- Avoid unnecessary model calls.
- Run independent operations concurrently.
- Use local models when operationally justified.

### 8.3 Streaming generation

Streaming returns generated tokens incrementally.

Without streaming:

\`\`\`text
Request -> Wait -> Complete Answer
\`\`\`

With streaming:

\`\`\`text
Request
   |
   v
First Token
   |
   v
Token Stream
   |
   v
Complete Answer
\`\`\`

Streaming reduces perceived waiting time but does not necessarily reduce total generation time.

### 8.4 Timeouts

Every remote dependency should have an explicit timeout.

Example:

\`\`\`python
import asyncio

async def retrieve_with_timeout(query):
    try:
        return await asyncio.wait_for(
            retriever.search(query),
            timeout=2.0
        )
    except asyncio.TimeoutError:
        return []
\`\`\`

Returning an empty list is only safe if the caller can distinguish a retrieval failure from a genuine no-results outcome. Production systems should preserve failure metadata.

### 8.5 Latency percentiles

Do not measure only average latency.

| Metric | Meaning                                   |
| ------ | ----------------------------------------- |
| p50    | Median request latency                    |
| p90    | 90% of requests complete within this time |
| p95    | 95% complete within this time             |
| p99    | 99% complete within this time             |

Tail latency matters in production because a small number of slow requests can damage user experience and downstream resource utilization.

---

## 9. Throughput Optimization

Throughput is the number of requests processed per unit of time.

```math
Throughput=
\frac{CompletedRequests}{Time}
```

### 9.1 Batching

Batch operations when the dependency supports them.

Examples:

- Embedding batches.
- Database writes.
- Reranking batches.
- Document ingestion batches.

Batching improves efficiency but can increase individual request waiting time. Use maximum batch size and maximum batch wait time.

### 9.2 Asynchronous ingestion

Do not make a user-facing upload request wait for every indexing stage.

Recommended architecture:

\`\`\`text
Upload API
    |
    v
Validate File
    |
    v
Store Original
    |
    v
Publish Ingestion Job
    |
    v
Return Job ID
    |
    v
Background Workers
    |
    +--> Parse
    +--> Process
    +--> Chunk
    +--> Embed
    +--> Index
    |
    v
Update Job Status
\`\`\`

### 9.3 Worker scaling

Scale workers based on workload indicators:

- Queue depth.
- Queue age.
- Processing latency.
- CPU usage.
- GPU utilization.
- Memory pressure.
- Error rate.

Avoid scaling only by CPU when the workload is dominated by external API limits or GPU memory.

### 9.4 Backpressure

Backpressure prevents producers from overwhelming downstream consumers.

Examples:

- Bounded queues.
- Request admission control.
- Worker concurrency limits.
- Rate limits.
- Queue-based load leveling.

---

## 10. Cost Optimization

### 10.1 Cost components

```math
C_{total} =
C_{embedding}+
C_{vectorDB}+
C_{reranking}+
C_{LLM}+
C_{storage}+
C_{network}+
C_{compute}
```

### 10.2 Token cost

For a request:

```math
C_{LLM}=
\frac{T_{input}}{10^6}P_{input}
+
\frac{T_{output}}{10^6}P_{output}
```

Where:

- $`T_{input}`$: input tokens.
- $`T_{output}`$: output tokens.
- $`P_{input}`$: input price per million tokens.
- $`P_{output}`$: output price per million tokens.

Use actual provider pricing when estimating production expenditure.

### 10.3 Model routing

Use different models for different task complexity.

| Task                  | Potential model class         |
| --------------------- | ----------------------------- |
| Query classification  | Small model                   |
| Query rewriting       | Small or medium model         |
| Reranking             | Dedicated reranker            |
| Simple factual answer | Efficient generation model    |
| Complex synthesis     | More capable generation model |
| Final validation      | Lightweight evaluator         |

Model routing should be evaluated for correctness, not just cost.

### 10.4 Reduce unnecessary LLM calls

Potential optimizations:

- Deterministic query preprocessing.
- Rule-based classification for simple cases.
- Cached responses.
- Dedicated rerankers.
- Structured database lookups.
- Smaller models for simple tasks.
- Avoid repeated summarization of unchanged content.

### 10.5 Cost per successful answer

Cost per request alone can be misleading.

```math
CostPerSuccessfulAnswer=
\frac{TotalSystemCost}
{NumberOfCorrectAnswers}
```

A cheaper system with poor accuracy may have a higher effective cost.

---

## 11. Ingestion Optimization

### 11.1 Incremental indexing

Avoid reprocessing an entire corpus after every update.

Track:

- Document ID.
- Document version.
- Content hash.
- Processing version.
- Embedding version.
- Index status.

Only process documents whose relevant content or processing configuration changed.

### 11.2 Content-hash deduplication

\`\`\`python
import hashlib

def content_hash(content):
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()
\`\`\`

Use the hash to detect identical content. Keep document identity and access-control metadata separate; identical content does not imply identical authorization.

### 11.3 Parallel document processing

\`\`\`python
import asyncio

async def process_batch(files, concurrency=8):
    semaphore = asyncio.Semaphore(concurrency)

    async def process_one(file):
        async with semaphore:
            return await process_document(file)

    return await asyncio.gather(
        *(process_one(file) for file in files),
        return_exceptions=True
    )
\`\`\`

Production considerations:

- Limit concurrent file descriptors.
- Enforce file-size limits.
- Isolate malformed documents.
- Use retry policies for transient failures.
- Track per-document processing status.
- Make indexing idempotent.

### 11.4 Reuse existing embeddings

When a document's text and embedding configuration have not changed, avoid recomputing its vectors.

A safe reuse key includes:

\`\`\`text
content_hash

+ chunking_version
+ embedding_model_version
+ embedding_configuration
  \`\`\`

---

## 12. Production Optimization Architecture

\`\`\`text
                    CLIENT
                       |
                       v
                  API GATEWAY
                       |
             Authentication / Limits
                       |
                       v
                QUERY ORCHESTRATOR
                       |
            +----------+----------+
            |          |          |
            v          v          v
        Query       Cache      Metadata
      Processing    Lookup      Lookup
            |          |          |
            +----------+----------+
                       |
                       v
                QUERY EMBEDDING
                       |
                       v
                 HYBRID SEARCH
                 /
                v            v
          Vector DB       BM25 Index
                \            /
                 \          /
                       |
                       v
                   RERANKER
                       |
                       v
               CONTEXT SELECTOR
                       |
                       v
                 PROMPT BUILDER
                       |
                       v
                   LLM SERVICE
                       |
                       v
                OUTPUT VALIDATOR
                       |
                       v
                 STREAM RESPONSE

         Metrics / Traces / Logs / Evaluation
                across all services
\`\`\`

### 12.1 Observability

Capture:

- Request ID.
- Tenant ID or safe pseudonymous identifier.
- Query classification.
- Embedding duration.
- Retrieval duration.
- Candidate count.
- Reranking duration.
- Context token count.
- Model identifier.
- First-token latency.
- Total generation duration.
- Input and output tokens.
- Cache hit/miss.
- Error category.
- Evaluation outcome.

Avoid logging raw confidential prompts and retrieved documents unless a documented privacy and retention policy explicitly permits it.

### 12.2 Example request trace

| Stage                | Duration |
| -------------------- | -------: |
| Authentication       |     8 ms |
| Query preprocessing  |    12 ms |
| Embedding            |    45 ms |
| Hybrid retrieval     |    70 ms |
| Reranking            |    85 ms |
| Context construction |    10 ms |
| LLM first token      |   450 ms |
| Generation remainder |   900 ms |

These values are illustrative. Measure actual service latency.

### 12.3 SLO examples

| SLI                       | Example target    |
| ------------------------- | ----------------- |
| API availability          | 99.9%             |
| Retrieval p95             | Below 250 ms      |
| First-token latency p95   | Below 1.5 seconds |
| Total response p95        | Below 5 seconds   |
| Successful ingestion jobs | Above 99%         |

Targets must be selected based on product requirements and actual workload.

---

## 13. Optimization Techniques Comparison

| Technique            | Main benefit              | Trade-off                      |
| -------------------- | ------------------------- | ------------------------------ |
| ANN indexing         | Faster retrieval          | Approximation error            |
| Hybrid search        | Better candidate coverage | More retrieval work            |
| Reranking            | Better ordering           | Extra latency                  |
| Context compression  | Lower token usage         | Potential information loss     |
| Embedding cache      | Lower embedding latency   | Cache invalidation             |
| Semantic cache       | Reuse similar requests    | False cache matches            |
| Batch processing     | Higher throughput         | Waiting time                   |
| Model routing        | Lower inference cost      | Routing complexity             |
| Streaming            | Better perceived latency  | More complex response handling |
| Incremental indexing | Faster ingestion          | Version management             |
| Quantization         | Lower model memory        | Possible quality degradation   |
| Metadata filtering   | Smaller search space      | Filter/index complexity        |

---

## 14. Python: End-to-End Optimization-Oriented RAG Skeleton

The following is an illustrative architecture. Retriever, reranker, generator, and cache are interfaces that must be implemented using the selected providers.

\`\`\`python
from dataclasses import dataclass
from typing import Any
import asyncio
import time

@dataclass
class RAGConfig:
    retrieval_k: int = 20
    final_k: int = 5
    context_token_budget: int = 5000
    retrieval_timeout: float = 2.0
    generation_timeout: float = 30.0

class OptimizedRAG:

    def __init__(
        self,
        retriever,
        reranker,
        generator,
        cache,
        config=None
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.cache = cache
        self.config = config or RAGConfig()

    async def answer(self, query, tenant_id):
        started = time.perf_counter()

        cache_key = self.make_cache_key(
            query,
            tenant_id
        )

        cached = await self.cache.get(cache_key)

        if cached is not None:
            return {
                "answer": cached,
                "cache_hit": True
            }

        candidates = await asyncio.wait_for(
            self.retriever.search(
                query=query,
                tenant_id=tenant_id,
                k=self.config.retrieval_k
            ),
            timeout=self.config.retrieval_timeout
        )

        candidates = self.deduplicate(candidates)

        ranked = await self.reranker.rank(
            query,
            candidates
        )

        selected = ranked[:self.config.final_k]

        context = self.build_context(
            selected,
            self.config.context_token_budget
        )

        answer = await asyncio.wait_for(
            self.generator.generate(
                query=query,
                context=context
            ),
            timeout=self.config.generation_timeout
        )

        await self.cache.set(
            cache_key,
            answer,
            ttl=300
        )

        return {
            "answer": answer,
            "cache_hit": False,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "latency_ms": round(
                (time.perf_counter() - started) * 1000,
                2
            )
        }

    def make_cache_key(self, query, tenant_id):
        # Production implementation should use a stable
        # cryptographic hash and include relevant versions.
        return (
            f"rag:{tenant_id}:"
            f"{query.strip().lower()}"
        )

    def deduplicate(self, candidates):
        seen = set()
        output = []

        for candidate in candidates:
            key = candidate["chunk_id"]

            if key not in seen:
                seen.add(key)
                output.append(candidate)

        return output

    def build_context(self, chunks, token_budget):
        selected = []
        used = 0

        for chunk in chunks:
            tokens = chunk["token_count"]

            if used + tokens <= token_budget:
                selected.append(chunk)
                used += tokens

        return selected
\`\`\`

Production additions required:

- Authorization enforcement.
- Stable, versioned cache keys.
- Tokenizer-based token counting.
- Structured errors and timeout handling.
- Retrieval and generation telemetry.
- Cancellation propagation.
- Rate limiting.
- Cache isolation.
- Output validation.
- Evaluation and regression tests.

---

## 15. Benchmarking and Experimentation

### 15.1 Benchmark methodology

1. Establish a representative evaluation dataset.
2. Record baseline retrieval and generation metrics.
3. Fix model and corpus versions.
4. Change one major variable at a time.
5. Run the same workload.
6. Compare quality, latency, and cost.
7. Repeat tests to account for variability.
8. Keep a record of configuration and results.

### 15.2 Experiment matrix

| Experiment | Variable        | Quality metrics       | Performance metrics |
| ---------- | --------------- | --------------------- | ------------------- |
| E1         | Top-K           | Recall@K, NDCG        | Retrieval latency   |
| E2         | Embedding model | Recall, MRR           | Embedding cost      |
| E3         | HNSW efSearch   | Recall                | p95 latency         |
| E4         | Reranker        | NDCG, correctness     | Reranking latency   |
| E5         | Context budget  | Faithfulness          | Input tokens        |
| E6         | Cache           | Answer correctness    | Cache hit rate      |
| E7         | Model routing   | Answer quality        | Cost/request        |
| E8         | Batch size      | Ingestion correctness | Documents/sec       |

### 15.3 Pareto optimization

A configuration is Pareto-optimal when no objective can be improved without worsening at least one other objective.

Typical objectives:

- Maximize retrieval quality.
- Maximize answer quality.
- Minimize latency.
- Minimize cost.

There may not be a single best configuration. Select based on the product's quality, speed, and budget requirements.

---

## 16. Common Optimization Mistakes

| Mistake                              | Why it is harmful                          | Better approach                    |
| ------------------------------------ | ------------------------------------------ | ---------------------------------- |
| Increasing K indefinitely            | Adds noise and cost                        | Measure recall and context quality |
| Choosing the largest model           | Higher cost without guaranteed improvement | Benchmark models                   |
| Compressing all context aggressively | May remove evidence                        | Evaluate compression quality       |
| Caching without versioning           | Returns stale answers                      | Version cache keys                 |
| Ignoring p99 latency                 | Hides slow requests                        | Monitor tail latency               |
| Increasing worker count blindly      | Overloads dependencies                     | Apply backpressure                 |
| Using ANN without recall tests       | May miss relevant evidence                 | Compare with exact search          |
| Treating similarity as confidence    | Scores are not calibrated probabilities    | Calibrate separately               |
| Logging all prompts                  | Privacy and security risk                  | Apply data minimization            |
| Optimizing latency alone             | May reduce answer correctness              | Use multi-objective evaluation     |

---

## 17. Advanced Interview Questions

### Q1. What are the most important RAG optimization dimensions?

Retrieval quality, generation quality, latency, throughput, cost, reliability, and scalability. These dimensions should be measured together because improving one can degrade another.

### Q2. Why can increasing top-K reduce answer quality?

More retrieved documents may introduce irrelevant or contradictory context. The generator can attend to distractors, increasing token cost and potentially reducing answer faithfulness.

### Q3. How does ANN improve retrieval performance?

ANN algorithms avoid exhaustive comparison against every vector. They use structures such as proximity graphs or clustering to search a smaller candidate space, trading exactness for speed.

### Q4. What is the difference between retrieval caching and semantic caching?

Retrieval caching stores retrieval results for a specific cache key. Semantic caching attempts to reuse results for sufficiently similar queries. Semantic caching requires stronger correctness, authorization, and invalidation checks.

### Q5. How would you optimize a RAG system with high p95 latency?

Break latency down by stage, identify the dominant component, then apply targeted optimizations such as batching, caching, ANN tuning, candidate reduction, parallelization, streaming, or model routing. Re-evaluate quality after each change.

### Q6. How do you reduce RAG token costs?

Use relevant context selection, deduplication, compression, prompt optimization, caching, smaller models for suitable tasks, and output-length controls. Measure cost per correct answer.

### Q7. What is the role of MMR?

MMR balances query relevance against similarity to already selected documents, reducing redundant evidence in the final context.

### Q8. Why is context compression risky?

Compression may omit qualifications, numerical values, exceptions, or source relationships. Preserve provenance and compare generated answers against original source evidence.

### Q9. How can ingestion throughput be improved?

Use asynchronous workflows, batch embeddings, bounded concurrency, incremental indexing, content-hash deduplication, and queue-based worker scaling.

### Q10. Why should cache keys include model and corpus versions?

Because the same query may produce different results after document updates, model changes, prompt changes, or retrieval configuration changes. Versioned keys reduce stale-result reuse.

### Q11. What is the difference between TTFT and total latency?

Time to First Token measures the delay until generation begins producing output. Total latency measures the complete response duration. Streaming can improve TTFT without necessarily reducing total latency.

### Q12. How do you decide whether to use a reranker?

Compare the improvement in ranking quality and downstream answer correctness against added latency and cost. Use a reranker when the quality gain justifies its operational expense.

---

## 18. Practical Assignments

### Assignment 1: Retrieval benchmark

- Build an evaluation dataset with at least 100 queries.
- Compare top-K values of 5, 10, 20, and 50.
- Measure Recall@K and NDCG@K.
- Record p50 and p95 retrieval latency.
- Select a suitable configuration.

### Assignment 2: Embedding optimization

- Compare two embedding models.
- Measure vector dimensions and memory.
- Compare Recall@10 and MRR.
- Measure embedding throughput.
- Document the quality-cost trade-off.

### Assignment 3: Context compression

- Retrieve 10 chunks per query.
- Apply deduplication and reranking.
- Compare original context with compressed context.
- Measure token reduction.
- Evaluate answer correctness and faithfulness.

### Assignment 4: Redis caching

- Cache query embeddings.
- Cache retrieval results.
- Add version-aware invalidation.
- Measure cache hit rate.
- Test document updates and deletion.

### Assignment 5: Production performance test

- Generate concurrent query workloads.
- Measure throughput.
- Measure p50, p95, and p99.
- Identify the dominant latency stage.
- Implement one optimization.
- Repeat the benchmark and compare results.

---

## 19. Optimization Checklist

### Retrieval

- [ ] Top-K benchmarked.
- [ ] ANN index tuned.
- [ ] Metadata filters validated.
- [ ] Hybrid retrieval evaluated.
- [ ] Candidate deduplication implemented.
- [ ] Reranker evaluated.

### Embeddings

- [ ] Model benchmarked.
- [ ] Dimensions evaluated.
- [ ] Batch processing implemented.
- [ ] Embedding cache versioned.
- [ ] Normalization verified.

### Context

- [ ] Token budget enforced.
- [ ] Irrelevant chunks removed.
- [ ] Redundant context removed.
- [ ] Source provenance preserved.
- [ ] Compression quality tested.

### Infrastructure

- [ ] Request timeouts configured.
- [ ] Bounded concurrency implemented.
- [ ] Backpressure configured.
- [ ] Caching strategy documented.
- [ ] Incremental ingestion enabled.
- [ ] Failure handling implemented.

### Observability

- [ ] p50, p95, and p99 monitored.
- [ ] Stage-level latency recorded.
- [ ] Token usage tracked.
- [ ] Cost per request measured.
- [ ] Retrieval quality monitored.
- [ ] Regression tests automated.

---

## 20. Key Takeaways

1. Optimize the complete RAG pipeline, not only the LLM.
2. Retrieval recall and final context precision must be balanced.
3. ANN improves search efficiency but requires recall benchmarking.
4. Embedding model selection should be domain- and workload-specific.
5. Context compression can reduce cost but must preserve evidence.
6. Reranking improves candidate ordering at an additional latency cost.
7. Caching requires careful versioning and authorization isolation.
8. Asynchronous ingestion and bounded concurrency improve throughput.
9. Streaming improves perceived responsiveness, not necessarily total execution time.
10. Production optimization requires quality, latency, cost, and reliability measurements together.

## 21. References

### Research papers

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)
- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction](https://arxiv.org/abs/2004.12832)
- [Approximate Nearest Neighbor Search](https://arxiv.org/abs/1603.09320)
- [The Faiss Library](https://arxiv.org/abs/2401.08281)

### Engineering documentation

- [FAISS Documentation](https://faiss.ai/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Milvus Documentation](https://milvus.io/docs)
- [Redis Documentation](https://redis.io/docs/latest/)
- [Hugging Face Sentence Transformers](https://sbert.net/)
- [OpenTelemetry Documentation](https://opentelemetry.io/docs/)

---

**Next chapter:** `docs/25-rag-security.md` — RAG threat models, authentication, authorization, tenant isolation, document-level access control, data leakage, secure retrieval, and defense-in-depth.
