# 07. Vector Databases for RAG

> **Prerequisites:** [Embeddings](06-embedding-models.md)  
> **Next:** [Similarity Search](08-similarity-search.md)

## Learning objectives

By the end of this chapter, you should be able to explain how a vector database stores and searches embeddings, choose an index and distance metric, design metadata filters and namespaces, reason about recall/latency/memory trade-offs, and operate a vector index safely in a production RAG system.

## 1. Why a vector database?

An embedding model maps an object (usually text or an image) to a dense vector. A vector database stores vectors together with identifiers and metadata, then finds vectors near a query vector.

A RAG record commonly contains:

- `id`: stable chunk identifier;
- `vector`: embedding of the chunk;
- `text` or an external document reference;
- `metadata`: tenant, document ID, page, section, source, timestamps, ACL labels, language, and version.

A vector database is not automatically a complete document database, search engine, authorization system, or source of truth. Keep canonical documents in durable object/database storage when appropriate; treat the index as a derived, rebuildable retrieval structure.

## 2. Core data model

A useful logical schema:

```json
{
  "id": "tenant-7:doc-42:chunk-003:v2",
  "vector": [0.12, -0.08, 0.31],
  "text": "The retained passage...",
  "metadata": {
    "tenant_id": "tenant-7",
    "document_id": "doc-42",
    "chunk_index": 3,
    "document_version": 2,
    "source": "policy.pdf",
    "page": 8,
    "access_groups": ["hr"],
    "created_at": "2026-01-01T00:00:00Z"
  }
}
```

The vector dimension must match the embedding model and configured collection/index dimension. A model migration that changes dimensions generally requires a new collection or a controlled reindex.

## 3. Database families and deployment models

| Family | Typical strengths | Trade-offs / considerations |
|---|---|---|
| Purpose-built vector DB | ANN search, metadata filtering, vector lifecycle APIs | Additional infrastructure and operational model |
| Relational DB with vector extension | Transactions, joins, SQL, familiar operations | ANN and filtering performance depend on extension, version, schema, and workload |
| Search engine with vector support | Text search + vector search + filters | More complex relevance tuning and resource planning |
| Embedded/local vector index | Simple development, local experiments | Process-local durability, concurrency, and scale limitations vary |

Examples include pgvector, Qdrant, Milvus, Weaviate, Pinecone, Elasticsearch/OpenSearch vector search, and FAISS. These products are not interchangeable: validate the exact feature set, consistency model, filtering semantics, backup story, and pricing for the version you deploy.

## 4. Similarity metrics

The common metrics are:

**Cosine similarity**

```math
\mathrm{cos}(q,x)=\frac{q\cdot x}{\|q\|_2\|x\|_2}
```

It measures angular similarity. It is often used when vector magnitude should not dominate.

**Dot product**

```math
q\cdot x=\sum_{i=1}^{d}q_i x_i
```

Magnitude affects the score unless vectors are normalized.

**Euclidean distance**

```math
d_2(q,x)=\sqrt{\sum_{i=1}^{d}(q_i-x_i)^2}
```

Lower distance means closer vectors.

For L2-normalized vectors, cosine similarity and dot product induce the same ranking. Do not assume every database returns the same score direction or range: some return distance (lower is better), others similarity (higher is better). Verify score semantics before applying thresholds or fusing results.

## 5. Exact search versus approximate nearest neighbours

Exact k-nearest-neighbour search compares the query against every vector. Its work grows roughly with corpus size and vector dimension:

```math
O(Nd)
```

where (N) is the number of vectors and (d) is the dimension.

Approximate nearest-neighbour (ANN) indexes trade a controlled amount of recall for lower query latency and/or memory. ANN is a family of algorithms, not one index.

### 5.1 HNSW

Hierarchical Navigable Small World graphs navigate a multi-layer proximity graph.

Important controls (names vary by implementation):

- **M:** approximate maximum graph connections per node; larger values often improve connectivity/recall at memory and build-cost expense.
- **efConstruction:** candidate-list size during index construction; higher values can improve graph quality but increase build time.
- **efSearch:** search candidate-list size; higher values often improve recall while increasing latency.

Tune these against a representative benchmark. Do not copy one vendor's parameter values into another implementation and assume identical behaviour.

### 5.2 IVF / inverted-file indexes

IVF clusters vectors into coarse partitions. Search first selects likely clusters, then scans vectors within them.

- number of centroids / lists controls partition granularity;
- probes at query time control how many partitions are visited;
- more probes generally improve recall at additional latency.

IVF often requires training on representative vectors. Distribution drift can reduce quality.

### 5.3 Product quantization (PQ)

PQ compresses vectors by splitting dimensions into subvectors and quantizing each subvector. It reduces memory and can accelerate distance estimation, with an approximation error trade-off. Some systems combine IVF and PQ.

### 5.4 Flat / brute-force indexes

A flat index performs exact comparisons and is an important baseline. For small corpora, high recall requirements, or evaluation ground truth, exact search may be preferable.

## 6. Metadata filtering and hybrid constraints

A production retrieval query is often not simply “nearest vectors globally.” It may require:

- tenant isolation;
- user/group authorization;
- document status = active;
- language or content-type constraints;
- date/version ranges;
- product/category constraints.

Filtering can happen before ANN, during traversal, or after candidate retrieval depending on the engine. These approaches have different recall and performance behaviour. A highly selective filter can leave too few candidates or interact poorly with an ANN graph. Benchmark the exact filter patterns used in production.

**Security invariant:** authorization filters must be enforced server-side and cannot be supplied or overridden by an untrusted client or generated query. Apply access control before exposing retrieved text to the LLM. See [RAG Security](25-rag-security.md) and [Privacy-Preserving RAG](33-privacy-preserving-rag.md).

## 7. Collections, namespaces, partitions, and tenants

These terms are product-specific. Conceptually:

- **Collection/index:** logical group with a vector schema and index configuration.
- **Namespace/partition:** subdivision used for isolation, organization, or routing.
- **Tenant:** security and data-ownership boundary.

Do not rely on a namespace name alone as an authorization mechanism. Enforce identity and access policy in the application, and test cross-tenant negative cases.

## 8. Upserts, deletes, and document versioning

Ingestion should be idempotent. Use deterministic IDs or a stable mapping so retries do not create duplicate chunks.

A safe update strategy:

1. Parse and normalize the new document version.
2. Generate chunk IDs and embeddings.
3. Write the new version into a staging namespace or mark it pending.
4. Validate expected chunk count and metadata.
5. Atomically switch the active version where the database supports it, or use a carefully designed application-level pointer.
6. Retire the previous version after the new one is queryable.
7. Handle tombstones/deletes and ensure stale vectors are not retrievable.

A document-level version field helps trace citations and diagnose stale answers. Re-embedding with a new model should not silently mix incompatible vector spaces in one index.

## 9. Capacity and cost planning

Approximate raw float32 vector storage:

```math
\text{bytes} \approx N\times d\times 4
```

For example, one million 1,536-dimensional float32 vectors require about 6.14 GB for vector values alone (before IDs, metadata, replicas, graph/index overhead, WAL, and backups). Float16 or quantized representations change the estimate but may affect accuracy.

Also budget for:

- index build and rebuild headroom;
- replication and availability zones;
- metadata and payload storage;
- backups and snapshots;
- ingestion bursts and compaction;
- hot working set and cache;
- network transfer and managed-service request costs.

## 10. Query path and RAG integration

A robust retrieval path usually looks like:

1. Authenticate the caller.
2. Derive tenant and authorization constraints from trusted identity.
3. Normalize/rewrite the query if required.
4. Embed the query with the matching embedding model.
5. Run ANN/vector search with mandatory filters.
6. Optionally combine lexical retrieval.
7. Deduplicate and rerank candidates.
8. Fetch canonical text and verify document version/access.
9. Build bounded context and retain source metadata.
10. Generate a grounded answer with citations.

The vector database returns candidates; it does not decide whether the answer is supported. Retrieval and generation quality must be evaluated separately.

## 11. Operational reliability

Monitor at least:

- query p50/p95/p99 latency;
- QPS, concurrency, timeout and error rates;
- recall@k against an exact-search or judged baseline;
- empty-result rate and filter selectivity;
- index size, memory, CPU, disk and cache hit rate;
- ingestion lag, failed upserts, retry count and delete lag;
- index build/compaction duration;
- tenant-level usage and noisy-neighbour behaviour.

Plan for connection pooling, bounded concurrency, request deadlines, retries with jitter only for transient failures, circuit breakers, and a fallback strategy. Avoid retry storms. A fallback to lexical search or a previous healthy index should be explicit and observable.

## 12. Backup, recovery, and reindexing

Define RPO and RTO. Test restore, not merely snapshot creation. Because indexes are derived from source documents and embedding configuration, document a reproducible rebuild path:

- source corpus snapshot/version;
- parser and chunker versions;
- embedding model name and revision;
- vector dimension and normalization;
- metadata schema;
- index algorithm and parameters;
- filtering/ACL policy version.

A rebuild can be expensive; keep capacity and rollout plans for blue-green index migration.

## 13. Choosing a vector store: decision checklist

| Requirement | Questions to test |
|---|---|
| Recall and latency | Does ANN meet target p95 and recall@k on representative queries? |
| Filtering | Are selective filters efficient and semantically correct? |
| Isolation | Can tenant and ACL constraints be enforced without leakage? |
| Consistency | When are writes, deletes, and updates visible to reads? |
| Scale | What are practical limits for vectors, dimensions, QPS, and payload size? |
| Operations | How do backup, restore, upgrades, compaction, and reindexing work? |
| Portability | Can data and metadata be exported in a usable format? |
| Economics | What is the total cost at expected load, including replicas and storage? |

## 14. Common mistakes

- Choosing a database from a benchmark that does not match your filters or query distribution.
- Treating similarity score as a calibrated probability of relevance.
- Forgetting that score direction differs across APIs.
- Mixing embeddings from different models or dimensions.
- Storing no source/version metadata, making citations impossible to audit.
- Applying authorization only after the LLM has seen retrieved content.
- Assuming ANN always beats exact search for small datasets.
- Ignoring deletes, stale versions, and ingestion idempotency.
- Increasing HNSW/IVF search parameters without measuring p95 latency and memory.
- Treating the vector index as the only durable copy of source documents.

## 15. Practical lab

Build a small benchmark with at least 10,000 chunks:

1. Store chunk IDs, text, embeddings, document IDs, and tenant/ACL metadata.
2. Implement exact cosine search as a baseline.
3. Build an ANN index and compare recall@5, recall@10, p50, and p95.
4. Repeat with no filter, tenant filter, and a highly selective ACL filter.
5. Change HNSW search breadth or IVF probes and plot recall versus latency.
6. Update one document and verify that old chunks cannot leak into results.
7. Attempt cross-tenant retrieval and assert zero unauthorized results.
8. Rebuild the index from source records and compare result consistency.

## 16. Interview questions

1. What is the difference between a vector database and an embedding model?
2. Why does ANN sacrifice exactness, and how do you measure the trade-off?
3. Explain HNSW's M, efConstruction, and efSearch.
4. Compare HNSW, IVF, PQ, and flat search.
5. When do cosine similarity and dot product produce the same ranking?
6. Why can metadata filters reduce ANN recall?
7. How would you update a document without serving a partially indexed version?
8. How do you isolate tenants in a shared vector index?
9. How would you estimate memory for 50 million 768-dimensional vectors?
10. What is your rollback plan when a new embedding model degrades retrieval?

## 17. Key takeaways

- A vector DB stores and retrieves vector records; the embedding model creates the vectors.
- Exact search is the baseline; ANN is a measured latency/recall trade-off.
- Index parameters, metadata filters, and score semantics are engine-specific.
- Versioning, idempotency, authorization, observability, and rebuildability are production requirements.
- Evaluate retrieval with real queries and judged relevance—not only synthetic nearest-neighbour demos.

**Next:** [08. Similarity Search](08-similarity-search.md) explains the mathematics and ranking behaviour behind vector retrieval.
