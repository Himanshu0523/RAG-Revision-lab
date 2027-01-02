
# 36. Advanced RAG System Design

## 1. Introduction

Advanced RAG System Design focuses on designing, implementing, scaling, securing, and operating Retrieval-Augmented Generation systems under real-world production constraints.

A production RAG system is not simply:

```text
User Question → Vector Search → LLM → Answer
```

It is a distributed application involving:

- Document ingestion.
- Data extraction and processing.
- Chunking and metadata enrichment.
- Embedding generation.
- Vector and keyword indexing.
- Distributed retrieval.
- Reranking.
- Context construction.
- LLM inference.
- Citation verification.
- Authentication and authorization.
- Caching.
- Observability.
- Reliability and recovery.
- Cost management.

The engineering challenge is to balance five competing objectives:

1. Answer quality.
2. Latency.
3. Throughput.
4. Cost.
5. Security and reliability.

A system that produces excellent answers but takes 30 seconds per request may be unsuitable for interactive use. A system that responds in 200 milliseconds but retrieves unauthorized or irrelevant documents is also unacceptable.

The objective is to build a system that satisfies explicit quality, performance, security, and operational requirements.

---

## 2. System Design Requirements

Before designing architecture, define functional and non-functional requirements.

### 2.1 Functional requirements

| Requirement        | Description                                                   |
| ------------------ | ------------------------------------------------------------- |
| Document ingestion | Upload and process documents                                  |
| Multiple formats   | Support PDF, DOCX, HTML, TXT, CSV, and other approved formats |
| Text extraction    | Extract structured and unstructured content                   |
| Chunking           | Split documents into retrieval units                          |
| Embeddings         | Generate vector representations                               |
| Hybrid retrieval   | Support semantic and lexical search                           |
| Reranking          | Improve candidate relevance                                   |
| Generation         | Generate evidence-grounded answers                            |
| Citations          | Associate claims with source documents                        |
| Multi-tenancy      | Isolate customers and organizations                           |
| Document lifecycle | Support updates, revocation, and deletion                     |
| Feedback           | Capture answer-quality feedback                               |
| Administration     | Manage users, sources, and permissions                        |

### 2.2 Non-functional requirements

| Requirement     | Design consideration                           |
| --------------- | ---------------------------------------------- |
| Scalability     | Horizontal scaling and partitioning            |
| Availability    | Redundancy and failover                        |
| Latency         | Retrieval, inference, and caching optimization |
| Throughput      | Concurrent request handling                    |
| Reliability     | Retries, timeouts, and circuit breakers        |
| Consistency     | Versioned indexes and controlled publication   |
| Security        | Authentication and authorization               |
| Privacy         | Data minimization and tenant isolation         |
| Observability   | Metrics, logs, and traces                      |
| Cost efficiency | Token, storage, and compute optimization       |
| Maintainability | Modular services and versioned contracts       |

### 2.3 Example system assumptions

For a hypothetical enterprise RAG platform:

| Parameter                   |   Illustrative target |
| --------------------------- | --------------------: |
| Tenants                     |                10,000 |
| Registered users            |             1,000,000 |
| Documents                   |           100 million |
| Average chunks per document |                    20 |
| Total chunks                |             2 billion |
| Average document size       |                  2 MB |
| Peak query traffic          | 2,000 requests/second |
| Interactive latency target  |   p95 under 3 seconds |
| Availability objective      |                 99.9% |

These values are illustrative design inputs, not universal production requirements. The architecture must be adjusted based on actual workloads and measured benchmarks.

---

## 3. High-Level Enterprise RAG Architecture

A production system should separate the ingestion plane from the online query plane.

### 3.1 Complete architecture

```text
                         CLIENT APPLICATIONS
                                  |
                                  v
                            API GATEWAY
                                  |
                                  v
                     AUTHENTICATION / AUTHORIZATION
                                  |
                                  v
                         QUERY ORCHESTRATOR
                                  |
              +-------------------+-------------------+
              |                   |                   |
              v                   v                   v
        QUERY CACHE         QUERY REWRITER       POLICY ENGINE
              |                   |                   |
              +-------------------+-------------------+
                                  |
                                  v
                           RETRIEVAL SERVICE
                                  |
                  +---------------+---------------+
                  |                               |
                  v                               v
             VECTOR SEARCH                   KEYWORD SEARCH
                  |                               |
                  +---------------+---------------+
                                  |
                                  v
                           RESULT FUSION
                                  |
                                  v
                              RERANKER
                                  |
                                  v
                         CONTEXT BUILDER
                                  |
                                  v
                            LLM GATEWAY
                                  |
                                  v
                         GENERATION SERVICE
                                  |
                                  v
                      CITATION / OUTPUT VALIDATION
                                  |
                                  v
                           RESPONSE SERVICE
                                  |
                                  v
                                USER


                     ASYNCHRONOUS INGESTION PLANE

        DOCUMENT SOURCES / UPLOADS / CONNECTORS
                         |
                         v
                   INGESTION API
                         |
                         v
                  OBJECT STORAGE
                         |
                         v
                    EVENT QUEUE
                         |
                         v
                  PROCESSING WORKERS
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
       EXTRACTOR      OCR SERVICE    METADATA SERVICE
          |              |              |
          +--------------+--------------+
                         |
                         v
                  NORMALIZATION
                         |
                         v
                      CHUNKING
                         |
                         v
                   EMBEDDING WORKERS
                         |
                         v
                    INDEX BUILDER
                         |
             +-----------+-----------+
             |                       |
             v                       v
       VECTOR INDEX             KEYWORD INDEX
             |                       |
             +-----------+-----------+
                         |
                         v
                 INDEX VALIDATION
                         |
                         v
                 VERSION PUBLICATION
```

### 3.2 Why separate ingestion and query planes?

The two workloads have different resource requirements.

| Ingestion plane                  | Query plane                    |
| -------------------------------- | ------------------------------ |
| High-throughput batch processing | Low-latency request processing |
| Large files                      | Small queries                  |
| OCR and parsing                  | Retrieval and generation       |
| Embedding batches                | Query embeddings               |
| Queue-based execution            | Synchronous orchestration      |
| Retryable workflows              | Strict request deadlines       |
| Storage-intensive                | Memory and inference-intensive |

Combining both into one tightly coupled service can cause ingestion spikes to degrade interactive query latency.

### 3.3 Core architectural principles

- Keep ingestion asynchronous.
- Keep query orchestration bounded by deadlines.
- Use independently scalable services.
- Separate data storage from execution.
- Enforce authorization before retrieval.
- Use versioned indexes.
- Make ingestion operations idempotent.
- Treat model output as untrusted until validated.
- Make every important operation observable.

---

## 4. Service Decomposition

A large RAG system can be decomposed into domain-oriented services.

| Service                | Responsibility                           |
| ---------------------- | ---------------------------------------- |
| API Gateway            | Routing, rate limits, request validation |
| Identity Service       | Authentication and identity management   |
| Authorization Service  | Document and resource access decisions   |
| Tenant Service         | Tenant configuration and lifecycle       |
| Document Service       | Upload, metadata, and document state     |
| Ingestion Orchestrator | Coordinates document processing          |
| Extraction Service     | Extracts document content                |
| Chunking Service       | Creates retrieval chunks                 |
| Embedding Service      | Generates embeddings                     |
| Indexing Service       | Writes search indexes                    |
| Retrieval Service      | Vector and keyword search                |
| Reranking Service      | Reorders retrieved candidates            |
| Query Orchestrator     | Coordinates query workflow               |
| LLM Gateway            | Provider routing and model configuration |
| Generation Service     | Produces answers                         |
| Evaluation Service     | Measures answer quality                  |
| Feedback Service       | Stores user feedback                     |
| Observability Service  | Logs, metrics, traces, and alerts        |

### 4.1 Modular monolith versus microservices

Not every RAG application needs dozens of microservices.

| Modular monolith               | Microservices                          |
| ------------------------------ | -------------------------------------- |
| Simpler deployment             | Independent deployment                 |
| Lower operational overhead     | Greater scaling flexibility            |
| Easier local development       | More distributed complexity            |
| Shared runtime                 | Independent runtime boundaries         |
| Suitable for smaller workloads | Useful for large independent workloads |

A practical approach is to start with clear module boundaries and extract services only when workload, reliability, or team ownership requires it.

---

## 5. Multi-Tenant RAG Architecture

Multi-tenancy allows multiple organizations or customers to share a platform while keeping their data isolated.

### 5.1 Tenant isolation requirements

Each tenant may have:

- Users.
- Documents.
- Knowledge bases.
- Vector indexes.
- Permissions.
- API credentials.
- Usage quotas.
- Billing records.
- Retention policies.

The system must prevent one tenant from accessing another tenant's data.

### 5.2 Isolation models

#### Model A: Shared database, shared tables

All tenants share tables with tenant identifiers.

```text
Documents
--------------------------------
id | tenant_id | content | metadata
--------------------------------
1  | tenant_A  | ...     | ...
2  | tenant_B  | ...     | ...
3  | tenant_A  | ...     | ...
```

Advantages:

- Low infrastructure cost.
- Easier centralized management.
- Efficient resource utilization.

Disadvantages:

- Strong query filtering is mandatory.
- One missing tenant filter can cause data leakage.
- Resource contention may occur.

#### Model B: Shared database, separate schemas

```text
Database
    |
    +-- tenant_A
    |      +-- documents
    |      +-- metadata
    |
    +-- tenant_B
           +-- documents
           +-- metadata
```

Advantages:

- Better logical separation.
- Easier tenant-specific schema operations.

Disadvantages:

- More schema management.
- Migration complexity.
- Database limits may become relevant.

#### Model C: Separate database per tenant

```text
Platform
   |
   +-- Tenant A Database
   |
   +-- Tenant B Database
   |
   +-- Tenant C Database
```

Advantages:

- Stronger isolation.
- Independent backup and restore.
- Tenant-specific resource control.

Disadvantages:

- Higher cost.
- More operational complexity.
- More difficult fleet-wide migrations.

### 5.3 Isolation comparison

| Model              | Isolation                  | Cost   | Operational complexity |
| ------------------ | -------------------------- | ------ | ---------------------- |
| Shared tables      | Logical                    | Low    | Low to medium          |
| Separate schemas   | Logical                    | Medium | Medium                 |
| Separate databases | Stronger resource boundary | High   | High                   |

No isolation model automatically guarantees security. Access policies, credentials, query validation, and infrastructure configuration remain necessary.

### 5.4 Tenant-aware metadata

```json
{
  "chunk_id": "chunk_1001",
  "document_id": "doc_500",
  "tenant_id": "tenant_001",
  "knowledge_base_id": "kb_001",
  "classification": "internal",
  "owner_id": "user_100",
  "document_version": 3,
  "embedding_version": "embedding-v2",
  "content_hash": "sha256:..."
}
```

### 5.5 Tenant-aware retrieval

A retrieval request should carry a trusted authorization context.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class AccessContext:
    user_id: str
    tenant_id: str
    allowed_knowledge_bases: frozenset[str]


def build_retrieval_filter(
    access: AccessContext
) -> dict:

    return {
        "tenant_id": access.tenant_id,
        "knowledge_base_id": {
            "$in": list(access.allowed_knowledge_bases)
        }
    }
```

The access context must be generated from authenticated server-side identity and policy evaluation. Never accept a tenant identifier from the client as proof of authorization.

### 5.6 Defense-in-depth isolation

Use multiple independent controls:

1. Authentication.
2. Tenant membership validation.
3. Knowledge-base authorization.
4. Document-level authorization.
5. Query-level tenant filtering.
6. Storage-level access policies where supported.
7. Tenant-aware cache keys.
8. Audit logging.
9. Cross-tenant security tests.

### 5.7 Row-level security example

A PostgreSQL design may use row-level security.

```sql
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation_policy
ON documents
USING (
    tenant_id = current_setting('app.tenant_id')
);
```

Application code should establish the trusted tenant context within a transaction:

```sql
BEGIN;

SET LOCAL app.tenant_id = 'tenant_001';

SELECT *
FROM documents;

COMMIT;
```

Important production considerations:

- Use transaction-scoped settings.
- Prevent untrusted clients from setting tenant context.
- Avoid connection-pool context leakage.
- Ensure privileged database roles cannot bypass policies unintentionally.
- Test all application access paths.

---

## 6. High-Throughput Document Ingestion

Ingestion is the process of converting raw documents into searchable representations.

### 6.1 Ingestion stages

```text
Document Upload
      |
      v
File Validation
      |
      v
Object Storage
      |
      v
Ingestion Event
      |
      v
Document Extraction
      |
      v
OCR if Required
      |
      v
Content Normalization
      |
      v
Metadata Enrichment
      |
      v
Chunking
      |
      v
Embedding Generation
      |
      v
Index Construction
      |
      v
Index Validation
      |
      v
Publication
```

### 6.2 Asynchronous processing

Large document ingestion should not block the upload request.

Example:

```text
Client
  |
  v
Upload API
  |
  v
Object Storage
  |
  v
Queue
  |
  +---- Worker 1: Extraction
  |
  +---- Worker 2: OCR
  |
  +---- Worker 3: Chunking
  |
  +---- Worker 4: Embedding
  |
  +---- Worker 5: Indexing
```

The upload API returns a document identifier and processing status.

Example response:

```json
{
  "document_id": "doc_1001",
  "status": "queued",
  "status_url": "/api/documents/doc_1001/status"
}
```

### 6.3 Queue-based ingestion

Use message queues for:

- Work distribution.
- Buffering traffic spikes.
- Retry management.
- Worker scaling.
- Dead-letter handling.
- Event-driven processing.

Example event:

```json
{
  "event_id": "evt_1001",
  "event_type": "document.uploaded",
  "document_id": "doc_1001",
  "tenant_id": "tenant_001",
  "object_key": "tenant_001/doc_1001.pdf",
  "schema_version": 1
}
```

### 6.4 Idempotent ingestion

Retries can cause duplicate work.

Use deterministic processing identifiers:

```math
ProcessingKey =
Hash(
DocumentID +
DocumentVersion +
PipelineVersion
)
```

Example:

```python
import hashlib


def processing_key(
    document_id: str,
    document_version: int,
    pipeline_version: str
) -> str:

    value = (
        f"{document_id}:"
        f"{document_version}:"
        f"{pipeline_version}"
    )

    return hashlib.sha256(
        value.encode()
    ).hexdigest()
```

Before creating new chunks or embeddings, check whether the same processing key has already completed.

### 6.5 Batch embedding

Embedding APIs often support batching.

Instead of:

```text
Chunk 1 → API call
Chunk 2 → API call
Chunk 3 → API call
...
```

Use:

```text
Chunk 1
Chunk 2
Chunk 3
Chunk 4
   |
   v
Embedding Batch
   |
   v
Embedding API
```

Benefits:

- Lower request overhead.
- Better throughput.
- Easier concurrency management.
- More efficient rate-limit handling.

Batch sizes must respect provider limits, token limits, memory constraints, and retry behavior.

### 6.6 Backpressure

When incoming ingestion exceeds processing capacity, queues grow.

Backpressure prevents downstream systems from being overwhelmed.

Controls include:

- Bounded queue sizes.
- Worker concurrency limits.
- Upload quotas.
- Tenant-level quotas.
- Dynamic batch sizes.
- Queue-age monitoring.
- Load shedding for non-critical work.

### 6.7 Ingestion capacity estimation

Let:

- $`D`$ = number of documents.
- $`C`$ = average chunks per document.
- $`R`$ = embedding throughput in chunks per second.

Then:

```math
TotalChunks = D \times C
```

```math
EmbeddingTime \approx
\frac{D \times C}{R}
```

Example:

- 1,000,000 documents.
- 20 chunks per document.
- 5,000 chunks per second.

```math
TotalChunks = 20,000,000
```

```math
EmbeddingTime =
\frac{20,000,000}{5,000}
= 4,000 \text{ seconds}
```

This is an idealized embedding-time estimate. Real completion time is affected by extraction, OCR, API limits, queueing, retries, indexing, and worker availability.

---

## 7. Distributed Retrieval Architecture

Distributed retrieval supports large indexes and high query volumes.

### 7.1 Why distribute retrieval?

A single search node may eventually become constrained by:

- Memory.
- CPU.
- Index size.
- Disk I/O.
- Network throughput.
- Concurrent search load.

Distributed systems partition the index and execute searches across multiple nodes.

### 7.2 Sharding

Sharding divides the dataset into partitions.

```text
                 RETRIEVAL COORDINATOR
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
       SHARD 1          SHARD 2          SHARD 3
          |                |                |
          v                v                v
      Search Index     Search Index     Search Index
          |                |                |
          +----------------+----------------+
                           |
                           v
                     RESULT MERGE
                           |
                           v
                     TOP-K RESULTS
```

### 7.3 Sharding strategies

**Tenant-based sharding**

Partition by tenant.

Advantages:

- Natural tenant separation.
- Easier tenant-specific scaling.
- Useful for large tenants.

Disadvantages:

- Large tenants can create hot shards.
- Small tenants can create inefficient partitions.

**Hash-based sharding**

Partition using a stable hash.

```math
ShardID = Hash(DocumentID) \bmod N
```

Advantages:

- More even distribution.
- Simple routing.

Disadvantages:

- Resharding may require data movement.
- Tenant locality is weaker.

**Range-based sharding**

Partition by a range of identifiers or time.

Advantages:

- Useful for ordered workloads.
- Supports range-based access.

Disadvantages:

- Hot ranges may develop.
- Data distribution can become uneven.

### 7.4 Replication

Replication creates multiple copies of index data.

```text
             PRIMARY SHARD
                   |
          +--------+--------+
          |                 |
          v                 v
       REPLICA 1         REPLICA 2
```

Benefits:

- Read scaling.
- Fault tolerance.
- Improved availability.

Trade-offs:

- Additional storage.
- Replication lag.
- More complicated consistency behavior.

### 7.5 Distributed top-k retrieval

Suppose there are $`S`$ shards.

Each shard returns its local top $`k`$ candidates.

The coordinator merges candidates and computes the global top $`k`$.

```python
def merge_top_k(shard_results, k):
    candidates = []

    for results in shard_results:
        candidates.extend(results)

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return candidates[:k]
```

This is a simplified exact merge assuming compatible scores and that every shard returns enough candidates.

In practice:

- Score normalization may be needed.
- ANN search may be approximate.
- Local candidate counts affect recall.
- Duplicate documents need deduplication.
- Filters must be applied consistently.
- Shards may return partial or failed results.

### 7.6 Retrieval fan-out

If every query searches every shard, latency depends on the slowest participating shard.

For parallel requests:

```math
T_{query}
\approx
T_{routing}
+
\max(T_1,T_2,\ldots,T_S)
+
T_{merge}
```

Fan-out increases:

- Network traffic.
- CPU utilization.
- Coordinator load.
- Tail-latency exposure.

Use routing, tenant locality, index partitioning, and query planning to avoid unnecessary shard searches.

---

## 8. Distributed Retrieval Optimization

### 8.1 Two-stage retrieval

A common architecture is:

```text
User Query
    |
    v
Fast ANN Search
    |
    v
Top 100 Candidates
    |
    v
Cross-Encoder Reranking
    |
    v
Top 10 Documents
    |
    v
Context Construction
```

This reduces expensive reranking over the entire index.

### 8.2 Retrieval parameters

| Parameter            | Impact                                     |
| -------------------- | ------------------------------------------ |
| Candidate K          | Higher recall, more computation            |
| ANN search breadth   | Recall and latency trade-off               |
| Number of shards     | Parallelism and coordination overhead      |
| Filter selectivity   | Search workload                            |
| Reranker depth       | Ranking quality and latency                |
| Embedding dimensions | Memory and search cost                     |
| Quantization         | Memory reduction and possible quality loss |

### 8.3 Adaptive retrieval

Use different retrieval strategies based on query complexity.

| Query type          | Retrieval strategy                       |
| ------------------- | ---------------------------------------- |
| Simple factual      | Standard semantic retrieval              |
| Exact identifier    | Keyword or metadata lookup               |
| Multi-part question | Query decomposition                      |
| Ambiguous query     | Query rewriting                          |
| High-risk question  | Strong authorization and evidence checks |
| Complex research    | Hybrid retrieval and reranking           |

### 8.4 Retrieval fallback

```text
Primary Hybrid Retrieval
          |
          v
Candidate Count Check
          |
    +-----+-----+
    |           |
 Sufficient   Insufficient
    |           |
    v           v
 Reranking   Expanded Retrieval
                |
                v
          Alternative Query
                |
                v
           Final Decision
```

Fallback must remain within the user's authorization boundary.

---

## 9. Cache Architecture

Caching reduces repeated computation and can improve latency and cost.

However, RAG caching requires careful handling because answers depend on user permissions, tenant context, document versions, and prompt configuration.

### 9.1 Cache layers

```text
                 QUERY CACHE
                      |
                      v
              QUERY EMBEDDING CACHE
                      |
                      v
               RETRIEVAL CACHE
                      |
                      v
               RERANKING CACHE
                      |
                      v
               CONTEXT CACHE
                      |
                      v
                ANSWER CACHE
```

### 9.2 Cache types

| Cache           | Stored value                      | Benefit                        |
| --------------- | --------------------------------- | ------------------------------ |
| Query cache     | Normalized query result           | Avoid repeated work            |
| Embedding cache | Query vector                      | Avoid repeated embedding calls |
| Retrieval cache | Candidate document IDs and scores | Reduce search cost             |
| Reranking cache | Ranked candidate list             | Avoid repeated reranking       |
| Context cache   | Constructed evidence context      | Reduce context assembly work   |
| Answer cache    | Final generated response          | Reduce inference cost          |

### 9.3 Cache key design

A secure cache key must include every dimension that affects the result.

Example:

```python
import hashlib
import json


def build_cache_key(
    tenant_id: str,
    user_scope_hash: str,
    question: str,
    prompt_version: str,
    index_version: str,
    model_config_version: str
) -> str:

    payload = {
        "tenant_id": tenant_id,
        "user_scope": user_scope_hash,
        "question": question.strip(),
        "prompt_version": prompt_version,
        "index_version": index_version,
        "model_config_version": model_config_version
    }

    serialized = json.dumps(
        payload,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode()
    ).hexdigest()
```

### 9.4 Why tenant ID alone is insufficient

Two users in the same tenant may have different document permissions.

A cache key should account for the effective authorization scope, not only the tenant.

The application should revalidate access before returning cached content, especially when permissions or documents may have changed.

### 9.5 Cache invalidation

Suppose a document changes from version 1 to version 2.

Old answers may still reference version 1.

Possible controls:

- Include document/index versions in cache keys.
- Invalidate affected retrieval and answer caches.
- Use short TTLs for highly dynamic content.
- Maintain dependency records between answers and documents.
- Recheck authorization before cache delivery.

### 9.6 Cache invalidation strategies

| Strategy           | Description                                 |
| ------------------ | ------------------------------------------- |
| TTL                | Expire entries after a defined period       |
| Event-based        | Invalidate after document updates           |
| Version-based      | Change cache key when index version changes |
| Explicit deletion  | Remove entries by dependency                |
| Namespace rotation | Switch to a new cache namespace             |

### 9.7 Cache stampede

A cache stampede occurs when many requests simultaneously miss the same cache key and recompute the same expensive result.

Mitigation:

- Request coalescing.
- Distributed locks.
- Single-flight execution.
- Stale-while-revalidate where safe.
- Randomized TTLs.

Do not serve stale cached data if doing so would violate revocation, privacy, or authorization requirements.

---

## 10. Database and Storage Design

A production RAG platform usually uses multiple storage systems.

### 10.1 Storage responsibilities

| Storage                 | Responsibility                                 |
| ----------------------- | ---------------------------------------------- |
| PostgreSQL              | Users, tenants, permissions, document metadata |
| Object storage          | Original documents and extracted artifacts     |
| Vector database         | Embeddings and vector metadata                 |
| Search engine           | Keyword and lexical retrieval                  |
| Redis                   | Cache, rate limits, transient state            |
| Kafka or message broker | Ingestion and event workflows                  |
| Analytics storage       | Usage, quality, and operational metrics        |

### 10.2 Why use multiple storage systems?

Each storage technology is optimized for a different access pattern.

Forcing one database to handle every workload may produce unnecessary complexity and poor performance.

### 10.3 Metadata model

A possible relational schema:

```sql
CREATE TABLE tenants (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE documents (
    id UUID PRIMARY KEY,
    tenant_id UUID NOT NULL REFERENCES tenants(id),
    name TEXT NOT NULL,
    object_key TEXT NOT NULL,
    status TEXT NOT NULL,
    current_version INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE document_versions (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id),
    version INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    pipeline_version TEXT NOT NULL,
    index_version TEXT,
    status TEXT NOT NULL,
    UNIQUE(document_id, version)
);

CREATE TABLE chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id),
    document_version INTEGER NOT NULL,
    tenant_id UUID NOT NULL REFERENCES tenants(id),
    chunk_index INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    metadata JSONB,
    UNIQUE(document_id, document_version, chunk_index)
);
```

This is a starting point. Production schemas should include ownership, classification, retention, access-control metadata, and appropriate indexes.

### 10.4 Index design

Typical indexes include:

```sql
CREATE INDEX idx_documents_tenant
ON documents(tenant_id);

CREATE INDEX idx_documents_status
ON documents(status);

CREATE INDEX idx_chunks_tenant_document
ON chunks(tenant_id, document_id);

CREATE INDEX idx_document_versions
ON document_versions(document_id, version);
```

Index selection should follow actual query plans and workload measurements.

---

## 11. Database Consistency and Index Publication

RAG systems often maintain metadata in a relational database and searchable representations in vector and keyword indexes.

These stores do not necessarily participate in one atomic transaction.

### 11.1 The consistency problem

Consider a document update:

```text
1. Metadata updated in PostgreSQL.
2. New chunks generated.
3. Embeddings created.
4. Vector index updated.
5. Keyword index updated.
```

A failure between steps can leave the system inconsistent.

For example:

- Metadata points to version 2.
- Vector index contains version 1.
- Keyword index contains both versions.
- Retrieval returns outdated content.

### 11.2 Versioned indexing

Use immutable document versions.

```text
Document
   |
   +-- Version 1
   |
   +-- Version 2
   |
   +-- Version 3
```

Build new index entries without immediately exposing them.

### 11.3 Atomic publication pattern

```text
Document Update
      |
      v
Create Version N+1
      |
      v
Extract and Chunk
      |
      v
Generate Embeddings
      |
      v
Build Vector Index
      |
      v
Build Keyword Index
      |
      v
Validate Both Indexes
      |
      v
Mark Version Ready
      |
      v
Switch Active Version Pointer
      |
      v
Expose Version N+1
```

The active version pointer is stored in a transactional metadata system.

### 11.4 Version-filtered retrieval

Every chunk should include:

- Tenant ID.
- Document ID.
- Document version.
- Index version.
- Publication status.

Retrieval must return only authorized and published versions.

### 11.5 Tombstones

When a document is revoked or deleted, publish a tombstone event.

```json
{
  "event_type": "document.revoked",
  "document_id": "doc_1001",
  "tenant_id": "tenant_001",
  "document_version": 3
}
```

Consumers use the event to remove or deactivate related search entries and invalidate dependent caches.

### 11.6 Eventual consistency

Some distributed systems cannot update every storage layer immediately.

If eventual consistency is accepted, define:

- Maximum permitted propagation delay.
- Which operations must be immediately blocked.
- How stale results are detected.
- How deletion is enforced.
- How failed consumers recover.

For security revocation, a strong design uses an authoritative authorization or publication check so that stale index entries cannot be served merely because asynchronous deletion has not completed.

---

## 12. Failure Handling and Resilience

Production RAG systems depend on multiple external and internal services.

A single failure should not necessarily cause the entire application to become unavailable.

### 12.1 Failure scenarios

| Component             | Possible failure | Response                                |
| --------------------- | ---------------- | --------------------------------------- |
| Object storage        | Temporary outage | Retry and preserve queue state          |
| OCR service           | Timeout          | Retry or quarantine                     |
| Embedding API         | Rate limit       | Backoff and queue                       |
| Vector database       | Unavailable      | Approved fallback or controlled failure |
| Keyword search        | Unavailable      | Semantic-only fallback if acceptable    |
| Reranker              | Timeout          | Use initial retrieval ranking           |
| LLM provider          | Unavailable      | Approved model fallback                 |
| Redis                 | Unavailable      | Bypass cache with protection            |
| Message broker        | Unavailable      | Reject or buffer according to capacity  |
| Authorization service | Unavailable      | Fail closed for protected access        |

### 12.2 Circuit breaker

A circuit breaker prevents repeated calls to an unhealthy dependency.

States:

- Closed: requests are allowed.
- Open: requests are blocked.
- Half-open: limited test requests are allowed.

```text
CLOSED
   |
   | Failure threshold reached
   v
OPEN
   |
   | Recovery timeout
   v
HALF-OPEN
   |
   +---- Success ----> CLOSED
   |
   +---- Failure ----> OPEN
```

### 12.3 Retry with exponential backoff

```math
Delay_n =
\min(
Delay_{max},
Delay_{base} \times 2^n
)
```

Add randomized jitter to reduce synchronized retry bursts.

Do not retry every error. Authentication failures, malformed requests, and deterministic validation errors generally require a different response.

### 12.4 Fallback chains

Example:

```text
Primary LLM
    |
    v
Provider Timeout?
    |
    +---- No ----> Return Answer
    |
    +---- Yes
           |
           v
       Backup LLM
           |
           v
       Fallback Available?
           |
           +---- Yes ----> Return Validated Answer
           |
           +---- No ----> Controlled Failure
```

Fallback providers must be compatible with the application's security, data-handling, and output requirements.

### 12.5 Graceful degradation

Examples:

- Skip reranking when its service is unavailable.
- Use keyword retrieval when vector search is temporarily unavailable.
- Use a smaller approved model during overload.
- Return retrieved sources without a generated answer if policy permits.
- Ask the user to retry when evidence cannot be retrieved reliably.

Do not degrade security controls or authorization to preserve availability.

---

## 13. Reliability and Service-Level Objectives

A production system should define measurable reliability targets.

### 13.1 Service-level indicators

| SLI                       | Measurement                                            |
| ------------------------- | ------------------------------------------------------ |
| Availability              | Successful eligible requests / total eligible requests |
| Latency                   | Request duration distribution                          |
| Retrieval success         | Requests with usable retrieval results                 |
| Generation success        | Successful model responses                             |
| Ingestion success         | Successfully processed documents                       |
| Index freshness           | Delay between source update and publication            |
| Citation validity         | Valid citations / generated citations                  |
| Authorization correctness | Correct access decisions                               |
| Error rate                | Failed requests / total requests                       |

### 13.2 Percentile latency

Average latency can hide tail behavior.

Monitor:

- p50: median.
- p90: 90th percentile.
- p95: 95th percentile.
- p99: 99th percentile.

For example:

| Metric | Latency |
| ------ | ------: |
| p50    |  700 ms |
| p90    |   1.8 s |
| p95    |   2.7 s |
| p99    |   7.5 s |

The p99 is substantially higher than the median. This may indicate overloaded dependencies, queueing, slow shards, or inference variability.

### 13.3 Error budget

For a 99.9% availability target:

```math
ErrorBudget = 1 - 0.999 = 0.001
```

Over a 30-day period:

```math
30 \times 24 \times 60 \times 0.001
= 43.2 \text{ minutes}
```

The system can consume approximately 43.2 minutes of downtime within that period, assuming the availability objective is measured continuously and using this simple time-based model.

---

## 14. Scalability Strategies

### 14.1 Horizontal scaling

Add more service instances.

```text
                LOAD BALANCER
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Worker 1    Worker 2    Worker 3
```

Suitable for:

- Stateless API servers.
- Query workers.
- Embedding workers.
- OCR workers.
- Evaluation workers.

### 14.2 Vertical scaling

Increase CPU, memory, GPU, or storage capacity.

Useful when:

- Workloads are difficult to partition.
- A database node needs additional memory.
- A model-serving instance requires more GPU capacity.

Vertical scaling has hardware and cost limits.

### 14.3 Autoscaling

Scale services based on workload metrics.

Examples:

- Queue depth for ingestion workers.
- CPU and memory for API workers.
- Request concurrency for inference services.
- Search latency and utilization for retrieval nodes.

Do not rely exclusively on CPU. A service may be saturated by network or external API latency while CPU remains low.

### 14.4 Hot tenants

A single tenant may produce a disproportionate amount of traffic.

Mitigation:

- Tenant-specific quotas.
- Weighted fair scheduling.
- Dedicated partitions.
- Separate indexes for large tenants.
- Tenant-aware cache allocation.
- Per-tenant concurrency limits.

### 14.5 Capacity planning

Estimate resources using actual workload measurements.

Important dimensions:

- Queries per second.
- Concurrent requests.
- Average query length.
- Average context size.
- Documents ingested per hour.
- Chunks per document.
- Embedding throughput.
- Index memory.
- Storage growth.
- Model token throughput.

Avoid sizing the system from document count alone.

---

## 15. Cost Optimization

RAG cost comes from multiple components.

### 15.1 Cost categories

| Component       | Cost source                  |
| --------------- | ---------------------------- |
| Object storage  | Original and processed files |
| Extraction      | CPU and specialized parsers  |
| OCR             | Per-page or compute usage    |
| Embeddings      | Input tokens or compute      |
| Vector database | Memory, storage, and queries |
| Keyword search  | Search nodes and storage     |
| Reranking       | Inference requests           |
| LLM generation  | Input and output tokens      |
| Caching         | Memory and infrastructure    |
| Networking      | Data transfer                |
| Observability   | Metrics, traces, and logs    |

### 15.2 Cost model

A simplified total cost model:

```math
C_{total} =
C_{ingestion}
+
C_{storage}
+
C_{retrieval}
+
C_{reranking}
+
C_{generation}
+
C_{network}
+
C_{operations}
```

### 15.3 Per-request cost

```math
C_{request} =
C_{embedding}
+
C_{retrieval}
+
C_{reranking}
+
C_{LLM}
+
C_{other}
```

For a model with input and output pricing:

```math
C_{LLM} =
\frac{T_{in}}{10^6}P_{in}
+
\frac{T_{out}}{10^6}P_{out}
```

### 15.4 Cost optimization techniques

**Embedding**

- Batch embedding requests.
- Avoid re-embedding unchanged documents.
- Track embedding versions.
- Reuse cached query embeddings when safe.

**Retrieval**

- Use appropriate ANN indexes.
- Apply selective authorized filters.
- Avoid unnecessarily large candidate sets.
- Use query routing.

**Reranking**

- Rerank a bounded candidate set.
- Use cheaper models where quality permits.
- Skip reranking for suitable simple queries.

**Generation**

- Reduce irrelevant context.
- Limit unnecessary output.
- Use smaller models for suitable tasks.
- Cache reusable answers when authorization and freshness permit.

**Infrastructure**

- Autoscale workers.
- Use storage tiers.
- Monitor idle capacity.
- Separate batch and interactive workloads.

### 15.5 Cost-quality optimization

Do not optimize cost independently of answer quality.

For each change, measure:

- Correctness.
- Groundedness.
- Retrieval recall.
- Citation quality.
- Latency.
- Cost per request.

A cheaper model that creates substantially more hallucinations may increase the total operational cost through retries, human review, and customer support.

---

## 16. End-to-End Query Orchestration

A query orchestrator coordinates the entire online RAG workflow.

### 16.1 Query lifecycle

```text
Incoming Query
      |
      v
Request Validation
      |
      v
Authentication
      |
      v
Authorization
      |
      v
Query Normalization
      |
      v
Query Cache Lookup
      |
      +---- Cache Hit ----> Access/Freshness Validation
      |                              |
      |                              v
      |                         Return Cached Result
      |
      v
Query Transformation
      |
      v
Query Embedding
      |
      v
Hybrid Retrieval
      |
      v
Candidate Fusion
      |
      v
Reranking
      |
      v
Context Construction
      |
      v
LLM Generation
      |
      v
Output Validation
      |
      v
Citation Verification
      |
      v
Response
```

### 16.2 Time budgeting

A request should have an overall deadline.

Example:

| Stage                     |   Budget |
| ------------------------- | -------: |
| Authentication and policy |   100 ms |
| Query transformation      |   150 ms |
| Embedding                 |   100 ms |
| Retrieval                 |   250 ms |
| Reranking                 |   300 ms |
| Context construction      |    50 ms |
| Generation                | 1,600 ms |
| Validation and response   |   200 ms |
| Total                     | 2,750 ms |

These are illustrative budgets. Actual timings depend on the selected models, network, infrastructure, and workload.

### 16.3 Deadline propagation

Every downstream service should receive the remaining request deadline.

If the overall deadline is exhausted:

- Cancel unnecessary work.
- Stop retries.
- Release resources.
- Return a controlled timeout response.
- Record the failure stage.

Do not allow every downstream service to independently consume its full timeout.

---

## 17. Advanced RAG Architecture Choices

Different systems need different retrieval and generation strategies.

### 17.1 Naive RAG

```text
Query → Vector Search → Context → LLM
```

Suitable for:

- Small knowledge bases.
- Simple semantic questions.
- Prototypes.

### 17.2 Advanced RAG

```text
Query
  |
  v
Query Transformation
  |
  v
Hybrid Retrieval
  |
  v
Reranking
  |
  v
Context Compression
  |
  v
Grounded Generation
```

Suitable for:

- Larger knowledge bases.
- Complex search requirements.
- Better retrieval precision.

### 17.3 Modular RAG

Separates retrieval, ranking, generation, and evaluation into replaceable modules.

Suitable for:

- Multiple retrieval strategies.
- Independent component optimization.
- Enterprise applications.

### 17.4 Graph RAG

Uses entity and relationship structures to support multi-hop questions.

Suitable for:

- Relationship-heavy information.
- Complex organizational knowledge.
- Multi-document reasoning.

### 17.5 Agentic RAG

Uses an agent to plan and execute retrieval or tool operations.

Suitable for:

- Complex multi-step tasks.
- Dynamic retrieval workflows.
- Controlled external tool integration.

Agentic workflows need stricter execution limits and tool authorization.

### 17.6 Architecture comparison

| Architecture          | Complexity   | Main strength                     |
| --------------------- | ------------ | --------------------------------- |
| Naive RAG             | Low          | Simplicity                        |
| Advanced RAG          | Medium       | Better retrieval quality          |
| Modular RAG           | Medium–high | Replaceable components            |
| Graph RAG             | High         | Relationship reasoning            |
| Agentic RAG           | High         | Multi-step orchestration          |
| Hybrid enterprise RAG | Very high    | Multiple specialized capabilities |

Choose architecture based on workload requirements rather than using the most complex architecture by default.

---

## 18. Security and Governance

Security must be enforced throughout the system.

### 18.1 Security layers

| Layer         | Controls                                    |
| ------------- | ------------------------------------------- |
| API           | Authentication, rate limiting, validation   |
| Identity      | User and tenant identity                    |
| Authorization | Document and operation permissions          |
| Ingestion     | File validation, provenance, scanning       |
| Storage       | Encryption and access policies              |
| Retrieval     | Tenant and document filtering               |
| Prompt        | Instruction hierarchy and context isolation |
| Generation    | Output validation                           |
| Tools         | Least privilege and authorization           |
| Operations    | Audit logging and incident response         |

### 18.2 Threats

- Cross-tenant retrieval.
- Indirect prompt injection.
- Poisoned documents.
- Unauthorized document uploads.
- Embedding inversion and sensitive-data inference.
- Cache leakage.
- Credential exposure.
- Unauthorized tool execution.
- Stale data after revocation.
- Excessive request abuse.

### 18.3 Security architecture rule

The LLM must not determine:

- Which tenant a user belongs to.
- Whether a document is authorized.
- Whether a tool call is permitted.
- Whether a user may delete a record.
- Whether a sensitive operation should bypass approval.

These decisions belong to trusted application services.

---

## 19. Observability and Monitoring

A production RAG system requires end-to-end observability.

### 19.1 Metrics by layer

| Layer          | Metrics                                                |
| -------------- | ------------------------------------------------------ |
| API            | Requests/sec, errors, latency                          |
| Authentication | Failure rate, token validation latency                 |
| Ingestion      | Queue depth, processing duration, failures             |
| Extraction     | Pages/sec, parser errors                               |
| Embedding      | Tokens/sec, API failures, cost                         |
| Vector search  | Query latency, recall estimates, node utilization      |
| Keyword search | Search latency, index freshness                        |
| Reranking      | Latency, candidate count                               |
| LLM            | TTFT, TPOT, token usage, error rate                    |
| Generation     | Groundedness, completeness, refusal rate               |
| Cache          | Hit rate, eviction rate                                |
| Security       | Denied requests, suspicious content, policy violations |

### 19.2 End-to-end tracing

Use a trace ID across all services.

```text
Request ID: req_1001
      |
      +-- API Gateway
      |
      +-- Authentication
      |
      +-- Authorization
      |
      +-- Query Orchestrator
      |
      +-- Embedding Service
      |
      +-- Vector Search
      |
      +-- Keyword Search
      |
      +-- Reranker
      |
      +-- LLM Gateway
      |
      +-- Output Validation
      |
      +-- Response
```

### 19.3 Quality observability

Operational success does not guarantee answer quality.

Track:

- Retrieval precision.
- Retrieval recall.
- MRR.
- NDCG.
- Citation validity.
- Groundedness.
- Correctness.
- Answer relevance.
- User feedback.
- Abstention quality.

Use offline evaluation datasets and carefully designed production sampling.

### 19.4 Alert examples

| Alert                  | Possible threshold           |
| ---------------------- | ---------------------------- |
| Query p95 latency      | Exceeds defined SLO          |
| Ingestion queue age    | Exceeds freshness objective  |
| Embedding error rate   | Above error budget           |
| Unauthorized retrieval | Any confirmed occurrence     |
| Citation validity      | Below quality threshold      |
| LLM timeout rate       | Sustained increase           |
| Cache hit rate         | Unexpected drop              |
| Tenant quota           | Approaching configured limit |

Thresholds should be calibrated using actual baseline behavior.

---

## 20. Data Lifecycle and Deletion

Document lifecycle management is a critical production requirement.

### 20.1 Document states

```text
UPLOADED
    |
    v
PROCESSING
    |
    v
INDEXING
    |
    v
PUBLISHED
    |
    +----> UPDATED
    |
    +----> REVOKED
    |
    +----> DELETED
```

### 20.2 Document update

When a document changes:

1. Create a new version.
2. Extract content.
3. Generate chunks.
4. Generate embeddings.
5. Build keyword indexes.
6. Validate the new version.
7. Publish the new version.
8. Invalidate dependent caches.
9. Retire the old version according to policy.

### 20.3 Document deletion

A deletion workflow should address:

- Original files.
- Extracted content.
- Chunk records.
- Vector entries.
- Keyword entries.
- Cache entries.
- Temporary processing files.
- Backups and retention copies.
- Downstream derived data where applicable.

### 20.4 Deletion workflow

```text
Delete Request
      |
      v
Verify Authorization
      |
      v
Mark Document Revoked
      |
      v
Block Retrieval Immediately
      |
      v
Publish Deletion Event
      |
      v
Delete Vector and Keyword Entries
      |
      v
Delete Object and Derived Artifacts
      |
      v
Invalidate Cache Dependencies
      |
      v
Verify Completion
      |
      v
Audit Deletion
```

Logical revocation should happen before asynchronous physical deletion completes.

This prevents stale index entries from remaining accessible during the deletion process.

---

## 21. System Design Case Study 1: Enterprise Knowledge Assistant

### Problem

Design an assistant that answers questions from internal enterprise documents.

Requirements:

- 100,000 employees.
- 10 million documents.
- Multiple departments.
- Document-level access control.
- Citation-backed responses.
- Interactive latency objective.

### Proposed architecture

```text
Employee
   |
   v
SSO Authentication
   |
   v
Policy Engine
   |
   v
Query Orchestrator
   |
   v
Hybrid Retrieval
   |
   v
Department and Document Filters
   |
   v
Reranking
   |
   v
Context Builder
   |
   v
LLM
   |
   v
Citation Validator
   |
   v
Answer
```

### Important design decisions

1. Use centralized identity and authorization.
2. Use tenant and department metadata.
3. Enforce document-level permissions.
4. Use hybrid retrieval for exact terms and semantic questions.
5. Rerank candidates.
6. Return source citations.
7. Use versioned indexes.
8. Cache only within an authorized access scope.

### Failure handling

- If retrieval is unavailable, return a controlled error.
- If reranking is unavailable, use approved initial rankings.
- If the LLM is unavailable, return an explicit service error or authorized source links.
- If authorization is unavailable, block protected retrieval.

---

## 22. System Design Case Study 2: Multi-Tenant SaaS RAG

### Problem

Design a RAG platform for 10,000 organizations.

Each organization can:

- Upload documents.
- Create knowledge bases.
- Invite users.
- Set permissions.
- Query its data.
- Monitor usage.
- Delete its information.

### Architecture

```text
                    SAAS PLATFORM
                          |
                          v
                      API GATEWAY
                          |
                          v
                    IDENTITY SERVICE
                          |
                          v
                     TENANT ROUTER
                          |
              +-----------+-----------+
              |           |           |
              v           v           v
           Tenant A    Tenant B    Tenant C
              |           |           |
              v           v           v
          Knowledge   Knowledge   Knowledge
           Base A      Base B      Base C
              |           |           |
              +-----------+-----------+
                          |
                          v
                 SHARED COMPUTE LAYER
                          |
                          v
                 TENANT-AWARE RETRIEVAL
                          |
                          v
                    LLM GATEWAY
                          |
                          v
                       RESPONSE
```

### Important design decisions

- Use a shared compute layer where economically appropriate.
- Use tenant-aware storage and retrieval.
- Isolate large tenants when necessary.
- Apply per-tenant quotas.
- Use tenant-aware cache keys.
- Maintain tenant-specific audit records.
- Support independent document lifecycle operations.
- Consider dedicated indexes for high-volume tenants.

### Critical security test

Create two tenants:

- Tenant A uploads a private document.
- Tenant B submits the exact same query.

Verify that Tenant B cannot retrieve the document through vector search, keyword search, cache lookup, citation resolution, or any fallback path.

---

## 23. System Design Case Study 3: High-Throughput Document Ingestion

### Problem

Process 50 million documents with variable sizes and formats.

Requirements:

- Asynchronous processing.
- Retry support.
- Duplicate prevention.
- Batch embedding.
- Multiple worker types.
- Monitoring.
- Document versioning.

### Architecture

```text
                  INGESTION API
                        |
                        v
                  OBJECT STORAGE
                        |
                        v
                  EVENT BROKER
                        |
                        v
                 WORKFLOW MANAGER
                        |
         +--------------+--------------+
         |              |              |
         v              v              v
      EXTRACTOR       OCR WORKER    METADATA WORKER
         |              |              |
         +--------------+--------------+
                        |
                        v
                   CHUNK WORKER
                        |
                        v
                 EMBEDDING QUEUE
                        |
                        v
                 EMBEDDING WORKERS
                        |
                        v
                  INDEXING QUEUE
                        |
                        v
                  INDEX WORKERS
                        |
                        v
                 INDEX VALIDATION
                        |
                        v
                  VERSION PUBLISH
```

### Important design decisions

- Use a durable event broker.
- Keep large file content in object storage.
- Pass references rather than entire files through messages.
- Use idempotent stage operations.
- Separate OCR from ordinary text extraction.
- Batch embedding requests.
- Use dead-letter queues.
- Monitor queue age and processing throughput.
- Publish only validated index versions.

### Back-of-the-envelope estimate

Assume:

- 50 million documents.
- 15 chunks per document.
- 2,500 embedding chunks per second.

Total chunks:

```math
50,000,000 \times 15
= 750,000,000
```

Idealized embedding time:

```math
\frac{750,000,000}{2,500}
= 300,000 \text{ seconds}
```

```math
= 83.33 \text{ hours}
```

This is only the embedding stage. Full ingestion will take longer because of extraction, OCR, queueing, retries, indexing, and publication.

---

## 24. System Design Case Study 4: Low-Latency RAG

### Problem

Design an interactive RAG application with a p95 latency objective below two seconds.

### Architecture

```text
User Query
    |
    v
API Gateway
    |
    v
Authorization
    |
    v
Query Cache
    |
    +---- Hit ----> Validate Scope and Freshness
    |                        |
    |                        v
    |                    Return Result
    |
    v
Query Embedding
    |
    v
Parallel Hybrid Retrieval
    |
    v
Candidate Fusion
    |
    v
Fast Reranking
    |
    v
Small Context
    |
    v
Optimized LLM
    |
    v
Output Validation
    |
    v
Response
```

### Optimization strategies

- Use fast query embeddings.
- Execute vector and keyword retrieval in parallel.
- Restrict candidate counts.
- Optimize ANN parameters.
- Use a fast reranker.
- Reduce irrelevant context.
- Use appropriate model selection.
- Stream responses where the product supports it.
- Cache safe repeated requests.

### Important trade-off

A two-second objective may be difficult when generation itself consumes most of the request budget.

Measure each stage independently before attempting optimization.

---

## 25. System Design Case Study 5: Highly Available RAG

### Problem

Design a RAG service that remains operational during partial infrastructure failures.

### Architecture

```text
                     LOAD BALANCER
                           |
              +------------+------------+
              |                         |
              v                         v
          REGION A                  REGION B
              |                         |
              v                         v
        API SERVICES               API SERVICES
              |                         |
              v                         v
        RETRIEVAL CLUSTER          RETRIEVAL CLUSTER
              |                         |
              v                         v
        MODEL PROVIDER A           MODEL PROVIDER B
              |                         |
              +------------+------------+
                           |
                           v
                  HEALTH / FAILOVER
```

### Design decisions

- Use multiple application instances.
- Replicate critical indexes.
- Maintain durable ingestion events.
- Use health checks.
- Configure dependency timeouts.
- Use circuit breakers.
- Maintain approved model fallbacks.
- Define regional recovery procedures.
- Test restoration and failover.

### Recovery objectives

**RTO — Recovery Time Objective**

Maximum acceptable time to restore a service after failure.

**RPO — Recovery Point Objective**

Maximum acceptable data loss measured in time.

For example:

- RTO: 30 minutes.
- RPO: 5 minutes.

These are example targets. The actual values depend on business impact and architecture.

---

## 26. Capacity Planning and Back-of-the-Envelope Calculations

System design interviews often require approximate sizing.

### 26.1 Storage estimation

Let:

- $`N`$ = number of chunks.
- $`D`$ = embedding dimensions.
- $`B`$ = bytes per embedding value.

Raw vector storage:

```math
S = N \times D \times B
```

Example:

- 100 million chunks.
- 1,536 dimensions.
- 4 bytes per float32 value.

```math
S =
100,000,000 \times 1,536 \times 4
```

```math
S = 614.4 \text{ GB}
```

This excludes:

- ANN index overhead.
- Metadata.
- Replicas.
- Deleted-vector overhead.
- Storage engine overhead.
- Backups.

Actual provisioned capacity can be substantially higher.

### 26.2 Request volume

If the platform receives 100 million queries per day:

```math
QPS_{average} =
\frac{100,000,000}{86,400}
```

```math
QPS_{average}
\approx 1,157.4
```

Peak QPS may be several times the average, depending on traffic patterns.

### 26.3 Concurrency estimation

Using Little's Law:

```math
L = \lambda W
```

Where:

- $`L`$ = average number of requests in the system.
- $`\lambda`$ = arrival rate.
- $`W`$ = average time in the system.

If:

- Arrival rate = 500 requests/second.
- Average response time = 2 seconds.

Then:

```math
L = 500 \times 2 = 1,000
```

The system must support approximately 1,000 requests in flight on average at that operating point.

### 26.4 Storage growth

If the system adds 2 million chunks daily and each chunk requires an average of 8 KB of combined vector and metadata storage:

```math
DailyGrowth =
2,000,000 \times 8 \text{ KB}
```

```math
DailyGrowth \approx 16 \text{ GB}
```

This is an illustrative estimate. Real sizing must include index structures, replication, and storage compression.

---

## 27. Design Trade-Offs

There is no universally optimal RAG architecture.

| Decision     | Option A       | Option B              | Trade-off                              |
| ------------ | -------------- | --------------------- | -------------------------------------- |
| Deployment   | Monolith       | Microservices         | Simplicity vs independent scaling      |
| Storage      | Shared tables  | Dedicated databases   | Cost vs isolation                      |
| Retrieval    | Exact search   | ANN                   | Accuracy vs latency                    |
| Retrieval    | Dense          | Hybrid                | Semantic matching vs lexical precision |
| Ranking      | No reranker    | Cross-encoder         | Speed vs relevance                     |
| Generation   | Large model    | Small model           | Capability vs cost                     |
| Ingestion    | Synchronous    | Asynchronous          | Simplicity vs throughput               |
| Cache        | No cache       | Multi-layer cache     | Freshness vs performance               |
| Index update | In-place       | Versioned publication | Simplicity vs consistency              |
| Architecture | Fixed pipeline | Agentic pipeline      | Predictability vs flexibility          |

### Decision-making framework

For each architectural decision:

1. Define the requirement.
2. Identify constraints.
3. Measure the baseline.
4. Compare alternatives.
5. Evaluate failure behavior.
6. Evaluate cost.
7. Evaluate security.
8. Document the decision.
9. Revisit when workload changes.

---

## 28. Advanced System Design Interview Problems

### Problem 1: Design a ChatGPT-style enterprise RAG assistant

Requirements:

- Multi-turn conversations.
- Document retrieval.
- Source citations.
- User authentication.
- Tenant isolation.
- Streaming responses.

Discuss:

- Conversation storage.
- Context-window management.
- Retrieval strategy.
- Message ordering.
- Prompt versioning.
- Cache design.
- Authorization.
- Latency budgets.
- Streaming failure handling.

### Problem 2: Design a RAG platform for 100 million documents

Discuss:

- Object storage.
- Ingestion queue.
- Distributed extraction.
- Embedding throughput.
- Vector database sharding.
- Keyword indexes.
- Index versioning.
- Replication.
- Storage estimation.
- Reindexing strategy.

### Problem 3: Design multi-tenant RAG for 10,000 customers

Discuss:

- Tenant identity.
- Shared versus dedicated storage.
- Document-level permissions.
- Tenant-aware caching.
- Fair scheduling.
- Hot tenants.
- Billing and quotas.
- Cross-tenant isolation testing.

### Problem 4: Design a RAG system with a two-second latency target

Discuss:

- Query transformation.
- Parallel retrieval.
- ANN search.
- Reranking.
- Context compression.
- Model selection.
- Token budgets.
- Streaming.
- Caching.
- p95 and p99 measurement.

### Problem 5: Design a highly available RAG system

Discuss:

- Replication.
- Failover.
- Circuit breakers.
- Model fallback.
- Index recovery.
- Queue durability.
- RTO and RPO.
- Disaster recovery.
- Data consistency.

### Problem 6: Design a secure agentic RAG platform

Discuss:

- Instruction hierarchy.
- Indirect prompt injection.
- Tool allowlists.
- Least privilege.
- Human approval.
- Memory isolation.
- Tenant authorization.
- Audit logging.
- Bounded agent execution.

### Problem 7: Design document deletion across distributed indexes

Discuss:

- Revocation.
- Tombstones.
- Event delivery.
- Vector deletion.
- Keyword deletion.
- Cache invalidation.
- Backups.
- Retention requirements.
- Completion verification.

### Problem 8: Design RAG with multiple LLM providers

Discuss:

- LLM gateway.
- Model capability routing.
- Provider health.
- Circuit breakers.
- Token budgets.
- Cost-aware routing.
- Data residency.
- Response compatibility.
- Fallback behavior.

---

## 29. System Design Interview Answer Framework

Use the following structure when answering RAG system-design questions.

### Step 1: Clarify requirements

Ask about:

- User count.
- Tenant count.
- Document count.
- Query volume.
- Latency.
- Availability.
- Security.
- Data retention.
- Supported document types.

### Step 2: Estimate scale

Calculate:

- Daily queries.
- Peak QPS.
- Concurrent requests.
- Document storage.
- Chunk count.
- Vector storage.
- Embedding throughput.
- Inference token volume.

### Step 3: Define APIs

Example endpoints:

```http
POST   /api/documents
GET    /api/documents/:id
DELETE /api/documents/:id

POST   /api/query
POST   /api/query/stream

GET    /api/conversations/:id
GET    /api/conversations/:id/messages

POST   /api/feedback
GET    /api/usage
```

### Step 4: Design data models

Identify:

- Tenant.
- User.
- Knowledge base.
- Document.
- Document version.
- Chunk.
- Embedding.
- Conversation.
- Message.
- Prompt version.
- Evaluation result.

### Step 5: Draw the architecture

Separate:

- Ingestion plane.
- Query plane.
- Storage layer.
- Model layer.
- Security layer.
- Observability layer.

### Step 6: Explain critical algorithms

Discuss:

- Chunking.
- Embedding.
- ANN.
- Hybrid search.
- RRF.
- Reranking.
- Context compression.
- Cache key generation.

### Step 7: Explain scaling

Discuss:

- Sharding.
- Replication.
- Queue-based workers.
- Autoscaling.
- Tenant isolation.
- Cache architecture.

### Step 8: Explain failure handling

Discuss:

- Retries.
- Timeouts.
- Circuit breakers.
- Dead-letter queues.
- Fallbacks.
- Recovery.

### Step 9: Explain trade-offs

Discuss:

- Cost.
- Latency.
- Accuracy.
- Availability.
- Security.
- Operational complexity.

### Step 10: Explain monitoring

Discuss:

- SLIs and SLOs.
- Retrieval quality.
- Answer quality.
- Latency.
- Cost.
- Security events.

---

## 30. Production Readiness Checklist

### Architecture

- [ ] Ingestion and query planes are separated.
- [ ] Services have clear responsibilities.
- [ ] APIs have versioned contracts.
- [ ] Critical dependencies have health checks.
- [ ] Workloads can scale independently.

### Ingestion

- [ ] Upload validation exists.
- [ ] Object storage is durable.
- [ ] Ingestion is asynchronous.
- [ ] Processing is idempotent.
- [ ] Retries are bounded.
- [ ] Dead-letter queues exist.
- [ ] Embedding is batched.
- [ ] Index publication is versioned.

### Retrieval

- [ ] Hybrid search is supported where needed.
- [ ] ANN parameters are benchmarked.
- [ ] Candidate depth is tuned.
- [ ] Reranking is bounded.
- [ ] Distributed search has failure handling.
- [ ] Retrieval respects permissions.

### Multi-tenancy

- [ ] Tenant identity is trusted.
- [ ] Tenant filters are enforced.
- [ ] Document-level authorization exists.
- [ ] Cache keys include authorization scope.
- [ ] Cross-tenant tests are automated.
- [ ] Tenant quotas are implemented.

### Consistency

- [ ] Document versions are immutable.
- [ ] Index versions are tracked.
- [ ] Publication is controlled.
- [ ] Stale entries are not served.
- [ ] Revocation is immediate at the authorization layer.
- [ ] Deletion events are recoverable.

### Generation

- [ ] Prompt versions are recorded.
- [ ] Model configuration is versioned.
- [ ] Context size is bounded.
- [ ] Output schemas are validated.
- [ ] Citations are checked.
- [ ] Insufficient evidence is handled.

### Reliability

- [ ] Timeouts are propagated.
- [ ] Retries use backoff and jitter.
- [ ] Circuit breakers exist.
- [ ] Fallback behavior is defined.
- [ ] Backpressure is implemented.
- [ ] Recovery procedures are tested.

### Cost and performance

- [ ] Token budgets exist.
- [ ] Query latency is measured by stage.
- [ ] Cache hit rate is monitored.
- [ ] Embedding reuse is implemented where safe.
- [ ] Worker autoscaling is configured.
- [ ] Storage growth is monitored.
- [ ] Cost per request is measured.

### Security and operations

- [ ] Authentication and authorization are enforced.
- [ ] Secrets are managed securely.
- [ ] Prompt injection tests exist.
- [ ] Tools use least privilege.
- [ ] Audit logging exists.
- [ ] Sensitive telemetry is controlled.
- [ ] SLOs and alerts are defined.
- [ ] Disaster recovery is tested.

---

## 31. Final Enterprise RAG Reference Architecture

```text
                           CLIENT LAYER
                                |
                                v
                          API GATEWAY
                                |
                                v
                     IDENTITY AND POLICY LAYER
                                |
                                v
                       QUERY ORCHESTRATOR
                                |
                 +--------------+--------------+
                 |              |              |
                 v              v              v
              CACHE       QUERY PLANNER    RATE LIMITER
                                |
                                v
                         RETRIEVAL LAYER
                                |
                 +--------------+--------------+
                 |                             |
                 v                             v
           VECTOR SEARCH                 KEYWORD SEARCH
                 |                             |
                 +--------------+--------------+
                                |
                                v
                           RERANKING
                                |
                                v
                        CONTEXT CONSTRUCTION
                                |
                                v
                          LLM GATEWAY
                                |
                                v
                         MODEL PROVIDERS
                                |
                                v
                      OUTPUT AND CITATION
                           VALIDATION
                                |
                                v
                           RESPONSE API


                         INGESTION LAYER

                        DOCUMENT SOURCES
                                |
                                v
                           UPLOAD API
                                |
                                v
                          OBJECT STORAGE
                                |
                                v
                           EVENT BROKER
                                |
                                v
                       WORKFLOW ORCHESTRATOR
                                |
                 +--------------+--------------+
                 |              |              |
                 v              v              v
              EXTRACTOR        OCR          METADATA
                 |              |              |
                 +--------------+--------------+
                                |
                                v
                             CHUNKING
                                |
                                v
                            EMBEDDINGS
                                |
                                v
                           INDEX BUILDER
                                |
                 +--------------+--------------+
                 |                             |
                 v                             v
             VECTOR INDEX                 KEYWORD INDEX
                 |                             |
                 +--------------+--------------+
                                |
                                v
                         INDEX VALIDATION
                                |
                                v
                       VERSION PUBLICATION


                       SHARED PLATFORM LAYER

         +--------------------+--------------------+
         |                    |                    |
         v                    v                    v
     SECURITY             OBSERVABILITY          GOVERNANCE
         |                    |                    |
         v                    v                    v
   Authorization          Tracing              Prompt Registry
   Tenant Isolation       Metrics              Version Control
   Encryption             Logs                 Evaluations
   Audit                  Alerts                Rollback
   Secret Management      SLOs                 Approvals
```

---

## 32. Final Takeaways

1. Production RAG is a distributed system, not simply a vector database connected to an LLM.
2. Separate ingestion and query workloads.
3. Design multi-tenancy around trusted identity and resource-level authorization.
4. Use asynchronous, idempotent ingestion pipelines.
5. Use sharding and replication for distributed retrieval at scale.
6. Optimize retrieval using candidate selection, hybrid search, and reranking.
7. Build cache keys around authorization scope, model configuration, prompt version, and index freshness.
8. Use immutable document versions and controlled index publication.
9. Handle revocation before asynchronous physical deletion completes.
10. Apply timeouts, backpressure, circuit breakers, and controlled fallbacks.
11. Optimize cost without sacrificing correctness, security, or reliability.
12. Monitor both infrastructure performance and answer quality.
13. Test tenant isolation, prompt security, deletion, and recovery as first-class requirements.
14. Use measured workloads to choose architecture instead of adding complexity prematurely.

**The central engineering principle: design RAG as a secure, observable, versioned, distributed information system whose LLM is one component—not the system itself.**

---

## 33. References and Further Reading

### RAG and retrieval research

1. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
2. [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906)
3. [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction](https://arxiv.org/abs/2004.12832)
4. [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997)

### Distributed systems

5. [Designing Data-Intensive Applications](https://dataintensive.net/)
6. [Apache Kafka Documentation](https://kafka.apache.org/documentation/)
7. [PostgreSQL Documentation](https://www.postgresql.org/docs/)
8. [Redis Documentation](https://redis.io/docs/latest/)
9. [Kubernetes Documentation](https://kubernetes.io/docs/home/)

### Vector databases and search

10. [Qdrant Documentation](https://qdrant.tech/documentation/)
11. [Milvus Documentation](https://milvus.io/docs)
12. [Weaviate Documentation](https://docs.weaviate.io/)
13. [Elasticsearch Documentation](https://www.elastic.co/guide/index.html)
14. [FAISS Documentation](https://github.com/facebookresearch/faiss)

### LLM and RAG frameworks

15. [LangChain Documentation](https://docs.langchain.com/)
16. [LlamaIndex Documentation](https://docs.llamaindex.ai/)
17. [Haystack Documentation](https://docs.haystack.deepset.ai/)
18. [OpenAI API Documentation](https://platform.openai.com/docs/)

### Reliability, security, and observability

19. [Google Site Reliability Engineering](https://sre.google/sre-book/table-of-contents/)
20. [OpenTelemetry Documentation](https://opentelemetry.io/docs/)
21. [OWASP GenAI Security Project](https://genai.owasp.org/)
22. [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)

---

## RAG Documentation Series — Completion

**Chapter 36 complete: Advanced RAG System Design.**

The roadmap's final chapter is complete. The series now covers RAG fundamentals, ingestion, retrieval, generation, advanced architectures, evaluation, optimization, security, deployment, inference, distributed systems, reliability, privacy, prompt governance, and enterprise system design.
