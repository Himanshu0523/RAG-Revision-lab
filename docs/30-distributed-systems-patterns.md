
### 30. Distributed Systems Patterns for RAG

### 1. Why Distributed Systems Matter in RAG

A production RAG platform is rarely a single application. It typically consists of multiple independently deployed services:

- API gateway
- Authentication and authorization service
- Document ingestion service
- File storage
- Document processing workers
- Embedding service
- Vector database
- Metadata database
- Retrieval service
- Reranking service
- LLM inference service
- Cache
- Message broker
- Monitoring and observability services

These components communicate over networks and may fail independently.

### 1.1 Example distributed RAG architecture

```text
                    CLIENT
                       |
                       v
                 API GATEWAY
                       |
             Authentication Service
                       |
              Document Upload API
                       |
                       v
               OBJECT STORAGE
                       |
                       v
                 MESSAGE BROKER
                       |
          +------------+-------------+
          |            |             |
          v            v             v
     Extractor     OCR Worker    Metadata Worker
          |            |             |
          +------------+-------------+
                       |
                       v
                CHUNKING SERVICE
                       |
                       v
                EMBEDDING SERVICE
                       |
                       v
                VECTOR DATABASE
                       |
                       v
                RETRIEVAL SERVICE
                       |
                       v
                 RERANKER
                       |
                       v
                   LLM API
                       |
                       v
                   RESPONSE
```

The system must handle:

- Network failures.
- Duplicate messages.
- Partial processing.
- Worker crashes.
- Database failures.
- Out-of-order events.
- Concurrent updates.
- Retry storms.
- Inconsistent state across services.
- Message delivery delays.

Distributed systems patterns provide mechanisms to handle these problems.

---

### 2. CQRS — Command Query Responsibility Segregation

### 2.1 Definition

CQRS separates operations that modify application state from operations that read application state.

It introduces two logical models:

1. **Command model:** handles state-changing operations.
2. **Query model:** handles read-only operations.

Traditional CRUD combines both operations around the same data model.

CQRS separates them so each model can be optimized independently.

#### Traditional CRUD architecture

```text
             CLIENT
                |
                v
          APPLICATION
                |
                v
          SINGLE DATABASE
           /         \
        WRITE        READ
```

#### CQRS architecture

```text
                 CLIENT
                    |
             +------+------+
             |             |
             v             v
         COMMAND API   QUERY API
             |             |
             v             v
        WRITE MODEL    READ MODEL
             |             ^
             v             |
        WRITE DATABASE     |
             |             |
             v             |
          EVENTS -----------+
```

The write model is optimized for business rules and consistency.

The read model is optimized for queries, filtering, aggregation, and presentation.

### 2.2 Commands vs Queries

| Property       | Command                   | Query                  |
| -------------- | ------------------------- | ---------------------- |
| Purpose        | Change state              | Read state             |
| Side effects   | Possible                  | None intended          |
| Return value   | Result or acknowledgement | Data                   |
| Examples       | UploadDocument            | GetDocument            |
| Validation     | Business rules            | Query constraints      |
| Database       | Write model               | Read model             |
| Retry behavior | Requires idempotency      | Usually safe to repeat |

Examples in RAG:

**Commands**

```text
UploadDocument
DeleteDocument
ReprocessDocument
UpdateDocumentMetadata
PublishDocument
RevokeDocumentAccess
```

**Queries**

```text
GetDocument
SearchDocuments
GetIngestionStatus
GetDocumentChunks
GetKnowledgeBaseStatistics
```

### 2.3 CQRS in document ingestion

Suppose a user uploads a PDF.

The command side:

1. Validates the user.
2. Checks tenant permissions.
3. Stores the original file.
4. Creates a document record.
5. Publishes an ingestion event.
6. Returns an accepted response.

The query side:

1. Reads document metadata.
2. Reads ingestion status.
3. Returns indexing progress.
4. Exposes document information to the frontend.

The upload request should not need to wait for OCR, chunking, embedding, and indexing to finish.

Example response:

```json
{
  "document_id": "doc_123",
  "status": "queued",
  "message": "Document accepted for processing"
}
```

The frontend can query ingestion status separately.

### 2.4 Python implementation

```python
from dataclasses import dataclass
from uuid import uuid4


@dataclass
class UploadDocumentCommand:
    tenant_id: str
    user_id: str
    filename: str
    storage_key: str


class DocumentCommandHandler:

    def __init__(self, repository, event_publisher):
        self.repository = repository
        self.event_publisher = event_publisher

    async def handle(self, command: UploadDocumentCommand):

        document_id = str(uuid4())

        document = {
            "id": document_id,
            "tenant_id": command.tenant_id,
            "user_id": command.user_id,
            "filename": command.filename,
            "storage_key": command.storage_key,
            "status": "queued"
        }

        await self.repository.create(document)

        await self.event_publisher.publish(
            "document.uploaded",
            {
                "document_id": document_id,
                "tenant_id": command.tenant_id
            }
        )

        return {
            "document_id": document_id,
            "status": "queued"
        }
```

Query handler:

```python
class DocumentQueryHandler:

    def __init__(self, repository):
        self.repository = repository

    async def get_document(
        self,
        tenant_id: str,
        document_id: str
    ):

        return await self.repository.find_one({
            "id": document_id,
            "tenant_id": tenant_id
        })
```

Notice that the query explicitly scopes the read to the tenant.

### 2.5 CQRS read-model synchronization

A read model may be updated asynchronously from events.

```text
DocumentUploaded
       |
       v
Write Database
       |
       v
DocumentUploaded Event
       |
       v
Projection Consumer
       |
       v
Read Database
```

This introduces **eventual consistency**.

A command may succeed before the corresponding query model reflects the change.

For example:

```text
T1: Upload document
T2: Write model commits
T3: Upload API returns success
T4: Projection consumer receives event
T5: Read model updates
```

Between T3 and T5, a status query may return an older value.

The application must distinguish:

- Command accepted.
- Command committed.
- Projection updated.
- Processing completed.

### 2.6 When to use CQRS

Use CQRS when:

- Read and write workloads have different scaling requirements.
- Read queries are significantly more complex than writes.
- Multiple projections are needed.
- Asynchronous workflows are already present.
- Read models require denormalization.
- Different services need different representations of the same information.

Avoid unnecessary CQRS when a simple CRUD service is sufficient. Separate models introduce operational complexity, synchronization requirements, and additional failure modes.

---

### 3. Saga Pattern

### 3.1 The distributed transaction problem

Consider a document ingestion workflow:

1. Save document.
2. Extract text.
3. Generate chunks.
4. Generate embeddings.
5. Store vectors.
6. Update document status.

Each operation may belong to a different service or database.

A traditional database transaction cannot normally cover all these independent systems.

For example:

```text
Storage Service       SUCCESS
Extraction Service    SUCCESS
Chunking Service      SUCCESS
Embedding Service     SUCCESS
Vector Database       FAILURE
```

The workflow is now partially completed.

The Saga pattern coordinates a long-running business transaction using multiple local transactions.

Each step commits independently. If a later step fails, the system can execute compensating actions.

### 3.2 Saga definition

A Saga is a sequence of local transactions:

```math
S = T_1, T_2, T_3, \ldots, T_n
```

Each transaction $`T_i`$ has a possible compensating action $`C_i`$.

If transaction $`T_k`$ fails, compensation may execute in reverse order:

```math
C_{k-1}, C_{k-2}, \ldots, C_1
```

Compensation is a business operation, not necessarily a database rollback.

For example, deleting already-created vectors is a compensating action for failed indexing.

### 3.3 Saga architecture

```text
             SAGA ORCHESTRATOR
                     |
                     v
             T1: Store Document
                     |
                     v
             T2: Extract Content
                     |
                     v
             T3: Generate Chunks
                     |
                     v
             T4: Generate Embeddings
                     |
                     v
             T5: Store Vectors
                     |
                     v
             T6: Mark Completed
                     |
                     v
                  SUCCESS
```

Failure path:

```text
             T1: Store Document
                     |
                     v
             T2: Extract Content
                     |
                     v
             T3: Generate Chunks
                     |
                     v
             T4: Generate Embeddings
                     |
                     v
             T5: Store Vectors
                     |
                  FAILURE
                     |
                     v
             C4: Remove Embeddings
                     |
                     v
             C3: Remove Chunks
                     |
                     v
             C2: Mark Extraction Failed
                     |
                     v
             C1: Mark Document Failed
```

The actual compensation sequence depends on business requirements. For example, retaining extracted text for diagnostics may be preferable to deleting it.

### 3.4 Choreography vs Orchestration

There are two common Saga coordination approaches.

### A. Choreography

Services react to events published by other services.

```text
Document Service
       |
       | DocumentUploaded
       v
Extraction Service
       |
       | TextExtracted
       v
Chunking Service
       |
       | ChunksCreated
       v
Embedding Service
       |
       | EmbeddingsGenerated
       v
Vector Service
       |
       | VectorsIndexed
       v
Document Service
```

Advantages:

- Loose coupling.
- No central workflow coordinator.
- Services can evolve independently.
- Natural fit for event-driven architectures.

Disadvantages:

- Workflow logic becomes distributed.
- Difficult to understand the complete execution path.
- Event dependencies become harder to maintain.
- Compensation is more complicated.
- Cyclic event dependencies can emerge.

### B. Orchestration

A central orchestrator decides which operation executes next.

```text
                 SAGA ORCHESTRATOR
                  /      |       \
                 v       v        v
             Extract   Chunk   Embed
                 |       |        |
                 +-------+--------+
                         |
                         v
                     Vector DB
```

Advantages:

- Centralized workflow visibility.
- Easier timeout and retry management.
- Explicit compensation logic.
- Better support for long-running workflows.

Disadvantages:

- Orchestrator becomes important infrastructure.
- Requires durable workflow state.
- Can become tightly coupled to service contracts.

### Choreography vs Orchestration

| Property        | Choreography        | Orchestration              |
| --------------- | ------------------- | -------------------------- |
| Coordination    | Events              | Central coordinator        |
| Coupling        | Distributed         | Centralized workflow logic |
| Visibility      | Harder              | Easier                     |
| Debugging       | More complex        | More straightforward       |
| Compensation    | Distributed         | Explicitly managed         |
| Best suited for | Simple event chains | Complex workflows          |

For a multi-stage RAG ingestion pipeline, orchestration is often easier to operate because the workflow has explicit dependencies, retries, timeouts, and compensation policies.

### 3.5 Python Saga implementation

A simplified orchestrator:

```python
class IngestionSaga:

    def __init__(
        self,
        storage,
        extractor,
        chunker,
        embedder,
        vector_store
    ):
        self.storage = storage
        self.extractor = extractor
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store

    async def execute(self, document):

        state = {
            "document_id": document["id"],
            "completed_steps": []
        }

        try:

            await self.storage.save(document)
            state["completed_steps"].append("storage")

            text = await self.extractor.extract(document)
            state["completed_steps"].append("extraction")

            chunks = await self.chunker.create(text)
            state["completed_steps"].append("chunking")

            embeddings = await self.embedder.generate(chunks)
            state["completed_steps"].append("embedding")

            await self.vector_store.upsert(
                document["id"],
                chunks,
                embeddings
            )

            state["completed_steps"].append("indexing")

            return {
                "status": "completed",
                "state": state
            }

        except Exception as error:

            await self.compensate(state)

            return {
                "status": "failed",
                "error": str(error),
                "state": state
            }

    async def compensate(self, state):

        steps = state["completed_steps"]

        if "indexing" in steps:
            await self.vector_store.delete_document(
                state["document_id"]
            )

        if "embedding" in steps:
            await self.embedder.delete_for_document(
                state["document_id"]
            )

        if "chunking" in steps:
            await self.chunker.delete_for_document(
                state["document_id"]
            )
```

This is an educational skeleton. A production Saga must persist its execution state and compensation progress, make compensation idempotent, handle compensation failures, and support process restarts.

### 3.6 Saga state machine

A durable workflow can use states such as:

```text
PENDING
   |
   v
STORAGE_COMPLETED
   |
   v
EXTRACTION_COMPLETED
   |
   v
CHUNKING_COMPLETED
   |
   v
EMBEDDING_COMPLETED
   |
   v
INDEXING_COMPLETED
   |
   v
COMPLETED
```

Failure states:

```text
FAILED
COMPENSATING
COMPENSATION_FAILED
MANUAL_INTERVENTION_REQUIRED
```

Never assume that compensation always succeeds.

A compensation failure must be observable and recoverable.

---

### 4. Event-Driven Architecture (EDA)

### 4.1 Definition

Event-driven architecture organizes services around the production and consumption of events.

An event represents something that has already happened.

Examples:

```text
DocumentUploaded
DocumentValidated
TextExtracted
ChunksGenerated
EmbeddingsGenerated
VectorsIndexed
DocumentDeleted
```

Events are facts, not instructions.

Compare:

| Command            | Event                        |
| ------------------ | ---------------------------- |
| ExtractDocument    | DocumentExtractionRequested  |
| DeleteDocument     | DocumentDeleted              |
| GenerateEmbeddings | EmbeddingGenerationRequested |
| StoreVectors       | VectorsIndexed               |

A command asks a component to perform an action.

An event records that an action or state transition occurred.

### 4.2 Basic architecture

```text
                PRODUCER
                   |
                   v
              EVENT BROKER
              /     |     \
             v      v      v
          Consumer Consumer Consumer
             A        B       C
```

In RAG:

```text
Document API
     |
     v
Message Broker
     |
     +-----------> Extraction Worker
     |
     +-----------> Audit Consumer
     |
     +-----------> Notification Consumer
```

The document API does not need direct knowledge of every downstream service.

### 4.3 Event structure

A production event should carry metadata and a stable identity.

```json
{
  "event_id": "evt_01JXYZ",
  "event_type": "document.uploaded",
  "event_version": 1,
  "occurred_at": "2026-12-30T00:00:00Z",
  "producer": "document-service",
  "tenant_id": "tenant_123",
  "aggregate_id": "doc_456",
  "correlation_id": "req_789",
  "causation_id": null,
  "payload": {
    "document_id": "doc_456",
    "storage_key": "tenant_123/doc_456.pdf"
  }
}
```

Important fields:

- `event_id`: globally unique event identifier.
- `event_type`: event classification.
- `event_version`: schema version.
- `occurred_at`: event creation time.
- `producer`: producing service.
- `tenant_id`: tenant context.
- `aggregate_id`: entity associated with the event.
- `correlation_id`: identifies a complete workflow.
- `causation_id`: identifies the event or command that caused this event.
- `payload`: event-specific information.

Do not place raw confidential document content into a broker event unless there is a clear security and data-retention justification. Prefer references to protected object storage.

### 4.4 Event ordering

Distributed systems do not guarantee global event ordering.

For example:

```text
DocumentUploaded
DocumentDeleted
DocumentIndexed
```

If consumers process messages concurrently, `DocumentIndexed` could arrive after deletion.

The consumer must verify whether the event is still valid.

Useful techniques:

- Aggregate sequence numbers.
- Entity version checks.
- Partitioning by aggregate ID.
- Idempotent handlers.
- Tombstones or deletion markers.
- Version-aware upserts.

Example:

```python
async def handle_indexing_event(event, repository):

    document = await repository.get(event["document_id"])

    if document is None:
        return

    if document["status"] == "deleted":
        return

    if event["document_version"] != document["version"]:
        return

    await index_document(event)
```

A real implementation must make the state check and indexing operation safe against concurrent changes, for example by using conditional updates or version-aware writes.

### 4.5 Event broker choices

| Technology     | Main strengths                                   | Common use                                |
| -------------- | ------------------------------------------------ | ----------------------------------------- |
| Apache Kafka   | Distributed durable log, high throughput, replay | Large-scale ingestion and event streaming |
| RabbitMQ       | Flexible routing and acknowledgement patterns    | Task queues and service messaging         |
| Redis Streams  | Lightweight stream processing                    | Smaller event workloads                   |
| AWS SQS        | Managed queue service                            | Asynchronous cloud workflows              |
| Google Pub/Sub | Managed messaging and subscriptions              | Cloud event pipelines                     |
| NATS JetStream | Lightweight messaging with persistence           | Low-latency distributed messaging         |

The correct broker depends on delivery requirements, throughput, retention, operational skills, and infrastructure constraints.

---

### 5. Event Sourcing

### 5.1 Definition

Event sourcing stores state changes as an append-only sequence of events instead of storing only the latest state.

Traditional persistence:

```text
documents table

document_id | status
------------|------------
doc_123     | indexed
```

Event-sourced persistence:

```text
document_events

event_id | document_id | event_type
---------|-------------|--------------------
1        | doc_123     | DocumentUploaded
2        | doc_123     | TextExtracted
3        | doc_123     | ChunksCreated
4        | doc_123     | EmbeddingsGenerated
5        | doc_123     | VectorsIndexed
```

Current state is reconstructed by replaying events or loading a snapshot and applying subsequent events.

### 5.2 Event replay

Let the initial state be $`S_0`$, and let events be $`E_1, E_2, \ldots, E_n`$.

A state transition function applies each event:

```math
S_n = f(f(\ldots f(S_0,E_1),E_2)\ldots,E_n)
```

Example:

```python
def apply_event(state, event):

    event_type = event["type"]

    if event_type == "DocumentUploaded":
        state["status"] = "uploaded"

    elif event_type == "TextExtracted":
        state["status"] = "extracted"

    elif event_type == "ChunksCreated":
        state["status"] = "chunked"

    elif event_type == "EmbeddingsGenerated":
        state["status"] = "embedded"

    elif event_type == "VectorsIndexed":
        state["status"] = "indexed"

    elif event_type == "DocumentDeleted":
        state["status"] = "deleted"

    return state


def rebuild_document_state(events):

    state = {"status": "not_created"}

    for event in events:
        state = apply_event(state, event)

    return state
```

### 5.3 Event sourcing architecture

```text
          COMMAND
             |
             v
       COMMAND HANDLER
             |
             v
       EVENT VALIDATION
             |
             v
        EVENT STORE
             |
             v
        EVENT STREAM
          /       \
         v         v
    Projection   Projection
         |         |
         v         v
     Read DB    Analytics DB
```

### 5.4 Benefits

- Complete historical state transitions.
- Auditable workflow history.
- Ability to rebuild projections.
- Temporal debugging.
- Replay for new consumers.
- Clear record of business events.

### 5.5 Challenges

- Event schema evolution.
- Large event histories.
- Replay performance.
- Duplicate event processing.
- Snapshot management.
- Data retention.
- Privacy and deletion requirements.

Event sourcing does not automatically solve distributed consistency. It also does not mean every technical log should become a permanent business event.

### 5.6 Snapshots

Replaying millions of events can be expensive.

A snapshot stores state at a particular event version.

```text
E1 -> E2 -> E3 -> E4 -> E5 -> E6
                  |
                  v
             SNAPSHOT S4
                  |
                  v
             E5 -> E6
```

Reconstruction becomes:

```math
S_6 = apply(apply(S_4,E_5),E_6)
```

Snapshots are optimizations. The event history remains the authoritative source.

### 5.7 Event sourcing vs audit logging

| Property          | Event Sourcing                | Audit Logging            |
| ----------------- | ----------------------------- | ------------------------ |
| Primary purpose   | Reconstruct application state | Record actions           |
| Events            | State-transition facts        | User/system activity     |
| State derivation  | Yes                           | Not necessarily          |
| Replay            | Core capability               | Usually not              |
| Schema importance | Very high                     | High                     |
| Typical example   | Document lifecycle            | User downloaded document |

---

### 6. Transactional Outbox Pattern

### 6.1 The dual-write problem

Consider this code:

```python
await database.insert_document(document)

await kafka.publish(
    "document.uploaded",
    event
)
```

Two independent operations occur:

1. Database write.
2. Broker publish.

What if the database write succeeds but broker publishing fails?

```text
Database: SUCCESS
Kafka: FAILURE
```

The document exists, but no ingestion event is published.

The opposite ordering is also unsafe:

```text
Kafka: SUCCESS
Database: FAILURE
```

A worker may receive an event for a document that was never committed.

This is the dual-write problem.

### 6.2 Outbox solution

The transactional outbox stores the business record and an event record in the same database transaction.

```text
             APPLICATION
                  |
                  v
           DATABASE TRANSACTION
             /           \
            v             v
      Document Row    Outbox Row
             \           /
              \         /
               COMMIT
                  |
                  v
            OUTBOX PUBLISHER
                  |
                  v
              MESSAGE BROKER
                  |
                  v
               CONSUMERS
```

If the transaction commits, both records exist.

If it rolls back, neither record exists.

### 6.3 Outbox schema

```sql
CREATE TABLE outbox_events (
    event_id UUID PRIMARY KEY,
    aggregate_id UUID NOT NULL,
    event_type VARCHAR(150) NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    published_at TIMESTAMPTZ,
    attempts INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX idx_outbox_unpublished
ON outbox_events(created_at)
WHERE published_at IS NULL;
```

### 6.4 Atomic business write

```sql
BEGIN;

INSERT INTO documents (
    id,
    tenant_id,
    filename,
    status
)
VALUES (
    'doc-123',
    'tenant-1',
    'report.pdf',
    'queued'
);

INSERT INTO outbox_events (
    event_id,
    aggregate_id,
    event_type,
    payload
)
VALUES (
    'evt-123',
    'doc-123',
    'document.uploaded',
    '{"document_id":"doc-123"}'
);

COMMIT;
```

The database guarantees atomicity for these two inserts because they share one transaction.

### 6.5 Outbox publisher

A publisher periodically claims unpublished records and sends them to the broker.

Simplified PostgreSQL claim query:

```sql
BEGIN;

SELECT *
FROM outbox_events
WHERE published_at IS NULL
ORDER BY created_at
FOR UPDATE SKIP LOCKED
LIMIT 100;

-- Application publishes claimed records.

COMMIT;
```

This query is only part of a complete implementation. A production publisher should use a lease or claim state, commit the claim before network publishing, and safely recover expired claims after worker crashes.

Never hold a database transaction open across a slow broker network request unless the design explicitly accepts the resulting lock and connection costs.

### 6.6 The duplicate publishing problem

Consider:

```text
1. Publisher sends event.
2. Broker accepts event.
3. Publisher crashes.
4. Database row is still marked unpublished.
5. Publisher restarts.
6. Same event is sent again.
```

The outbox pattern generally provides reliable eventual publication, not automatic exactly-once delivery to every consumer.

Therefore:

- Events need stable IDs.
- Consumers need idempotency.
- Publisher state must be recoverable.
- Broker acknowledgement and outbox updates must be handled carefully.

### 6.7 CDC-based outbox

Change Data Capture can read committed outbox rows from the database transaction log and publish them to a broker.

Example architecture:

```text
Application
    |
    v
PostgreSQL Transaction
    |
    v
Outbox Table
    |
    v
WAL / Transaction Log
    |
    v
CDC Connector
    |
    v
Kafka
    |
    v
Consumers
```

A common implementation uses Debezium with Kafka Connect.

CDC reduces the need for polling but introduces connector operations, offset management, schema compatibility, and monitoring requirements.

---

### 7. Idempotency

### 7.1 Definition

An operation is idempotent if repeating it produces the same intended result as performing it once.

Mathematically:

```math
f(f(x)) = f(x)
```

Distributed systems frequently retry operations because they cannot always determine whether a previous request succeeded.

For example:

```text
Worker sends embedding request.
Embedding service processes request.
Network connection times out.
Worker retries.
```

Without idempotency, the retry may create duplicate chunks, vectors, billing records, or notifications.

### 7.2 Idempotency in RAG

| Operation            | Idempotency requirement                                   |
| -------------------- | --------------------------------------------------------- |
| Document upload      | Prevent duplicate logical uploads                         |
| Text extraction      | Same document version should not create duplicate results |
| Chunk generation     | Stable chunk identities                                   |
| Embedding generation | Avoid duplicate records and unnecessary cost              |
| Vector upsert        | Repeated upsert should converge to intended state         |
| Document deletion    | Repeated deletion should be safe                          |
| Billing              | Never charge twice for one logical operation              |

### 7.3 Idempotency key

A client can send a unique idempotency key:

```http
POST /api/documents
Idempotency-Key: 7e8f6c9a-1234
```

The backend stores:

```text
idempotency_key
request_hash
response_body
status
created_at
```

If the same key and equivalent request are submitted again, return the stored result.

If the same key is reused with a different request payload, reject it.

### 7.4 Python implementation

```python
import hashlib
import json


class IdempotencyService:

    def __init__(self, repository):
        self.repository = repository

    async def execute(
        self,
        key,
        request_payload,
        operation
    ):

        request_hash = hashlib.sha256(
            json.dumps(
                request_payload,
                sort_keys=True
            ).encode()
        ).hexdigest()

        existing = await self.repository.get(key)

        if existing:

            if existing["request_hash"] != request_hash:
                raise ValueError(
                    "Idempotency key reused with different payload"
                )

            if existing["status"] == "completed":
                return existing["response"]

            raise RuntimeError(
                "Request with this key is still processing"
            )

        await self.repository.create({
            "key": key,
            "request_hash": request_hash,
            "status": "processing"
        })

        try:

            response = await operation()

            await self.repository.complete(
                key,
                response
            )

            return response

        except Exception:
            await self.repository.mark_retryable_failure(key)
            raise
```

This is illustrative. A production implementation needs atomic key reservation, uniqueness constraints, lease expiration, concurrency handling, and a clearly defined retry policy.

### 7.5 Stable vector IDs

A common strategy is to derive chunk IDs from stable document identity and version.

```python
import hashlib


def generate_chunk_id(
    tenant_id,
    document_id,
    document_version,
    chunk_index
):

    raw = (
        f"{tenant_id}:"
        f"{document_id}:"
        f"{document_version}:"
        f"{chunk_index}"
    )

    return hashlib.sha256(
        raw.encode()
    ).hexdigest()
```

Then use an upsert:

```python
await vector_db.upsert(
    id=chunk_id,
    vector=embedding,
    metadata={
        "tenant_id": tenant_id,
        "document_id": document_id,
        "document_version": document_version
    }
)
```

This makes repeated indexing of the same version and chunk converge on the same vector identity.

A changed document version should produce different identities or an explicitly managed replacement strategy.

---

### 8. Distributed Transactions

### 8.1 Definition

A distributed transaction attempts to maintain a coordinated transactional outcome across multiple independent resources.

For example:

```text
Document Database
       |
       v
Vector Database
       |
       v
Object Storage
       |
       v
Message Broker
```

A failure in one resource can leave the overall workflow partially completed.

Traditional ACID transactions apply within a transactional database boundary. They do not automatically extend across unrelated databases and services.

### 8.2 Two-Phase Commit (2PC)

Two-Phase Commit is a distributed transaction protocol with two main phases.

### Phase 1: Prepare

The coordinator asks each participant whether it can commit.

```text
Coordinator
    |
    +---- PREPARE ----> Database A
    |
    +---- PREPARE ----> Database B
    |
    +---- PREPARE ----> Database C
```

Participants prepare and vote:

```text
Database A: READY
Database B: READY
Database C: READY
```

### Phase 2: Commit or Abort

If all participants vote READY:

```text
Coordinator
    |
    +---- COMMIT ----> Database A
    |
    +---- COMMIT ----> Database B
    |
    +---- COMMIT ----> Database C
```

If a participant votes NO, the coordinator requests abort.

### 8.3 2PC limitations

- Coordinator failure can block participants.
- Participants may hold locks while waiting.
- Recovery is complicated.
- Latency increases with network round trips.
- Not every database or external service supports XA transactions.
- Long-running workflows are a poor fit.

2PC is more appropriate for short-lived transactions involving compatible transactional resources.

It is generally not the preferred coordination model for an ingestion pipeline involving OCR, external embedding APIs, object storage, and vector databases.

### 8.4 Saga vs 2PC

| Property         | Two-Phase Commit                   | Saga                           |
| ---------------- | ---------------------------------- | ------------------------------ |
| Atomicity        | Coordinated atomic commit          | Business-level compensation    |
| Duration         | Usually short                      | Can be long-running            |
| Locking          | May hold locks                     | Independent local commits      |
| Failure recovery | Protocol recovery                  | Retry and compensation         |
| External APIs    | Poor fit                           | Better fit                     |
| Availability     | Can block                          | Can continue with recovery     |
| Best suited for  | Compatible transactional resources | Distributed business workflows |

### 8.5 Practical RAG strategy

A common approach:

- Use ACID transactions inside each service database.
- Use transactional outbox for event publication.
- Use idempotent consumers.
- Use Saga orchestration for long-running workflows.
- Use reconciliation jobs to detect inconsistent states.

Do not attempt to make every service participate in one global transaction.

---

### 9. Consistency Models

### 9.1 Why consistency matters

Suppose a user uploads a document and immediately asks a question about it.

The document record exists, but the vector index has not been updated.

The application may return no results even though the upload request succeeded.

This is a consistency problem across independently updated systems.

### 9.2 Strong consistency

A read always observes the latest successfully committed write according to the system's consistency guarantees.

Example:

```text
WRITE: Document status = indexed
READ:  Document status = indexed
```

Strong consistency is useful when stale data would violate a critical business rule.

It can require coordination and may increase latency or reduce availability during partitions, depending on the system.

### 9.3 Eventual consistency

Replicas or projections may temporarily disagree, but converge if updates stop and processing succeeds.

```text
T1: Write database updated
T2: Read replica still stale
T3: Event published
T4: Projection updated
T5: Read model converges
```

Eventual consistency is common in RAG systems because indexing and embedding generation are asynchronous.

### 9.4 Read-your-writes consistency

A user should be able to observe their own successful writes.

Possible implementation:

1. Return the document ID and ingestion state.
2. Track the last completed ingestion stage.
3. Allow queries to wait for a specific version.
4. Provide a temporary read-your-writes path.
5. Return an explicit not-yet-indexed response when appropriate.

### 9.5 Monotonic reads

A client should not observe an older state after it has already observed a newer state.

For example:

```text
Request 1: status = embedding
Request 2: status = extraction
```

This can happen if reads are served by replicas at different replication positions.

Solutions include:

- Sticky reads.
- Version numbers.
- Read-your-writes tokens.
- Monotonic version checks in the client.

### 9.6 Consistency comparison

| Model                | Guarantee                              | Example                     |
| -------------------- | -------------------------------------- | --------------------------- |
| Strong consistency   | Reads reflect committed latest state   | Permission revocation check |
| Eventual consistency | Replicas converge eventually           | Vector index update         |
| Read-your-writes     | User sees own completed writes         | Uploaded document status    |
| Monotonic reads      | No backward movement in observed state | Ingestion progress          |
| Causal consistency   | Causally related events remain ordered | Upload before indexing      |

### 9.7 Version-based consistency

Assign a monotonically increasing version to each document.

```json
{
  "document_id": "doc_123",
  "version": 7,
  "status": "indexed"
}
```

A query can request a minimum indexed version:

```json
{
  "document_id": "doc_123",
  "minimum_version": 7
}
```

The retrieval service can:

- Serve version 7 or later.
- Wait for indexing.
- Return a retryable response.
- Explain that the requested version is not yet searchable.

This prevents the system from silently treating an older index as current.

### 9.8 Vector and metadata consistency

The metadata database and vector database are often updated separately.

Potential inconsistency:

```text
Metadata DB:
Document status = deleted

Vector DB:
Document vectors still present
```

A robust deletion workflow should:

1. Mark the document as deleted or inaccessible.
2. Prevent retrieval authorization immediately.
3. Publish a deletion event through an outbox.
4. Delete vector records asynchronously.
5. Delete or expire related caches.
6. Verify deletion through reconciliation.
7. Record completion.

The authorization layer must not depend solely on asynchronous vector deletion for access control.

---

### 10. Message Queues

### 10.1 Definition

A message queue decouples producers from consumers.

The producer publishes a task or message. A consumer processes it independently.

```text
PRODUCER
   |
   v
MESSAGE QUEUE
   |
   v
CONSUMER
   |
   v
RESULT
```

In RAG, queues are useful for:

- PDF extraction.
- OCR.
- Chunking.
- Embedding generation.
- Vector indexing.
- Document deletion.
- Reprocessing.
- Evaluation jobs.

### 10.2 Why use queues?

### Decoupling

The upload service does not need to wait for all processing services.

### Buffering

The queue absorbs bursts of incoming workloads.

### Independent scaling

Embedding workers can scale independently from OCR workers.

### Retry handling

Transient failures can be retried without requiring the client to resubmit the original request.

### Load management

Consumers can process work at a controlled rate.

### 10.3 Queue-based ingestion architecture

```text
                UPLOAD API
                    |
                    v
                 QUEUE
                    |
           +--------+--------+
           |                 |
           v                 v
      OCR WORKER       EXTRACTION WORKER
           |                 |
           +--------+--------+
                    |
                    v
               CHUNK QUEUE
                    |
                    v
              CHUNK WORKERS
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
              VECTOR DATABASE
```

A production design should separate queues by workload when they have different resource profiles and service-level requirements.

### 10.4 Queue vs event stream

| Property          | Task Queue                       | Event Stream                |
| ----------------- | -------------------------------- | --------------------------- |
| Main purpose      | Distribute work                  | Publish event history       |
| Consumption       | Usually competing workers        | Independent consumer groups |
| Replay            | Depends on broker                | Often a core capability     |
| Message retention | Often until acknowledged/expired | Configurable retention      |
| Example           | Process this PDF                 | DocumentUploaded            |
| Common systems    | RabbitMQ, SQS                    | Kafka, Pulsar               |

These are conceptual distinctions, not absolute product boundaries. Many brokers support both queue-like and stream-like behavior.

### 10.5 Consumer acknowledgement

A consumer should acknowledge a message only after the required durable operation succeeds.

```python
async def consume(message):

    try:

        await process_document(message.payload)

        await message.ack()

    except TemporaryProcessingError:

        await message.retry()

    except PermanentProcessingError:

        await message.reject(
            requeue=False
        )
```

The exact acknowledgement and retry APIs depend on the broker.

Do not acknowledge before processing is durable. Otherwise, a worker crash can cause message loss.

### 10.6 At-most-once, at-least-once, and effectively-once processing

| Delivery model   | Meaning                                                            | Main risk            |
| ---------------- | ------------------------------------------------------------------ | -------------------- |
| At-most-once     | Message is delivered zero or one time                              | Loss                 |
| At-least-once    | Message is delivered one or more times                             | Duplicates           |
| Exactly-once     | Defined processing outcome occurs once within a supported boundary | Scope limitations    |
| Effectively-once | Retries and duplicates converge to one logical result              | Requires idempotency |

In many distributed applications, at-least-once delivery plus idempotent processing is the practical design.

A broker's exactly-once feature does not automatically make external API calls, database writes, vector indexing, and notifications globally exactly-once.

---

### 11. Dead-Letter Queues (DLQ)

### 11.1 Definition

A Dead-Letter Queue stores messages that cannot be processed successfully under the configured retry policy.

Example:

```text
                 MAIN QUEUE
                     |
                     v
                   WORKER
                     |
             +-------+-------+
             |               |
             v               v
          SUCCESS          FAILURE
             |               |
             v               v
          ACKNOWLEDGE     RETRY POLICY
                             |
                    +--------+--------+
                    |                 |
                    v                 v
                 RETRY             MAX RETRIES
                                      |
                                      v
                                    DLQ
```

### 11.2 Why messages reach DLQ

- Corrupt PDF.
- Unsupported file type.
- Invalid event schema.
- Missing object-storage reference.
- Permanent permission error.
- Incompatible embedding dimensions.
- Repeated downstream failure.
- Malformed metadata.
- Unrecoverable application bug.

### 11.3 Retry classification

Not all errors should be retried.

| Error                        | Retry?                       | Reason                         |
| ---------------------------- | ---------------------------- | ------------------------------ |
| Network timeout              | Yes                          | May be transient               |
| HTTP 429                     | Yes, respect retry guidance  | Rate limit                     |
| HTTP 503                     | Usually                      | Temporary unavailability       |
| Invalid PDF                  | No                           | Permanent input problem        |
| Unsupported file format      | No                           | Permanent input problem        |
| Missing authorization        | Usually no                   | Requires permission correction |
| Invalid embedding dimensions | No until configuration fixed | Contract mismatch              |
| Database connection reset    | Yes                          | Potentially transient          |

### 11.4 Exponential backoff

A common retry schedule is:

```math
d_n = \min(d_{\max},d_0 \cdot 2^n)
```

Where:

- $`d_0`$ = initial delay.
- $`n`$ = retry number.
- $`d_{\max}`$ = maximum delay.

Add random jitter to avoid synchronized retry storms.

One full-jitter strategy:

```math
d_n = U(0,\min(d_{\max},d_0 \cdot 2^n))
```

Where $`U(a,b)`$ is a uniform random value between $`a`$ and $`b`$.

Example:

```python
import random


def retry_delay(
    attempt,
    base_delay=1,
    max_delay=60
):

    upper_bound = min(
        max_delay,
        base_delay * (2 ** attempt)
    )

    return random.uniform(0, upper_bound)
```

### 11.5 DLQ message metadata

Store enough information to diagnose and replay the message.

```json
{
  "original_event_id": "evt_123",
  "event_type": "document.embedding.requested",
  "document_id": "doc_123",
  "tenant_id": "tenant_123",
  "attempts": 5,
  "first_failed_at": "2026-12-30T00:00:00Z",
  "last_failed_at": "2026-12-30T00:05:00Z",
  "error_code": "EMBEDDING_PROVIDER_TIMEOUT",
  "error_message": "Provider request timed out",
  "correlation_id": "req_123"
}
```

Avoid storing raw document contents, secrets, or unnecessary PII in DLQ records.

### 11.6 DLQ replay

A safe replay workflow:

1. Inspect the failure.
2. Determine whether the cause has been fixed.
3. Validate the event schema.
4. Confirm that the document version is still current.
5. Confirm that the tenant remains authorized.
6. Reprocess with the same logical idempotency identity where appropriate.
7. Record the replay attempt.
8. Monitor the resulting workflow.

Do not blindly replay all DLQ messages. A deletion event, stale indexing event, or revoked-permission event may no longer be valid.

---

### 12. Ingestion Workflow Orchestration

### 12.1 Why orchestration is important

RAG ingestion is a long-running workflow involving multiple services.

A simple linear implementation is insufficient when:

- A worker crashes.
- A document is updated during processing.
- An embedding provider becomes unavailable.
- A vector database is temporarily down.
- A tenant reaches a quota.
- A file must be reprocessed.
- A document is deleted during indexing.

The orchestration layer manages the lifecycle and recovery of these operations.

### 12.2 Complete ingestion workflow

```text
                DOCUMENT UPLOAD
                       |
                       v
               VALIDATE REQUEST
                       |
                       v
               STORE ORIGINAL FILE
                       |
                       v
             CREATE DOCUMENT RECORD
                       |
                       v
                PUBLISH OUTBOX
                       |
                       v
                 EXTRACT CONTENT
                       |
                       v
             CLASSIFY DOCUMENT TYPE
                       |
              +--------+--------+
              |                 |
              v                 v
           TEXT PDF          SCANNED PDF
              |                 |
              v                 v
        TEXT EXTRACTION         OCR
              |                 |
              +--------+--------+
                       |
                       v
                 NORMALIZATION
                       |
                       v
                   CHUNKING
                       |
                       v
              CHUNK VALIDATION
                       |
                       v
             EMBEDDING GENERATION
                       |
                       v
              VECTOR VALIDATION
                       |
                       v
                 VECTOR UPSERT
                       |
                       v
              METADATA UPDATE
                       |
                       v
              MARK INDEXED
                       |
                       v
                  COMPLETED
```

### 12.3 Workflow state model

Example states:

| State           | Meaning                                  |
| --------------- | ---------------------------------------- |
| `uploaded`    | Original file stored                     |
| `queued`      | Waiting for worker                       |
| `validating`  | Input validation in progress             |
| `extracting`  | Text extraction in progress              |
| `normalizing` | Extracted content being cleaned          |
| `chunking`    | Chunks being generated                   |
| `embedding`   | Embeddings being generated               |
| `indexing`    | Vectors being stored                     |
| `indexed`     | Current document version is searchable   |
| `retrying`    | Waiting for another attempt              |
| `failed`      | Terminal or manually recoverable failure |
| `deleting`    | Deletion workflow running                |
| `deleted`     | Deletion workflow completed              |

Do not use a single boolean such as `is_processed` to represent a multi-stage workflow.

### 12.4 Workflow database schema

A simplified relational model:

```sql
CREATE TABLE documents (
    id UUID PRIMARY KEY,
    tenant_id UUID NOT NULL,
    filename TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE ingestion_jobs (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id),
    document_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    current_step TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_ingestion_jobs_status
ON ingestion_jobs(status, updated_at);
```

In a production implementation, consider:

- Job ownership and leases.
- Lease expiration.
- Attempt history.
- Per-step state.
- Correlation IDs.
- Retry scheduling.
- Optimistic concurrency.
- Tenant quotas.
- Workflow deadlines.
- Schema versioning.

### 12.5 Document versioning

Suppose a user uploads a new version while the previous version is still being indexed.

```text
Document Version 1
       |
       v
Embedding Generation
       |
       | User uploads updated file
       v
Document Version 2
       |
       v
New Ingestion Workflow
```

A worker processing version 1 must not overwrite the current version 2 state.

Use version-aware updates:

```sql
UPDATE documents
SET status = 'indexed'
WHERE id = :document_id
  AND version = :expected_version;
```

If zero rows are updated, the worker is processing an outdated version.

The old workflow should be marked superseded or cancelled according to the business rules.

### 12.6 Workflow orchestration with Python

A simplified state-aware workflow:

```python
class DocumentIngestionWorkflow:

    def __init__(
        self,
        repository,
        extractor,
        chunker,
        embedder,
        vector_store
    ):
        self.repository = repository
        self.extractor = extractor
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store

    async def run(
        self,
        document_id,
        expected_version
    ):

        document = await self.repository.get(
            document_id
        )

        if document is None:
            raise ValueError("Document not found")

        if document["version"] != expected_version:
            return {"status": "superseded"}

        try:

            await self.repository.update_status(
                document_id,
                expected_version,
                "extracting"
            )

            text = await self.extractor.extract(
                document["storage_key"]
            )

            await self.repository.update_status(
                document_id,
                expected_version,
                "chunking"
            )

            chunks = await self.chunker.create(text)

            await self.repository.update_status(
                document_id,
                expected_version,
                "embedding"
            )

            embeddings = await self.embedder.generate(
                chunks
            )

            await self.repository.update_status(
                document_id,
                expected_version,
                "indexing"
            )

            await self.vector_store.upsert(
                document_id=document_id,
                version=expected_version,
                chunks=chunks,
                embeddings=embeddings
            )

            updated = await self.repository.mark_indexed(
                document_id,
                expected_version
            )

            if not updated:
                return {"status": "superseded"}

            return {"status": "indexed"}

        except Exception as error:

            await self.repository.record_failure(
                document_id,
                expected_version,
                str(error)
            )

            raise
```

This code illustrates state transitions, not a complete durable workflow engine. The workflow should execute in a worker with persistent state, bounded concurrency, retry classification, and restart recovery.

### 12.7 Workflow engines

For complex workflows, consider a durable orchestration engine.

| Tool               | Primary strength                                      |
| ------------------ | ----------------------------------------------------- |
| Temporal           | Durable execution, retries, timers, workflow recovery |
| AWS Step Functions | Managed cloud workflow orchestration                  |
| Prefect            | Python-oriented workflow orchestration                |
| Apache Airflow     | Scheduled and dependency-driven data pipelines        |
| Dagster            | Data asset and pipeline orchestration                 |
| Celery             | Distributed task execution                            |
| BullMQ             | Redis-backed Node.js job processing                   |

Important distinction:

- A task queue distributes work.
- A workflow engine coordinates multiple tasks and their state over time.
- A message broker transports messages or events.

These tools can complement one another.

For example, Temporal can coordinate an ingestion workflow while Kafka carries domain events.

---

### 13. Backpressure and Queue Management

Backpressure prevents producers from overwhelming downstream consumers.

Suppose:

```text
Incoming documents: 10,000/minute
Embedding capacity: 2,000/minute
```

The backlog grows by approximately 8,000 documents per minute.

Without control, this can cause:

- Memory exhaustion.
- Long queue delays.
- Increased infrastructure cost.
- Provider rate-limit failures.
- Timeouts.
- Cascading failures.

Useful mechanisms:

- Bounded queues.
- Consumer concurrency limits.
- Rate limiting.
- Admission control.
- Tenant quotas.
- Workload prioritization.
- Autoscaling based on queue lag.
- Load shedding.

### Queue stability

Let:

- $`\lambda`$ = average arrival rate.
- $`\mu`$ = average processing rate.

For a stable single-server queue, the basic utilization ratio is:

```math
\rho = \frac{\lambda}{\mu}
```

A necessary stability condition in the simple model is:

```math
\rho < 1
```

If arrival rate consistently exceeds processing capacity, the queue grows without bound unless the system rejects, throttles, or redirects work.

For multiple workers, total service capacity must account for worker count and actual scaling constraints.

---

### 14. Multi-Tenant Event Processing

A multi-tenant RAG platform must preserve tenant isolation across every asynchronous boundary.

Every event should carry tenant identity:

```json
{
  "event_id": "evt_123",
  "tenant_id": "tenant_123",
  "document_id": "doc_123",
  "event_type": "document.embedding.requested"
}
```

Important controls:

1. Validate tenant authorization before accepting the command.
2. Persist tenant ownership with the document.
3. Include tenant context in internal event envelopes.
4. Revalidate ownership at sensitive processing boundaries.
5. Scope vector metadata and queries by tenant.
6. Avoid sharing tenant-specific cache entries.
7. Prevent cross-tenant event replay.
8. Apply per-tenant concurrency and quota limits.
9. Protect DLQ access.
10. Audit administrative reprocessing.

A queue message is not an authorization token. Consumers must not trust tenant identity in a message without validating it against trusted application state or a signed internal event contract.

---

### 15. Observability for Distributed Workflows

A distributed workflow needs a traceable identity across services.

Use:

- `correlation_id`: identifies a logical workflow.
- `causation_id`: identifies the preceding event or command.
- `event_id`: identifies an individual event.
- `trace_id`: identifies a distributed tracing trace.
- `document_id`: identifies the business entity.
- `tenant_id`: identifies the tenant.

Example:

```text
API Request
  trace_id = trace-001
  correlation_id = flow-001
       |
       v
Document Service
       |
       v
Kafka Event
  event_id = evt-001
  correlation_id = flow-001
       |
       v
Extraction Worker
  trace_id = trace-001
       |
       v
Embedding Worker
  trace_id = trace-001
       |
       v
Vector Service
  trace_id = trace-001
```

Useful metrics:

| Metric                   | Meaning                                   |
| ------------------------ | ----------------------------------------- |
| Queue depth              | Number of waiting messages                |
| Queue lag                | Delay between publication and consumption |
| Processing duration      | Time per workflow stage                   |
| Retry count              | Frequency of transient failures           |
| DLQ depth                | Number of permanently failed messages     |
| Workflow completion rate | Successful workflows / started workflows  |
| Workflow age             | Time since job creation                   |
| Consumer throughput      | Messages processed per second             |
| Duplicate rate           | Repeated event processing frequency       |
| Projection lag           | Delay before read model catches up        |

Avoid putting document content, secrets, or sensitive user data into logs and tracing attributes.

---

### 16. Failure Scenarios and Recovery

| Failure                                     | Consequence                  | Recovery strategy                         |
| ------------------------------------------- | ---------------------------- | ----------------------------------------- |
| Database commits but event publishing fails | Workflow never starts        | Transactional outbox                      |
| Event delivered twice                       | Duplicate work               | Idempotent consumer                       |
| Worker crashes                              | Job remains incomplete       | Lease expiry and retry                    |
| Vector DB unavailable                       | Indexing fails               | Retry with backoff                        |
| OCR fails permanently                       | Document cannot be extracted | DLQ and user-visible failure              |
| Old event arrives late                      | Stale index update           | Version validation                        |
| User deletes during ingestion               | Data may reappear            | Tombstone and version checks              |
| Read projection lags                        | Stale UI status              | Eventual consistency handling             |
| Compensation fails                          | Partial state remains        | Recovery workflow and manual intervention |
| Broker unavailable                          | Event publishing stalls      | Outbox backlog and backpressure           |
| Embedding provider rate-limits              | Processing slows             | Concurrency limits and delayed retries    |
| Poison message                              | Repeated worker failure      | Retry limit and DLQ                       |

### 16.1 Reconciliation jobs

Even a well-designed distributed system can develop inconsistent state.

A reconciliation process compares authoritative metadata with downstream state.

Example checks:

```text
Document marked indexed
        |
        v
Are expected vectors present?
        |
   +----+----+
   |         |
  YES        NO
   |         |
   v         v
Healthy   Schedule repair
```

Other reconciliation cases:

- Deleted document still has vectors.
- Vector metadata references an obsolete version.
- Outbox events remain unpublished beyond a threshold.
- Jobs remain processing after their leases expire.
- Read projections have not advanced.
- Documents have no associated ingestion job.

Reconciliation should be safe, bounded, observable, and idempotent.

---

### 17. Recommended Production RAG Architecture

```text
                       CLIENT
                          |
                          v
                     API GATEWAY
                          |
                          v
                   DOCUMENT SERVICE
                          |
                  +-------+-------+
                  |               |
                  v               v
             OBJECT STORAGE   POSTGRESQL
                                  |
                           TRANSACTIONAL
                              OUTBOX
                                  |
                                  v
                           OUTBOX PUBLISHER
                                  |
                                  v
                             KAFKA
                                  |
                 +----------------+----------------+
                 |                |                |
                 v                v                v
           EXTRACTION         CHUNKING         AUDIT EVENT
             WORKERS          WORKERS            CONSUMER
                 |
                 v
           EMBEDDING QUEUE
                 |
                 v
           EMBEDDING WORKERS
                 |
                 v
           VECTOR INDEX QUEUE
                 |
                 v
           VECTOR INDEX WORKERS
                 |
                 v
            VECTOR DATABASE
                 |
                 v
          INDEX COMPLETION EVENT
                 |
                 v
          DOCUMENT PROJECTION
                 |
                 v
           POSTGRESQL READ MODEL


        DLQ <------ Failed message handling
        TEMPORAL <-- Durable workflow coordination
        REDIS <----- Cache and rate-limit state
```

### 17.1 Pattern selection

| Requirement                           | Recommended pattern       |
| ------------------------------------- | ------------------------- |
| Separate read/write workloads         | CQRS                      |
| Coordinate multi-service processing   | Saga                      |
| Decouple service communication        | Event-driven architecture |
| Preserve state transition history     | Event sourcing            |
| Avoid database/broker dual-write      | Transactional outbox      |
| Prevent duplicate side effects        | Idempotency               |
| Coordinate compatible DB transactions | 2PC where justified       |
| Support asynchronous processing       | Message queues            |
| Isolate permanently failing messages  | DLQ                       |
| Recover long-running workflows        | Durable orchestration     |
| Detect cross-system inconsistencies   | Reconciliation            |

---

### 18. Advanced Design Considerations

### 18.1 Schema evolution

Events are contracts between independently deployed services.

Suppose version 1 contains:

```json
{
  "document_id": "doc_123",
  "tenant_id": "tenant_123"
}
```

Version 2 adds:

```json
{
  "document_id": "doc_123",
  "tenant_id": "tenant_123",
  "document_version": 4
}
```

Prefer backward-compatible evolution:

- Add optional fields.
- Preserve existing field meanings.
- Avoid renaming fields without a migration.
- Version event schemas.
- Validate compatibility in CI.
- Support old messages during rolling deployments.
- Use schema registries when appropriate.

Never assume every consumer deploys simultaneously.

### 18.2 Partitioning

For Kafka-like systems, messages are partitioned to enable parallel processing.

A common key is:

```text
tenant_id + document_id
```

This can preserve ordering for events belonging to the same partition key.

However, high-volume tenants may create partition hotspots.

Partition strategy must balance:

- Ordering requirements.
- Throughput.
- Key distribution.
- Consumer parallelism.
- Tenant fairness.

### 18.3 Priority queues

Not all ingestion jobs have the same business priority.

Example:

```text
HIGH PRIORITY:
Interactive user uploads

MEDIUM PRIORITY:
Scheduled document updates

LOW PRIORITY:
Bulk backfills and re-indexing
```

Separate queues or scheduling policies can prevent bulk jobs from delaying interactive workloads.

Priority must be balanced with starvation prevention.

### 18.4 Re-indexing

Embedding models and chunking strategies change over time.

A production system may need to rebuild the index.

A safer migration:

```text
Current Index v1
       |
       v
Build New Index v2
       |
       v
Validate Retrieval Quality
       |
       v
Compare Latency and Recall
       |
       v
Switch Query Traffic to v2
       |
       v
Retain v1 for Rollback
       |
       v
Delete v1 After Validation
```

Use versioned index namespaces or collections and explicit model/chunking metadata.

Do not overwrite the active index before the replacement has been validated.

---

### 19. Interview Questions and Answers

### Q1. What is CQRS?

CQRS separates command operations that modify state from query operations that read state. It enables independent optimization and scaling of read and write models.

### Q2. Why is CQRS useful in RAG?

Document ingestion is write-heavy and asynchronous, while retrieval and document-status queries have different read patterns. Separate models can optimize these workloads independently.

### Q3. What is a Saga?

A Saga coordinates a long-running distributed transaction through a sequence of local transactions and compensating actions.

### Q4. What is the difference between Saga choreography and orchestration?

Choreography coordinates services through events. Orchestration uses a central coordinator to control workflow progression and recovery.

### Q5. Why can a distributed transaction not simply use one SQL transaction?

Independent services may use different databases, external APIs, and storage systems that do not share one transactional boundary.

### Q6. What is the dual-write problem?

It occurs when an application must update a database and publish a message separately. One operation can succeed while the other fails.

### Q7. How does the transactional outbox solve dual writes?

It stores the business update and event record in the same local database transaction. A separate publisher delivers committed outbox events.

### Q8. Does the outbox guarantee exactly-once message delivery?

No. A publisher can send an event and crash before marking it published. Consumers must tolerate duplicate delivery.

### Q9. What is idempotency?

An operation is idempotent when repeating it produces the same intended logical outcome as performing it once.

### Q10. Why is idempotency essential for message consumers?

At-least-once delivery and retries can cause duplicate processing. Idempotency prevents duplicate logical side effects.

### Q11. What is event sourcing?

Event sourcing stores state transitions as an append-only event history, allowing application state to be reconstructed through event replay.

### Q12. What is the difference between event sourcing and event-driven architecture?

Event-driven architecture describes communication through events. Event sourcing describes persistence through an event history. They can be used independently.

### Q13. What is eventual consistency?

It means distributed replicas or projections may temporarily disagree but converge when updates stop and processing succeeds.

### Q14. Why is eventual consistency common in RAG?

Embedding generation and vector indexing are asynchronous and often occur independently from document metadata updates.

### Q15. What is a DLQ?

A dead-letter queue stores messages that cannot be successfully processed within the configured retry policy.

### Q16. Should every failure be sent to a DLQ immediately?

No. Transient errors should generally be retried with bounded exponential backoff and jitter. Permanent errors should be isolated.

### Q17. What is the purpose of a correlation ID?

It connects logs, traces, events, and operations belonging to the same logical workflow.

### Q18. What happens if a document is deleted while its indexing event is still in the queue?

A stale event could recreate vectors. Use deletion markers, version checks, conditional writes, and retrieval authorization checks.

### Q19. When would you choose 2PC instead of Saga?

When a short-lived transaction spans compatible transactional resources and coordinated atomic commit is required. Saga is generally more appropriate for long-running workflows and external services.

### Q20. How would you design a reliable ingestion pipeline for millions of documents?

Use asynchronous ingestion, durable queues, bounded worker concurrency, tenant-aware scheduling, transactional outbox, idempotent consumers, versioned indexing, DLQs, durable workflow state, observability, and reconciliation.

---

### 20. Practical Assignments

## Assignment 1 — CQRS implementation

Build separate command and query handlers for document management.

Requirements:

- Upload command.
- Delete command.
- Document status query.
- Tenant-scoped query.
- Independent read model.

## Assignment 2 — Transactional outbox

Implement:

- Documents table.
- Outbox table.
- Atomic transaction.
- Background publisher.
- Duplicate event handling.
- Publisher recovery.

Test the scenario where the broker accepts a message but the publisher crashes before recording successful publication.

## Assignment 3 — Idempotent consumer

Build a consumer that:

- Receives `DocumentUploaded`.
- Checks the event ID.
- Rejects duplicate logical processing.
- Uses stable chunk IDs.
- Uses vector upsert.
- Records processing state.

## Assignment 4 — Saga workflow

Implement:

```text
Upload
  -> Extract
  -> Chunk
  -> Embed
  -> Index
```

Requirements:

- Persist workflow state.
- Retry transient failures.
- Compensate where appropriate.
- Handle compensation failure.
- Resume after worker restart.

## Assignment 5 — DLQ and replay

Build:

- Main queue.
- Retry policy.
- Dead-letter queue.
- Failure metadata.
- Administrative inspection.
- Safe replay operation.

## Assignment 6 — Version-safe indexing

Simulate:

1. Version 1 starts indexing.
2. Version 2 is uploaded.
3. Version 2 finishes indexing.
4. Version 1 finishes late.

Verify that version 1 cannot overwrite version 2.

## Assignment 7 — Production design

Design a multi-tenant ingestion architecture supporting:

- 1 million documents.
- Concurrent uploads.
- Multiple embedding providers.
- OCR workloads.
- Vector database failures.
- Document deletion.
- Re-indexing.
- Tenant-level quotas.
- Workflow recovery.

Explain the failure behavior of every component.

---

### 21. Knowledge Checklist

- [ ] Explain CQRS and its read/write models.
- [ ] Distinguish commands from events.
- [ ] Explain Saga and local transactions.
- [ ] Compare choreography and orchestration.
- [ ] Design compensating actions.
- [ ] Explain event-driven architecture.
- [ ] Design an event envelope.
- [ ] Explain event sourcing and replay.
- [ ] Explain snapshots.
- [ ] Identify the dual-write problem.
- [ ] Implement the transactional outbox pattern.
- [ ] Explain CDC-based outbox publishing.
- [ ] Implement idempotent consumers.
- [ ] Explain stable vector identities.
- [ ] Compare Saga and 2PC.
- [ ] Explain strong and eventual consistency.
- [ ] Implement version-aware indexing.
- [ ] Understand message acknowledgement.
- [ ] Compare delivery guarantees.
- [ ] Design retry policies.
- [ ] Design a DLQ and safe replay.
- [ ] Design durable ingestion orchestration.
- [ ] Explain backpressure and queue stability.
- [ ] Implement multi-tenant event processing.
- [ ] Trace workflows using correlation IDs.
- [ ] Design reconciliation jobs.
- [ ] Plan event schema evolution.
- [ ] Design a safe index migration.

---

### 22. Official References and Further Reading

## Distributed systems

- [Designing Data-Intensive Applications — Martin Kleppmann](https://dataintensive.net/)
- [Microsoft Cloud Design Patterns](https://learn.microsoft.com/en-us/azure/architecture/patterns/)
- [AWS Prescriptive Guidance](https://docs.aws.amazon.com/prescriptive-guidance/)

## Messaging and event streaming

- [Apache Kafka Documentation](https://kafka.apache.org/documentation/)
- [RabbitMQ Documentation](https://www.rabbitmq.com/docs)
- [Redis Streams Documentation](https://redis.io/docs/latest/develop/data-types/streams/)
- [Google Cloud Pub/Sub Documentation](https://cloud.google.com/pubsub/docs)

## Transactional patterns

- [Microservices.io — Transactional Outbox](https://microservices.io/patterns/data/transactional-outbox.html)
- [Microservices.io — Saga](https://microservices.io/patterns/data/saga.html)
- [Microservices.io — CQRS](https://microservices.io/patterns/data/cqrs.html)
- [Microservices.io — Event Sourcing](https://microservices.io/patterns/data/event-sourcing.html)

## Workflow orchestration

- [Temporal Documentation](https://docs.temporal.io/)
- [AWS Step Functions](https://docs.aws.amazon.com/step-functions/)
- [Apache Airflow Documentation](https://airflow.apache.org/docs/)

## Database and CDC

- [PostgreSQL Documentation](https://www.postgresql.org/docs/)
- [Debezium Documentation](https://debezium.io/documentation/)

---

**Chapter 30 complete.**
