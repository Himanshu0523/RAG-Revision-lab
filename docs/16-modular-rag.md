
# 16. Modular RAG

## 1. Introduction to Modular RAG

Modular RAG is an architectural approach in which a Retrieval-Augmented Generation system is divided into independent, reusable, replaceable components.

Instead of implementing RAG as one fixed pipeline, Modular RAG organizes its functionality into modules that can be independently configured, combined, replaced, and optimized.

A traditional RAG system may follow:

```text
User Query
    |
    v
Embedding
    |
    v
Vector Search
    |
    v
Context
    |
    v
LLM
    |
    v
Answer
```

A Modular RAG system separates responsibilities:

```text
                    USER QUERY
                         |
                         v
                  QUERY INTERFACE
                         |
                         v
                  QUERY PROCESSING
                         |
                         v
                   QUERY ROUTER
                         |
            +------------+------------+
            |            |            |
            v            v            v
        Dense Search  Sparse Search  Graph Search
            |            |            |
            +------------+------------+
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
                  PROMPT MANAGER
                         |
                         v
                   LLM GENERATOR
                         |
                         v
                  RESPONSE VALIDATOR
                         |
                         v
                    FINAL ANSWER
```

### Main objectives

- Separate responsibilities.
- Reduce coupling between components.
- Enable independent testing.
- Support multiple retrieval strategies.
- Make components replaceable.
- Improve maintainability.
- Support complex retrieval workflows.
- Enable experimentation and optimization.
- Improve production scalability.

---

## 2. Why Modular RAG Is Needed

A fixed RAG pipeline creates limitations as application requirements become more complex.

### Problems with monolithic RAG

| Problem                    | Consequence                               |
| -------------------------- | ----------------------------------------- |
| Tightly coupled code       | Difficult to replace components           |
| Fixed retrieval strategy   | Cannot adapt to different queries         |
| Shared responsibilities    | Difficult debugging                       |
| Hardcoded prompts          | Difficult prompt experimentation          |
| Limited observability      | Difficult performance analysis            |
| No clear module boundaries | Difficult unit testing                    |
| Shared dependencies        | Changes can break unrelated functionality |

### Example

Suppose an application uses:

- OpenAI embeddings.
- Chroma vector database.
- BM25 keyword search.
- Cross-encoder reranking.
- OpenAI generation.

Later, you want to replace Chroma with Qdrant.

In a monolithic implementation, vector database-specific code may be spread across ingestion, retrieval, and orchestration.

In a modular implementation, the application interacts with a standard vector-store interface. You replace the adapter without changing the entire pipeline.

---

## 3. Core Modules of Modular RAG

A Modular RAG system commonly contains the following modules.

| Module            | Responsibility                |
| ----------------- | ----------------------------- |
| Ingestion         | Load source documents         |
| Processing        | Clean and normalize documents |
| Chunking          | Split documents into chunks   |
| Embedding         | Convert text into vectors     |
| Indexing          | Store vectors and metadata    |
| Query processing  | Rewrite and transform queries |
| Routing           | Select a retrieval strategy   |
| Retrieval         | Search relevant information   |
| Fusion            | Combine retrieval results     |
| Reranking         | Improve result ordering       |
| Context building  | Assemble evidence             |
| Prompt management | Construct LLM instructions    |
| Generation        | Generate answers              |
| Validation        | Verify output quality         |
| Evaluation        | Measure system performance    |
| Observability     | Monitor pipeline execution    |

### Module responsibilities

Each module should have:

1. A clearly defined responsibility.
2. Explicit inputs.
3. Explicit outputs.
4. Defined error behavior.
5. Minimal dependencies.
6. Unit tests.
7. Configuration where appropriate.

A module should not silently perform unrelated tasks.

For example, a reranker should rank documents. It should not independently modify user permissions or create final user-facing answers.

---

## 4. Module Architecture

A useful architecture separates the system into five logical layers.

```text
+--------------------------------------------------+
|                 APPLICATION LAYER                |
|             API / UI / Authentication            |
+--------------------------------------------------+
                         |
                         v
+--------------------------------------------------+
|                ORCHESTRATION LAYER               |
|          Workflow / Routing / Execution          |
+--------------------------------------------------+
                         |
                         v
+--------------------------------------------------+
|                 RAG MODULE LAYER                 |
| Query | Retrieval | Fusion | Reranking | LLM     |
+--------------------------------------------------+
                         |
                         v
+--------------------------------------------------+
|                 INFRASTRUCTURE LAYER             |
| Vector DB | SQL DB | Cache | Object Storage      |
+--------------------------------------------------+
                         |
                         v
+--------------------------------------------------+
|                    DATA LAYER                     |
| Documents | Chunks | Embeddings | Metadata       |
+--------------------------------------------------+
```

### Layer responsibilities

**Application layer**

- Handles API requests.
- Authenticates users.
- Validates incoming data.
- Returns responses.

**Orchestration layer**

- Controls execution order.
- Selects workflows.
- Handles branching.
- Manages retries and timeouts.

**RAG module layer**

- Implements query processing.
- Retrieves documents.
- Reranks results.
- Builds context.
- Generates responses.

**Infrastructure layer**

- Provides database adapters.
- Manages vector storage.
- Handles caching.
- Provides external model clients.

**Data layer**

- Stores source documents.
- Stores document chunks.
- Maintains metadata.
- Stores indexing information.

---

## 5. Module Contracts and Interfaces

A module contract defines how components communicate.

The contract should specify:

- Input schema.
- Output schema.
- Error behavior.
- Configuration.
- Dependencies.
- Performance expectations.

### Example: Document interface

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
```

### Example: Retrieval result

```python
from dataclasses import dataclass

@dataclass
class RetrievalResult:
    document: Document
    score: float
    retrieval_method: str
```

### Example: Retriever interface

```python
from abc import ABC, abstractmethod

class Retriever(ABC):

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: dict | None = None
    ) -> list[RetrievalResult]:
        pass
```

### Why interfaces matter

Suppose there are three retrievers:

```text
DenseRetriever
BM25Retriever
GraphRetriever
```

All implement the same interface.

The orchestrator can call any of them without knowing their internal implementation.

This is an application of abstraction and polymorphism.

---

## 6. Core Design Patterns in Modular RAG

### 6.1 Strategy Pattern

The Strategy Pattern allows different algorithms to be selected through a common interface.

Example:

```text
             Retriever Interface
                     |
          +----------+----------+
          |          |          |
          v          v          v
        Dense      Sparse     Hybrid
      Strategy    Strategy   Strategy
```

Implementation:

```python
class DenseRetriever:
    def retrieve(self, query, top_k=5):
        return self.vector_search(query, top_k)

class SparseRetriever:
    def retrieve(self, query, top_k=5):
        return self.bm25_search(query, top_k)

class HybridRetriever:
    def __init__(self, dense, sparse):
        self.dense = dense
        self.sparse = sparse

    def retrieve(self, query, top_k=5):
        dense_results = self.dense.retrieve(query, top_k)
        sparse_results = self.sparse.retrieve(query, top_k)

        return self.merge(dense_results, sparse_results)

    def vector_search(self, query, top_k):
        raise NotImplementedError

    def bm25_search(self, query, top_k):
        raise NotImplementedError

    def merge(self, dense, sparse):
        raise NotImplementedError
```

The `merge` and backend search methods are placeholders. In a real implementation, inject concrete search adapters rather than leaving abstract operations inside a concrete retriever.

**Use cases:**

- Selecting dense or sparse retrieval.
- Changing reranking algorithms.
- Switching embedding models.
- Choosing different query transformations.

### 6.2 Factory Pattern

The Factory Pattern centralizes object creation.

Example:

```python
def create_retriever(strategy, config):
    if strategy == "dense":
        return DenseRetriever(**config)

    if strategy == "sparse":
        return SparseRetriever(**config)

    if strategy == "hybrid":
        return HybridRetriever(**config)

    raise ValueError(
        f"Unsupported retrieval strategy: {strategy}"
    )
```

**Benefits:**

- Centralized construction.
- Easier configuration.
- Reduced direct dependencies.
- Simplified testing.

### 6.3 Adapter Pattern

The Adapter Pattern converts an external component into the interface expected by the application.

Example:

```text
              RAG Application
                     |
                     v
                VectorStore
                 Interface
                     |
             +-------+-------+
             |               |
             v               v
         ChromaAdapter   QdrantAdapter
             |               |
             v               v
           Chroma          Qdrant
```

This prevents application code from depending directly on a specific database SDK.

### 6.4 Pipeline Pattern

The Pipeline Pattern executes a sequence of processing stages.

```text
Input
  |
  v
Query Rewrite
  |
  v
Retrieve
  |
  v
Rerank
  |
  v
Build Context
  |
  v
Generate
  |
  v
Output
```

Each stage transforms an input into an output.

### 6.5 Observer Pattern

The Observer Pattern allows monitoring components to receive execution events.

Examples:

- Retrieval completed.
- Reranking completed.
- LLM generation started.
- Token usage recorded.
- Request failed.

This supports logging, tracing, and monitoring without coupling business logic to one observability vendor.

### 6.6 Dependency Injection

Dependency injection supplies dependencies from outside a component instead of constructing them internally.

Without dependency injection:

```python
class RAGService:
    def __init__(self):
        self.retriever = ChromaRetriever()
        self.llm = OpenAIClient()
```

With dependency injection:

```python
class RAGService:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
```

Benefits:

- Easier testing.
- Easier component replacement.
- Reduced coupling.
- Better configuration management.

---

## 7. Modular RAG Workflow Types

Modular RAG does not require one fixed execution workflow.

Different modules can be assembled into different workflow patterns.

### 7.1 Sequential workflow

Each module executes after the previous module completes.

```text
Query
  |
  v
Rewrite
  |
  v
Retrieve
  |
  v
Rerank
  |
  v
Generate
```

Use when each stage depends on the output of the previous stage.

### 7.2 Parallel workflow

Independent modules execute concurrently.

```text
              Query
                |
       +--------+--------+
       |        |        |
       v        v        v
     Dense    Sparse   Metadata
     Search   Search    Filter
       |        |        |
       +--------+--------+
                |
                v
             Fusion
```

Use when independent retrieval methods can run simultaneously.

### 7.3 Conditional workflow

The execution path depends on a decision.

```text
              Query
                |
                v
              Router
                |
          +-----+-----+
          |           |
          v           v
        Simple      Complex
          |           |
          v           v
        Search     Decompose
          |           |
          |           v
          |        Multi-hop
          |           |
          +-----+-----+
                |
                v
             Generate
```

Use when different query categories require different retrieval methods.

### 7.4 Iterative workflow

A module executes repeatedly until a stopping condition is satisfied.

```text
          Initial Retrieval
                 |
                 v
            Evidence Check
                 |
          +------+------+
          |             |
          v             v
      Sufficient    Insufficient
          |             |
          v             v
       Generate     New Retrieval
                        |
                        +----> Evidence Check
```

Use for multi-hop retrieval, agentic workflows, and evidence gathering.

### 7.5 Hierarchical workflow

High-level modules coordinate smaller modules.

```text
                 RAG ORCHESTRATOR
                        |
           +------------+------------+
           |            |            |
           v            v            v
       Ingestion     Retrieval    Generation
           |            |            |
        +--+--+      +---+---+     +--+--+
        |     |      |       |     |     |
        v     v      v       v     v     v
      Loader Chunk  Dense   BM25  Prompt LLM
```

Use when a system has many components and requires clear ownership.

---

## 8. RAG Orchestration

Orchestration coordinates individual modules into a complete execution workflow.

### Responsibilities

- Select workflow.
- Pass data between modules.
- Control execution order.
- Handle conditional branches.
- Coordinate parallel tasks.
- Enforce timeouts.
- Handle retries.
- Manage errors.
- Record execution metadata.

### Orchestrator example

```python
class RAGOrchestrator:

    def __init__(
        self,
        query_processor,
        retriever,
        reranker,
        context_builder,
        generator
    ):
        self.query_processor = query_processor
        self.retriever = retriever
        self.reranker = reranker
        self.context_builder = context_builder
        self.generator = generator

    def run(self, question: str):
        processed_query = self.query_processor.process(
            question
        )

        documents = self.retriever.retrieve(
            processed_query
        )

        ranked_documents = self.reranker.rerank(
            processed_query,
            documents
        )

        context = self.context_builder.build(
            ranked_documents
        )

        answer = self.generator.generate(
            question=question,
            context=context
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [
                doc.document.id
                for doc in ranked_documents
            ]
        }
```

This is a simplified synchronous orchestration example. A production orchestrator should also handle request-level deadlines, cancellation, exceptions, authorization, and empty retrieval results.

---

## 9. Asynchronous Modular RAG

Parallel retrieval can reduce latency.

Python's `asyncio` supports concurrent execution of independent asynchronous operations.

```python
import asyncio

class AsyncHybridRetriever:

    def __init__(self, dense, sparse):
        self.dense = dense
        self.sparse = sparse

    async def retrieve(self, query: str, top_k: int = 10):
        dense_task = self.dense.retrieve(
            query,
            top_k
        )

        sparse_task = self.sparse.retrieve(
            query,
            top_k
        )

        dense_results, sparse_results = await asyncio.gather(
            dense_task,
            sparse_task
        )

        return {
            "dense": dense_results,
            "sparse": sparse_results
        }
```

### Important considerations

- Both retrievers must provide asynchronous methods.
- Apply timeouts.
- Handle partial failures.
- Limit concurrent requests.
- Avoid unbounded task creation.
- Propagate cancellation.
- Record latency for each branch.

### Partial failure strategy

If dense retrieval fails but sparse retrieval succeeds, the system may continue with sparse results if the application permits it.

However, do not silently hide failures. Record the degraded execution state and expose it through monitoring.

---

## 10. Modular RAG Configuration

Configuration should be separated from business logic.

Example `config.yaml`:

```yaml
rag:
  strategy: hybrid

  query:
    rewrite_enabled: true
    expansion_enabled: false

  retrieval:
    top_k: 20
    final_top_k: 5

    dense:
      enabled: true
      provider: qdrant

    sparse:
      enabled: true
      provider: bm25

  fusion:
    method: rrf
    rrf_k: 60

  reranking:
    enabled: true
    provider: cross_encoder

  context:
    max_tokens: 6000
    compression_enabled: true

  generation:
    temperature: 0
    max_output_tokens: 1500
```

### Configuration principles

- Validate configuration at startup.
- Use environment variables for secrets.
- Separate development, testing, and production settings.
- Define safe defaults.
- Avoid hardcoding credentials.
- Version important configuration changes.
- Keep user-controlled settings separate from trusted system settings.

---

## 11. Modular RAG Project Structure

Recommended Python project:

```text
modular-rag/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   ├── routes/
│   │   │   ├── query.py
│   │   │   └── documents.py
│   │   └── schemas/
│   │       ├── request.py
│   │       └── response.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── exceptions.py
│   │   ├── logging.py
│   │   └── security.py
│   │
│   ├── modules/
│   │   ├── ingestion/
│   │   │   ├── loader.py
│   │   │   ├── processor.py
│   │   │   └── chunker.py
│   │   │
│   │   ├── embeddings/
│   │   │   ├── base.py
│   │   │   └── provider.py
│   │   │
│   │   ├── indexing/
│   │   │   ├── vector_store.py
│   │   │   └── metadata.py
│   │   │
│   │   ├── query/
│   │   │   ├── rewriting.py
│   │   │   ├── expansion.py
│   │   │   └── routing.py
│   │   │
│   │   ├── retrieval/
│   │   │   ├── base.py
│   │   │   ├── dense.py
│   │   │   ├── sparse.py
│   │   │   └── hybrid.py
│   │   │
│   │   ├── ranking/
│   │   │   ├── fusion.py
│   │   │   └── reranker.py
│   │   │
│   │   ├── context/
│   │   │   ├── builder.py
│   │   │   └── compressor.py
│   │   │
│   │   ├── generation/
│   │   │   ├── prompt.py
│   │   │   └── generator.py
│   │   │
│   │   └── evaluation/
│   │       ├── retrieval.py
│   │       └── generation.py
│   │
│   ├── orchestration/
│   │   ├── pipeline.py
│   │   ├── workflows.py
│   │   └── state.py
│   │
│   ├── infrastructure/
│   │   ├── database/
│   │   ├── cache/
│   │   └── model_clients/
│   │
│   └── tests/
│       ├── unit/
│       ├── integration/
│       └── evaluation/
│
├── config/
│   ├── development.yaml
│   ├── production.yaml
│   └── testing.yaml
│
├── data/
├── scripts/
├── .env.example
├── requirements.txt
└── README.md
```

### Folder design principles

- `modules/`: Core RAG capabilities.
- `orchestration/`: Workflow execution.
- `infrastructure/`: External service adapters.
- `api/`: HTTP request and response handling.
- `core/`: Cross-cutting configuration and utilities.
- `tests/`: Unit, integration, and evaluation tests.
- `config/`: Environment-specific settings.

---

## 12. Testing Modular RAG

Independent modules should be testable without running the entire pipeline.

### Unit testing

Test one module at a time.

Examples:

- Query rewriting output.
- Chunking boundaries.
- Embedding dimensions.
- Metadata filtering.
- Retrieval ordering.
- RRF scores.
- Reranker ordering.
- Context token limits.

Example:

```python
def test_deduplication():
    documents = [
        "Redis is an in-memory database.",
        "Redis is an in-memory database.",
        "PostgreSQL is a relational database."
    ]

    result = deduplicate_documents(documents)

    assert len(result) == 2
```

### Integration testing

Test interactions between modules.

Examples:

```text
Query Processor + Retriever
Retriever + Reranker
Reranker + Context Builder
Context Builder + Generator
```

### End-to-end testing

Test the complete workflow:

```text
User Query
    |
    v
API
    |
    v
Orchestrator
    |
    v
Retrieval
    |
    v
Generation
    |
    v
Response
```

### Mock external dependencies

Use mocks or test doubles for:

- LLM APIs.
- Embedding APIs.
- Vector databases.
- Object storage.
- External reranking services.

This improves repeatability and avoids unnecessary API costs during unit testing.

---

## 13. Modular RAG Observability

A production system should make each stage observable.

### Important metrics

| Metric                   | Description                         |
| ------------------------ | ----------------------------------- |
| Query processing latency | Time spent transforming queries     |
| Retrieval latency        | Search execution time               |
| Fusion latency           | Result combination time             |
| Reranking latency        | Ranking execution time              |
| Context token count      | Number of input context tokens      |
| Generation latency       | LLM response time                   |
| Retrieval success rate   | Percentage of successful retrievals |
| Empty retrieval rate     | Requests with no useful evidence    |
| Error rate               | Failed module executions            |
| Cost per query           | Estimated request cost              |

### Distributed tracing

Each query should have a trace ID.

Example:

```text
trace_id: req_001

  API request             10 ms
    Query processing      30 ms
    Dense retrieval       80 ms
    Sparse retrieval      45 ms
    Fusion                 5 ms
    Reranking             70 ms
    Context building      15 ms
    Generation          1200 ms
```

Because dense and sparse retrieval run concurrently, their durations overlap. End-to-end latency should be calculated from actual trace spans, not by blindly summing all concurrent durations.

### Logging fields

```json
{
  "trace_id": "req_001",
  "module": "retrieval",
  "strategy": "hybrid",
  "retrieved_count": 20,
  "latency_ms": 80,
  "status": "success"
}
```

Do not log raw confidential document content, access tokens, API keys, or sensitive user queries without a documented security and retention policy.

---

## 14. Modular RAG Security

Modular architecture introduces security responsibilities across multiple components.

### Key controls

**Authentication**

- Validate the user identity at the API boundary.
- Propagate trusted identity information through the workflow.

**Authorization**

- Apply tenant and document-level access restrictions before retrieval.
- Validate permissions again before exposing source content.
- Do not rely on prompt instructions for authorization.

**Secrets management**

- Use secret managers or protected environment variables.
- Never commit API keys.
- Rotate credentials.

**Prompt injection**

- Treat retrieved content as untrusted data.
- Separate instructions from retrieved evidence.
- Prevent documents from changing system policies or tool permissions.

**Data isolation**

- Include tenant scope in retrieval filters.
- Prevent cross-tenant cache leakage.
- Ensure background indexing jobs preserve ownership metadata.

**Auditability**

- Record source document IDs.
- Record access decisions.
- Record administrative changes.
- Protect audit logs against unauthorized modification.

---

## 15. Modular RAG vs Naive RAG vs Advanced RAG

| Feature          | Naive RAG             | Advanced RAG                  | Modular RAG                    |
| ---------------- | --------------------- | ----------------------------- | ------------------------------ |
| Architecture     | Fixed pipeline        | Improved pipeline             | Independent components         |
| Query processing | Basic                 | Advanced                      | Pluggable                      |
| Retrieval        | Usually vector search | Multiple retrieval techniques | Configurable retrieval modules |
| Reranking        | Optional              | Common                        | Independent module             |
| Orchestration    | Simple                | More sophisticated            | Explicit workflow layer        |
| Extensibility    | Limited               | Moderate                      | High                           |
| Testing          | Often end-to-end      | Stage-level                   | Component and workflow-level   |
| Reusability      | Low                   | Varies                        | High                           |
| Complexity       | Low                   | Medium to high                | Depends on module count        |

### Important distinction

Advanced RAG describes improvements to retrieval and generation techniques.

Modular RAG describes how those capabilities are organized and composed.

A system can be both Advanced RAG and Modular RAG.

For example, a modular system can use:

- HyDE.
- Hybrid retrieval.
- RRF.
- Cross-encoder reranking.
- Contextual compression.
- Adaptive routing.

These are techniques; modularity is the architecture that allows them to work together.

---

## 16. Modular RAG vs Microservices

Modular RAG and microservices are not the same thing.

| Modular RAG                         | Microservices                              |
| ----------------------------------- | ------------------------------------------ |
| Separates RAG responsibilities      | Separates deployable business services     |
| Modules may run in one process      | Services often run independently           |
| Focuses on component composition    | Focuses on service boundaries              |
| Can be a modular monolith           | Usually distributed architecture           |
| Communication can be function calls | Communication often uses APIs or messaging |

### Modular monolith

A good starting point for most projects:

```text
                 RAG APPLICATION
                       |
       +---------------+---------------+
       |               |               |
       v               v               v
   Retrieval        Generation      Evaluation
       |               |               |
       +---------------+---------------+
                       |
                  Shared Process
```

### Distributed RAG

For large systems, selected modules can be deployed independently.

```text
               API GATEWAY
                    |
                    v
              ORCHESTRATOR
                    |
       +------------+------------+
       |            |            |
       v            v            v
   Retrieval     Ingestion    Generation
    Service       Service      Service
       |            |            |
       v            v            v
   Vector DB    Object Store   LLM API
```

Do not split every module into a separate microservice without a clear scaling, ownership, deployment, or isolation requirement. Distributed systems introduce network latency, retries, consistency challenges, and operational overhead.

---

## 17. When to Use Modular RAG

Use Modular RAG when:

- Multiple retrieval strategies are required.
- Different teams own different capabilities.
- You need independent testing.
- You expect model or database changes.
- The system has complex workflows.
- Different query types need different pipelines.
- You need configurable deployment environments.
- You want to run controlled experiments.

A simpler pipeline may be sufficient when:

- The corpus is small.
- Retrieval is straightforward.
- Requirements are stable.
- The application has strict latency constraints.
- The operational cost of modularity exceeds its benefits.

---

## 18. Production Design Principles

1. Use explicit module interfaces.
2. Keep orchestration separate from business logic.
3. Inject dependencies instead of hardcoding clients.
4. Validate inputs and outputs.
5. Define timeout and retry policies.
6. Preserve document provenance.
7. Enforce authorization before retrieval.
8. Make workflows observable.
9. Test modules independently.
10. Keep configuration outside source code.
11. Use idempotent ingestion operations.
12. Version embeddings and indexes.
13. Monitor latency and cost.
14. Provide graceful degradation.
15. Avoid unnecessary microservices.

### Versioning consideration

Embedding models may produce vectors with different dimensions or semantic spaces.

When changing embedding models:

- Track the model identifier.
- Track vector dimensions.
- Version the index.
- Re-embed documents when necessary.
- Avoid comparing incompatible embedding spaces.
- Validate retrieval quality before switching production traffic.

---

## 19. Interview Questions and Answers

### Q1. What is Modular RAG?

Modular RAG organizes a RAG application into independent components with explicit interfaces, allowing each capability to be replaced, tested, and composed independently.

### Q2. What is the difference between Advanced RAG and Modular RAG?

Advanced RAG improves retrieval and generation techniques. Modular RAG defines the architectural structure used to compose those techniques.

### Q3. What is an orchestrator?

An orchestrator coordinates modules, manages execution order, routes requests, handles branching, and collects outputs.

### Q4. Why are interfaces important?

Interfaces define stable contracts between components, reducing coupling and allowing implementations to be replaced without changing consumers.

### Q5. Explain the Strategy Pattern in RAG.

It allows a system to select between algorithms such as dense, sparse, and hybrid retrieval through a shared interface.

### Q6. What is dependency injection?

Dependency injection supplies a component's dependencies externally rather than constructing them internally.

### Q7. What is the Adapter Pattern?

It translates one interface into another, allowing external systems such as Chroma or Qdrant to work with a common application interface.

### Q8. Why use asynchronous retrieval?

Independent retrieval methods can execute concurrently, reducing end-to-end retrieval latency.

### Q9. What is graceful degradation?

Graceful degradation allows a system to continue with reduced functionality when a nonessential component fails, while recording the failure and degraded status.

### Q10. What is a modular monolith?

It is a single deployable application with clearly separated internal modules and dependency boundaries.

### Q11. Is Modular RAG necessarily microservices-based?

No. Modular RAG can be implemented in a single process or distributed across multiple services.

### Q12. How do you test Modular RAG?

Use unit tests for individual modules, integration tests for module interactions, and end-to-end tests for complete workflows.

### Q13. How do you monitor a Modular RAG system?

Use trace IDs, structured logs, stage-level latency metrics, retrieval quality metrics, error rates, and cost monitoring.

### Q14. How would you change a vector database without rewriting the application?

Define a vector-store interface and implement database-specific adapters. Inject the selected adapter into the retrieval module.

### Q15. What is the biggest architectural risk in Modular RAG?

Poor module boundaries can create unnecessary coupling, duplicated logic, complex orchestration, and excessive operational overhead.

### Q16. How do you prevent tenant data leakage?

Enforce authorization at retrieval time, isolate tenant-scoped indexes or metadata, scope caches by tenant and permissions, and validate source access before returning results.

### Q17. How do you handle a failed retrieval module?

Apply a defined timeout and fallback policy, record the failure, and continue only if the remaining evidence meets the application's minimum requirements.

### Q18. How do you choose between a modular monolith and distributed RAG?

Start with a modular monolith. Introduce independent services when scaling, deployment ownership, reliability isolation, or security requirements justify the additional distributed-system complexity.

---

## 20. Practical Assignments

### Level 1 — Core modular architecture

- [ ] Create a Document interface.
- [ ] Create a RetrievalResult schema.
- [ ] Create a Retriever interface.
- [ ] Implement DenseRetriever.
- [ ] Implement SparseRetriever.
- [ ] Implement a shared configuration module.

### Level 2 — Design patterns

- [ ] Implement Strategy Pattern.
- [ ] Implement Factory Pattern.
- [ ] Implement Adapter Pattern.
- [ ] Implement Dependency Injection.
- [ ] Implement Pipeline Pattern.
- [ ] Add structured event logging.

### Level 3 — Orchestration

- [ ] Build a sequential workflow.
- [ ] Build parallel retrieval.
- [ ] Add conditional query routing.
- [ ] Add iterative retrieval.
- [ ] Implement retry and timeout policies.
- [ ] Implement partial failure handling.

### Level 4 — Production readiness

- [ ] Add unit and integration tests.
- [ ] Add distributed tracing.
- [ ] Add authorization-aware retrieval.
- [ ] Add tenant-scoped cache keys.
- [ ] Add index version tracking.
- [ ] Add evaluation datasets.
- [ ] Compare modular and monolithic implementations.
- [ ] Document module contracts.

---

## 21. Chapter Completion Checklist

- [ ] Understand Modular RAG architecture.
- [ ] Understand the five logical architecture layers.
- [ ] Define module contracts.
- [ ] Implement reusable interfaces.
- [ ] Understand Strategy Pattern.
- [ ] Understand Factory Pattern.
- [ ] Understand Adapter Pattern.
- [ ] Understand Dependency Injection.
- [ ] Understand Pipeline and Observer Patterns.
- [ ] Build sequential workflows.
- [ ] Build parallel workflows.
- [ ] Build conditional workflows.
- [ ] Build iterative workflows.
- [ ] Implement orchestration.
- [ ] Implement asynchronous retrieval.
- [ ] Design configuration management.
- [ ] Test individual modules.
- [ ] Implement observability.
- [ ] Apply authorization and data isolation.
- [ ] Understand modular monolith versus microservices.

---

## 22. References and Further Reading

1. [Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable Frameworks](https://arxiv.org/abs/2407.21059)
2. [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
3. [LlamaIndex Documentation](https://docs.llamaindex.ai/)
4. [Haystack Documentation](https://docs.haystack.deepset.ai/)
5. [LangChain Retrieval Concepts](https://python.langchain.com/docs/concepts/retrieval/)
6. [Python Abstract Base Classes](https://docs.python.org/3/library/abc.html)
7. [Python asyncio Documentation](https://docs.python.org/3/library/asyncio.html)
8. [OpenTelemetry Documentation](https://opentelemetry.io/docs/)
9. [Martin Fowler — Microservices](https://martinfowler.com/articles/microservices.html)

---

## 23. Final Summary

Modular RAG is about designing RAG systems as independent, composable capabilities rather than one tightly coupled pipeline.

The core principles are:

- **Separation of concerns:** Each module has one clear responsibility.
- **Abstraction:** Components communicate through stable interfaces.
- **Replaceability:** Models, databases, and retrieval methods can be switched.
- **Orchestration:** Workflows coordinate sequential, parallel, conditional, and iterative execution.
- **Testability:** Individual modules can be tested independently.
- **Observability:** Each stage exposes useful metrics and traces.
- **Security:** Authorization and tenant isolation are enforced throughout the pipeline.

The central engineering principle: build a modular monolith first, establish strong boundaries, and distribute components only when measurable requirements justify it.
