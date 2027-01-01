
### 31. Reliability and Resilience in Production RAG Systems

### 1. Introduction to Reliability and Resilience

A production RAG system depends on multiple components:

- API gateway
- Authentication service
- Document ingestion service
- OCR and extraction workers
- Embedding providers
- Vector databases
- Metadata databases
- Redis cache
- Message brokers
- Reranking services
- LLM inference providers
- External APIs

Every dependency introduces a potential failure point.

Consider a typical query workflow:

```text
User
 |
 v
API Gateway
 |
 v
Query Processing
 |
 v
Embedding Service
 |
 v
Vector Database
 |
 v
Reranking Service
 |
 v
Context Construction
 |
 v
LLM Provider
 |
 v
Response
```

If the embedding provider becomes unavailable, retrieval may fail.

If the vector database becomes slow, the entire request may exceed its deadline.

If the LLM provider returns HTTP 429, requests may accumulate and exhaust application resources.

Reliability engineering focuses on keeping the system within acceptable service levels despite these failures.

### 1.1 Reliability vs Availability vs Resilience

| Concept         | Meaning                                                   | RAG example                                       |
| --------------- | --------------------------------------------------------- | ------------------------------------------------- |
| Reliability     | Probability that a component performs correctly over time | Embedding service processes requests successfully |
| Availability    | Proportion of time a service is operational               | Retrieval API remains accessible                  |
| Resilience      | Ability to withstand failures and recover                 | RAG falls back to keyword retrieval               |
| Fault tolerance | Ability to continue operating despite component failure   | A replica handles database failure                |
| Recoverability  | Ability to restore normal operation                       | Reprocess failed ingestion jobs                   |
| Durability      | Ability to preserve committed data                        | Uploaded documents survive service restarts       |

These concepts are related but not interchangeable.

---

### 2. Reliability Metrics

### 2.1 Availability

Availability measures the proportion of time a service is operational.

```math
Availability = \frac{Uptime}{Total\ Time}
```

Another formulation:

```math
Availability =
\frac{MTBF}{MTBF + MTTR}
```

Where:

- MTBF = Mean Time Between Failures.
- MTTR = Mean Time To Repair or Recover.

#### Availability examples

| Availability | Approximate downtime per 30-day month |
| ------------ | ------------------------------------: |
| 99%          |                    7 hours 12 minutes |
| 99.9%        |                 43 minutes 12 seconds |
| 99.95%       |                 21 minutes 36 seconds |
| 99.99%       |                  4 minutes 19 seconds |
| 99.999%      |                            26 seconds |

Higher availability targets usually require greater infrastructure and operational investment.

### 2.2 MTBF

Mean Time Between Failures estimates the average operating time between failures.

```math
MTBF = \frac{Total\ Operating\ Time}{Number\ of\ Failures}
```

A higher MTBF generally indicates fewer failures.

### 2.3 MTTR

Mean Time To Repair or Recover measures the average time required to restore a failed component.

```math
MTTR = \frac{Total\ Repair\ Time}{Number\ of\ Repairs}
```

Reducing MTTR requires:

- Good observability.
- Automated recovery.
- Documented runbooks.
- Health checks.
- Deployment rollback.
- Backup and restore procedures.
- Clear incident ownership.

### 2.4 Error budget

An error budget is the amount of unreliability permitted by a service-level objective.

For a 99.9% availability SLO:

```math
Error\ Budget = 1 - 0.999 = 0.001
```

For a 30-day month:

```math
30 \times 24 \times 60 \times 0.001
= 43.2\ minutes
```

If the service exceeds its error budget, the team may reduce risky deployments and prioritize reliability improvements.

---

### 3. Backpressure

### 3.1 Definition

Backpressure is a flow-control mechanism that prevents a downstream component from receiving more work than it can process.

Without backpressure, a fast producer can overwhelm a slow consumer.

#### Example

Assume a RAG ingestion platform receives:

- 10,000 documents per minute.
- 2,000 documents per minute can be embedded.

The backlog grows by:

```math
10000 - 2000 = 8000
```

documents per minute.

Eventually, the system may experience:

- Increasing queue latency.
- Memory exhaustion.
- Worker saturation.
- Database connection exhaustion.
- Provider rate limits.
- Cascading failures.

### 3.2 Backpressure architecture

```text
              DOCUMENT PRODUCERS
                      |
                      v
                 ADMISSION
                  CONTROL
                      |
                      v
                 INGESTION
                    QUEUE
                      |
                      v
                QUEUE MONITOR
                      |
              +-------+-------+
              |               |
              v               v
          NORMAL LOAD      HIGH LOAD
              |               |
              v               v
        FULL PROCESSING    THROTTLE
                              |
                              v
                         DELAY OR
                         REJECT JOB
```

### 3.3 Queue-based backpressure

A bounded queue prevents unbounded accumulation.

```python
import asyncio

queue = asyncio.Queue(maxsize=1000)


async def producer(job):

    try:
        await asyncio.wait_for(
            queue.put(job),
            timeout=2
        )

    except asyncio.TimeoutError:
        raise RuntimeError(
            "Ingestion queue is full"
        )


async def consumer():

    while True:

        job = await queue.get()

        try:
            await process_job(job)

        finally:
            queue.task_done()
```

When the queue reaches capacity, producers wait or reject new work.

This example controls only in-process work. Production systems generally require durable broker-backed queues and explicit admission policies.

### 3.4 Queue stability

Let:

- $`\lambda`$ = arrival rate.
- $`\mu`$ = service rate.

For a simple single-server queue, stable operation generally requires:

```math
\lambda < \mu
```

Utilization:

```math
\rho = \frac{\lambda}{\mu}
```

As utilization approaches 1, queueing delay can rise sharply.

For $`c`$ equivalent workers, approximate total service capacity is:

```math
Capacity \approx c\mu
```

This approximation assumes equivalent workers and does not account for shared bottlenecks such as API quotas or database connections.

### 3.5 Backpressure strategies

| Strategy             | Description                  | Use case                      |
| -------------------- | ---------------------------- | ----------------------------- |
| Bounded queues       | Limit queued work            | Memory protection             |
| Rate limiting        | Restrict request rate        | External API quotas           |
| Admission control    | Accept or reject work        | Overloaded ingestion API      |
| Consumer throttling  | Limit worker processing      | Provider protection           |
| Queue prioritization | Process important jobs first | Interactive vs bulk workloads |
| Autoscaling          | Increase worker capacity     | Sustained workload growth     |
| Load shedding        | Drop low-priority work       | Severe overload               |

### 3.6 RAG-specific implementation

Use different processing pools:

```text
                    INGESTION API
                          |
                     JOB ROUTER
                          |
             +------------+------------+
             |            |            |
             v            v            v
          PRIORITY      STANDARD      BULK
           QUEUE         QUEUE        QUEUE
             |            |            |
             v            v            v
        Fast Workers  Normal Workers  Batch Workers
```

This prevents bulk re-indexing from starving interactive uploads.

---

### 4. Bulkhead Pattern

### 4.1 Definition

The bulkhead pattern isolates resources so failure or overload in one subsystem does not consume all resources required by other subsystems.

The name comes from compartments in a ship. If one compartment floods, the others remain protected.

### Without bulkheads

```text
                 RAG APPLICATION
                       |
              SHARED WORKER POOL
                       |
       +---------------+---------------+
       |               |               |
       v               v               v
    OCR JOBS      EMBEDDING JOBS    LLM JOBS
       |               |               |
       +---------------+---------------+
                       |
                  SATURATION
                       |
                 TOTAL FAILURE
```

If OCR jobs consume all workers, embedding and LLM tasks may stop receiving resources.

### With bulkheads

```text
                 RAG APPLICATION
                       |
          +------------+------------+
          |            |            |
          v            v            v
       OCR POOL    EMBEDDING POOL  LLM POOL
          |            |            |
          v            v            v
       Isolated     Isolated      Isolated
       Resources    Resources     Resources
```

### 4.2 Resource isolation

Bulkheads can isolate:

- Worker pools.
- Thread pools.
- Database connection pools.
- HTTP connection pools.
- CPU quotas.
- Memory limits.
- Queue partitions.
- Tenant workloads.
- External provider clients.

### 4.3 Python implementation

```python
import asyncio


class WorkerBulkheads:

    def __init__(self):

        self.ocr_semaphore = asyncio.Semaphore(4)

        self.embedding_semaphore = asyncio.Semaphore(8)

        self.llm_semaphore = asyncio.Semaphore(12)

    async def process_ocr(self, document):

        async with self.ocr_semaphore:
            return await run_ocr(document)

    async def generate_embeddings(self, chunks):

        async with self.embedding_semaphore:
            return await embed_chunks(chunks)

    async def generate_answer(self, prompt):

        async with self.llm_semaphore:
            return await call_llm(prompt)
```

Each subsystem has its own concurrency limit.

The limits must be chosen based on actual resource capacity, provider quotas, latency, and workload behavior.

### 4.4 Bulkhead vs backpressure

| Property       | Bulkhead                | Backpressure                      |
| -------------- | ----------------------- | --------------------------------- |
| Purpose        | Isolate resources       | Control incoming workload         |
| Main mechanism | Separate resource pools | Flow control                      |
| Prevents       | Failure propagation     | Overload accumulation             |
| Example        | Separate OCR workers    | Reject uploads when queue is full |
| Scope          | Resource isolation      | Producer-consumer relationship    |

They complement each other.

### 4.5 Tenant-level bulkheads

A multi-tenant RAG platform should prevent one tenant from monopolizing shared resources.

Example:

```text
                    EMBEDDING SERVICE
                           |
                +----------+----------+
                |          |          |
                v          v          v
             TENANT A   TENANT B   TENANT C
              LIMIT      LIMIT      LIMIT
                |          |          |
                v          v          v
             WORKERS    WORKERS    WORKERS
```

Possible controls:

- Maximum concurrent ingestion jobs per tenant.
- Maximum embedding requests per minute.
- Maximum tokens per hour.
- Maximum document size.
- Maximum query concurrency.
- Tenant-specific queue weights.

---

### 5. Circuit Breaker Pattern

### 5.1 Definition

A circuit breaker prevents repeated calls to a dependency that is likely unavailable.

Repeatedly calling a failing service wastes resources and may cause cascading failures.

A circuit breaker has three primary states:

1. CLOSED
2. OPEN
3. HALF-OPEN

### 5.2 Circuit breaker states

### CLOSED

Requests are allowed.

Failures are monitored.

```text
Application ---> Dependency
```

### OPEN

Requests are rejected or sent to a fallback without calling the failing dependency.

```text
Application ---> Circuit Breaker
                       |
                       v
                   REJECT / FALLBACK
```

### HALF-OPEN

After a recovery interval, a limited number of test requests are allowed.

```text
Application
    |
    v
Circuit Breaker
    |
    v
Limited Probe
    |
    +---- Success ----> CLOSED
    |
    +---- Failure ----> OPEN
```

### 5.3 State transitions

```text
                 CLOSED
                    |
             Failure threshold
                    |
                    v
                  OPEN
                    |
              Recovery timeout
                    |
                    v
                HALF-OPEN
                 /      \
          Success      Failure
             |             |
             v             v
          CLOSED          OPEN
```

### 5.4 Configuration

Typical configuration:

| Parameter         | Meaning                           |
| ----------------- | --------------------------------- |
| Failure threshold | Failures required to open         |
| Rolling window    | Period used to measure failures   |
| Open duration     | Time before probing recovery      |
| Half-open limit   | Number of test requests           |
| Success threshold | Successful probes needed to close |
| Timeout           | Maximum dependency call duration  |

A robust circuit breaker should distinguish failures that indicate dependency unavailability from application errors that should not affect circuit state.

For example, a malformed request returning HTTP 400 should not usually count as a provider outage.

### 5.5 Python implementation

The following is a simplified single-process circuit breaker for illustrating state transitions.

```python
import asyncio
import time
from enum import Enum


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:

    def __init__(
        self,
        failure_threshold=5,
        recovery_timeout=30
    ):

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout

        self.failure_count = 0
        self.last_failure_time = None

        self.state = CircuitState.CLOSED
        self.lock = asyncio.Lock()

    async def call(self, operation):

        async with self.lock:

            if self.state == CircuitState.OPEN:

                elapsed = (
                    time.monotonic()
                    - self.last_failure_time
                )

                if elapsed < self.recovery_timeout:
                    raise RuntimeError(
                        "Circuit is OPEN"
                    )

                self.state = CircuitState.HALF_OPEN

        try:

            result = await operation()

            async with self.lock:

                self.failure_count = 0
                self.state = CircuitState.CLOSED

            return result

        except Exception:

            async with self.lock:

                self.failure_count += 1
                self.last_failure_time = time.monotonic()

                if self.failure_count >= self.failure_threshold:
                    self.state = CircuitState.OPEN

                elif self.state == CircuitState.HALF_OPEN:
                    self.state = CircuitState.OPEN

            raise
```

This is educational, not production-ready. Concurrent half-open probes require explicit limits, and the lock should not serialize the entire dependency call. Production implementations also need rolling-window metrics, typed failure classification, cancellation handling, and suitable multi-process behavior.

### 5.6 Circuit breaker in RAG

Consider an embedding provider outage.

```text
User Query
    |
    v
Embedding Client
    |
    v
Circuit Breaker
    |
    +------ CLOSED ------> Embedding API
    |
    +------ OPEN --------> Fallback Retrieval
    |
    +------ HALF-OPEN ---> Recovery Probe
```

Fallback retrieval may use:

- BM25.
- Keyword search.
- Cached query embeddings, if valid.
- A secondary embedding provider with a compatible index.

The fallback must not silently use embeddings from an incompatible model or vector space.

### 5.7 Circuit breaker vs retry

| Property    | Retry                          | Circuit Breaker                      |
| ----------- | ------------------------------ | ------------------------------------ |
| Purpose     | Recover from transient failure | Stop calls to unhealthy dependency   |
| Behavior    | Repeat request                 | Temporarily reject request           |
| Useful for  | Timeouts and temporary errors  | Sustained dependency outage          |
| Risk        | Retry storm                    | Prematurely blocking healthy service |
| Combination | Yes                            | Yes                                  |

Retries should generally be bounded and circuit-breaker-aware.

---

### 6. Retry with Exponential Backoff

### 6.1 Why retry?

Distributed systems experience transient failures:

- Network interruptions.
- Temporary database connection loss.
- HTTP 429.
- HTTP 502.
- HTTP 503.
- HTTP 504.
- Temporary provider overload.

Retrying may allow an operation to succeed without user intervention.

However, retrying permanent errors wastes resources.

### 6.2 Exponential backoff

The delay increases after each failed attempt.

```math
d_n = \min(d_{\max}, d_0 \times 2^n)
```

Example:

| Attempt | Delay without cap |
| ------- | ----------------: |
| 1       |          1 second |
| 2       |         2 seconds |
| 3       |         4 seconds |
| 4       |         8 seconds |
| 5       |        16 seconds |
| 6       |        32 seconds |

### 6.3 Jitter

If thousands of workers fail at the same time, synchronized retries can overload the recovering dependency.

Jitter adds randomness to retry delays.

Full jitter:

```math
d_n = U(0,\min(d_{\max},d_0 \times 2^n))
```

### 6.4 Python implementation

```python
import asyncio
import random


async def retry_async(
    operation,
    max_attempts=5,
    base_delay=1,
    max_delay=30
):

    for attempt in range(max_attempts):

        try:
            return await operation()

        except TransientError:

            if attempt == max_attempts - 1:
                raise

            upper_bound = min(
                max_delay,
                base_delay * (2 ** attempt)
            )

            delay = random.uniform(
                0,
                upper_bound
            )

            await asyncio.sleep(delay)
```

`TransientError` is an application-defined exception representing a retryable failure.

### 6.5 Retry classification

| Failure                 | Retry policy                              |
| ----------------------- | ----------------------------------------- |
| Network timeout         | Retry within deadline                     |
| Connection reset        | Retry                                     |
| HTTP 429                | Respect `Retry-After` when provided     |
| HTTP 502                | Usually retry                             |
| HTTP 503                | Usually retry                             |
| HTTP 504                | Usually retry                             |
| HTTP 400                | Do not retry unchanged request            |
| HTTP 401                | Refresh credentials or fail               |
| HTTP 403                | Do not retry without authorization change |
| Invalid PDF             | Do not retry unchanged input              |
| Schema validation error | Do not retry unchanged input              |

### 6.6 Retry amplification

Suppose a request is retried five times at three different layers:

- API gateway.
- Application service.
- HTTP client.

If every layer independently performs five attempts, the worst-case number of downstream attempts can reach:

```math
5 \times 5 \times 5 = 125
```

This is retry amplification.

Use:

- One clearly defined retry owner per dependency boundary.
- A shared deadline.
- Bounded attempts.
- Retry budgets.
- Circuit breakers.
- Idempotency keys.

---

### 7. Timeout Propagation

### 7.1 Definition

A timeout specifies the maximum duration an operation is allowed to consume.

Without timeouts, a request may remain blocked indefinitely.

In RAG, a user query may call:

```text
API Gateway
   |
   v
Query Service
   |
   v
Embedding API
   |
   v
Vector Database
   |
   v
Reranker
   |
   v
LLM API
```

Each component must respect the remaining time budget.

### 7.2 End-to-end deadline

Suppose the total request deadline is 10 seconds.

| Operation            | Budget |
| -------------------- | -----: |
| Authentication       |  0.5 s |
| Query embedding      |  1.5 s |
| Vector retrieval     |  1.0 s |
| Reranking            |  1.5 s |
| Context construction |  0.5 s |
| LLM generation       |  4.0 s |
| Response overhead    |  1.0 s |
| Total                | 10.0 s |

These are illustrative budgets, not universal production defaults.

### 7.3 Timeout hierarchy

```text
CLIENT DEADLINE: 10s
        |
        v
API DEADLINE: 9s
        |
        v
QUERY SERVICE: 8s
        |
        +------ Embedding: 1.5s
        |
        +------ Retrieval: 1.0s
        |
        +------ Reranking: 1.5s
        |
        +------ LLM: remaining budget
```

A downstream operation should not receive more time than the remaining upstream deadline.

### 7.4 Python timeout

```python
import asyncio


async def retrieve_with_timeout(query):

    try:

        return await asyncio.wait_for(
            vector_search(query),
            timeout=2.0
        )

    except asyncio.TimeoutError:

        raise RuntimeError(
            "Vector retrieval exceeded deadline"
        )
```

### 7.5 Propagating deadlines

Use a deadline rather than independently assigning long timeouts at every layer.

```python
import asyncio
import time


def remaining_time(deadline):

    return max(
        0,
        deadline - time.monotonic()
    )


async def query_pipeline(query, deadline):

    timeout = remaining_time(deadline)

    if timeout <= 0:
        raise TimeoutError("Request deadline exceeded")

    return await asyncio.wait_for(
        process_query(query),
        timeout=timeout
    )
```

A real distributed implementation should propagate deadline metadata through HTTP or RPC requests and enforce it at every service boundary.

### 7.6 Timeout types

| Timeout            | Purpose                              |
| ------------------ | ------------------------------------ |
| Connection timeout | Maximum time to establish connection |
| Read timeout       | Maximum wait for response data       |
| Write timeout      | Maximum time to send request data    |
| Request timeout    | Overall operation limit              |
| Queue timeout      | Maximum waiting time for a worker    |
| Database timeout   | Maximum query execution or wait time |
| Workflow timeout   | Maximum lifecycle duration           |

Timeouts should be selected from observed latency distributions and the user-facing deadline.

---

### 8. Rate Limiting

### 8.1 Definition

Rate limiting controls how frequently a client or tenant can perform an operation.

It protects infrastructure from excessive traffic and helps enforce provider quotas.

Examples:

- 100 retrieval requests per minute per user.
- 20 document uploads per minute per tenant.
- 500 embedding requests per minute per provider account.
- 10 concurrent LLM generations per tenant.

### 8.2 Common algorithms

### A. Fixed Window Counter

Counts requests in fixed time intervals.

```text
10:00:00 - 10:00:59
Allowed: 100 requests
```

Advantages:

- Simple.
- Low memory overhead.

Disadvantages:

- Boundary bursts can occur.

### B. Sliding Window Log

Stores individual request timestamps.

The system counts requests inside a moving time interval.

Advantages:

- Accurate.
- Avoids fixed-window boundary bursts.

Disadvantages:

- More storage and processing overhead.

### C. Sliding Window Counter

Approximates a sliding window using current and previous fixed-window counters.

Advantages:

- Lower memory usage than a full request log.
- Smoother limits than fixed windows.

### D. Token Bucket

Tokens are added at a configured refill rate.

Each request consumes tokens.

```text
             TOKEN GENERATOR
                    |
                    v
                TOKEN BUCKET
                    |
             +------+------+
             |             |
          Tokens        No Tokens
             |             |
             v             v
          ALLOW          REJECT
```

Advantages:

- Allows controlled bursts.
- Easy to configure.

### E. Leaky Bucket

Requests enter a queue and are processed at a controlled rate.

Useful for smoothing bursty workloads.

### 8.3 Algorithm comparison

| Algorithm       | Burst handling           | Memory          | Main use                |
| --------------- | ------------------------ | --------------- | ----------------------- |
| Fixed window    | Boundary bursts possible | Low             | Simple API quotas       |
| Sliding log     | Accurate moving window   | High            | Strict rate limits      |
| Sliding counter | Approximate              | Low             | General API limits      |
| Token bucket    | Controlled bursts        | Low             | API/provider protection |
| Leaky bucket    | Smooth output rate       | Queue-dependent | Traffic shaping         |

### 8.4 Token bucket implementation

```python
import time


class TokenBucket:

    def __init__(
        self,
        capacity,
        refill_rate
    ):

        self.capacity = capacity
        self.refill_rate = refill_rate

        self.tokens = capacity
        self.last_refill = time.monotonic()

    def allow_request(self, cost=1):

        now = time.monotonic()

        elapsed = now - self.last_refill

        self.tokens = min(
            self.capacity,
            self.tokens + elapsed * self.refill_rate
        )

        self.last_refill = now

        if self.tokens >= cost:

            self.tokens -= cost
            return True

        return False
```

This implementation is process-local and is not safe as a shared global rate limiter across multiple application instances.

A distributed implementation can use Redis with an atomic Lua script or another centralized rate-limiting mechanism.

### 8.5 Rate limiting in RAG

Different operations should have separate quotas.

| Operation      | Rate-limit dimension             |
| -------------- | -------------------------------- |
| Upload         | Requests and bytes per tenant    |
| OCR            | Jobs and processing minutes      |
| Embedding      | Tokens and requests per provider |
| Retrieval      | Queries per user                 |
| Reranking      | Candidates per second            |
| LLM generation | Requests, tokens, concurrency    |
| Re-indexing    | Background compute budget        |

A single request counter is insufficient when workloads have different resource costs.

---

### 9. Load Shedding

### 9.1 Definition

Load shedding deliberately rejects or drops work when the system is overloaded.

It protects critical operations from being overwhelmed.

Unlike backpressure, which attempts to regulate work flow, load shedding may reject work immediately.

### 9.2 Architecture

```text
                 INCOMING REQUESTS
                         |
                         v
                  LOAD MONITOR
                         |
              +----------+----------+
              |                     |
              v                     v
          NORMAL LOAD          OVERLOAD
              |                     |
              v                     v
          ACCEPT ALL          PRIORITY FILTER
                                    |
                          +---------+---------+
                          |                   |
                          v                   v
                       CRITICAL            OPTIONAL
                          |                   |
                          v                   v
                       ACCEPT              REJECT
```

### 9.3 RAG load-shedding priorities

Possible priority levels:

| Priority | Operation                        | Overload behavior        |
| -------- | -------------------------------- | ------------------------ |
| Critical | Authentication and authorization | Preserve                 |
| High     | Interactive retrieval            | Preserve within capacity |
| Medium   | Interactive document ingestion   | Queue or throttle        |
| Low      | Bulk re-indexing                 | Pause                    |
| Low      | Background analytics             | Delay                    |
| Optional | Expensive secondary reranking    | Use fallback if safe     |

Never shed authorization checks merely to improve latency.

### 9.4 Load-shedding mechanisms

- Reject low-priority requests.
- Pause background ingestion.
- Limit maximum context size.
- Reduce candidate count within tested quality bounds.
- Disable optional secondary model calls.
- Enforce tenant concurrency quotas.
- Return HTTP 429 or 503 with suitable retry guidance.
- Preserve health and administrative endpoints.

### 9.5 Graceful degradation vs load shedding

Load shedding rejects work to preserve system stability.

Graceful degradation returns reduced functionality while maintaining useful service.

They can be combined.

---

### 10. Graceful Degradation

### 10.1 Definition

Graceful degradation means maintaining core functionality when optional or non-critical components fail.

A RAG system should avoid turning every dependency failure into a total outage.

### 10.2 Example fallback chain

```text
              USER QUERY
                   |
                   v
            PRIMARY RETRIEVAL
                   |
              +----+----+
              |         |
            SUCCESS   FAILURE
              |         |
              v         v
           CONTINUE   BM25 SEARCH
                         |
                    +----+----+
                    |         |
                  SUCCESS   FAILURE
                    |         |
                    v         v
                 CONTINUE  CACHED RESULT
                              |
                         +----+----+
                         |         |
                       SUCCESS   FAILURE
                         |         |
                         v         v
                      CONTINUE  LIMITED
                                RESPONSE
```

The fallback chain must preserve correctness and authorization.

### 10.3 RAG fallback strategies

| Failure                  | Primary behavior         | Fallback                                               |
| ------------------------ | ------------------------ | ------------------------------------------------------ |
| Embedding API down       | Generate query embedding | BM25 or keyword retrieval                              |
| Vector database down     | Semantic search          | Secondary index or keyword search                      |
| Reranker unavailable     | Rerank candidates        | Use initial retrieval ordering                         |
| Cache unavailable        | Read cache               | Query source systems                                   |
| LLM provider unavailable | Generate answer          | Secondary provider or transparent unavailable response |
| OCR unavailable          | OCR scanned document     | Queue for later processing                             |
| Analytics unavailable    | Record metrics           | Buffer or drop non-critical analytics                  |

### 10.4 Important correctness rule

A fallback should not silently reduce trustworthiness.

For example:

- Do not return stale cached answers after document access has been revoked.
- Do not use a different embedding model against an incompatible vector index.
- Do not claim that a document was indexed when indexing failed.
- Do not invent an answer when retrieval returned no valid evidence.
- Do not bypass tenant authorization because the primary database is unavailable.

A safe system may return a clear temporary-unavailability response instead of an unsafe fallback.

### 10.5 Reliability-aware RAG response

A response can expose degraded operation:

```json
{
  "answer": "I found relevant information using keyword retrieval.",
  "retrieval_mode": "bm25_fallback",
  "degraded": true,
  "source_count": 4
}
```

This makes reduced capability observable to the client and monitoring system.

---

### 11. Health Checks

### 11.1 Definition

Health checks determine whether a service is operating correctly.

Common health-check types:

1. Liveness.
2. Readiness.
3. Startup.

### 11.2 Liveness probe

Answers:

**Is the process alive, or should it be restarted?**

A liveness check should usually avoid deep dependency checks.

If an external LLM provider is unavailable, restarting every application instance is unlikely to help.

Example:

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/health/live")
async def liveness():

    return {
        "status": "alive"
    }
```

### 11.3 Readiness probe

Answers:

**Can this instance safely receive traffic?**

A readiness check may verify:

- Application initialization.
- Required configuration.
- Database connectivity.
- Essential internal resources.

```python
@app.get("/health/ready")
async def readiness():

    database_ready = await check_database()

    if not database_ready:
        return {
            "status": "not_ready"
        }

    return {
        "status": "ready"
    }
```

An external optional dependency should not necessarily make the whole service unready. Readiness should reflect the service's actual traffic contract.

### 11.4 Startup probe

Answers:

**Has the application completed initialization?**

Useful for:

- Loading large models.
- Building indexes.
- Initializing connection pools.
- Loading configuration.
- Starting background consumers.

### 11.5 Health-check comparison

| Probe     | Question                      | Failure action            |
| --------- | ----------------------------- | ------------------------- |
| Liveness  | Is process functioning?       | Restart process           |
| Readiness | Can instance receive traffic? | Remove from traffic       |
| Startup   | Has initialization completed? | Delay liveness evaluation |

### 11.6 Kubernetes example

```yaml
apiVersion: apps/v1
kind: Deployment

metadata:
  name: rag-retrieval

spec:
  replicas: 3

  selector:
    matchLabels:
      app: rag-retrieval

  template:
    metadata:
      labels:
        app: rag-retrieval

    spec:
      containers:
        - name: retrieval
          image: rag-retrieval:latest

          ports:
            - containerPort: 8000

          startupProbe:
            httpGet:
              path: /health/startup
              port: 8000
            periodSeconds: 5
            failureThreshold: 30

          livenessProbe:
            httpGet:
              path: /health/live
              port: 8000
            periodSeconds: 10
            failureThreshold: 3

          readinessProbe:
            httpGet:
              path: /health/ready
              port: 8000
            periodSeconds: 5
            failureThreshold: 3
```

Production deployments should pin image versions and configure probe thresholds based on measured startup and recovery behavior.

---

### 12. Failure Recovery

### 12.1 Definition

Failure recovery restores a service or workflow after an unexpected failure.

Recovery should preserve data integrity and prevent duplicate side effects.

### 12.2 Recovery strategies

| Strategy             | Purpose                                     |
| -------------------- | ------------------------------------------- |
| Retry                | Recover from transient errors               |
| Restart              | Recover a failed process                    |
| Failover             | Switch to another healthy instance          |
| Rollback             | Revert a bad deployment                     |
| Replay               | Reprocess durable events                    |
| Compensation         | Undo or neutralize partial business effects |
| Reconciliation       | Repair inconsistent downstream state        |
| Restore              | Recover from backups                        |
| Circuit breaker      | Stop calls to unhealthy dependencies        |
| Graceful degradation | Preserve reduced functionality              |

### 12.3 Worker crash recovery

Consider a document worker:

```text
Job Received
     |
     v
Text Extracted
     |
     v
Chunks Generated
     |
     v
WORKER CRASH
```

The workflow must resume safely.

A durable job record might contain:

```json
{
  "job_id": "job_123",
  "document_id": "doc_123",
  "document_version": 5,
  "current_step": "chunking",
  "status": "processing",
  "attempt": 2,
  "lease_expires_at": "2026-12-30T00:05:00Z"
}
```

After the lease expires, another worker can claim the job.

Use atomic claiming:

```sql
UPDATE ingestion_jobs
SET
    status = 'processing',
    lease_owner = :worker_id,
    lease_expires_at = NOW() + INTERVAL '60 seconds'
WHERE id = :job_id
  AND (
      status = 'queued'
      OR (
          status = 'processing'
          AND lease_expires_at < NOW()
      )
  )
RETURNING *;
```

This is a simplified lease claim. A complete implementation should use an attempt counter, fencing token or version, renewal, and conditional completion to prevent an expired worker from committing stale results.

### 12.4 Recovery after database failure

Possible steps:

1. Detect database unavailability.
2. Stop accepting operations that require unavailable durable writes.
3. Preserve already committed outbox records.
4. Re-establish connections with bounded retries.
5. Verify database readiness.
6. Resume queued work.
7. Run consistency checks.
8. Monitor error rates and queue lag.

Never acknowledge a message if the required durable state was not committed.

### 12.5 Recovery after vector database failure

Possible steps:

1. Open the vector database circuit breaker.
2. Stop or delay indexing workers.
3. Preserve pending indexing jobs.
4. Continue safe operations that do not require the vector database.
5. Use keyword retrieval if the query path supports it.
6. Restore vector database connectivity.
7. Resume indexing with bounded concurrency.
8. Reconcile expected and actual vector counts.
9. Validate index version consistency.

---

### 13. Failure Domains and Cascading Failures

### 13.1 Failure domains

A failure domain is a boundary within which a failure can occur.

Examples:

- Process.
- Container.
- Host.
- Availability zone.
- Region.
- Database cluster.
- Cloud provider.
- External API provider.

A reliable system avoids placing all critical functionality inside one failure domain.

### 13.2 Cascading failure example

```text
Embedding API becomes slow
          |
          v
Requests remain in flight
          |
          v
Application connection pool fills
          |
          v
API request latency increases
          |
          v
Clients retry requests
          |
          v
Request volume increases
          |
          v
Application becomes overloaded
          |
          v
Entire RAG service degrades
```

### 13.3 Prevention

- Timeouts.
- Circuit breakers.
- Bounded concurrency.
- Backpressure.
- Retry budgets.
- Bulkheads.
- Load shedding.
- Connection-pool limits.
- Autoscaling.
- Dependency isolation.

---

### 14. Reliability in Multi-Provider RAG

A RAG platform may use multiple providers:

```text
              RAG APPLICATION
                    |
          +---------+---------+
          |         |         |
          v         v         v
       PROVIDER A PROVIDER B PROVIDER C
```

A fallback provider can improve availability, but it introduces compatibility concerns.

### Embedding compatibility

Embeddings from different models may have different:

- Dimensions.
- Vector distributions.
- Tokenization.
- Semantic geometry.
- Similarity behavior.

Never mix incompatible embedding spaces in the same retrieval operation.

A safe migration strategy:

```text
Embedding Model A
       |
       v
Index A

Embedding Model B
       |
       v
Index B
       |
       v
Validation
       |
       v
Traffic Switch
```

### LLM fallback

LLM providers may differ in:

- Context windows.
- Tool-calling support.
- Structured output behavior.
- Safety policies.
- Latency.
- Pricing.
- Output quality.

Use provider-specific adapters and validate fallback behavior before production deployment.

---

### 15. SLO, SLA, and SLI for RAG

### 15.1 SLI — Service Level Indicator

A measurable indicator of service performance.

Examples:

- Successful query percentage.
- P95 retrieval latency.
- P99 end-to-end response latency.
- Ingestion completion rate.
- Embedding provider error rate.
- Queue age.

### 15.2 SLO — Service Level Objective

A target for an SLI.

Example:

```text
Retrieval API:
99.9% successful requests per 30 days.

Query latency:
P95 below 1.5 seconds.

Ingestion:
99% of valid documents indexed within 10 minutes.
```

Targets must be measured over defined windows and exclude only explicitly documented cases.

### 15.3 SLA — Service Level Agreement

A contractual commitment to customers.

It may include:

- Availability commitments.
- Response-time targets.
- Support commitments.
- Service credits.
- Exclusions.

An internal SLO is not automatically a contractual SLA.

### 15.4 Example RAG SLO table

| Service        | SLI                        | Example SLO                       |
| -------------- | -------------------------- | --------------------------------- |
| Query API      | Successful requests        | 99.9%                             |
| Retrieval      | P95 latency                | Below 1.5 seconds                 |
| LLM generation | P95 time to first token    | Below 2 seconds                   |
| Ingestion      | Completion within target   | 99% within 10 minutes             |
| Queue          | Maximum age                | Below 5 minutes under normal load |
| Authorization  | Correct access enforcement | 100% required                     |
| Deletion       | Completion time            | Defined by retention policy       |

Security guarantees should not be weakened to meet availability objectives.

---

### 16. Chaos Engineering

### 16.1 Definition

Chaos engineering deliberately introduces controlled failures to verify whether the system behaves as expected.

It is not random production destruction.

It is a disciplined experiment with:

- A hypothesis.
- A controlled failure.
- Observable metrics.
- A defined blast radius.
- A rollback procedure.

### 16.2 RAG chaos experiments

| Experiment                   | Expected behavior                                    |
| ---------------------------- | ---------------------------------------------------- |
| Stop vector database         | Circuit opens; fallback or controlled error          |
| Block embedding provider     | Retries remain bounded                               |
| Kill ingestion worker        | Job lease expires and job is recovered               |
| Stop Kafka                   | Outbox backlog grows without losing committed events |
| Slow LLM API                 | Deadline and concurrency limits protect service      |
| Disable Redis                | Cache fallback works without database overload       |
| Deliver duplicate event      | Consumer remains idempotent                          |
| Deliver stale indexing event | Version check rejects stale update                   |
| Fill queue                   | Admission control throttles new work                 |
| Revoke tenant access         | Cached results do not bypass authorization           |

### 16.3 Experiment example

**Hypothesis:** If the embedding provider becomes unavailable, retrieval requests will not exhaust the application connection pool.

Procedure:

1. Establish baseline latency and error rate.
2. Limit test traffic to a controlled environment.
3. Simulate embedding provider timeouts.
4. Observe retry count.
5. Observe circuit breaker state.
6. Measure connection-pool usage.
7. Verify fallback retrieval.
8. Restore the provider.
9. Verify automatic recovery.

Success criteria should be defined before running the experiment.

---

### 17. Production Reliability Checklist

## Application

- [ ] Every external request has a timeout.
- [ ] Retry behavior is bounded.
- [ ] Retryable and permanent errors are distinguished.
- [ ] Idempotency is implemented for retried writes.
- [ ] Cancellation is handled.
- [ ] Resource pools are bounded.

## Dependencies

- [ ] Critical dependencies have circuit breakers.
- [ ] Connection pools have limits.
- [ ] Dependency failures are observable.
- [ ] Fallbacks are tested.
- [ ] Provider quotas are enforced.

## Messaging

- [ ] Queues are durable where required.
- [ ] Consumers acknowledge after durable processing.
- [ ] Duplicate messages are safe.
- [ ] Poison messages reach DLQ.
- [ ] DLQ replay is controlled.
- [ ] Queue lag is monitored.

## Infrastructure

- [ ] Liveness checks exist.
- [ ] Readiness checks exist.
- [ ] Startup probes exist where needed.
- [ ] Autoscaling policies are defined.
- [ ] Worker resource limits are configured.
- [ ] Backups are tested.
- [ ] Recovery procedures are documented.

## Operations

- [ ] SLI and SLO definitions exist.
- [ ] Dashboards expose dependency health.
- [ ] Alerts have actionable thresholds.
- [ ] Runbooks are documented.
- [ ] Deployment rollback is tested.
- [ ] Reconciliation jobs exist.
- [ ] Chaos experiments are performed.

---

### 18. Advanced Interview Questions

### Q1. What is backpressure?

Backpressure is a flow-control mechanism that prevents producers from overwhelming downstream consumers by slowing, buffering, throttling, or rejecting incoming work.

### Q2. What is the bulkhead pattern?

Bulkheads isolate resources into independent pools so one subsystem's overload does not exhaust resources required by other subsystems.

### Q3. Explain circuit breaker states.

- CLOSED: requests are allowed.
- OPEN: calls are rejected or redirected.
- HALF-OPEN: limited probes test recovery.

### Q4. Why should retries use jitter?

Jitter prevents many clients from retrying simultaneously after a shared failure, reducing synchronized traffic spikes.

### Q5. What is retry amplification?

Retry amplification occurs when multiple application layers retry independently, multiplying downstream requests during failure.

### Q6. How do you prevent cascading failures?

Use bounded retries, deadlines, circuit breakers, backpressure, bulkheads, rate limiting, load shedding, and dependency isolation.

### Q7. What is timeout propagation?

Timeout propagation carries an end-to-end deadline through service boundaries so downstream operations cannot consume more time than the remaining request budget.

### Q8. Difference between liveness and readiness?

Liveness checks whether the process should continue running. Readiness checks whether it should receive traffic.

### Q9. Why should a liveness probe not check every external dependency?

An external outage could cause all application instances to restart unnecessarily, worsening the incident.

### Q10. What is graceful degradation?

Graceful degradation preserves core functionality by disabling optional capabilities or using safe alternatives when dependencies fail.

### Q11. How would you handle an embedding provider outage?

Open the provider circuit breaker, preserve ingestion jobs, apply bounded retries, use a compatible secondary provider or keyword retrieval where appropriate, and reconcile pending work after recovery.

### Q12. What is load shedding?

Load shedding deliberately rejects or drops selected work to preserve critical system functionality under overload.

### Q13. How would you protect a RAG platform from one tenant consuming all resources?

Use per-tenant concurrency limits, quotas, weighted queues, rate limiting, and isolated resource pools.

### Q14. What is the difference between an SLI and an SLO?

An SLI is a measured service indicator. An SLO is the target value for that indicator over a defined period.

### Q15. What is chaos engineering?

It is controlled experimentation that validates system resilience by introducing failures and observing whether the system meets predefined expectations.

### Q16. How do you recover a partially completed ingestion workflow?

Persist workflow state, use leases, make each stage idempotent, retry transient failures, compensate where appropriate, and reconcile downstream state.

### Q17. Why are timeouts and circuit breakers complementary?

Timeouts bound the duration of individual calls. Circuit breakers prevent repeated calls to a dependency that is persistently unhealthy.

### Q18. How can a fallback create a correctness problem?

A fallback may use stale, incompatible, unauthorized, or lower-quality data. Fallbacks must preserve access control and disclose degraded operation.

### Q19. What is an error budget?

An error budget is the allowed unreliability under a defined SLO. It helps balance feature delivery against reliability work.

### Q20. Design a resilient RAG architecture.

Use independently scalable services, durable queues, transactional outbox, idempotent workers, bulkheads, bounded retries, circuit breakers, deadline propagation, graceful degradation, health probes, observability, and recovery automation.

---

### 19. Practical Assignments

## Assignment 1 — Backpressure

Build a document ingestion queue with:

- Bounded capacity.
- Multiple consumers.
- Queue-depth monitoring.
- Producer throttling.
- Overload rejection.

## Assignment 2 — Bulkhead

Create independent worker pools for:

- OCR.
- Embeddings.
- Vector indexing.
- LLM generation.

Simulate OCR saturation and verify that interactive retrieval remains operational.

## Assignment 3 — Circuit Breaker

Implement:

- CLOSED.
- OPEN.
- HALF-OPEN.
- Failure thresholds.
- Recovery timeout.
- Limited recovery probes.

Test with a simulated embedding provider outage.

## Assignment 4 — Retry System

Implement:

- Exponential backoff.
- Full jitter.
- Retry classification.
- Maximum attempts.
- Deadline-aware retries.
- `Retry-After` support.

## Assignment 5 — Distributed Rate Limiter

Build a Redis-backed token bucket.

Requirements:

- Atomic updates.
- Per-user limits.
- Per-tenant limits.
- Provider-wide quotas.
- Burst handling.

## Assignment 6 — Graceful Degradation

Build a retrieval fallback chain:

```text
Vector Search
    |
    v
BM25 Search
    |
    v
Cached Result
    |
    v
Controlled Unavailable Response
```

Ensure authorization is checked for every returned result.

## Assignment 7 — Kubernetes Health Checks

Create liveness, readiness, and startup endpoints.

Deploy them using Kubernetes probes and test recovery behavior.

## Assignment 8 — Chaos Engineering

Simulate:

- Redis outage.
- Kafka outage.
- Vector DB timeout.
- Embedding API 429.
- Worker termination.
- LLM latency spike.

Record observed failure behavior and verify recovery.

---

### 20. Final Knowledge Checklist

- [ ] Reliability, availability, resilience, and fault tolerance.
- [ ] MTBF and MTTR.
- [ ] Availability and error budgets.
- [ ] Backpressure and queue stability.
- [ ] Bulkhead isolation.
- [ ] Circuit breaker state transitions.
- [ ] Exponential backoff.
- [ ] Full jitter.
- [ ] Retry amplification.
- [ ] Timeout propagation.
- [ ] Connection and request timeouts.
- [ ] Fixed and sliding window rate limiting.
- [ ] Token bucket and leaky bucket.
- [ ] Load shedding.
- [ ] Graceful degradation.
- [ ] Liveness, readiness, and startup probes.
- [ ] Worker recovery and leases.
- [ ] Cascading failures.
- [ ] SLI, SLO, and SLA.
- [ ] Chaos engineering.
- [ ] Multi-provider fallback.
- [ ] Multi-tenant isolation.
- [ ] Production incident recovery.

---

### 21. Official References

## Reliability and architecture

- [Microsoft Azure Architecture Center — Cloud Design Patterns](https://learn.microsoft.com/en-us/azure/architecture/patterns/)
- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html)
- [Google SRE Book](https://sre.google/sre-book/table-of-contents/)
- [Google SRE Workbook](https://sre.google/workbook/table-of-contents/)

## Kubernetes

- [Kubernetes Liveness, Readiness, and Startup Probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/)
- [Kubernetes Resource Management](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/)

## Distributed systems

- [Resilience4j Documentation](https://resilience4j.readme.io/)
- [Temporal Documentation](https://docs.temporal.io/)
- [Redis Documentation](https://redis.io/docs/latest/)

## Observability

- [OpenTelemetry Documentation](https://opentelemetry.io/docs/)
- [Prometheus Documentation](https://prometheus.io/docs/)

## Chaos engineering

- [Principles of Chaos Engineering](https://principlesofchaos.org/)
- [AWS Fault Injection Service](https://docs.aws.amazon.com/fis/)

---

**Chapter 31 complete.**
