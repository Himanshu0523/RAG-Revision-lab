
# 26. Production Deployment of RAG Systems

## 1. Introduction

Production deployment is the process of converting a RAG prototype into a secure, scalable, observable, reliable, and maintainable application.

A production RAG system must handle more than document retrieval and LLM generation. It must support:

- Concurrent users.
- Large document collections.
- Asynchronous ingestion.
- Distributed retrieval.
- Authentication and authorization.
- Model and database failures.
- Monitoring and alerting.
- Continuous deployment.
- Cost management.
- Data retention and deletion.
- Disaster recovery.

A notebook-based RAG pipeline is not automatically production-ready.

### 1.1 Development RAG vs production RAG

| Dimension       | Prototype            | Production                      |
| --------------- | -------------------- | ------------------------------- |
| Data ingestion  | Manual               | Automated pipeline              |
| Storage         | Local files          | Durable object storage          |
| Vector database | Local index          | Managed or distributed database |
| Embeddings      | One-off generation   | Versioned embedding service     |
| Retrieval       | Direct function call | Authorized retrieval service    |
| LLM             | Direct API call      | Gateway or model service        |
| Authentication  | Often absent         | Centralized identity            |
| Error handling  | Basic exceptions     | Retries, timeouts, fallbacks    |
| Observability   | Print statements     | Metrics, logs, traces           |
| Deployment      | Local environment    | Containerized infrastructure    |
| Scaling         | Single process       | Horizontal scaling              |
| Evaluation      | Manual testing       | Automated regression evaluation |
| Security        | Minimal              | Defense in depth                |

---

## 2. Production RAG Architecture

### 2.1 High-level architecture

```text
                       CLIENTS
                          |
                          v
                    API GATEWAY
                          |
               Authentication / Rate Limits
                          |
                          v
                  RAG APPLICATION API
                          |
                 QUERY ORCHESTRATOR
                          |
          +---------------+---------------+
          |               |               |
          v               v               v
     Query Cache    Conversation DB   User Context
          |
          v
     Embedding Service
          |
          v
     Retrieval Service
          |
       +--+--+
       |     |
       v     v
    Vector  BM25
      DB    Index
       |     |
       +--+--+
          |
          v
       Reranker
          |
          v
     Context Builder
          |
          v
      LLM Gateway
          |
          v
     Output Validator
          |
          v
     Streaming Response


             ASYNCHRONOUS INGESTION

        Upload API
             |
             v
       Object Storage
             |
             v
        Message Queue
             |
             v
      Ingestion Workers
             |
       +-----+-----+
       |     |     |
       v     v     v
     Parse  Chunk Embed
       |     |     |
       +-----+-----+
             |
             v
        Vector Index
             |
             v
      Ingestion Status DB
```

### 2.2 Separate online and offline workloads

**Online workloads:**

- Query processing.
- Embedding user queries.
- Retrieval.
- Reranking.
- Generation.
- Streaming responses.

**Offline workloads:**

- Document parsing.
- Chunking.
- Embedding generation.
- Bulk indexing.
- Re-indexing.
- Evaluation.
- Data cleanup.

Separating these workloads prevents large ingestion jobs from consuming resources needed by interactive requests.

---

## 3. Production Service Architecture

A modular architecture separates responsibilities into independently manageable services.

| Service               | Responsibility                         |
| --------------------- | -------------------------------------- |
| API Gateway           | Routing, authentication, rate limiting |
| Auth Service          | Identity and token management          |
| Document Service      | Upload and document lifecycle          |
| Ingestion Service     | Processing workflow                    |
| Embedding Service     | Vector generation                      |
| Retrieval Service     | Dense and sparse search                |
| Reranking Service     | Candidate ranking                      |
| RAG Orchestrator      | Workflow coordination                  |
| LLM Gateway           | Model routing and generation           |
| Evaluation Service    | Quality measurement                    |
| Observability Service | Metrics, logs, traces                  |

### 3.1 Monolith vs microservices

| Factor              | Modular monolith | Microservices  |
| ------------------- | ---------------- | -------------- |
| Initial complexity  | Lower            | Higher         |
| Deployment          | Simpler          | More complex   |
| Network overhead    | Lower            | Higher         |
| Independent scaling | Limited          | Strong         |
| Team ownership      | Centralized      | Distributed    |
| Failure isolation   | Process-level    | Service-level  |
| Operational cost    | Usually lower    | Usually higher |

**Recommendation:** Start with a well-structured modular application unless independent scaling, team ownership, deployment requirements, or isolation justify microservices.

Do not split a RAG system into many services merely because the architecture diagram looks more advanced.

---

## 4. Infrastructure Components

### 4.1 Core infrastructure

| Component           | Purpose                | Example technologies         |
| ------------------- | ---------------------- | ---------------------------- |
| API server          | Handle client requests | FastAPI, Express             |
| Object storage      | Store source documents | S3, MinIO                    |
| Relational database | Users, metadata, jobs  | PostgreSQL                   |
| Vector database     | Store embeddings       | Qdrant, Milvus               |
| Search engine       | Lexical search         | OpenSearch, Elasticsearch    |
| Cache               | Cache results          | Redis                        |
| Message broker      | Distribute jobs        | Kafka, RabbitMQ              |
| LLM provider        | Generate responses     | Hosted or self-hosted models |
| Container runtime   | Package applications   | Docker                       |
| Orchestrator        | Manage containers      | Kubernetes                   |
| Monitoring          | Collect metrics        | Prometheus                   |
| Visualization       | Dashboards             | Grafana                      |
| Tracing             | Distributed traces     | OpenTelemetry                |

### 4.2 Infrastructure selection principles

Choose technologies based on:

- Dataset size.
- Query volume.
- Ingestion volume.
- Latency requirements.
- Data residency.
- Security requirements.
- Team expertise.
- Operational budget.
- Recovery requirements.

A managed service may reduce operational overhead. Self-hosting may provide more control but requires stronger infrastructure expertise.

---

## 5. Environment Configuration

Production secrets and configuration must not be embedded in source code.

### 5.1 Environment separation

Maintain separate configurations for:

```text
development
testing
staging
production
```

Each environment should have its own:

- Database credentials.
- Vector database endpoint.
- API keys.
- Storage bucket.
- Cache namespace.
- Logging configuration.
- Allowed origins.
- Rate limits.

### 5.2 Example environment template

```env
# Application
APP_ENV=development
APP_HOST=0.0.0.0
APP_PORT=8000
LOG_LEVEL=INFO

# PostgreSQL
DATABASE_URL=postgresql://user:password@localhost:5432/ragdb

# Redis
REDIS_URL=redis://localhost:6379/0

# Vector database
VECTOR_DB_URL=http://localhost:6333
VECTOR_COLLECTION=rag_documents

# Object storage
OBJECT_STORAGE_ENDPOINT=http://localhost:9000
OBJECT_STORAGE_BUCKET=rag-documents

# Embeddings
EMBEDDING_PROVIDER=your-provider
EMBEDDING_MODEL=your-embedding-model

# LLM
LLM_PROVIDER=your-provider
LLM_MODEL=your-model
LLM_API_KEY=replace-with-secret

# Security
JWT_ISSUER=https://auth.example.com
JWT_AUDIENCE=rag-api

# Observability
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

This is a development template. Production secrets should come from a secrets manager or secure deployment configuration.

### 5.3 Configuration validation

Fail fast when required settings are missing.

```python
import os

REQUIRED = [
    "DATABASE_URL",
    "REDIS_URL",
    "VECTOR_DB_URL",
    "LLM_API_KEY"
]

def validate_environment():
    missing = [
        key for key in REQUIRED
        if not os.getenv(key)
    ]

    if missing:
        raise RuntimeError(
            f"Missing environment variables: {missing}"
        )
```

Avoid printing secret values in validation errors.

---

## 6. Containerization with Docker

Containers package an application and its runtime dependencies into a consistent deployment unit.

### 6.1 Benefits

- Reproducible environments.
- Dependency isolation.
- Consistent development and production runtime.
- Easier deployment.
- Resource limits.
- Simplified scaling.

### 6.2 Example FastAPI Dockerfile

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home appuser

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000"]
```

### 6.3 Docker best practices

- Use trusted, pinned base images.
- Prefer multi-stage builds when appropriate.
- Run as a non-root user.
- Avoid copying `.env` files into images.
- Add `.dockerignore`.
- Scan images for vulnerabilities.
- Minimize image size.
- Use health checks.
- Set CPU and memory limits.
- Keep secrets outside the image.

### 6.4 Example `.dockerignore`

```text
.git
.env
.env.*
__pycache__
.pytest_cache
.venv
venv
node_modules
dist
build
*.log
```

---

## 7. Local Multi-Service Deployment with Docker Compose

Docker Compose is useful for local development and integration testing.

### 7.1 Example architecture

```text
Docker Compose
    |
    +-- rag-api
    |
    +-- postgres
    |
    +-- redis
    |
    +-- qdrant
    |
    +-- minio
    |
    +-- worker
```

### 7.2 Example `docker-compose.yml`

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
      qdrant:
        condition: service_started

  worker:
    build: .
    command: python -m app.worker
    env_file:
      - .env
    depends_on:
      - redis
      - postgres
      - qdrant

  postgres:
    image: postgres:16
    environment:
      POSTGRES_DB: ragdb
      POSTGRES_USER: raguser
      POSTGRES_PASSWORD: localpassword
    volumes:
      - postgres_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U raguser -d ragdb"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  postgres_data:
  qdrant_data:
```

This example is for local development. Pin image versions or digests for reproducible deployments. Do not use default credentials or publicly expose internal database ports in production.

`depends_on` controls startup ordering, not complete application readiness. Each service must still handle temporary dependency failures.

### 7.3 Useful commands

```bash
# Start services
docker compose up -d

# View status
docker compose ps

# Follow logs
docker compose logs -f api

# Rebuild images
docker compose build

# Stop services
docker compose down

# Stop and remove volumes
docker compose down -v
```

The final command deletes persistent local development data. Use it carefully.

---

## 8. Kubernetes Deployment

Kubernetes manages containerized workloads across a cluster.

### 8.1 Core concepts

| Concept          | Responsibility               |
| ---------------- | ---------------------------- |
| Pod              | Smallest deployable workload |
| Deployment       | Manages stateless replicas   |
| Service          | Stable network endpoint      |
| ConfigMap        | Non-secret configuration     |
| Secret           | Sensitive configuration      |
| Ingress          | External HTTP routing        |
| HPA              | Horizontal Pod Autoscaler    |
| Job              | Finite task execution        |
| CronJob          | Scheduled task execution     |
| PersistentVolume | Persistent storage           |
| StatefulSet      | Stateful workload management |

### 8.2 Example API Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: rag-api
  template:
    metadata:
      labels:
        app: rag-api
    spec:
      containers:
        - name: rag-api
          image: registry.example.com/rag-api:v1.0.0
          ports:
            - containerPort: 8000
          env:
            - name: APP_ENV
              value: production
          resources:
            requests:
              cpu: "250m"
              memory: "512Mi"
            limits:
              cpu: "1"
              memory: "1Gi"
          readinessProbe:
            httpGet:
              path: /ready
              port: 8000
            periodSeconds: 10
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 20
```

### 8.3 Kubernetes Service

```yaml
apiVersion: v1
kind: Service
metadata:
  name: rag-api
spec:
  selector:
    app: rag-api
  ports:
    - port: 80
      targetPort: 8000
  type: ClusterIP
```

### 8.4 Horizontal scaling

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rag-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: rag-api
  minReplicas: 3
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
```

CPU-only autoscaling may not be sufficient for RAG workloads. Consider queue depth, active requests, GPU utilization, and model-provider limits.

### 8.5 Kubernetes production considerations

- Configure readiness and liveness probes.
- Set resource requests and limits.
- Use pod disruption budgets.
- Configure autoscaling.
- Use network policies.
- Restrict service accounts.
- Use external secrets management.
- Configure persistent storage.
- Apply rolling updates.
- Test cluster failure and recovery.

---

## 9. CI/CD Pipeline

Continuous Integration and Continuous Deployment automate building, testing, and releasing software.

### 9.1 CI/CD stages

```text
Developer Push
      |
      v
Source Checkout
      |
      v
Dependency Installation
      |
      v
Lint and Static Analysis
      |
      v
Unit Tests
      |
      v
Integration Tests
      |
      v
Security Scanning
      |
      v
RAG Evaluation
      |
      v
Build Container
      |
      v
Push Image
      |
      v
Deploy Staging
      |
      v
Smoke Tests
      |
      v
Production Approval
      |
      v
Production Deployment
      |
      v
Post-Deployment Monitoring
```

### 9.2 What to test in a RAG CI/CD pipeline

**Application tests**

- API behavior.
- Authentication.
- Authorization.
- Input validation.
- Error handling.

**Retrieval tests**

- Recall@K.
- MRR.
- NDCG@K.
- Metadata filtering.
- Tenant isolation.

**Generation tests**

- Answer correctness.
- Faithfulness.
- Citation validity.
- Abstention behavior.

**Infrastructure tests**

- Database migrations.
- Queue connectivity.
- Storage access.
- Container health.
- Secret availability.

### 9.3 Example GitHub Actions workflow

```yaml
name: RAG CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Lint
        run: |
          ruff check .

      - name: Unit tests
        run: |
          pytest tests/unit -q

      - name: Integration tests
        run: |
          pytest tests/integration -q
```

Pin third-party GitHub Actions to reviewed versions or immutable commit SHAs in security-sensitive production workflows. Add secrets and service dependencies through the repository's approved configuration.

### 9.4 RAG evaluation gates

A deployment should be rejected if important quality metrics regress beyond accepted thresholds.

Example policy:

```text
Recall@10 must not decrease beyond tolerance.
Faithfulness must remain above the release threshold.
Tenant isolation tests must all pass.
No critical security regression is permitted.
p95 latency must remain within the SLO.
```

Evaluation thresholds should be based on a representative dataset and confidence in metric reliability.

---

## 10. Deployment Strategies

### 10.1 Rolling deployment

Gradually replace old application replicas with new ones.

Advantages:

- Low downtime.
- Incremental rollout.
- Straightforward deployment.

Risks:

- Old and new versions may run simultaneously.
- Database and event schema compatibility is required.

### 10.2 Blue-green deployment

```text
                 Load Balancer
                       |
                +------+------+
                |             |
                v             v
           Blue Version   Green Version
           Current        New Release
```

Switch traffic after validating the new environment.

Advantages:

- Fast traffic switch.
- Straightforward application rollback.

Risks:

- Requires duplicate infrastructure capacity.
- Database migrations still require compatibility planning.

### 10.3 Canary deployment

Send a small percentage of traffic to the new version.

```text
                 User Traffic
                      |
                +-----+-----+
                |           |
                v           v
             Stable       Canary
              95%           5%
```

Monitor:

- Error rate.
- p95 latency.
- Retrieval quality.
- Answer quality.
- Cost per request.

Increase traffic only when the canary meets release criteria.

### 10.4 Shadow deployment

Run a new version alongside the existing system without using its output as the user-facing answer.

Compare:

- Retrieval results.
- Ranking.
- Generated answers.
- Latency.
- Token consumption.

Ensure shadow traffic does not cause duplicate external side effects or expose sensitive data to unauthorized environments.

### 10.5 Deployment strategy comparison

| Strategy   | Main benefit             | Main limitation         |
| ---------- | ------------------------ | ----------------------- |
| Rolling    | Efficient gradual update | Version compatibility   |
| Blue-green | Fast traffic switch      | Duplicate capacity      |
| Canary     | Risk-controlled release  | Traffic management      |
| Shadow     | Safe comparison          | Additional compute cost |

---

## 11. Database Migrations and Index Versioning

RAG systems often maintain several related data stores:

- Relational metadata.
- Original documents.
- Extracted text.
- Chunks.
- Embeddings.
- Search indexes.
- Cache entries.

A production deployment must keep these components consistent.

### 11.1 Database migration practices

- Version every migration.
- Test migrations against realistic data.
- Prefer backward-compatible schema changes.
- Back up before risky changes.
- Separate schema deployment from application release when necessary.
- Provide a recovery strategy.
- Monitor migration duration.

### 11.2 Expand-and-contract migration

```text
Old Schema
    |
    v
Add New Compatible Fields
    |
    v
Deploy Code Supporting Both
    |
    v
Backfill Existing Data
    |
    v
Switch Reads and Writes
    |
    v
Remove Old Fields Later
```

This reduces the risk of deployments where old and new application instances run simultaneously.

### 11.3 Embedding versioning

An embedding record should carry relevant version metadata:

```json
{
  "document_id": "doc_101",
  "chunk_id": "chunk_005",
  "embedding_model": "embedding-model-v2",
  "embedding_dimension": 1024,
  "chunking_version": "v3",
  "content_hash": "sha256-value",
  "index_version": "index-v2"
}
```

Never mix vectors from incompatible embedding spaces in a way that makes similarity comparisons invalid.

### 11.4 Re-indexing strategy

For a new embedding model:

1. Create a new index or collection.
2. Reprocess documents.
3. Generate new embeddings.
4. Validate dimensions and metadata.
5. Run retrieval evaluation.
6. Compare latency and quality.
7. Switch traffic.
8. Retain the old index temporarily for rollback.
9. Remove obsolete data according to retention policy.

---

## 12. Production Scaling

### 12.1 Horizontal vs vertical scaling

| Approach   | Description                        | Example           |
| ---------- | ---------------------------------- | ----------------- |
| Vertical   | Increase resources of one instance | More RAM or CPU   |
| Horizontal | Add instances                      | More API replicas |

Horizontal scaling is often useful for stateless API and worker services.

Stateful services require appropriate replication, partitioning, and consistency design.

### 12.2 Scaling individual components

| Component         | Scaling strategy                |
| ----------------- | ------------------------------- |
| API               | Horizontal replicas             |
| Ingestion workers | Queue-driven scaling            |
| Embedding service | Batch and GPU scaling           |
| Vector database   | Sharding and replication        |
| BM25 index        | Search-node scaling             |
| Reranker          | Dedicated inference workers     |
| LLM gateway       | Provider/model routing          |
| Redis             | Memory and topology planning    |
| PostgreSQL        | Query optimization and replicas |

### 12.3 Capacity planning

Estimate request throughput:

```math
QPS=\frac{TotalRequests}{TotalSeconds}
```

Estimate concurrent requests using Little's Law:

```math
L=\lambda W
```

Where:

- $`L`$: average number of requests in the system.
- $`\lambda`$: arrival rate.
- $`W`$: average time in the system.

Example:

If a service receives 20 requests per second and average response time is 2 seconds:

```math
L=20\times2=40
```

The system has approximately 40 requests in flight on average under those assumptions.

This is a planning approximation, not a direct replica-count formula.

### 12.4 Capacity planning variables

- Requests per second.
- Concurrent requests.
- Average and maximum prompt tokens.
- Average completion tokens.
- Retrieval candidate count.
- Embedding throughput.
- Reranking throughput.
- Ingestion volume.
- Dataset size.
- Peak-to-average traffic ratio.

---

## 13. Reliability and High Availability

Production RAG must continue operating when individual dependencies fail.

### 13.1 Dependency failure scenarios

| Dependency     | Failure                    | Possible response                             |
| -------------- | -------------------------- | --------------------------------------------- |
| Redis          | Cache unavailable          | Bypass cache safely                           |
| Vector DB      | Retrieval unavailable      | Use permitted fallback or abstain             |
| BM25           | Lexical search unavailable | Continue dense retrieval if safe              |
| Reranker       | Ranking unavailable        | Use initial ranking with reduced quality      |
| LLM provider   | Generation unavailable     | Route to approved fallback                    |
| Object storage | Upload unavailable         | Reject or queue only if durable               |
| Message broker | Ingestion unavailable      | Return retryable status or persist job safely |

### 13.2 Health endpoints

Common endpoint purposes:

```text
/health
/ready
/live
```

- Liveness: process is alive.
- Readiness: instance can serve its assigned workload.
- Dependency health: checks the state of required external services.

Do not make liveness fail merely because a noncritical external dependency is temporarily unavailable; this can trigger restart loops.

### 13.3 Graceful degradation

Examples:

- Bypass cache if Redis is down.
- Skip reranking if the reranker is unavailable.
- Use a permitted alternate retrieval path.
- Return an explicit temporary-unavailability response when evidence cannot be retrieved.
- Queue ingestion jobs if durable queueing is available.

Never silently return an unsupported answer merely to keep the endpoint responsive.

### 13.4 Disaster recovery

Define:

- Recovery Time Objective (RTO).
- Recovery Point Objective (RPO).
- Backup frequency.
- Backup encryption.
- Restore procedures.
- Index rebuild procedures.
- Region failure procedures.
- Credential recovery.

A backup is useful only if restoration has been tested.

---

## 14. Observability and Monitoring

### 14.1 Three pillars of observability

| Pillar  | Purpose                           |
| ------- | --------------------------------- |
| Logs    | Explain individual events         |
| Metrics | Measure system behavior over time |
| Traces  | Follow requests across services   |

### 14.2 Important production metrics

**Application**

- Request count.
- Error rate.
- Request duration.
- Active connections.

**Retrieval**

- Search duration.
- Candidate count.
- Recall on evaluation datasets.
- Reranker duration.
- Empty-result rate.

**LLM**

- Time to first token.
- Time per output token.
- Input tokens.
- Output tokens.
- Provider errors.
- Model-specific latency.

**Infrastructure**

- CPU.
- Memory.
- GPU utilization.
- Queue depth.
- Database connections.
- Disk usage.
- Network throughput.

**Business and quality**

- Successful answer rate.
- User feedback.
- Citation validity.
- Cost per successful answer.

### 14.3 Distributed tracing

```text
Request ID: req_123
    |
    +--> API Gateway
    |
    +--> Authentication
    |
    +--> Query Embedding
    |
    +--> Vector Search
    |
    +--> BM25 Search
    |
    +--> Reranking
    |
    +--> LLM Generation
    |
    +--> Output Validation
```

Use OpenTelemetry-compatible instrumentation where possible.

Avoid high-cardinality metric labels such as raw queries, full user IDs, or document contents. Use controlled identifiers in traces and logs according to privacy policy.

---

## 15. Security in Production Deployment

### 15.1 Infrastructure security

- HTTPS and TLS.
- Private database networks.
- Secret managers.
- Least-privilege IAM.
- Network policies.
- Container image scanning.
- Dependency vulnerability scanning.
- Secure backups.
- Access logging.
- Key rotation.

### 15.2 Supply-chain security

Production builds depend on:

- Python packages.
- JavaScript packages.
- Container base images.
- CI/CD actions.
- Model artifacts.
- External APIs.

Controls:

- Pin dependencies.
- Generate software bills of materials (SBOMs).
- Scan dependencies.
- Verify image provenance.
- Restrict build credentials.
- Review model and dataset sources.
- Use signed artifacts where appropriate.

### 15.3 Production access control

Separate privileges for:

- Developers.
- Operators.
- Ingestion workers.
- Retrieval workers.
- Database administrators.
- Security administrators.

Production access should be audited and restricted.

---

## 16. Cost and Resource Optimization

### 16.1 Cost categories

```math
C_{total} =
C_{compute}+
C_{storage}+
C_{database}+
C_{vector}+
C_{embedding}+
C_{LLM}+
C_{network}+
C_{monitoring}
```

### 16.2 Cost-control methods

- Batch embedding requests.
- Incrementally index changed documents.
- Use model routing.
- Cache eligible responses.
- Limit unnecessary context.
- Use efficient vector indexes.
- Scale workers based on workload.
- Apply storage retention policies.
- Track tenant-level consumption.
- Set budget alerts.

### 16.3 Cost per tenant

For multi-tenant applications, track resource consumption by tenant.

Potential dimensions:

- Uploaded documents.
- Indexed chunks.
- Embedding tokens.
- Retrieval requests.
- Generation tokens.
- Storage consumption.
- Worker processing time.

This enables quota enforcement and more accurate cost allocation.

---

## 17. Production Release Runbook

### Before deployment

- [ ] Tests pass.
- [ ] Security scans pass.
- [ ] RAG evaluation passes.
- [ ] Database migration reviewed.
- [ ] Embedding and prompt versions recorded.
- [ ] Secrets configured.
- [ ] Backup verified.
- [ ] Rollback procedure documented.

### During deployment

- [ ] Deploy to staging.
- [ ] Run smoke tests.
- [ ] Validate health checks.
- [ ] Start canary rollout.
- [ ] Monitor errors and latency.
- [ ] Compare retrieval and answer quality.
- [ ] Increase traffic gradually.

### After deployment

- [ ] Verify production health.
- [ ] Check ingestion queue.
- [ ] Check retrieval success.
- [ ] Check LLM provider errors.
- [ ] Check p95 and p99 latency.
- [ ] Review cost metrics.
- [ ] Confirm rollback readiness.
- [ ] Record deployment outcome.

---

## 18. Production RAG Failure Scenarios

| Scenario                   | Detection                     | Response                                   |
| -------------------------- | ----------------------------- | ------------------------------------------ |
| Vector DB unavailable      | Connection and query errors   | Fail safely or use approved fallback       |
| Embedding provider outage  | Embedding failures            | Route to compatible provider if configured |
| Queue backlog              | Queue age and depth           | Scale workers and apply admission control  |
| Incorrect index version    | Evaluation regression         | Restore previous index                     |
| Prompt regression          | Quality evaluation            | Roll back prompt version                   |
| Database migration failure | Migration status              | Follow migration recovery plan             |
| Cache contamination        | Authorization tests and audit | Disable affected cache and investigate     |
| LLM rate limit             | Provider errors               | Backoff and controlled routing             |
| Worker crash               | Job failures                  | Retry idempotently and use DLQ             |
| Region outage              | Availability monitoring       | Execute disaster recovery plan             |

---

## 19. Production Deployment Project

Build a deployable RAG platform with the following components.

### 19.1 Suggested repository structure

```text
production-rag/
│
├── app/
│   ├── api/
│   │   ├── routes/
│   │   └── dependencies.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── security.py
│   │   └── logging.py
│   │
│   ├── ingestion/
│   │   ├── parser.py
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   └── worker.py
│   │
│   ├── retrieval/
│   │   ├── dense.py
│   │   ├── sparse.py
│   │   └── reranker.py
│   │
│   ├── rag/
│   │   ├── orchestrator.py
│   │   ├── context.py
│   │   └── generator.py
│   │
│   ├── storage/
│   │   ├── postgres.py
│   │   ├── vector_db.py
│   │   └── object_store.py
│   │
│   └── main.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── security/
│   └── evaluation/
│
├── deployment/
│   ├── docker/
│   └── kubernetes/
│
├── scripts/
│   ├── migrate.py
│   ├── reindex.py
│   └── evaluate.py
│
├── docs/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

### 19.2 Required features

**Core application**

- Document upload API.
- Authentication.
- Document-level authorization.
- RAG query API.
- Streaming responses.
- Conversation persistence.

**Ingestion**

- Asynchronous processing.
- Document parsing.
- Chunking.
- Embedding generation.
- Vector indexing.
- Retry and dead-letter handling.

**Retrieval**

- Dense search.
- Sparse search.
- Hybrid retrieval.
- Reranking.
- Metadata filtering.

**Production operations**

- Docker deployment.
- CI/CD.
- Health checks.
- Metrics and traces.
- Evaluation gates.
- Backup and restore.
- Deployment rollback.

### 19.3 Completion criteria

- [ ] Local development works through Docker Compose.
- [ ] Application and worker services run independently.
- [ ] Documents are indexed asynchronously.
- [ ] Unauthorized documents cannot be retrieved.
- [ ] Retrieval evaluation is automated.
- [ ] Model and index versions are tracked.
- [ ] Cache invalidation is tested.
- [ ] CI/CD pipeline passes.
- [ ] Staging deployment is repeatable.
- [ ] Monitoring and alerts are active.
- [ ] Backup restoration has been tested.
- [ ] Rollback procedure has been exercised.

---

## 20. Advanced Interview Questions

### Q1. How would you deploy a RAG system for 100,000 concurrent users?

Start by clarifying workload assumptions: request rate, concurrency, context size, latency targets, model throughput, ingestion rate, and availability requirements.

Then design:

- Horizontally scalable stateless APIs.
- Distributed query orchestration.
- Dedicated embedding and reranking services.
- Scalable vector and lexical search.
- Model gateway and capacity controls.
- Caching with authorization isolation.
- Queue-based ingestion.
- Backpressure and rate limiting.
- Distributed observability.
- Multi-region recovery where justified.

Capacity-test the system. Replica count cannot be derived from user count alone.

### Q2. Why separate ingestion from query processing?

Ingestion is resource-intensive and often asynchronous. Separating it protects interactive query latency from indexing spikes and allows each workload to scale independently.

### Q3. How do you deploy a new embedding model without downtime?

Create a separate index, generate new embeddings, validate quality, and gradually switch retrieval traffic. Keep the previous index until the new one is proven stable and rollback is no longer needed.

### Q4. What is the difference between liveness and readiness?

Liveness determines whether the process should be restarted. Readiness determines whether it should receive traffic. A service can be alive but temporarily unable to serve requests.

### Q5. How would you prevent a faulty prompt release?

Version prompts, evaluate changes against a regression dataset, deploy through canary or shadow testing, monitor quality and latency, and retain an immediate rollback path.

### Q6. How do you handle vector database failure?

Use timeouts, bounded retries, circuit breakers, and an approved fallback path. If no safe retrieval path exists, return an explicit failure or abstention rather than fabricate evidence.

### Q7. Why is database schema compatibility important during rolling deployments?

Old and new application versions may operate simultaneously. A backward-compatible expand-and-contract migration prevents one version from breaking the other.

### Q8. What should be included in RAG observability?

Stage-level latency, retrieval metrics, model usage, token consumption, errors, queue health, cache behavior, answer quality, and cost.

### Q9. How do you estimate RAG infrastructure capacity?

Measure request arrival rates, concurrency, latency, token sizes, embedding throughput, retrieval throughput, ingestion workload, and peak traffic. Use load testing and Little's Law as part of capacity planning.

### Q10. How would you design disaster recovery?

Define RTO and RPO, back up source documents and metadata, protect database snapshots, document index rebuild procedures, test restore workflows, and establish regional recovery procedures.

### Q11. Why should RAG evaluation be part of CI/CD?

A deployment can be technically healthy while retrieval or answer quality regresses. Automated evaluation catches quality failures before release.

### Q12. Should every RAG component be a microservice?

No. Use independent services when they provide measurable benefits in scaling, isolation, deployment, or ownership. A modular monolith is often simpler for an initial production release.

---

## 21. Practical Assignments

### Assignment 1: Docker deployment

- Containerize the RAG API.
- Add PostgreSQL, Redis, and Qdrant.
- Add persistent volumes.
- Add health checks.
- Run an integration test through Docker Compose.

### Assignment 2: CI/CD

- Create a GitHub Actions workflow.
- Add linting and unit tests.
- Add integration tests.
- Add security scanning.
- Add an evaluation gate.
- Build and publish a container image.

### Assignment 3: Kubernetes

- Deploy the API.
- Create a Service.
- Configure readiness and liveness probes.
- Set resource limits.
- Configure HPA.
- Test rolling deployment.

### Assignment 4: Blue-green or canary release

- Deploy two application versions.
- Route traffic gradually.
- Compare errors and latency.
- Test rollback.
- Record the release procedure.

### Assignment 5: Production observability

- Instrument API requests.
- Trace retrieval and generation.
- Track token consumption.
- Build a latency dashboard.
- Add alerts for queue backlog and provider errors.

### Assignment 6: Disaster recovery

- Back up metadata and source documents.
- Record vector index configuration.
- Restore the application in a clean environment.
- Rebuild or restore the index.
- Measure RTO and RPO.

---

## 22. Key Takeaways

1. Production RAG requires architecture, security, observability, and operational discipline.
2. Separate interactive query workloads from asynchronous ingestion.
3. Use Docker for reproducible packaging and Kubernetes when orchestration needs justify it.
4. Automate application, security, and RAG quality testing through CI/CD.
5. Version prompts, embeddings, chunking configurations, and indexes.
6. Deploy changes through controlled release strategies.
7. Scale individual bottlenecks instead of scaling every service uniformly.
8. Monitor retrieval quality as well as infrastructure health.
9. Design graceful degradation and disaster recovery before failures occur.
10. A successful production system must be measurable, recoverable, secure, and maintainable.

## 23. References

### Containerization and orchestration

- [Docker Documentation](https://docs.docker.com/)
- [Docker Compose Documentation](https://docs.docker.com/compose/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [Kubernetes Deployment Strategies](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)

### CI/CD and software delivery

- [GitHub Actions Documentation](https://docs.github.com/en/actions)
- [The Twelve-Factor App](https://12factor.net/)
- [Google SRE Book](https://sre.google/sre-book/table-of-contents/)

### Observability

- [OpenTelemetry Documentation](https://opentelemetry.io/docs/)
- [Prometheus Documentation](https://prometheus.io/docs/)
- [Grafana Documentation](https://grafana.com/docs/)

### Data and infrastructure

- [PostgreSQL Documentation](https://www.postgresql.org/docs/)
- [Redis Documentation](https://redis.io/docs/latest/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [MinIO Documentation](https://min.io/docs/)

### Security

- [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/)
- [NIST Cybersecurity Framework](https://www.nist.gov/cyberframework)

---

**Next chapter:** `docs/27-interview-preparation.md` — RAG fundamentals, architecture, retrieval, embeddings, vector databases, advanced RAG patterns, evaluation, optimization, security, production system design, and practical interview problems.
