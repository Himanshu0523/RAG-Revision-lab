
# 15. Advanced RAG

## 1. Introduction to Advanced RAG

Advanced Retrieval-Augmented Generation (Advanced RAG) improves the basic Naive RAG pipeline through specialized techniques at three stages:

1. **Pre-retrieval:** Improve the query and knowledge base before searching.
2. **Retrieval:** Retrieve more relevant, diverse, and accurate information.
3. **Post-retrieval:** Refine retrieved results before passing them to the LLM.

Naive RAG generally follows:

```text
User Query
    |
    v
Embedding Model
    |
    v
Vector Similarity Search
    |
    v
Top-K Chunks
    |
    v
LLM
    |
    v
Answer
```

Advanced RAG introduces additional components:

```text
                         USER QUERY
                              |
                              v
                    QUERY ANALYSIS
                              |
                              v
                    QUERY TRANSFORMATION
                              |
                              v
                     QUERY EXPANSION
                              |
                              v
                    MULTI-STRATEGY RETRIEVAL
                      /       |        \
                     /        |         \
              Dense Search  BM25     Metadata Filter
                     \        |         /
                      \       |        /
                       v      v       v
                       RESULT FUSION
                              |
                              v
                         RERANKING
                              |
                              v
                     CONTEXT REFINEMENT
                              |
                              v
                       CONTEXT ASSEMBLY
                              |
                              v
                       PROMPT BUILDER
                              |
                              v
                             LLM
                              |
                              v
                       FAITHFUL ANSWER
```

### Objectives

- Improve retrieval precision and recall.
- Reduce irrelevant context.
- Handle ambiguous and complex questions.
- Improve answer faithfulness.
- Reduce hallucination risk.
- Optimize retrieval latency and token consumption.
- Build scalable production RAG systems.

---

## 2. Three Stages of Advanced RAG

### 2.1 Pre-retrieval optimization

Pre-retrieval techniques improve the query and indexed knowledge before retrieval.

| Technique                        | Purpose                                       |
| -------------------------------- | --------------------------------------------- |
| Query rewriting                  | Rewrite unclear queries                       |
| Query expansion                  | Generate additional search terms              |
| Query decomposition              | Split complex questions                       |
| Multi-query retrieval            | Search using multiple query variants          |
| HyDE                             | Generate hypothetical documents for retrieval |
| Metadata filtering               | Restrict the search space                     |
| Context-aware query construction | Include conversation context                  |

Example:

Original query:

```text
How does it work?
```

Conversation context:

```text
Previous topic: Redis caching
```

Rewritten query:

```text
How does Redis caching work, and how does it
improve application response time?
```

The rewritten query contains more useful retrieval information.

### 2.2 Retrieval optimization

Retrieval optimization improves the quality of documents selected from the knowledge base.

| Technique                | Purpose                                    |
| ------------------------ | ------------------------------------------ |
| Dense retrieval          | Semantic similarity                        |
| Sparse retrieval         | Keyword matching                           |
| Hybrid retrieval         | Combine dense and sparse search            |
| Multi-vector retrieval   | Represent documents using multiple vectors |
| Parent-child retrieval   | Retrieve small chunks with larger context  |
| Metadata-aware retrieval | Filter by document attributes              |
| Multi-hop retrieval      | Retrieve information across multiple steps |

### 2.3 Post-retrieval optimization

Post-retrieval techniques improve the retrieved context before generation.

| Technique                 | Purpose                           |
| ------------------------- | --------------------------------- |
| Cross-encoder reranking   | Reorder retrieved chunks          |
| Context compression       | Remove irrelevant information     |
| Context filtering         | Eliminate low-quality chunks      |
| Deduplication             | Remove repeated information       |
| Sentence selection        | Keep relevant sentences           |
| Context ordering          | Arrange evidence logically        |
| Token-budget optimization | Fit context into the model window |

---

## 3. Query Rewriting

Query rewriting converts the user's original question into a better retrieval query.

### Example

Original:

```text
Why is my API slow?
```

Rewritten:

```text
Common causes of slow REST API response times,
including database query latency, network overhead,
blocking operations, and inefficient caching.
```

### Why query rewriting matters

- User queries may be incomplete.
- Conversational questions may contain pronouns.
- Users may use informal terminology.
- Search systems may require more descriptive queries.
- Original wording may not match document terminology.

### Implementation

```python
from openai import OpenAI

client = OpenAI()

def rewrite_query(question: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Rewrite the user's question for document retrieval.

                Rules:
                - Preserve the original intent.
                - Resolve references when context is provided.
                - Add useful technical terminology.
                - Do not answer the question.
                - Return only the rewritten query.
                """
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()
```

### Important considerations

- Rewriting can accidentally change user intent.
- Technical identifiers should be preserved.
- Names, dates, numbers, and error codes should not be removed.
- Rewriting adds LLM latency and cost.
- Keep the original query available for fallback and evaluation.

---

## 4. Query Expansion

Query expansion generates multiple related queries from one original query.

Example:

```text
Original:
How does Redis improve performance?
```

Expanded queries:

```text
1. How does Redis caching work?
2. How does in-memory storage reduce latency?
3. Redis cache hit and cache miss behavior.
4. Redis caching strategies for backend applications.
5. Redis versus database query performance.
```

### Query expansion workflow

```text
Original Query
      |
      v
LLM Query Generator
      |
      v
Multiple Search Queries
      |
      v
Parallel Retrieval
      |
      v
Merge Results
      |
      v
Deduplicate
      |
      v
Rerank
      |
      v
Final Context
```

### Implementation

```python
import json
from openai import OpenAI

client = OpenAI()

def expand_query(question: str, count: int = 4):
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": f"""
                Generate {count} distinct search queries.

                Preserve the user's intent.
                Cover different relevant terminology.
                Return valid JSON with a queries array.
                """
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    result = json.loads(
        response.choices[0].message.content
    )

    return result["queries"]
```

### Advantages

- Improves recall.
- Finds information expressed using different terminology.
- Helps with terminology mismatch.
- Supports broad technical questions.

### Limitations

- More retrieval operations.
- More latency and computational cost.
- May retrieve redundant or irrelevant documents.
- Requires result fusion and deduplication.

---

## 5. Multi-Query Retrieval

Multi-query retrieval executes multiple related searches and combines their results.

Unlike a single-query approach, it searches different semantic interpretations of the same question.

### Architecture

```text
                  USER QUERY
                       |
                       v
                QUERY GENERATOR
                       |
          +------------+------------+
          |            |            |
          v            v            v
       Query 1      Query 2      Query 3
          |            |            |
          v            v            v
       Search       Search       Search
          |            |            |
          +------------+------------+
                       |
                       v
                  RESULT FUSION
                       |
                       v
                   DEDUPLICATE
                       |
                       v
                    RERANK
                       |
                       v
                  FINAL CONTEXT
```

### Multi-query versus query expansion

| Aspect          | Query expansion             | Multi-query retrieval      |
| --------------- | --------------------------- | -------------------------- |
| Main operation  | Generate additional queries | Execute multiple searches  |
| Retrieval calls | Not necessarily multiple    | Multiple                   |
| Result merging  | Optional                    | Usually required           |
| Main objective  | Improve query coverage      | Improve retrieval coverage |
| Cost            | Depends on implementation   | Usually higher             |

Query expansion generates alternative queries. Multi-query retrieval actually searches with those alternatives and combines the results.

---

## 6. Query Decomposition

Query decomposition breaks a complex question into smaller, independently retrievable questions.

### Example

Original question:

```text
Compare PostgreSQL and MongoDB for a high-traffic
e-commerce platform and recommend a suitable architecture.
```

Decomposed questions:

```text
Q1: What are PostgreSQL's strengths for e-commerce?
Q2: What are MongoDB's strengths for e-commerce?
Q3: How do they handle transactions?
Q4: How do they scale under high traffic?
Q5: What architecture supports both databases?
```

Each subquery retrieves relevant evidence.

### Architecture

```text
                 COMPLEX QUESTION
                         |
                         v
                  QUERY DECOMPOSER
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
        Q1               Q2             Q3
          |              |              |
          v              v              v
       Retrieve       Retrieve       Retrieve
          |              |              |
          +--------------+--------------+
                         |
                         v
                   EVIDENCE MERGE
                         |
                         v
                   SYNTHESIS LLM
                         |
                         v
                  COMPREHENSIVE ANSWER
```

### Implementation

```python
import json
from openai import OpenAI

client = OpenAI()

def decompose_query(question: str):
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Break complex questions into smaller retrieval
                questions.

                Each subquestion must be independently searchable.
                Preserve dependencies between questions.
                Return JSON: {"subquestions": []}.
                """
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    return json.loads(
        response.choices[0].message.content
    )["subquestions"]
```

### When to use

- Comparative questions.
- Multi-step technical questions.
- Questions requiring multiple documents.
- Research and analytical tasks.
- Questions involving several entities or conditions.

### Risks

- Decomposition can lose important constraints.
- Too many subqueries increase latency.
- Subquestions may overlap.
- Independent retrieval can miss dependencies.

---

## 7. Hypothetical Document Embeddings (HyDE)

HyDE stands for Hypothetical Document Embeddings.

It is a retrieval technique where an LLM generates a hypothetical answer or document based on the user's query. The system embeds that generated text and uses its vector to retrieve real documents.

### Why HyDE is useful

A user's short question may be semantically distant from the detailed technical documents containing its answer.

Example query:

```text
How does a database index improve performance?
```

Hypothetical document:

```text
A database index is a data structure that allows a
database management system to locate records without
scanning every row. B-tree indexes organize values
for efficient searching and range queries...
```

The system embeds the hypothetical document and searches for actual knowledge-base content with similar meaning.

### Architecture

```text
                 USER QUERY
                      |
                      v
                 GENERATE
              HYPOTHETICAL DOC
                      |
                      v
               EMBEDDING MODEL
                      |
                      v
                QUERY VECTOR
                      |
                      v
              VECTOR DATABASE
                      |
                      v
             REAL DOCUMENT CHUNKS
                      |
                      v
                  RERANKER
                      |
                      v
               FINAL CONTEXT
                      |
                      v
                     LLM
```

**Critical distinction:** The hypothetical document is only a retrieval aid. It must not be treated as verified evidence or directly supplied as factual context in place of retrieved documents.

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
                Generate a hypothetical technical passage that
                could answer the user's question.

                Do not claim that the passage is verified.
                Do not mention that you are generating a hypothesis.
                """
            },
            {
                "role": "user",
                "content": query
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content
```

### HyDE versus ordinary retrieval

| Feature                | Ordinary retrieval                     | HyDE                                          |
| ---------------------- | -------------------------------------- | --------------------------------------------- |
| Query representation   | Original query embedding               | Hypothetical document embedding               |
| Additional LLM call    | Not required                           | Required                                      |
| Retrieval intent       | Direct semantic matching               | Document-like semantic matching               |
| Hallucination exposure | Query embedding is not generated prose | Hypothetical text may contain invented claims |
| Cost                   | Lower                                  | Higher                                        |

### Limitations

- Generated hypothetical content can be inaccurate.
- Extra generation increases latency.
- Can underperform on exact identifiers and numerical queries.
- Must retrieve and validate real evidence afterward.

---

## 8. Metadata-Aware Retrieval

Metadata-aware retrieval uses document attributes to restrict or prioritize retrieval.

### Example metadata

```json
{
  "document_id": "doc_102",
  "title": "Redis Caching Guide",
  "category": "backend",
  "technology": "redis",
  "version": "7",
  "source": "official_documentation",
  "created_at": "2026-01-15",
  "access_level": "internal"
}
```

### Retrieval example

User query:

```text
Explain Redis caching in backend systems.
```

Filters:

```python
metadata_filter = {
    "technology": "redis",
    "category": "backend"
}
```

### Why metadata matters

- Reduces the search space.
- Improves relevance.
- Supports version-specific retrieval.
- Enables tenant isolation.
- Supports document permissions.
- Enables filtering by date, category, and source.

### Metadata filtering versus semantic search

| Semantic search                 | Metadata filtering         |
| ------------------------------- | -------------------------- |
| Uses vector similarity          | Uses structured attributes |
| Finds conceptually related text | Restricts eligible records |
| Handles semantic variation      | Handles exact constraints  |
| May retrieve the wrong version  | Can filter by version      |

In production systems, metadata filtering should often happen before vector ranking.

**Security requirement:** Authorization filters must be enforced by the trusted retrieval service. Never rely on an LLM-generated metadata filter as the sole access-control mechanism.

---

## 9. Parent-Child Retrieval

Parent-child retrieval solves the conflict between small chunks and sufficient context.

### Problem

Small chunks:

- Improve retrieval precision.
- Reduce irrelevant text.
- Can lose surrounding meaning.

Large chunks:

- Preserve context.
- May contain unrelated content.
- Consume more tokens.

### Solution

Store small child chunks for retrieval and associate them with larger parent documents or sections.

```text
                 PARENT DOCUMENT
                /       |       \
               /        |        \
              v         v         v
          Child 1    Child 2    Child 3
              |         |         |
              +---------+---------+
                        |
                        v
                  VECTOR SEARCH
                        |
                        v
                  MATCHED CHILD
                        |
                        v
                  FETCH PARENT
                        |
                        v
                 EXPANDED CONTEXT
                        |
                        v
                       LLM
```

### Example

Parent section:

```text
Document: Redis Architecture

Section:
Redis is an in-memory data store. It supports multiple
data structures, persistence options, replication,
and different eviction policies...
```

Child chunks:

```text
Child 1: Redis is an in-memory data store.
Child 2: Redis supports replication.
Child 3: Redis supports eviction policies.
```

If Child 3 matches the query, the system can retrieve its parent section to provide broader context.

### Implementation concept

```python
from dataclasses import dataclass

@dataclass
class ChildChunk:
    id: str
    parent_id: str
    text: str

@dataclass
class ParentDocument:
    id: str
    text: str

def expand_to_parent(
    matched_child: ChildChunk,
    parent_store: dict
):
    return parent_store.get(matched_child.parent_id)
```

### Advantages

- Fine-grained matching.
- Better context preservation.
- Reduced irrelevant retrieval.
- Useful for long technical documents.

### Limitations

- Requires parent-child mapping.
- Parent documents may exceed the context budget.
- Overlapping parents can cause duplication.
- Requires careful permission propagation.

---

## 10. Multi-Vector Retrieval

Multi-vector retrieval represents a document using multiple vectors rather than relying on a single embedding.

A document can have different representations for:

- Title.
- Summary.
- Individual chunks.
- Tables.
- Images.
- Captions.
- Questions generated from the document.

### Architecture

```text
                  DOCUMENT
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
        Title       Summary     Chunks
          |           |           |
          v           v           v
       Vector 1    Vector 2    Vector 3
          |           |           |
          +-----------+-----------+
                      |
                      v
               VECTOR DATABASE
                      |
                      v
                 QUERY MATCH
                      |
                      v
               ORIGINAL CONTENT
```

### Advantages

- Multiple semantic entry points.
- Better retrieval for varied query styles.
- Supports multimodal content.
- Can improve matching for long documents.

### Limitations

- More vectors to store.
- Higher indexing and update costs.
- Duplicate retrieval results.
- Requires aggregation across representations.

---

## 11. Contextual Compression

Contextual compression reduces retrieved content to the parts relevant to the query.

### Example

Retrieved document:

```text
Redis is an in-memory data store.

Redis supports strings, lists, sets, hashes, sorted sets,
streams, and other data structures.

Redis can be used for caching, session storage,
message processing, and real-time analytics.

Redis supports persistence using RDB snapshots and AOF.
```

Query:

```text
Which Redis data structures are supported?
```

Compressed context:

```text
Redis supports strings, lists, sets, hashes,
sorted sets, and streams.
```

### Compression workflow

```text
Retrieved Chunks
       |
       v
 Relevance Analysis
       |
       v
 Sentence Selection
       |
       v
 Remove Irrelevant Content
       |
       v
 Preserve Evidence
       |
       v
 Compressed Context
       |
       v
      LLM
```

### Types of compression

| Technique                   | Description                        |
| --------------------------- | ---------------------------------- |
| Extractive compression      | Select relevant original sentences |
| Abstractive compression     | Generate a shorter summary         |
| Selective context filtering | Remove irrelevant chunks           |
| Token compression           | Reduce context length              |
| Structured extraction       | Extract specific fields or facts   |

### Extractive versus abstractive compression

**Extractive:**

Uses original text without rewriting factual claims.

Advantages:

- Better source traceability.
- Lower risk of introducing new claims.
- Easier citation mapping.

**Abstractive:**

Uses an LLM to summarize relevant content.

Advantages:

- More compact context.
- Can combine related evidence.
- Useful for long passages.

Risk:

- May omit qualifiers or change meaning.
- Can introduce unsupported statements.
- Requires validation against source text.

### Implementation

```python
from openai import OpenAI

client = OpenAI()

def compress_context(query: str, documents: list[str]):
    context = "\n\n".join(documents)

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Extract only information relevant to the question.

                Preserve technical details and important qualifiers.
                Do not invent information.
                Keep source identifiers when provided.
                If no relevant evidence exists, return:
                NO_RELEVANT_EVIDENCE.
                """
            },
            {
                "role": "user",
                "content": f"""
                Question:
                {query}

                Retrieved documents:
                {context}
                """
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content
```

---

## 12
