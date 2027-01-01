
# 23. RAG Evaluation

## 1. Introduction to RAG Evaluation

### 1.1 What is RAG Evaluation?

RAG Evaluation is the systematic process of measuring the quality, correctness, relevance, reliability, and efficiency of a Retrieval-Augmented Generation system.

A RAG system has two major responsibilities:

1. Retrieve relevant evidence from a knowledge base.
2. Generate an accurate answer using the retrieved evidence.

A system can fail even when one of these stages performs well.

For example:

- Relevant documents are retrieved, but the LLM generates an incorrect answer.
- The LLM is capable of answering correctly, but the retriever returns irrelevant documents.
- The answer is correct, but citations do not support the claims.
- Retrieval is accurate, but latency and cost are too high.
- The answer is relevant, but important parts of the question remain unanswered.

Therefore, evaluating only the final answer is insufficient.

### 1.2 Why RAG Evaluation Is Important

| Problem                  | Evaluation requirement                |
| ------------------------ | ------------------------------------- |
| Irrelevant retrieval     | Measure retrieval relevance           |
| Missing evidence         | Measure retrieval recall and coverage |
| Hallucinations           | Measure faithfulness and groundedness |
| Incorrect answers        | Measure answer correctness            |
| Unsupported citations    | Measure citation accuracy             |
| Incomplete responses     | Measure answer completeness           |
| High latency             | Measure performance                   |
| High token usage         | Measure cost                          |
| Inconsistent answers     | Measure reliability                   |
| Poor abstention behavior | Measure selective prediction          |

### 1.3 RAG Evaluation Pipeline

```text
                    USER QUERY
                         |
                         v
                    RETRIEVER
                         |
                         v
                RETRIEVED DOCUMENTS
                         |
                         v
                   LLM GENERATION
                         |
                         v
                    FINAL ANSWER
                         |
                         v
                 EVALUATION PIPELINE
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
       RETRIEVAL      GENERATION     OPERATIONAL
       EVALUATION     EVALUATION     EVALUATION
          |              |              |
          v              v              v
       Recall         Faithfulness     Latency
       Precision      Correctness      Cost
       MRR            Relevance        Throughput
       NDCG           Citation         Reliability
          |              |              |
          +--------------+--------------+
                         |
                         v
                  EVALUATION REPORT
                         |
                         v
                  SYSTEM IMPROVEMENT
```

---

## 2. Evaluation Levels

A complete RAG evaluation framework should measure different system layers.

### 2.1 Component-level evaluation

Evaluate individual components independently.

| Component           | Evaluation target               |
| ------------------- | ------------------------------- |
| Document ingestion  | Extraction accuracy             |
| Document processing | Text and structure preservation |
| Chunking            | Semantic completeness           |
| Embedding           | Semantic representation quality |
| Vector database     | Search accuracy and latency     |
| Retriever           | Relevant document retrieval     |
| Reranker            | Ranking improvement             |
| Prompt              | Instruction adherence           |
| Generator           | Answer quality                  |
| Citation engine     | Evidence attribution            |

### 2.2 Pipeline-level evaluation

Evaluate the complete workflow:

```text
Query
  |
  v
Retrieval
  |
  v
Reranking
  |
  v
Context Construction
  |
  v
Generation
  |
  v
Citation
  |
  v
Final Response
```

### 2.3 System-level evaluation

Evaluate the application in production.

Important dimensions:

- Latency.
- Throughput.
- Availability.
- Cost per request.
- Failure rate.
- Security.
- Tenant isolation.
- Scalability.
- User satisfaction.

### 2.4 Three major evaluation categories

| Category               | Main question                                           |
| ---------------------- | ------------------------------------------------------- |
| Retrieval evaluation   | Did the system retrieve the correct evidence?           |
| Generation evaluation  | Did the system generate a correct, grounded answer?     |
| Operational evaluation | Can the system serve requests reliably and efficiently? |

---

## 3. Build a RAG Evaluation Dataset

An evaluation dataset is the foundation of reliable RAG testing.

Without representative test cases, metric values can be misleading.

### 3.1 Dataset structure

A typical evaluation record contains:

```json
{
  "question": "What database does the application use?",
  "ground_truth": "The application uses PostgreSQL.",
  "reference_contexts": [
    "The application stores relational data in PostgreSQL."
  ],
  "retrieved_contexts": [
    "The application uses PostgreSQL for persistent storage."
  ],
  "generated_answer": "The application uses PostgreSQL.",
  "expected_sources": [
    "architecture.md"
  ]
}
```

### 3.2 Important dataset fields

| Field              | Purpose                                       |
| ------------------ | --------------------------------------------- |
| question           | User query                                    |
| ground_truth       | Expected correct answer                       |
| reference_contexts | Evidence known to support the answer          |
| retrieved_contexts | Actual retrieved evidence                     |
| generated_answer   | Model output                                  |
| expected_sources   | Expected supporting documents                 |
| metadata           | Query category, difficulty, tenant, timestamp |

### 3.3 Query categories

A strong dataset should cover different types of questions.

| Category         | Example                                  |
| ---------------- | ---------------------------------------- |
| Simple factual   | What is RAG?                             |
| Specific factual | Which database is configured?            |
| Definition       | What is cosine similarity?               |
| Comparison       | Compare BM25 and dense retrieval         |
| Multi-hop        | Explain how embeddings affect indexing   |
| Analytical       | Why did retrieval recall decrease?       |
| Temporal         | What is the latest configuration?        |
| Unanswerable     | What is the private password?            |
| Ambiguous        | Which model is better?                   |
| Multi-document   | Compare information across three manuals |

### 3.4 Dataset quality requirements

- Questions must represent real user workloads.
- Ground-truth answers must be reviewed.
- Reference evidence must be traceable.
- Unanswerable queries must be included.
- Difficult queries must not be excluded.
- Dataset versions must be tracked.
- Test data must not accidentally leak into training or prompt optimization.
- Sensitive information must be protected.

### 3.5 Train, development, and test separation

Although RAG evaluation is not necessarily a traditional model-training problem, dataset separation is important.

| Split             | Purpose                              |
| ----------------- | ------------------------------------ |
| Development       | Tune retrieval and generation        |
| Validation        | Select configurations and thresholds |
| Test              | Measure final performance            |
| Production sample | Monitor real-world behavior          |

Avoid tuning repeatedly against the final test set. This produces optimistic estimates.

---

## 4. Retrieval Evaluation Metrics

Retrieval evaluation measures whether the retriever finds relevant documents and ranks them effectively.

Assume the following:

```text
Query:
"What are the benefits of hybrid search?"

Relevant documents:
D1, D3, D5

Retrieved top-5:
D1, D2, D3, D4, D5
```

Relevant documents retrieved:

```text
D1, D3, D5
```

### 4.1 Precision

Precision measures the proportion of retrieved documents that are relevant.

```math
Precision =
\frac{\text{Relevant Retrieved Documents}}
{\text{Total Retrieved Documents}}
```

Example:

```math
Precision@5 = \frac{3}{5} = 0.60
```

Interpretation:

60% of the retrieved top-five documents are relevant.

**When useful:**

- Measuring irrelevant retrieval.
- Optimizing context quality.
- Comparing retrieval strategies.

### 4.2 Recall

Recall measures the proportion of all relevant documents that were retrieved.

```math
Recall =
\frac{\text{Relevant Retrieved Documents}}
{\text{Total Relevant Documents}}
```

Example:

```math
Recall@5 = \frac{3}{3} = 1.0
```

Interpretation:

The system retrieved every known relevant document.

**When useful:**

- Knowledge-base question answering.
- Multi-document research.
- Evidence discovery.

### 4.3 Precision@K

Precision@K measures the proportion of relevant results within the first K retrieved documents.

```math
Precision@K =
\frac{\text{Relevant Documents in Top K}}{K}
```

Example:

Top five:

```text
D1, D2, D3, D4, D5
```

Relevant:

```text
D1, D3, D5
```

```math
P@5 = \frac{3}{5} = 0.60
```

### 4.4 Recall@K

Recall@K measures how many known relevant documents appear within the first K results.

```math
Recall@K =
\frac{|Relevant \cap Retrieved_K|}
{|Relevant|}
```

For RAG, Recall@K is important because missing a necessary document can make answer generation impossible.

### 4.5 F1 Score

F1 combines precision and recall using their harmonic mean.

```math
F1 =
2 \times
\frac{Precision \times Recall}
{Precision + Recall}
```

Example:

```math
Precision = 0.60
```

```math
Recall = 1.0
```

```math
F1 = 2 \times \frac{0.60 \times 1.0}{1.60}
```

```math
F1 = 0.75
```

### 4.6 Mean Reciprocal Rank (MRR)

MRR measures how highly the first relevant document appears in ranked results.

```math
RR_i = \frac{1}{rank_i}
```

```math
MRR =
\frac{1}{N}
\sum_{i=1}^{N} RR_i
```

Example:

| Query | First relevant rank | Reciprocal rank |
| ----- | ------------------: | --------------: |
| Q1    |                   1 |             1.0 |
| Q2    |                   2 |             0.5 |
| Q3    |                   4 |            0.25 |

```math
MRR =
\frac{1 + 0.5 + 0.25}{3}
```

```math
MRR \approx 0.5833
```

Higher MRR means relevant results tend to appear earlier.

### 4.7 Normalized Discounted Cumulative Gain (NDCG)

NDCG evaluates ranking quality when documents have different relevance grades.

A typical relevance scale:

| Grade | Meaning            |
| ----- | ------------------ |
| 3     | Highly relevant    |
| 2     | Relevant           |
| 1     | Partially relevant |
| 0     | Not relevant       |

Discounted Cumulative Gain:

```math
DCG@K =
\sum_{i=1}^{K}
\frac{2^{rel_i}-1}
{\log_2(i+1)}
```

Ideal DCG:

```math
IDCG@K =
\text{DCG of ideal ranking}
```

Normalized DCG:

```math
NDCG@K =
\frac{DCG@K}{IDCG@K}
```

NDCG is useful when retrieving a partially relevant document is not equivalent to retrieving a highly relevant one.

### 4.8 Hit Rate

Hit Rate measures whether at least one relevant document appears in the top K results.

```math
HitRate@K =
\frac{\text{Queries with at least one relevant result}}
{\text{Total Queries}}
```

This is useful for basic retrieval coverage analysis, but it does not measure how many relevant documents were retrieved or how well they were ranked.

### 4.9 Retrieval metric comparison

| Metric      | Measures                     | Main focus            |
| ----------- | ---------------------------- | --------------------- |
| Precision@K | Relevant fraction            | Result quality        |
| Recall@K    | Relevant coverage            | Evidence completeness |
| F1          | Precision-recall balance     | Combined quality      |
| MRR         | First relevant position      | Early ranking         |
| NDCG        | Graded ranking quality       | Ranking effectiveness |
| Hit Rate    | At least one relevant result | Retrieval success     |

---

## 5. Generation Evaluation Metrics

Generation evaluation measures the quality of the answer produced using retrieved evidence.

### 5.1 Answer correctness

Answer correctness measures whether the generated response agrees with the reference answer or verified facts.

Example:

```text
Question:
What database is used?

Ground truth:
PostgreSQL.

Generated:
The application uses PostgreSQL.
```

This is correct.

Incorrect example:

```text
Generated:
The application uses MongoDB.
```

### 5.2 Answer relevance

Answer relevance measures whether the response addresses the actual user question.

Example:

Question:

```text
What is hybrid search?
```

Relevant answer:

```text
Hybrid search combines lexical retrieval and dense vector retrieval.
```

Irrelevant answer:

```text
PostgreSQL is a relational database.
```

A response may be factually correct but irrelevant to the question.

### 5.3 Faithfulness

Faithfulness measures whether generated claims are supported by the supplied context.

Example:

Retrieved context:

```text
The application uses Redis for caching.
```

Generated answer:

```text
The application uses Redis for caching.
```

Faithful.

Incorrect:

```text
The application uses Redis for caching and PostgreSQL for authentication.
```

The second claim is unsupported by the retrieved context.

A simplified conceptual measure is:

```math
Faithfulness =
\frac{\text{Supported Claims}}
{\text{Total Claims}}
```

This is a conceptual ratio. Actual implementations need a consistent claim-extraction and evidence-verification procedure.

### 5.4 Groundedness

Groundedness evaluates whether answer content is anchored in supplied evidence.

It is closely related to faithfulness, but evaluation implementations may define the two terms differently.

For this repository:

- Faithfulness: Are generated claims supported by context?
- Groundedness: Can factual claims be traced to specific evidence?

### 5.5 Completeness

Completeness measures whether the answer addresses all important parts of the question.

Example:

Question:

```text
Explain BM25, dense retrieval, and how hybrid search combines them.
```

An answer that explains BM25 and dense retrieval but omits their combination is incomplete.

### 5.6 Conciseness

Conciseness measures whether the answer avoids unnecessary information while preserving required details.

A concise answer should not omit essential evidence merely to reduce length.

### 5.7 Citation accuracy

Citation accuracy measures whether a citation actually supports the statement attached to it.

Example:

```text
Redis is used as the application's cache.
[Source: architecture.md, section 4]
```

The cited section must explicitly support that claim.

### 5.8 Citation coverage

Citation coverage measures how much of the answer's factual content has appropriate citations.

A response with one valid citation does not automatically have complete citation coverage.

### 5.9 Generation metric comparison

| Metric            | Main question                        |
| ----------------- | ------------------------------------ |
| Correctness       | Is the answer factually correct?     |
| Relevance         | Does it answer the question?         |
| Faithfulness      | Are claims supported by context?     |
| Groundedness      | Can claims be traced to evidence?    |
| Completeness      | Are all required aspects covered?    |
| Conciseness       | Is unnecessary content avoided?      |
| Citation accuracy | Do citations support their claims?   |
| Citation coverage | Are factual claims adequately cited? |

---

## 6. Context Quality Metrics

Retrieval and generation are connected through the context supplied to the LLM.

Poor context can cause generation failures even when the model itself is capable.

### 6.1 Context precision

Context precision measures how much of the retrieved context is relevant to the query.

A simplified formulation:

```math
ContextPrecision =
\frac{\text{Relevant Context Units}}
{\text{Retrieved Context Units}}
```

This is a conceptual ratio. Some evaluation frameworks use rank-aware formulations.

### 6.2 Context recall

Context recall measures whether the retrieved context contains the information needed to answer the question.

```math
ContextRecall =
\frac{\text{Required Evidence Retrieved}}
{\text{Total Required Evidence}}
```

### 6.3 Context relevance

Context relevance measures how strongly the supplied evidence relates to the query.

It is particularly important when:

- Documents are long.
- Chunking produces noisy results.
- Multiple retrieval sources are combined.
- The context window is limited.

### 6.4 Context utilization

Context utilization asks whether the generator actually uses relevant retrieved evidence.

A system may retrieve the correct document but generate an answer based on model prior knowledge instead.

### 6.5 Context metric comparison

| Metric              | Objective                                |
| ------------------- | ---------------------------------------- |
| Context precision   | Reduce irrelevant context                |
| Context recall      | Preserve required evidence               |
| Context relevance   | Measure query-evidence relationship      |
| Context utilization | Measure evidence usage during generation |

---

## 7. RAG Evaluation Frameworks

Several frameworks provide tools for evaluating RAG systems.

### 7.1 RAGAS

<RAGAS: Retrieval Augmented Generation Assessment> is an evaluation framework for assessing RAG pipelines.

Common metric families include:

- Faithfulness.
- Answer relevance.
- Context precision.
- Context recall.
- Answer correctness in supported configurations.

Metric names, interfaces, and available implementations can change across versions.

Official documentation:

https://docs.ragas.io/

### 7.2 DeepEval

DeepEval provides testing and evaluation tools for LLM applications.

Common evaluation concepts include:

- Answer relevancy.
- Faithfulness.
- Contextual relevancy.
- Contextual recall.
- Contextual precision.
- Hallucination detection.

Official documentation:

https://docs.confident-ai.com/

### 7.3 TruLens

TruLens provides evaluation and observability capabilities for LLM applications.

A commonly discussed evaluation pattern is:

- Context relevance.
- Groundedness.
- Answer relevance.

Official documentation:

https://www.trulens.org/

### 7.4 Arize Phoenix

Phoenix provides tracing, evaluation, and observability for AI applications.

Useful capabilities include:

- Tracing.
- Retrieval inspection.
- LLM evaluation.
- Dataset evaluation.
- Experiment comparison.

Official documentation:

https://phoenix.arize.com/

### 7.5 Framework comparison

| Framework | Main strength               | Typical use                       |
| --------- | --------------------------- | --------------------------------- |
| RAGAS     | RAG-specific metrics        | Retrieval and answer evaluation   |
| DeepEval  | LLM testing                 | Automated quality tests           |
| TruLens   | Feedback and observability  | Application evaluation            |
| Phoenix   | Tracing and experimentation | Debugging and production analysis |

Framework selection should depend on the required metrics, model providers, integration needs, and deployment environment.

---

## 8. RAGAS Evaluation

### 8.1 Main evaluation workflow

```text
                 EVALUATION DATASET
                         |
                         v
                   RAG PIPELINE
                         |
                         v
                GENERATED ANSWERS
                         |
                         v
                 RETRIEVED CONTEXT
                         |
                         v
                    RAGAS
                         |
           +-------------+-------------+
           |             |             |
           v             v             v
       Faithfulness   Answer         Context
                      Relevance      Precision
           |             |             |
           +-------------+-------------+
                         |
                         v
                   METRIC SCORES
                         |
                         v
                 EVALUATION REPORT
```

### 8.2 Dataset example

A typical RAG evaluation dataset includes:

```python
questions = [
    "What is hybrid search?"
]

answers = [
    "Hybrid search combines dense and lexical retrieval."
]

contexts = [
    [
        "Hybrid search combines vector-based semantic retrieval "
        "with keyword-based retrieval."
    ]
]

ground_truths = [
    "Hybrid search combines semantic and lexical retrieval."
]
```

### 8.3 Installation

```bash
pip install ragas datasets
```

Install the required LLM and embedding integrations for your chosen RAGAS version separately.

### 8.4 Version-aware evaluation

RAGAS APIs have changed across releases. Avoid mixing examples from different major versions.

A typical modern evaluation workflow conceptually looks like:

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "user_input": [
        "What is hybrid search?"
    ],
    "response": [
        "Hybrid search combines dense and lexical retrieval."
    ],
    "retrieved_contexts": [
        [
            "Hybrid search combines vector and keyword search."
        ]
    ],
    "reference": [
        "Hybrid search combines semantic and lexical retrieval."
    ]
})
```

The dataset schema and metric invocation should be matched to the installed RAGAS version.

### 8.5 Metric interpretation

Suppose the evaluation returns:

```json
{
  "faithfulness": 0.94,
  "answer_relevancy": 0.91,
  "context_precision": 0.82,
  "context_recall": 0.88
}
```

Interpretation:

- Faithfulness is high: most answer claims are supported.
- Answer relevance is high: answers address the query.
- Context precision has room for improvement: some retrieved context may be unnecessary.
- Context recall is good but not perfect: some required evidence may be missing.

Do not interpret these scores as universal pass/fail thresholds. Metric definitions, judge models, and datasets affect the values.

---

## 9. LLM-as-a-Judge Evaluation

### 9.1 What is LLM-as-a-Judge?

LLM-as-a-Judge uses a language model to assess the quality of another model's output.

Instead of manually evaluating every answer, an evaluator model examines:

- Query.
- Retrieved context.
- Generated answer.
- Reference answer, when available.
- Evaluation criteria.

It then produces a score or structured judgment.

### 9.2 Architecture

```text
                  USER QUERY
                       |
                       v
                   RAG MODEL
                       |
                       v
                GENERATED ANSWER
                       |
                       v
                 EVALUATOR LLM
                       |
            +----------+----------+
            |          |          |
            v          v          v
        Correctness Faithfulness Relevance
            |          |          |
            +----------+----------+
                       |
                       v
                STRUCTURED SCORE
```

### 9.3 Evaluation prompt

```text
You are an impartial RAG evaluation judge.

Evaluate the generated answer using the supplied context.

Question:
{question}

Retrieved context:
{context}

Generated answer:
{answer}

Reference answer:
{reference_answer}

Evaluate:

1. Correctness
2. Faithfulness
3. Relevance
4. Completeness

Rules:

- Do not reward unsupported factual claims.
- Distinguish incorrect claims from missing information.
- Evaluate each criterion independently.
- Do not assume information that is absent from the context.
- Return structured JSON.

Use a score from 0 to 5 for each criterion.
Provide concise evidence for each score.
```

### 9.4 Example output

```json
{
  "correctness": {
    "score": 5,
    "reason": "The answer matches the reference."
  },
  "faithfulness": {
    "score": 4,
    "reason": "One minor statement is not directly supported."
  },
  "relevance": {
    "score": 5,
    "reason": "The answer addresses the question."
  },
  "completeness": {
    "score": 4,
    "reason": "One comparison detail is missing."
  }
}
```

### 9.5 Limitations

LLM judges can produce:

- Biased scores.
- Inconsistent evaluations.
- Position bias.
- Verbosity bias.
- Preference for their own writing style.
- Incorrect factual judgments.
- Poor performance on domain-specific content.

### 9.6 Improving evaluator reliability

- Use clear scoring rubrics.
- Require evidence for judgments.
- Use structured outputs.
- Calibrate against human ratings.
- Evaluate multiple examples.
- Track judge-model versions.
- Use deterministic settings where supported.
- Perform human review on high-impact cases.
- Use multiple judges for selected high-risk evaluations.

LLM-as-a-Judge should complement human evaluation rather than automatically replace it.

---

## 10. Human Evaluation

Human evaluation remains important for complex or high-impact RAG applications.

### 10.1 Human evaluation dimensions

| Dimension           | Question                                        |
| ------------------- | ----------------------------------------------- |
| Factual correctness | Is the answer true?                             |
| Evidence quality    | Are sources reliable?                           |
| Relevance           | Does the answer address the request?            |
| Completeness        | Is important information missing?               |
| Clarity             | Is the answer understandable?                   |
| Citation quality    | Can claims be verified?                         |
| Safety              | Does the answer violate applicable constraints? |

### 10.2 Rating scale

A five-point scale can be used.

| Score | Meaning    |
| ----: | ---------- |
|     1 | Very poor  |
|     2 | Poor       |
|     3 | Acceptable |
|     4 | Good       |
|     5 | Excellent  |

Define explicit criteria for every score. Otherwise, different reviewers may interpret the same rating differently.

### 10.3 Inter-annotator agreement

When multiple human evaluators label the same responses, measure their agreement.

Cohen's Kappa:

```math
\kappa =
\frac{p_o-p_e}
{1-p_e}
```

Where:

- $`p_o`$ = observed agreement.
- $`p_e`$ = expected agreement by chance.

For more than two annotators or other data types, alternatives such as Fleiss' Kappa or Krippendorff's Alpha may be appropriate.

---

## 11. Retrieval Failure Analysis

A low evaluation score should lead to root-cause analysis, not simply changing the LLM.

### 11.1 Failure categories

| Failure                    | Possible cause             | Improvement                                |
| -------------------------- | -------------------------- | ------------------------------------------ |
| Missing relevant documents | Low recall                 | Increase retrieval depth or improve search |
| Irrelevant documents       | Poor precision             | Improve query processing and reranking     |
| Wrong document version     | Stale index                | Add version-aware indexing                 |
| Wrong chunks               | Poor chunking              | Improve segmentation                       |
| Missing exact terms        | Dense retrieval limitation | Add keyword search                         |
| Poor ranking               | Weak candidate ordering    | Improve reranking                          |
| Missing multi-hop evidence | Single-query retrieval     | Decompose the query                        |
| Incorrect metadata filter  | Filter bug                 | Validate metadata                          |
| Duplicate context          | Overlapping chunks         | Deduplicate candidates                     |

### 11.2 Retrieval debugging workflow

```text
             FAILED QUERY
                  |
                  v
          INSPECT RETRIEVED DOCS
                  |
                  v
          IDENTIFY FAILURE TYPE
                  |
       +----------+----------+
       |          |          |
       v          v          v
     Missing   Irrelevant   Wrong Order
       |          |          |
       v          v          v
    Recall     Precision   Reranking
       |          |          |
       +----------+----------+
                  |
                  v
             APPLY FIX
                  |
                  v
            RUN EVALUATION
                  |
                  v
          COMPARE BASELINE
```

### 11.3 Query-level inspection

For every failed query, inspect:

1. Original query.
2. Query transformations.
3. Retrieval filters.
4. Candidate documents.
5. Ranking scores.
6. Reranker output.
7. Final context.
8. Generated answer.
9. Citations.
10. Model and index versions.

This makes debugging reproducible.

---

## 12. Generation Failure Analysis

### 12.1 Common generation failures

| Failure                 | Cause                       | Improvement                                |
| ----------------------- | --------------------------- | ------------------------------------------ |
| Hallucination           | Missing or ignored evidence | Strengthen grounding instructions          |
| Incomplete answer       | Context coverage failure    | Improve retrieval and context construction |
| Irrelevant answer       | Weak query understanding    | Improve prompt and routing                 |
| Unsupported citation    | Incorrect citation mapping  | Use source-aware generation                |
| Contradictory answer    | Conflicting evidence        | Detect and resolve source conflicts        |
| Overly verbose response | Poor output constraints     | Improve prompt structure                   |
| Incorrect calculation   | LLM arithmetic limitations  | Use deterministic computation              |
| Wrong temporal claim    | Stale evidence              | Add freshness-aware retrieval              |

### 12.2 Claim-level evaluation

Break the generated answer into atomic factual claims.

Example:

```text
Generated answer:

1. The application uses PostgreSQL.
2. Redis is used for caching.
3. Kafka handles asynchronous events.
```

Evaluate each claim against retrieved evidence.

```json
{
  "claims": [
    {
      "claim": "The application uses PostgreSQL.",
      "supported": true,
      "source": "architecture.md"
    },
    {
      "claim": "Redis is used for caching.",
      "supported": true,
      "source": "infrastructure.md"
    },
    {
      "claim": "Kafka handles asynchronous events.",
      "supported": false,
      "source": null
    }
  ]
}
```

This is more informative than assigning one score to the complete answer.

---

## 13. RAG Evaluation with Python

This section implements basic retrieval metrics without relying on an external evaluation framework.

### 13.1 Precision@K and Recall@K

```python
def precision_at_k(
    retrieved,
    relevant,
    k
):
    retrieved_top_k = retrieved[:k]

    if not retrieved_top_k:
        return 0.0

    relevant_count = sum(
        1
        for document in retrieved_top_k
        if document in relevant
    )

    return relevant_count / len(
        retrieved_top_k
    )


def recall_at_k(
    retrieved,
    relevant,
    k
):
    if not relevant:
        return 0.0

    retrieved_top_k = retrieved[:k]

    relevant_count = sum(
        1
        for document in retrieved_top_k
        if document in relevant
    )

    return relevant_count / len(relevant)
```

### 13.2 MRR

```python
def reciprocal_rank(
    retrieved,
    relevant
):

    for rank, document in enumerate(
        retrieved,
        start=1
    ):

        if document in relevant:
            return 1 / rank

    return 0.0


def mean_reciprocal_rank(
    results
):

    if not results:
        return 0.0

    scores = [
        reciprocal_rank(
            retrieved,
            relevant
        )
        for retrieved, relevant in results
    ]

    return sum(scores) / len(scores)
```

### 13.3 NDCG@K

```python
import math


def dcg_at_k(
    relevance_scores,
    k
):

    return sum(
        (2 ** score - 1) /
        math.log2(index + 2)

        for index, score in enumerate(
            relevance_scores[:k]
        )
    )


def ndcg_at_k(
    relevance_scores,
    k
):

    actual = dcg_at_k(
        relevance_scores,
        k
    )

    ideal = dcg_at_k(
        sorted(
            relevance_scores,
            reverse=True
        ),
        k
    )

    if ideal == 0:
        return 0.0

    return actual / ideal
```

### 13.4 Test metrics

```python
retrieved = [
    "D1",
    "D2",
    "D3",
    "D4",
    "D5"
]

relevant = {
    "D1",
    "D3",
    "D5"
}

print(
    "Precision@5:",
    precision_at_k(
        retrieved,
        relevant,
        5
    )
)

print(
    "Recall@5:",
    recall_at_k(
        retrieved,
        relevant,
        5
    )
)

print(
    "MRR:",
    reciprocal_rank(
        retrieved,
        relevant
    )
)
```

Expected results:

```text
Precision@5: 0.6
Recall@5: 1.0
MRR: 1.0
```

MRR is 1.0 because the first retrieved document is relevant.

---

## 14. RAG Evaluation with DeepEval

### 14.1 Installation

```bash
pip install deepeval
```

### 14.2 Test structure

```python
from deepeval.test_case import LLMTestCase


test_case = LLMTestCase(
    input="What is hybrid search?",
    actual_output=(
        "Hybrid search combines dense and lexical retrieval."
    ),
    expected_output=(
        "Hybrid search combines semantic and keyword retrieval."
    ),
    retrieval_context=[
        (
            "Hybrid search combines vector-based "
            "semantic search with keyword search."
        )
    ]
)
```

### 14.3 Define metrics

```python
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric
)


metrics = [
    AnswerRelevancyMetric(),
    FaithfulnessMetric(),
    ContextualPrecisionMetric(),
    ContextualRecallMetric()
]
```

### 14.4 Run evaluation

```python
from deepeval import evaluate


results = evaluate(
    test_cases=[test_case],
    metrics=metrics
)

print(results)
```

The evaluation metrics may require an LLM judge and provider configuration. Exact imports and parameters should be checked against the installed DeepEval version.

---

## 15. RAG Evaluation with pytest

Evaluation should be integrated into automated testing.

Example:

`tests/test_retrieval_metrics.py`

```python
from app.evaluation.metrics import (
    precision_at_k,
    recall_at_k
)


def test_precision_at_k():

    retrieved = [
        "D1",
        "D2",
        "D3",
        "D4"
    ]

    relevant = {
        "D1",
        "D3"
    }

    result = precision_at_k(
        retrieved,
        relevant,
        4
    )

    assert result == 0.5


def test_recall_at_k():

    retrieved = [
        "D1",
        "D2",
        "D3"
    ]

    relevant = {
        "D1",
        "D3",
        "D5"
    }

    result = recall_at_k(
        retrieved,
        relevant,
        3
    )

    assert abs(
        result - (2 / 3)
    ) < 1e-9
```

Run:

```bash
pytest -v
```

### CI evaluation pipeline

```text
             CODE CHANGE
                  |
                  v
              UNIT TESTS
                  |
                  v
            RETRIEVAL TESTS
                  |
                  v
            RAG EVALUATION
                  |
                  v
           REGRESSION CHECK
                  |
          +-------+-------+
          |               |
          v               v
        PASS            FAIL
          |               |
          v               v
       DEPLOY          BLOCK DEPLOY
```

Use a representative, versioned evaluation dataset and stable evaluator configuration for meaningful regression comparisons.

---

## 16. Production RAG Evaluation

Offline evaluation is necessary but does not fully represent real user behavior.

Production evaluation monitors the system using real traffic, sampled responses, user feedback, and operational telemetry.

### 16.1 Production metrics

| Metric                 | Purpose                          |
| ---------------------- | -------------------------------- |
| P50 latency            | Typical response time            |
| P95 latency            | Slow-request behavior            |
| P99 latency            | Extreme tail latency             |
| Retrieval success rate | Successful retrieval frequency   |
| Answer acceptance rate | User-reported usefulness         |
| Abstention rate        | Frequency of no-answer decisions |
| Hallucination reports  | Potential unsupported responses  |
| Error rate             | Request failures                 |
| Cost per query         | Financial efficiency             |
| Cache hit rate         | Cache effectiveness              |

### 16.2 Production observability

```text
                 USER REQUEST
                       |
                       v
                 REQUEST TRACE
                       |
           +-----------+-----------+
           |           |           |
           v           v           v
        RETRIEVAL   GENERATION   RESPONSE
           |           |           |
           v           v           v
        LATENCY      TOKENS      FEEDBACK
           |           |           |
           +-----------+-----------+
                       |
                       v
                METRICS STORE
                       |
                       v
                 DASHBOARD
                       |
                       v
              QUALITY MONITORING
```

### 16.3 Trace information

For each request, capture appropriate information such as:

```json
{
  "trace_id": "trace_1001",
  "query_id": "query_1001",
  "retriever_version": "retriever-v3",
  "embedding_version": "embedding-v2",
  "prompt_version": "prompt-v5",
  "generator_model": "model-version",
  "retrieval_latency_ms": 42,
  "generation_latency_ms": 850,
  "retrieved_document_ids": [
    "doc_1",
    "doc_2"
  ],
  "total_tokens": 1200,
  "status": "success"
}
```

Do not indiscriminately log raw prompts, retrieved documents, or user inputs. Apply access controls, redaction, data minimization, and retention policies.

---

## 17. RAG Regression Testing

Regression testing ensures that a new implementation does not silently reduce existing system quality.

### 17.1 What can cause regression?

- Changing the embedding model.
- Changing chunk size.
- Changing overlap.
- Changing vector database indexes.
- Changing top-k.
- Changing reranking.
- Changing prompts.
- Changing LLM models.
- Changing metadata filters.
- Changing document-processing logic.

### 17.2 Baseline comparison

Example:

| Metric             | Baseline | New version |
| ------------------ | -------: | ----------: |
| Recall@10          |     0.89 |        0.94 |
| MRR                |     0.81 |        0.84 |
| Faithfulness       |     0.93 |        0.91 |
| Answer correctness |     0.90 |        0.92 |
| P95 latency        |  1.2 sec |     1.5 sec |

Interpretation:

- Retrieval recall improved.
- MRR improved.
- Faithfulness decreased slightly.
- Correctness improved.
- Latency increased.

This version presents a quality-performance trade-off that should be investigated rather than blindly accepted.

### 17.3 Regression decision policy

A deployment policy might require:

```text
Recall@10 must not decrease by more than 2%.
Faithfulness must remain above the agreed threshold.
Answer correctness must not regress significantly.
P95 latency must remain within the service objective.
No critical security tests may fail.
```

Thresholds should be derived from product requirements and historical evaluation variance.

---

## 18. Advanced Evaluation Techniques

### 18.1 Ablation testing

Ablation testing removes one component at a time to measure its contribution.

Example:

| Experiment | Retrieval | Reranking | Hybrid Search |
| ---------- | --------- | --------- | ------------- |
| A          | Yes       | No        | No            |
| B          | Yes       | Yes       | No            |
| C          | Yes       | No        | Yes           |
| D          | Yes       | Yes       | Yes           |

Measure the effect of each configuration on retrieval and answer quality.

### 18.2 Sensitivity analysis

Measure how performance changes when configuration values change.

Parameters:

- Top-k.
- Chunk size.
- Chunk overlap.
- Similarity threshold.
- Reranking depth.
- Context window.
- Temperature.
- Maximum output tokens.

### 18.3 Error analysis by query category

Do not evaluate only aggregate scores.

Example:

| Query category | Recall@10 |              Correctness |
| -------------- | --------: | -----------------------: |
| Factual        |      0.96 |                     0.95 |
| Comparison     |      0.88 |                     0.87 |
| Multi-hop      |      0.71 |                     0.73 |
| Temporal       |      0.79 |                     0.82 |
| Unanswerable   |       N/A | 0.91 abstention accuracy |

This reveals that multi-hop retrieval needs improvement even when overall results appear strong.

### 18.4 Statistical significance

Small score differences may be caused by sampling noise.

Useful methods:

- Bootstrap confidence intervals.
- Paired comparisons.
- Repeated evaluation runs.
- Appropriate statistical hypothesis tests.

For paired experiments, compare the same evaluation queries under both system configurations.

### 18.5 Evaluation contamination

Evaluation can become unreliable when:

- Test questions are used to tune prompts repeatedly.
- Ground-truth answers leak into retrieval indexes.
- Evaluation documents overlap improperly with test targets.
- LLM judges see hidden reference data in a way unavailable to the evaluated system.

Maintain strict separation between evaluation references and runtime retrieval content.

---

## 19. Advanced Evaluation: Calibration and Abstention

A RAG system should know when evidence is insufficient.

### 19.1 Why abstention matters

Suppose the user asks:

```text
What was the exact revenue of the company last month?
```

If the knowledge base does not contain that information, the system should not invent a number.

It should communicate the evidence limitation.

### 19.2 Confidence-based answer policy

```text
                 QUERY
                   |
                   v
                RETRIEVE
                   |
                   v
              EVALUATE EVIDENCE
                   |
                   v
             CONFIDENCE ESTIMATE
                   |
           +-------+-------+
           |               |
           v               v
        HIGH             LOW
           |               |
           v               v
       GENERATE         ABSTAIN
           |               |
           v               v
        ANSWER       EXPLAIN LIMITATION
```

### 19.3 Important distinction

Retrieval similarity scores are not automatically probabilities that an answer is correct.

A score of 0.90 from a vector database does not mean there is a 90% probability that the answer is correct.

Confidence must be calibrated against observed outcomes.

Further study:

- `32-uncertainty-and-calibration.md`

---

## 20. Evaluation Optimization

### 20.1 Reduce evaluation cost

- Use small smoke-test datasets for every commit.
- Run full evaluations before major releases.
- Cache reusable deterministic evaluation results.
- Use smaller judges for low-risk preliminary checks.
- Use stronger judges for final evaluation.
- Sample production requests.
- Avoid unnecessary repeated evaluations.

### 20.2 Improve evaluation consistency

- Version evaluation datasets.
- Version prompts.
- Version models.
- Version metric implementations.
- Keep scoring rubrics stable.
- Record judge configuration.
- Use reproducible experiment identifiers.

### 20.3 Avoid metric over-optimization

A system can improve a benchmark score while becoming worse for users.

For example:

- Optimizing precision may reduce recall.
- Optimizing conciseness may reduce completeness.
- Increasing context length may increase cost.
- Aggressive abstention may reduce hallucinations but harm usefulness.

Use multiple metrics and human review to evaluate trade-offs.

---

## 21. Production Evaluation Checklist

### Dataset

- [ ] Build representative query dataset.
- [ ] Include factual and analytical questions.
- [ ] Include multi-hop questions.
- [ ] Include unanswerable questions.
- [ ] Maintain reference evidence.
- [ ] Separate development and test data.
- [ ] Version datasets.

### Retrieval

- [ ] Measure Precision@K.
- [ ] Measure Recall@K.
- [ ] Measure MRR.
- [ ] Measure NDCG.
- [ ] Evaluate reranking.
- [ ] Inspect failed retrievals.
- [ ] Evaluate metadata filtering.
- [ ] Test different top-k values.

### Generation

- [ ] Measure answer correctness.
- [ ] Measure answer relevance.
- [ ] Measure faithfulness.
- [ ] Measure groundedness.
- [ ] Measure completeness.
- [ ] Evaluate citations.
- [ ] Test abstention behavior.

### Operations

- [ ] Track P50/P95/P99 latency.
- [ ] Track token usage.
- [ ] Track cost per query.
- [ ] Track failure rate.
- [ ] Monitor cache hit rate.
- [ ] Track model and prompt versions.
- [ ] Implement regression tests.
- [ ] Add production tracing.

### Governance

- [ ] Protect evaluation data.
- [ ] Redact sensitive logs.
- [ ] Review high-impact outputs.
- [ ] Monitor evaluation drift.
- [ ] Maintain audit trails.
- [ ] Review evaluator reliability.

---

## 22. Interview Questions and Answers

### Q1. What is RAG evaluation?

RAG evaluation measures retrieval quality, answer quality, evidence grounding, and operational performance across a RAG pipeline.

### Q2. Why is retrieval evaluation different from generation evaluation?

Retrieval evaluation measures whether the correct evidence was found. Generation evaluation measures whether the LLM used that evidence to produce a correct and relevant response.

### Q3. What is Recall@K?

It measures the fraction of all known relevant documents that appear within the first K retrieved results.

### Q4. What is Precision@K?

It measures the fraction of retrieved top-K documents that are relevant.

### Q5. What is MRR?

Mean Reciprocal Rank measures the average reciprocal rank of the first relevant retrieved result.

### Q6. What is NDCG?

Normalized Discounted Cumulative Gain measures ranking quality using graded relevance and position-based discounts.

### Q7. What is faithfulness?

Faithfulness measures whether generated claims are supported by the supplied evidence.

### Q8. What is the difference between answer relevance and correctness?

Relevance asks whether the answer addresses the question. Correctness asks whether its claims are factually accurate.

### Q9. What is context precision?

It measures the proportion or ranking-aware quality of relevant information in the retrieved context, depending on the evaluation implementation.

### Q10. What is context recall?

It measures whether the retrieved context contains the information required to answer the question.

### Q11. What is LLM-as-a-Judge?

It is an evaluation approach in which a model assesses another model's output using defined criteria and a scoring rubric.

### Q12. What are the limitations of LLM-as-a-Judge?

Bias, inconsistent scoring, verbosity preference, model-specific preferences, and incorrect judgments.

### Q13. Why is human evaluation important?

Human reviewers can identify subtle factual errors, domain-specific issues, poor citations, and harmful responses that automated metrics may miss.

### Q14. What is retrieval failure analysis?

It is the process of examining failed queries, retrieved documents, ranking, filters, and context construction to identify the underlying retrieval problem.

### Q15. What is regression testing in RAG?

It compares a new system version with a baseline to detect reductions in retrieval, answer quality, safety, or performance.

### Q16. Why are unanswerable queries necessary in an evaluation dataset?

They measure whether the system can recognize insufficient evidence and abstain rather than hallucinate.

### Q17. How do you evaluate citation quality?

Check whether citations resolve to valid sources, support their associated claims, and cover factual statements adequately.

### Q18. How do you evaluate a multi-hop RAG system?

Evaluate retrieval coverage for each subquestion, evidence connectivity, answer completeness, and final claim-level grounding.

### Q19. How do you measure RAG latency?

Measure end-to-end latency and component-level latency, including query processing, retrieval, reranking, context construction, and generation. Report P50, P95, and P99.

### Q20. How would you build an enterprise RAG evaluation framework?

I would create a versioned representative dataset, establish retrieval and generation metrics, automate offline evaluations, add human review for high-impact cases, integrate regression tests into CI/CD, and monitor production quality and cost through tracing.

---

## 23. Practical Assignments

### Assignment 1: Retrieval metrics

Implement:

- Precision@K.
- Recall@K.
- F1.
- MRR.
- NDCG@K.
- Hit Rate.

Expected output: A reusable Python retrieval-metrics module with unit tests.

### Assignment 2: Evaluation dataset

Create 100 evaluation queries covering:

- Factual questions.
- Definitions.
- Comparisons.
- Multi-hop reasoning.
- Unanswerable questions.
- Temporal questions.

Expected output: A versioned evaluation dataset with ground truth and reference evidence.

### Assignment 3: RAGAS integration

Integrate RAGAS into a RAG application.

Measure:

- Faithfulness.
- Answer relevance.
- Context precision.
- Context recall.

Expected output: An automated evaluation report.

### Assignment 4: LLM-as-a-Judge

Build an evaluator that scores:

- Correctness.
- Faithfulness.
- Relevance.
- Completeness.

Expected output: Structured scores with supporting explanations.

### Assignment 5: Retrieval failure analysis

Identify at least 20 failed queries and classify their root causes.

Expected output: A failure-analysis report containing fixes and before/after measurements.

### Assignment 6: Regression testing

Compare two versions of a RAG pipeline.

Measure:

- Retrieval quality.
- Answer correctness.
- Faithfulness.
- Citation accuracy.
- Latency.
- Cost.

Expected output: A reproducible experiment report.

### Assignment 7: Production observability

Build an evaluation dashboard tracking:

- Query volume.
- Retrieval success.
- Faithfulness.
- Answer correctness.
- Abstention rate.
- P95 latency.
- Cost per query.

Expected output: A production evaluation dashboard with alert thresholds.

---

## 24. Key Takeaways

1. RAG evaluation must cover retrieval, generation, and operational behavior.
2. Precision measures retrieved-result quality.
3. Recall measures relevant evidence coverage.
4. MRR measures the position of the first relevant result.
5. NDCG evaluates ranking quality using graded relevance.
6. Faithfulness measures whether answer claims are supported by context.
7. Answer relevance and correctness measure different properties.
8. Context quality strongly affects generation quality.
9. RAGAS, DeepEval, TruLens, and Phoenix provide complementary evaluation capabilities.
10. LLM-as-a-Judge requires calibration and human validation.
11. Failure analysis is necessary to improve the correct component.
12. Regression testing prevents quality degradation.
13. Production evaluation must include latency, cost, reliability, and user feedback.
14. Unanswerable queries are necessary for testing abstention.
15. A high aggregate metric does not guarantee that every query category performs well.

---

## 25. References and Further Reading

### Research papers

- [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)
- [ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://arxiv.org/abs/2311.09476)
- [RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation](https://arxiv.org/abs/2408.08067)
- [BEIR: A Heterogeneous Benchmark for Information Retrieval](https://arxiv.org/abs/2104.08663)
- [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675)

### Framework documentation

- [RAGAS](https://docs.ragas.io/)
- [DeepEval](https://docs.confident-ai.com/)
- [TruLens](https://www.trulens.org/)
- [Arize Phoenix](https://phoenix.arize.com/)
- [Hugging Face Evaluate](https://huggingface.co/docs/evaluate/index)
- [pytest](https://docs.pytest.org/)

### Related repository chapters

- `08-similarity-search.md`
- `09-retrieval-methods.md`
- `10-hybrid-search.md`
- `11-reranking.md`
- `15-advanced-rag.md`
- `21-adaptive-rag.md`
- `22-multimodal-rag.md`
- `24-rag-optimization.md`
- `32-uncertainty-and-calibration.md`

**Next chapter:** `docs/24-rag-optimization.md` — Retrieval optimization, embedding optimization, context compression, caching, latency reduction, throughput, cost optimization, and production performance tuning.
