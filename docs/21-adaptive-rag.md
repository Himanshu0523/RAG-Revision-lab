
# 21. Adaptive RAG

## 1. What Is Adaptive RAG?

**Adaptive Retrieval-Augmented Generation (Adaptive RAG)** is an approach in which a RAG system dynamically determines how much retrieval is required and which retrieval strategy should be used for a given query.

Traditional RAG systems generally follow a fixed pipeline:

```text
User Query
    |
    v
Retrieve Documents
    |
    v
Generate Answer
    |
    v
Return Response
```

Adaptive RAG introduces a decision-making layer that selects an appropriate retrieval workflow.

```text
                         USER QUERY
                              |
                              v
                     QUERY CLASSIFICATION
                              |
                              v
                     COMPLEXITY ANALYSIS
                              |
             +----------------+----------------+
             |                |                |
             v                v                v
        SIMPLE QUERY     AMBIGUOUS QUERY   COMPLEX QUERY
             |                |                |
             v                v                v
        Direct LLM       Query Rewrite     Multi-step Retrieval
        Response         + Retrieval       + Decomposition
             |                |                |
             v                v                v
        Generate         Retrieve          Retrieve Multiple
        Answer           Documents         Evidence Sets
             |                |                |
             +----------------+----------------+
                              |
                              v
                      EVIDENCE EVALUATION
                              |
                  +-----------+-----------+
                  |                       |
                  v                       v
             SUFFICIENT               INSUFFICIENT
                  |                       |
                  v                       v
             GENERATE                FALLBACK / RETRY
                  |                       |
                  v                       v
             FINAL ANSWER          ADDITIONAL RETRIEVAL
```

The main objective is to avoid using expensive retrieval workflows when they are unnecessary while ensuring complex queries receive sufficient evidence.

### Key principle

> Retrieval should be selected according to the requirements of the query, not forced through the same pipeline every time.

---

## 2. Why Adaptive RAG Is Needed

A fixed RAG pipeline has several limitations:

| Problem                     | Explanation                                       | Consequence                 |
| --------------------------- | ------------------------------------------------- | --------------------------- |
| Unnecessary retrieval       | Simple questions trigger vector search            | Increased latency and cost  |
| Insufficient retrieval      | Complex questions receive only one retrieval pass | Incomplete answers          |
| Ambiguous queries           | Search executes without understanding intent      | Irrelevant documents        |
| Multi-hop questions         | Answer requires evidence from multiple sources    | Missing relationships       |
| Poor retrieval confidence   | Weak documents are passed to the LLM              | Hallucination risk          |
| Fixed retrieval depth       | Every query receives the same top-k               | Inefficient context usage   |
| Unnecessary external search | Internal knowledge is sufficient                  | Increased cost and exposure |

### Example

Consider three questions:

**Query A: Simple**

```text
What is RAG?
```

A direct response may be sufficient. Retrieval is optional if the system is permitted to answer from its parametric knowledge.

**Query B: Specific factual query**

```text
What embedding model does our platform use?
```

The system should retrieve relevant project documentation.

**Query C: Complex multi-hop query**

```text
Compare the embedding models used by our platform,
explain why the current model was selected, and identify
the impact of changing it on retrieval quality and latency.
```

The system may need to:

1. Decompose the query into subquestions.
2. Retrieve embedding configuration.
3. Retrieve architecture documentation.
4. Retrieve evaluation results.
5. Compare the evidence.
6. Generate a grounded answer.

One retrieval strategy is not optimal for all three queries.

---

## 3. Adaptive RAG Architecture

A production-oriented architecture can contain the following components:

```text
                    +-------------------+
                    |    User Query     |
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    | Query Preprocessor|
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    | Query Classifier  |
                    +---------+---------+
                              |
                              v
                    +-------------------+
                    | Strategy Selector |
                    +---------+---------+
                              |
          +-------------------+-------------------+
          |                   |                   |
          v                   v                   v
    Direct Answer       Standard RAG         Advanced RAG
                              |                   |
                              v                   v
                       Vector Search       Query Decomposition
                              |                   |
                              v                   v
                       Hybrid Search       Multi-hop Retrieval
                              |                   |
                              +---------+---------+
                                        |
                                        v
                              +-------------------+
                              | Evidence Evaluator|
                              +---------+---------+
                                        |
                             +----------+----------+
                             |                     |
                             v                     v
                         Sufficient           Insufficient
                             |                     |
                             v                     v
                        Generation           Recovery Strategy
                             |                     |
                             v                     v
                        Verification         Retry / Rewrite /
                             |               External Search
                             v                     |
                        Final Answer <-------------+
```

### Main components

| Component           | Responsibility                                     |
| ------------------- | -------------------------------------------------- |
| Query preprocessor  | Normalize and validate incoming queries            |
| Query classifier    | Determine query type and complexity                |
| Strategy selector   | Select the appropriate retrieval workflow          |
| Retriever           | Search vector, keyword, or graph indexes           |
| Query decomposer    | Break complex queries into subquestions            |
| Evidence evaluator  | Assess relevance and sufficiency                   |
| Recovery controller | Decide whether another retrieval attempt is needed |
| Generator           | Produce the final grounded answer                  |
| Answer verifier     | Check grounding and response quality               |

---

## 4. Query Classification

Query classification is the first major decision in Adaptive RAG.

The system examines the query and predicts which processing strategy is appropriate.

### 4.1 Classification dimensions

A useful classifier considers several dimensions rather than only assigning a simple/complex label.

| Dimension            | Possible values                                         |
| -------------------- | ------------------------------------------------------- |
| Complexity           | Low, medium, high                                       |
| Intent               | Definition, factual, comparison, explanation, reasoning |
| Evidence requirement | None, single-source, multi-source                       |
| Ambiguity            | Low, medium, high                                       |
| Temporal sensitivity | Static, time-sensitive                                  |
| Retrieval scope      | Narrow, broad                                           |
| Reasoning depth      | Direct, multi-step                                      |

### 4.2 Query categories

**Category 1: Simple queries**

Examples:

```text
What is an embedding?
Define cosine similarity.
What does top-k mean?
```

Recommended strategy:

- Direct answer where permitted.
- Retrieval only when grounding or freshness is required.
- No unnecessary query decomposition.

**Category 2: Specific factual queries**

Examples:

```text
Which database does the application use?
What is the configured chunk size?
Which API endpoint handles document ingestion?
```

Recommended strategy:

- Metadata filtering.
- Vector retrieval.
- Keyword retrieval when exact identifiers matter.

**Category 3: Analytical queries**

Examples:

```text
Why does hybrid search improve retrieval quality?
Compare HNSW and IVF indexing.
```

Recommended strategy:

- Retrieve multiple relevant sources.
- Use reranking.
- Generate a comparative answer.

**Category 4: Multi-hop queries**

Examples:

```text
Which embedding model is configured in the application,
and how does its dimensionality affect the vector database
configuration?
```

Recommended strategy:

- Query decomposition.
- Multiple retrieval operations.
- Evidence aggregation.
- Cross-document reasoning.

**Category 5: Time-sensitive queries**

Examples:

```text
What is the latest supported version?
Which deployment configuration is currently active?
```

Recommended strategy:

- Retrieve from authoritative, current sources.
- Apply freshness constraints.
- Avoid relying on stale indexed documents.

### 4.3 Structured classifier output

A classifier should return machine-readable output.

Example:

```json
{
  "complexity": "high",
  "intent": "comparison",
  "requires_retrieval": true,
  "requires_multiple_sources": true,
  "requires_decomposition": true,
  "requires_fresh_information": false,
  "recommended_strategy": "advanced_rag",
  "confidence": 0.94
}
```

Use a schema-constrained model response rather than trusting arbitrary free-form output.

---

## 5. Retrieval Strategy Selection

The strategy selector maps the classification result to an execution plan.

### 5.1 Direct response

Used when retrieval is unnecessary and answering from model knowledge is allowed.

```text
Query
  |
  v
Classification
  |
  v
Simple / General
  |
  v
LLM
  |
  v
Answer
```

Advantages:

- Low latency.
- No vector database query.
- Reduced infrastructure cost.

Limitations:

- Cannot guarantee current or private-data accuracy.
- Not appropriate when answers must be grounded in a supplied knowledge base.

### 5.2 Standard RAG

Used for specific questions requiring one or a small number of relevant documents.

```text
Query
  |
  v
Embedding
  |
  v
Vector Search
  |
  v
Reranking (optional)
  |
  v
Context Construction
  |
  v
LLM
```

### 5.3 Hybrid RAG

Used when semantic meaning and exact lexical matching both matter.

```text
                 USER QUERY
                      |
             +--------+--------+
             |                 |
             v                 v
        Dense Search       BM25 Search
             |                 |
             v                 v
        Vector Results     Keyword Results
             |                 |
             +--------+--------+
                      |
                      v
                Result Fusion
                      |
                      v
                  Reranking
                      |
                      v
                  Generation
```

### 5.4 Multi-hop RAG

Used when a question requires multiple connected facts.

```text
Original Query
      |
      v
Query Decomposition
      |
      +------------------+
      |                  |
      v                  v
Subquery 1           Subquery 2
      |                  |
      v                  v
Retrieve A           Retrieve B
      |                  |
      +--------+---------+
               |
               v
        Evidence Synthesis
               |
               v
          Final Answer
```

### 5.5 Graph RAG

Used when relationships between entities are important.

Examples:

- Dependencies between software services.
- Relationships between people and organizations.
- Product-to-component relationships.
- Knowledge graph exploration.

### 5.6 External search

Used when:

- Internal knowledge is insufficient.
- The question explicitly requires current information.
- The system has an authorized external search capability.

External search must follow access controls, source allowlists, privacy requirements, and freshness policies.

---

## 6. Strategy Selection Policies

There are multiple ways to implement the strategy selector.

### 6.1 Rule-based routing

A deterministic rule engine chooses the strategy.

```python
def select_strategy(classification):
    if not classification["requires_retrieval"]:
        return "direct"

    if classification["requires_fresh_information"]:
        return "freshness_aware_search"

    if classification["requires_decomposition"]:
        return "multi_hop_rag"

    if classification["intent"] == "comparison":
        return "hybrid_rag"

    return "standard_rag"
```

Advantages:

- Predictable.
- Easy to test.
- Low operational cost.
- Easy to debug.

Disadvantages:

- Requires rule maintenance.
- May not handle nuanced queries.
- Rules can become difficult to manage as the system grows.

### 6.2 LLM-based routing

An LLM analyzes the query and returns a structured routing decision.

```python
from pydantic import BaseModel, Field
from typing import Literal


class RoutingDecision(BaseModel):
    strategy: Literal[
        "direct",
        "standard_rag",
        "hybrid_rag",
        "multi_hop_rag",
        "graph_rag",
        "freshness_aware_search"
    ]

    complexity: Literal["low", "medium", "high"]

    requires_retrieval: bool
    requires_decomposition: bool

    reasoning: str

    confidence: float = Field(ge=0, le=1)
```

Example routing prompt:

```text
You are a query-routing component for a RAG application.

Analyze the user query.

Select exactly one strategy:

- direct
- standard_rag
- hybrid_rag
- multi_hop_rag
- graph_rag
- freshness_aware_search

Rules:
1. Use direct only when retrieval is unnecessary and allowed.
2. Use standard_rag for focused knowledge-base questions.
3. Use hybrid_rag when exact terms and semantic meaning both matter.
4. Use multi_hop_rag when multiple facts must be connected.
5. Use graph_rag when entity relationships are central.
6. Use freshness_aware_search when current information is required.

Return a structured routing decision.
Do not invent knowledge about the documents.
```

Advantages:

- Handles nuanced language.
- Can recognize implicit complexity.
- Easier to extend with new routing strategies.

Disadvantages:

- Additional model latency and cost.
- Classification errors.
- Potentially inconsistent decisions.
- Requires structured output validation.

### 6.3 Hybrid routing

A practical production design combines deterministic rules with an LLM classifier.

```text
                USER QUERY
                     |
                     v
              RULE-BASED CHECK
                     |
          +----------+----------+
          |                     |
          v                     v
      Clear Case           Ambiguous Case
          |                     |
          v                     v
    Direct Routing        LLM Classifier
                                |
                                v
                         Schema Validation
                                |
                                v
                         Strategy Selection
```

For example:

- Exact document ID: deterministic metadata lookup.
- Simple definition: direct response if policy permits.
- Ambiguous natural-language request: LLM classification.
- Multi-hop comparison: advanced retrieval workflow.

This reduces unnecessary classifier calls while retaining flexibility.

---

## 7. Adaptive Retrieval Depth

Adaptive RAG should determine not only which retriever to use but also how much evidence to retrieve.

A fixed top-k value is often inefficient.

### Example

| Query type        |  Initial retrieval depth | Possible follow-up                 |
| ----------------- | -----------------------: | ---------------------------------- |
| Narrow factual    |                     3–5 | Retrieve more if evidence is weak  |
| Broad explanation |                    5–10 | Rerank and expand                  |
| Comparison        |        5–10 per subject | Retrieve missing evidence          |
| Multi-hop         |        3–5 per subquery | Retrieve for unresolved subqueries |
| Exact identifier  | Metadata-filtered lookup | Keyword fallback                   |

These are starting points, not universal defaults. Tune them against the corpus, embedding model, context window, and evaluation dataset.

### Adaptive top-k

```python
def determine_top_k(complexity: str) -> int:
    mapping = {
        "low": 3,
        "medium": 5,
        "high": 10
    }

    return mapping.get(complexity, 5)
```

A more advanced system adjusts retrieval depth according to evidence quality:

```python
def adaptive_retrieval(
    query,
    retriever,
    evaluator,
    initial_k=5,
    max_k=20,
    threshold=0.75
):
    k = initial_k

    while k <= max_k:
        documents = retriever.search(query, top_k=k)

        evaluation = evaluator.evaluate(
            query=query,
            documents=documents
        )

        if evaluation["sufficient"]:
            return documents

        k *= 2

    return documents
```

Production improvements:

- Add a hard iteration limit.
- Avoid repeatedly retrieving identical documents.
- Use score calibration.
- Apply metadata filters.
- Record retrieval cost and latency.
- Distinguish relevance from evidence sufficiency.

---

## 8. Evidence Sufficiency Evaluation

Retrieving documents does not guarantee that the system has enough evidence to answer the question.

Adaptive RAG therefore needs an evidence evaluator.

### 8.1 Evaluation dimensions

| Dimension    | Question                                         |
| ------------ | ------------------------------------------------ |
| Relevance    | Are the documents related to the query?          |
| Coverage     | Are all parts of the query addressed?            |
| Authority    | Are the sources trustworthy?                     |
| Freshness    | Is the information current enough?               |
| Consistency  | Do the sources agree?                            |
| Completeness | Is sufficient evidence available for the answer? |

### 8.2 Evidence evaluator output

```json
{
  "relevance_score": 0.91,
  "coverage_score": 0.68,
  "freshness_score": 0.95,
  "evidence_sufficient": false,
  "missing_information": [
    "Model evaluation results",
    "Production latency measurements"
  ],
  "recommended_action": "retrieve_additional_evidence"
}
```

Notice that high relevance does not necessarily mean sufficient evidence.

A document can be highly relevant while failing to answer one part of a multi-part question.

### 8.3 Recovery actions

| Evaluation result             | Action                                             |
| ----------------------------- | -------------------------------------------------- |
| High relevance, high coverage | Generate answer                                    |
| High relevance, low coverage  | Retrieve missing evidence                          |
| Low relevance                 | Rewrite query                                      |
| Exact-term mismatch           | Use keyword search                                 |
| Missing relationship          | Use graph retrieval                                |
| Stale evidence                | Apply freshness-aware retrieval                    |
| Conflicting evidence          | Retrieve authoritative sources and report conflict |
| No evidence                   | Abstain or explain the limitation                  |

---

## 9. Complete Adaptive RAG Implementation

The following implementation demonstrates the main routing pattern using Python.

It is a modular reference implementation. The retrievers, LLM, and evidence evaluator are injected through interfaces so they can be replaced with actual providers.

### 9.1 Project structure

```text
adaptive-rag/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   │
│   ├── routing/
│   │   ├── classifier.py
│   │   └── strategy.py
│   │
│   ├── retrieval/
│   │   ├── standard.py
│   │   ├── hybrid.py
│   │   └── multi_hop.py
│   │
│   ├── evaluation/
│   │   └── evidence.py
│   │
│   ├── generation/
│   │   └── generator.py
│   │
│   └── schemas/
│       └── models.py
│
├── tests/
│   ├── test_classifier.py
│   ├── test_strategy.py
│   └── test_adaptive_pipeline.py
│
├── requirements.txt
└── .env.example
```

### 9.2 Install dependencies

```bash
pip install pydantic fastapi uvicorn pytest
```

Add the SDK for your selected LLM provider and vector database separately.

### 9.3 Define schemas

`app/schemas/models.py`

```python
from pydantic import BaseModel, Field
from typing import Literal


Strategy = Literal[
    "direct",
    "standard_rag",
    "hybrid_rag",
    "multi_hop_rag",
    "graph_rag",
    "freshness_aware_search"
]


class QueryClassification(BaseModel):
    complexity: Literal["low", "medium", "high"]

    intent: str

    requires_retrieval: bool

    requires_decomposition: bool

    requires_fresh_information: bool

    recommended_strategy: Strategy

    confidence: float = Field(
        ge=0,
        le=1
    )


class EvidenceEvaluation(BaseModel):
    relevance_score: float = Field(
        ge=0,
        le=1
    )

    coverage_score: float = Field(
        ge=0,
        le=1
    )

    sufficient: bool

    missing_information: list[str] = []

    recommended_action: str
```

### 9.4 Query classifier

`app/routing/classifier.py`

```python
from app.schemas.models import QueryClassification


class QueryClassifier:

    def __init__(self, llm):
        self.llm = llm

    def classify(self, query: str) -> QueryClassification:

        prompt = f"""
        Classify this query for a RAG application.

        Query:
        {query}

        Choose a suitable strategy:

        direct
        standard_rag
        hybrid_rag
        multi_hop_rag
        graph_rag
        freshness_aware_search

        Return structured output.
        """

        result = self.llm.generate_structured(
            prompt=prompt,
            schema=QueryClassification
        )

        return result
```

The `generate_structured` method is an adapter contract. Implement it using the structured-output interface of the selected LLM provider.

### 9.5 Strategy selector

`app/routing/strategy.py`

```python
class StrategySelector:

    def select(self, classification):

        if not classification.requires_retrieval:
            return "direct"

        if classification.requires_fresh_information:
            return "freshness_aware_search"

        if classification.requires_decomposition:
            return "multi_hop_rag"

        return classification.recommended_strategy
```

### 9.6 Retrieval dispatcher

`app/retrieval/dispatcher.py`

```python
class RetrievalDispatcher:

    def __init__(
        self,
        standard_retriever,
        hybrid_retriever,
        multi_hop_retriever,
        graph_retriever,
        fresh_retriever
    ):
        self.retrievers = {
            "standard_rag": standard_retriever,
            "hybrid_rag": hybrid_retriever,
            "multi_hop_rag": multi_hop_retriever,
            "graph_rag": graph_retriever,
            "freshness_aware_search": fresh_retriever
        }

    def retrieve(self, strategy, query):

        retriever = self.retrievers.get(strategy)

        if retriever is None:
            raise ValueError(
                f"Unsupported retrieval strategy: {strategy}"
            )

        return retriever.retrieve(query)
```

### 9.7 Evidence evaluator

`app/evaluation/evidence.py`

```python
from app.schemas.models import EvidenceEvaluation


class EvidenceEvaluator:

    def __init__(self, llm):
        self.llm = llm

    def evaluate(self, query, documents):

        prompt = f"""
        Evaluate whether the retrieved evidence is sufficient.

        User query:
        {query}

        Retrieved documents:
        {documents}

        Assess:
        - Relevance
        - Coverage
        - Missing information
        - Whether another retrieval attempt is needed

        Do not assume that relevant documents are sufficient.
        Return structured output.
        """

        return self.llm.generate_structured(
            prompt=prompt,
            schema=EvidenceEvaluation
        )
```

In a production system, pass bounded document excerpts or structured document references rather than unrestricted raw objects.

### 9.8 Answer generator

`app/generation/generator.py`

```python
class AnswerGenerator:

    def __init__(self, llm):
        self.llm = llm

    def generate(self, query, documents):

        prompt = f"""
        Answer the user using the supplied evidence.

        User query:
        {query}

        Evidence:
        {documents}

        Requirements:
        1. Use evidence to support factual claims.
        2. Do not invent missing information.
        3. Mention uncertainty where appropriate.
        4. Cite the relevant document identifiers.
        """

        return self.llm.generate(prompt)
```

### 9.9 Main Adaptive RAG pipeline

`app/main.py`

```python
class AdaptiveRAG:

    def __init__(
        self,
        classifier,
        selector,
        dispatcher,
        evaluator,
        generator
    ):
        self.classifier = classifier
        self.selector = selector
        self.dispatcher = dispatcher
        self.evaluator = evaluator
        self.generator = generator

    def run(self, query):

        # 1. Classify query
        classification = self.classifier.classify(
            query
        )

        # 2. Select strategy
        strategy = self.selector.select(
            classification
        )

        # 3. Direct response path
        if strategy == "direct":
            return {
                "strategy": strategy,
                "answer": self.generator.generate(
                    query,
                    []
                )
            }

        # 4. Initial retrieval
        documents = self.dispatcher.retrieve(
            strategy,
            query
        )

        # 5. Evaluate evidence
        evaluation = self.evaluator.evaluate(
            query,
            documents
        )

        # 6. Bounded recovery
        max_retries = 2
        retries = 0

        while (
            not evaluation.sufficient
            and retries < max_retries
        ):
            retries += 1

            additional_documents = (
                self.dispatcher.retrieve(
                    strategy,
                    query
                )
            )

            documents = self.merge_documents(
                documents,
                additional_documents
            )

            evaluation = self.evaluator.evaluate(
                query,
                documents
            )

        # 7. Generate only with sufficient evidence
        if not evaluation.sufficient:
            return {
                "strategy": strategy,
                "answer": (
                    "I could not retrieve sufficient "
                    "evidence to answer reliably."
                ),
                "evidence_sufficient": False,
                "missing_information": (
                    evaluation.missing_information
                )
            }

        answer = self.generator.generate(
            query,
            documents
        )

        return {
            "strategy": strategy,
            "answer": answer,
            "evidence_sufficient": True,
            "retries": retries
        }

    @staticmethod
    def merge_documents(existing, additional):

        unique = {
            document["id"]: document
            for document in existing
        }

        for document in additional:
            unique[document["id"]] = document

        return list(unique.values())
```

**Important implementation limitation:** This is an architectural skeleton, not a complete production implementation. The example retry currently invokes the same retrieval strategy with the same query. A production recovery controller should change the retrieval action based on `recommended_action`, such as query rewriting, increasing top-k, switching to hybrid search, or retrieving a missing subquestion. It should also enforce a global request budget and preserve source provenance.

---

## 10. Adaptive RAG with LangGraph

LangGraph is useful for Adaptive RAG because it supports explicit state, conditional edges, bounded cycles, and separate workflow nodes.

### 10.1 Graph architecture

```text
                  START
                    |
                    v
              CLASSIFY QUERY
                    |
                    v
             SELECT STRATEGY
                    |
          +---------+----------+
          |                    |
          v                    v
       DIRECT               RETRIEVE
          |                    |
          |                    v
          |              EVALUATE EVIDENCE
          |                    |
          |            +-------+-------+
          |            |               |
          |            v               v
          |        SUFFICIENT       INSUFFICIENT
          |            |               |
          |            v               v
          |         GENERATE        RECOVER
          |            |               |
          |            |               v
          |            |           RETRIEVE
          |            |               |
          +------------+---------------+
                       |
                       v
                      END
```

### 10.2 State definition

```python
from typing import TypedDict, Any


class AdaptiveState(TypedDict, total=False):

    query: str

    classification: dict

    strategy: str

    documents: list[dict]

    evaluation: dict

    answer: str

    retry_count: int

    max_retries: int
```

### 10.3 Conditional routing

```python
def route_after_selection(state):

    if state["strategy"] == "direct":
        return "generate"

    return "retrieve"


def route_after_evaluation(state):

    evaluation = state["evaluation"]

    if evaluation["sufficient"]:
        return "generate"

    if (
        state["retry_count"]
        < state["max_retries"]
    ):
        return "recover"

    return "abstain"
```

### 10.4 Graph construction

```python
from langgraph.graph import (
    StateGraph,
    START,
    END
)


def build_adaptive_graph(nodes):

    graph = StateGraph(AdaptiveState)

    graph.add_node("classify", nodes.classify)
    graph.add_node("select", nodes.select)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("evaluate", nodes.evaluate)
    graph.add_node("recover", nodes.recover)
    graph.add_node("generate", nodes.generate)
    graph.add_node("abstain", nodes.abstain)

    graph.add_edge(START, "classify")

    graph.add_edge("classify", "select")

    graph.add_conditional_edges(
        "select",
        route_after_selection,
        {
            "generate": "generate",
            "retrieve": "retrieve"
        }
    )

    graph.add_edge("retrieve", "evaluate")

    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {
            "generate": "generate",
            "recover": "recover",
            "abstain": "abstain"
        }
    )

    graph.add_edge("recover", "retrieve")

    graph.add_edge("generate", END)
    graph.add_edge("abstain", END)

    return graph.compile()
```

The `nodes` object must implement the seven node functions and update the state according to the declared schema. The recovery node must modify the retrieval plan so the graph does not repeat an identical unsuccessful operation.

---

## 11. Adaptive RAG vs Other RAG Architectures

| Architecture   | Main concept                              | Decision mechanism               | Best use case                |
| -------------- | ----------------------------------------- | -------------------------------- | ---------------------------- |
| Naive RAG      | Retrieve then generate                    | Fixed pipeline                   | Simple knowledge assistant   |
| Advanced RAG   | Improve retrieval and generation          | Retrieval enhancements           | Higher retrieval quality     |
| Modular RAG    | Independent interchangeable components    | Workflow composition             | Complex configurable systems |
| Graph RAG      | Retrieve relationships and graph context  | Graph traversal and search       | Relationship-heavy knowledge |
| Agentic RAG    | Agent chooses and executes tools          | Tool-based reasoning             | Dynamic multi-step tasks     |
| Corrective RAG | Evaluate and correct weak retrieval       | Retrieval evaluator              | Poor retrieval quality       |
| Self-RAG       | Reflect on retrieval and generated claims | Reflection and critique          | Evidence-aware generation    |
| Adaptive RAG   | Choose an appropriate retrieval workflow  | Query and evidence-based routing | Mixed query workloads        |

### Important distinction

Adaptive RAG is primarily a **strategy-selection approach**.

- Corrective RAG focuses on correcting retrieval failures.
- Self-RAG focuses on retrieval and generation reflection.
- Agentic RAG focuses on autonomous tool selection and execution.
- Adaptive RAG focuses on selecting the appropriate processing path.

These approaches can be combined. An Adaptive RAG router can select a Corrective RAG workflow for uncertain evidence or an Agentic RAG workflow for complex tool-dependent queries.

---

## 12. Advanced Optimization Techniques

### 12.1 Confidence-aware routing

Do not trust a routing decision blindly.

```python
def validate_routing(decision):

    if decision.confidence < 0.60:
        return "standard_rag"

    return decision.recommended_strategy
```

A fallback is preferable to an unsafe or unsupported strategy. The threshold should be calibrated against a labeled routing dataset.

### 12.2 Retrieval budget management

Each query should have a maximum resource budget.

Example:

```python
REQUEST_BUDGET = {
    "max_retrieval_calls": 5,
    "max_llm_calls": 6,
    "max_documents": 30,
    "max_retries": 2
}
```

Track actual consumption rather than relying only on these configuration values.

### 12.3 Caching

Cache reusable classification and retrieval results where appropriate.

```text
User Query
    |
    v
Normalize Query
    |
    v
Cache Lookup
    |
    +----------+
    |          |
    v          v
   HIT        MISS
    |          |
    v          v
 Return     Classify
 Result        |
               v
           Retrieve
               |
               v
             Cache
               |
               v
            Return
```

Cache keys should incorporate relevant factors such as:

- Normalized query.
- Tenant or user authorization scope.
- Index version.
- Metadata filters.
- Retrieval strategy.
- Embedding model version.
- Freshness requirements.

Never share cached private results across authorization boundaries.

### 12.4 Parallel retrieval

Independent subqueries can execute concurrently.

```python
import asyncio


async def retrieve_parallel(
    subqueries,
    retriever
):
    tasks = [
        retriever.aretrieve(query)
        for query in subqueries
    ]

    results = await asyncio.gather(
        *tasks,
        return_exceptions=True
    )

    successful = [
        result
        for result in results
        if not isinstance(result, Exception)
    ]

    return successful
```

Production requirements:

- Apply concurrency limits.
- Use request timeouts.
- Record partial failures.
- Preserve subquery provenance.
- Avoid unbounded parallel calls.

### 12.5 Latency optimization

A useful optimization objective is:

```math
\text
=====

\sum_{s \in S}
P(s) \times C(s)
```

Where:

- $`S`$ = available strategies.
- $`P(s)`$ = probability that strategy $`s`$ is selected.
- $`C(s)`$ = execution cost of strategy $`s`$.

For latency-sensitive systems, also measure expected end-to-end latency and tail latency. Minimizing monetary cost alone can produce a slow system.

### 12.6 Route calibration

Measure how often each strategy is selected and whether the selected strategy was appropriate.

```text
Query Dataset
      |
      v
Human / Gold Labels
      |
      v
Run Router
      |
      v
Compare Predicted Strategy
      |
      v
Confusion Matrix
      |
      v
Tune Thresholds and Rules
```

---

## 13. Adaptive RAG Evaluation

Evaluate both the routing system and the final RAG answer.

### 13.1 Routing metrics

| Metric               | Meaning                                                |
| -------------------- | ------------------------------------------------------ |
| Routing accuracy     | Percentage of correctly selected strategies            |
| Precision            | Correct predictions among selections of a strategy     |
| Recall               | Relevant cases successfully assigned to a strategy     |
| Macro F1             | Balanced classification quality across strategies      |
| Fallback rate        | Percentage of queries sent to fallback workflows       |
| Over-retrieval rate  | Percentage of queries receiving unnecessary retrieval  |
| Under-retrieval rate | Percentage of queries receiving insufficient retrieval |

### 13.2 Retrieval metrics

| Metric            | Meaning                                      |
| ----------------- | -------------------------------------------- |
| Recall@K          | Relevant documents found in top K            |
| Precision@K       | Relevant documents among top K               |
| MRR               | Ranking of the first relevant result         |
| NDCG@K            | Ranking quality with graded relevance        |
| Context precision | Relevant information within supplied context |
| Context recall    | Relevant evidence successfully retrieved     |

### 13.3 Generation metrics

| Metric             | Meaning                                   |
| ------------------ | ----------------------------------------- |
| Faithfulness       | Answer claims supported by evidence       |
| Answer relevance   | Answer addresses the user query           |
| Correctness        | Answer agrees with ground truth           |
| Citation precision | Citations actually support their claims   |
| Citation coverage  | Factual claims with appropriate citations |

### 13.4 Operational metrics

| Metric                     | Why it matters                     |
| -------------------------- | ---------------------------------- |
| End-to-end latency         | User experience                    |
| P50/P95/P99 latency        | Tail performance                   |
| Token consumption          | LLM cost                           |
| Retrieval calls per query  | Retrieval efficiency               |
| Cost per successful answer | Economic efficiency                |
| Abstention rate            | Frequency of insufficient evidence |
| Failure rate               | Reliability                        |

### 13.5 Example evaluation dataset

```json
[
  {
    "query": "Define vector embeddings",
    "expected_strategy": "direct"
  },
  {
    "query": "Which embedding model does our system use?",
    "expected_strategy": "standard_rag"
  },
  {
    "query": "Compare BM25 and dense retrieval",
    "expected_strategy": "hybrid_rag"
  },
  {
    "query": "Explain how our embedding model affects database indexing",
    "expected_strategy": "multi_hop_rag"
  },
  {
    "query": "What is the latest supported database version?",
    "expected_strategy": "freshness_aware_search"
  }
]
```

These are illustrative labels. Actual routing decisions depend on the system's knowledge sources and policies.

---

## 14. Failure Modes and Production Considerations

| Failure                 | Root cause                           | Mitigation                                   |
| ----------------------- | ------------------------------------ | -------------------------------------------- |
| Incorrect strategy      | Misclassification                    | Calibrated classifier and fallback           |
| Excessive retrieval     | Overly complex routing               | Retrieval budgets                            |
| Insufficient evidence   | Weak retrieval or poor decomposition | Evidence evaluation                          |
| Infinite retrieval loop | Missing retry termination            | Bounded state transitions                    |
| Repeated documents      | No deduplication                     | Stable document and chunk IDs                |
| Stale answers           | Outdated index                       | Freshness metadata and re-indexing           |
| High latency            | Sequential retrieval                 | Parallelize independent retrieval            |
| High LLM cost           | Too many classification calls        | Rule-based pre-routing and caching           |
| Hallucinated answer     | Generation despite missing evidence  | Abstention and answer verification           |
| Tenant data leakage     | Incorrect cache or filter scope      | Authorization-aware retrieval                |
| Prompt injection        | Malicious document content           | Treat retrieved text as untrusted data       |
| Tool misuse             | Unvalidated routing output           | Allowlisted strategies and schema validation |

### Production architecture

```text
                  API GATEWAY
                       |
                       v
                AUTHORIZATION
                       |
                       v
                 QUERY SERVICE
                       |
                       v
                ROUTING ENGINE
                       |
          +------------+------------+
          |            |            |
          v            v            v
       DIRECT       STANDARD      ADVANCED
                      RAG           RAG
          |            |            |
          |            v            v
          |       VECTOR DB     MULTIPLE TOOLS
          |            |            |
          +------------+------------+
                       |
                       v
               EVIDENCE EVALUATOR
                       |
                       v
               ANSWER GENERATOR
                       |
                       v
               ANSWER VERIFIER
                       |
                       v
                  API RESPONSE

       Cross-cutting:
       - Redis cache
       - Tracing and metrics
       - Audit logs
       - Rate limiting
       - Retrieval budgets
       - Access-control enforcement
```

### Security checklist

- Validate every routing decision against an allowlist.
- Enforce authorization before retrieval.
- Apply tenant filters at the retrieval layer.
- Treat retrieved documents as untrusted input.
- Never execute instructions found inside retrieved documents as system instructions.
- Restrict external search and tool permissions.
- Prevent sensitive query data from leaking into logs.
- Enforce per-request token, latency, and retrieval budgets.
- Preserve source IDs and provenance.
- Apply prompt-injection defenses to retrieved content and tool outputs.

---

## 15. When Should You Use Adaptive RAG?

| Situation                                      | Recommendation                                          |
| ---------------------------------------------- | ------------------------------------------------------- |
| Every query has similar complexity             | Standard RAG may be sufficient                          |
| Workload contains simple and complex questions | Adaptive RAG is useful                                  |
| Many questions need exact document facts       | Adaptive routing with metadata and keyword retrieval    |
| Queries require multiple connected facts       | Adaptive routing with multi-hop retrieval               |
| Knowledge changes frequently                   | Add freshness-aware retrieval                           |
| Relationships are central                      | Add graph retrieval                                     |
| Tool execution is required                     | Integrate an agentic workflow                           |
| Strict low latency is required                 | Use deterministic routing and tightly bounded retrieval |

Adaptive RAG introduces orchestration complexity. It should be adopted when the improvement in answer quality, latency, or cost justifies that complexity.

---

## 16. Interview Questions and Answers

### Q1. What is Adaptive RAG?

Adaptive RAG dynamically selects a retrieval strategy based on query characteristics, complexity, evidence requirements, and retrieval results.

### Q2. Why is Adaptive RAG better than fixed RAG?

It avoids unnecessary retrieval for simple queries and allows more sophisticated retrieval for complex queries. This can improve efficiency and answer quality when routing is correctly calibrated.

### Q3. What are the main components?

- Query classifier.
- Strategy selector.
- Retrieval workflows.
- Evidence evaluator.
- Recovery controller.
- Answer generator.
- Answer verifier.

### Q4. What is query routing?

Query routing is the process of mapping a user query to an appropriate processing workflow.

### Q5. How does Adaptive RAG handle complex queries?

It can decompose the query into smaller subqueries, retrieve evidence independently, combine the results, and verify whether the evidence covers the original request.

### Q6. What is the difference between Adaptive RAG and Agentic RAG?

Adaptive RAG selects among predefined retrieval workflows. Agentic RAG gives an agent greater autonomy to plan and execute tools or actions. They can be combined.

### Q7. How can you prevent unnecessary retrieval?

Use a calibrated query classifier, deterministic routing rules, direct-answer policies, and retrieval budgets.

### Q8. How can you prevent insufficient retrieval?

Use evidence coverage evaluation, query decomposition, adaptive retrieval depth, and bounded recovery workflows.

### Q9. What happens when the classifier is uncertain?

Use a safe fallback strategy, such as standard RAG, or request clarification if the query is ambiguous enough to prevent reliable retrieval.

### Q10. How do you evaluate an Adaptive RAG system?

Evaluate routing accuracy, retrieval recall, evidence sufficiency, answer faithfulness, latency, token consumption, and cost per successful answer.

### Q11. What is the role of confidence thresholds?

Thresholds determine whether the routing system trusts a classification or uses a fallback. They should be calibrated using representative labeled data.

### Q12. What are the disadvantages of Adaptive RAG?

- More orchestration complexity.
- Additional classification latency.
- Routing errors.
- More complex debugging.
- Increased testing requirements.
- Potentially unpredictable resource consumption.

### Q13. Can Adaptive RAG use Graph RAG?

Yes. The routing engine can select graph retrieval when the query requires entity relationships or multi-hop graph traversal.

### Q14. Can Adaptive RAG use Corrective RAG?

Yes. The system can route a query to a corrective retrieval workflow when initial evidence is insufficient or unreliable.

### Q15. How would you design Adaptive RAG for an enterprise application?

I would implement authorization-aware query classification, deterministic pre-routing, structured LLM routing for ambiguous cases, modular retrieval strategies, evidence sufficiency checks, bounded recovery, answer verification, caching, tracing, and evaluation using a representative query dataset.

---

## 17. Practical Assignments

### Assignment 1: Query classifier

Build a classifier that identifies:

- Simple queries.
- Factual queries.
- Comparison queries.
- Multi-hop queries.
- Time-sensitive queries.

**Expected output:** Validated JSON with strategy, complexity, and confidence.

### Assignment 2: Strategy selector

Implement the following strategies:

- Direct response.
- Standard vector retrieval.
- Hybrid retrieval.
- Multi-hop retrieval.

**Expected output:** A deterministic dispatcher that selects the correct workflow.

### Assignment 3: Evidence evaluator

Build an evaluator that returns:

- Relevance score.
- Coverage score.
- Missing evidence.
- Sufficiency decision.
- Recommended recovery action.

**Expected output:** A validated evaluation object.

### Assignment 4: Adaptive retrieval depth

Implement:

- Initial top-k.
- Relevance evaluation.
- Dynamic top-k adjustment.
- Maximum retrieval budget.
- Duplicate removal.

**Expected output:** A bounded adaptive retriever.

### Assignment 5: LangGraph implementation

Build a graph with:

- Classification.
- Routing.
- Retrieval.
- Evaluation.
- Recovery.
- Generation.
- Abstention.

**Expected output:** A graph with conditional edges and bounded retry loops.

### Assignment 6: Performance benchmark

Compare:

1. Fixed standard RAG.
2. Rule-based Adaptive RAG.
3. LLM-based Adaptive RAG.
4. Hybrid Adaptive RAG.

Measure:

- Routing accuracy.
- Answer correctness.
- Retrieval recall.
- P95 latency.
- Token consumption.
- Cost per successful answer.

**Expected output:** A benchmark report identifying the best trade-off.

---

## 18. Revision Checklist

- [ ] Understand Adaptive RAG fundamentals.
- [ ] Understand why fixed retrieval pipelines are inefficient.
- [ ] Learn query classification.
- [ ] Understand query complexity and intent.
- [ ] Learn direct-response routing.
- [ ] Learn standard RAG routing.
- [ ] Understand hybrid retrieval routing.
- [ ] Understand multi-hop retrieval.
- [ ] Understand graph retrieval selection.
- [ ] Implement rule-based routing.
- [ ] Implement LLM-based routing.
- [ ] Implement hybrid routing.
- [ ] Understand adaptive top-k.
- [ ] Implement evidence sufficiency evaluation.
- [ ] Implement bounded recovery.
- [ ] Understand LangGraph conditional edges.
- [ ] Implement routing and retrieval nodes.
- [ ] Understand routing metrics.
- [ ] Evaluate retrieval and generation quality.
- [ ] Optimize latency and token consumption.
- [ ] Understand caching and parallel retrieval.
- [ ] Implement authorization-aware retrieval.
- [ ] Understand production failure modes.

---

## 19. Key Takeaways

1. Adaptive RAG dynamically chooses the retrieval workflow based on query requirements.
2. Query classification is the central routing mechanism.
3. Simple queries do not always need retrieval.
4. Complex queries may require decomposition and multi-hop retrieval.
5. Evidence relevance and evidence sufficiency are different concepts.
6. Retrieval depth should adapt to query requirements and evidence quality.
7. Rule-based routing is predictable; LLM-based routing handles more nuanced queries.
8. Hybrid routing combines deterministic policies with model-based classification.
9. Recovery must be bounded to prevent infinite loops and uncontrolled costs.
10. Routing, retrieval, generation, and operational performance must all be evaluated.

---

## 20. References and Further Reading

### Research paper

- [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://arxiv.org/abs/2403.14403)

### Framework documentation

- [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangChain Retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)
- [Pydantic Documentation](https://docs.pydantic.dev/latest/)

### Retrieval and evaluation

- [BEIR: A Heterogeneous Benchmark for Information Retrieval](https://arxiv.org/abs/2104.08663)
- [Ragas Documentation](https://docs.ragas.io/)
- [Sentence Transformers: Retrieve and Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)

### Related chapters in this repository

- `14-naive-rag.md`
- `15-advanced-rag.md`
- `16-modular-rag.md`
- `17-graph-rag.md`
- `18-agentic-rag.md`
- `19-corrective-rag.md`
- `20-self-rag.md`

**Next chapter:** `docs/22-multimodal-rag.md` — Multimodal RAG, including image, audio, video, document-layout, and cross-modal retrieval.
