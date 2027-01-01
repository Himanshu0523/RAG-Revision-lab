
# 17. Graph RAG (Knowledge Graph Retrieval-Augmented Generation)

## 1. Introduction to Graph RAG

Graph RAG is a Retrieval-Augmented Generation architecture that uses **knowledge graphs** to represent and retrieve relationships between entities.

Traditional RAG primarily retrieves text chunks using semantic or keyword similarity.

Graph RAG additionally represents information as:

- Entities.
- Relationships.
- Properties.
- Nodes.
- Edges.
- Communities.
- Graph paths.

It uses this structured representation to answer questions that require understanding connections between multiple entities or facts.

### Traditional RAG

```text
User Query
    |
    v
Query Embedding
    |
    v
Vector Database
    |
    v
Relevant Text Chunks
    |
    v
LLM
    |
    v
Answer
```

### Graph RAG

```text
                  USER QUERY
                       |
                       v
                QUERY ANALYSIS
                       |
                       v
                ENTITY EXTRACTION
                       |
                       v
                 GRAPH RETRIEVAL
                       |
                       v
              RELATIONSHIP TRAVERSAL
                       |
                       v
                GRAPH EVIDENCE
                       |
                       v
               CONTEXT CONSTRUCTION
                       |
                       v
                      LLM
                       |
                       v
                     ANSWER
```

### Main objectives

- Represent complex relationships.
- Retrieve connected information.
- Support multi-hop questions.
- Discover indirect relationships.
- Improve global knowledge exploration.
- Combine structured and unstructured information.
- Support explainable, source-linked retrieval.

---

## 2. What Is a Knowledge Graph?

A knowledge graph represents information as entities and relationships.

Its basic structure consists of:

1. Nodes.
2. Edges.
3. Properties.

### Example

Consider these statements:

```text
Himanshu works on CodeCollab Arena.
CodeCollab Arena uses Node.js.
Node.js uses the V8 JavaScript engine.
V8 is developed by the Chromium project.
```

A knowledge graph represents these facts:

```text
[Himanshu]
     |
     | WORKS_ON
     v
[CodeCollab Arena]
     |
     | USES
     v
[Node.js]
     |
     | USES
     v
[V8 Engine]
     |
     | ASSOCIATED_WITH
     v
[Chromium Project]
```

The graph makes relationships explicit.

A user can ask:

```text
Which JavaScript engine is used by the platform
that Himanshu works on?
```

The system can traverse multiple relationships to find the answer.

### Graph terminology

| Term             | Meaning                                             |
| ---------------- | --------------------------------------------------- |
| Node             | An entity or object                                 |
| Edge             | A relationship between nodes                        |
| Property         | An attribute of a node or edge                      |
| Label            | Entity or relationship type                         |
| Degree           | Number of edges connected to a node                 |
| Path             | Sequence of connected nodes and edges               |
| Directed graph   | Edges have a direction                              |
| Undirected graph | Edges have no direction                             |
| Weighted graph   | Edges have associated weights                       |
| Subgraph         | A subset of a graph                                 |
| Community        | A group of densely connected nodes                  |
| Ontology         | Formal definition of entity types and relationships |

---

## 3. Nodes, Edges, and Properties

### 3.1 Nodes

A node represents an entity.

Examples:

- Person.
- Organization.
- Product.
- Technology.
- Location.
- Event.
- Document.
- Concept.

Example:

```json
{
  "id": "node_001",
  "label": "Technology",
  "name": "Node.js",
  "properties": {
    "category": "Runtime",
    "language": "JavaScript"
  }
}
```

### 3.2 Edges

An edge represents a relationship between nodes.

Example:

```json
{
  "source": "Node.js",
  "target": "V8",
  "relationship": "USES",
  "properties": {
    "source_document": "doc_101"
  }
}
```

### 3.3 Properties

Properties store additional information.

Node properties:

```json
{
  "name": "PostgreSQL",
  "category": "Database",
  "version": "17"
}
```

Edge properties:

```json
{
  "relationship": "DEPENDS_ON",
  "confidence": 0.96,
  "source": "architecture.md"
}
```

### 3.4 Knowledge graph triple

A fundamental knowledge representation is the subject-predicate-object triple.

```math
(subject,\ predicate,\ object)
```

Example:

```math
(Node.js,\ USES,\ V8)
```

Another example:

```math
(CodeCollabArena,\ USES,\ MongoDB)
```

A collection of triples forms a graph.

---

## 4. Graph Data Models

Knowledge graphs can use different data models.

### 4.1 Property graph

A property graph represents:

- Nodes with labels and properties.
- Relationships with types and properties.
- Directed connections.

Example:

```text
(:Person {name: "Alice"})
    -[:WORKS_AT {since: 2024}]->
(:Company {name: "OpenAI"})
```

Popular technologies:

- Neo4j.
- Memgraph.
- Amazon Neptune (supports multiple graph models).

### 4.2 RDF graph

RDF stands for Resource Description Framework.

It represents facts as subject-predicate-object triples.

Example:

```turtle
@prefix ex: <https://example.org/> .

ex:NodeJS ex:uses ex:V8 .
ex:V8 ex:associatedWith ex:Chromium .
```

RDF commonly uses:

- URIs to identify resources.
- Literals for values.
- Predicates for relationships.
- Named graphs for grouping statements.

### Property graph vs RDF

| Feature                 | Property graph                 | RDF graph                                  |
| ----------------------- | ------------------------------ | ------------------------------------------ |
| Main representation     | Nodes and relationships        | Subject-predicate-object triples           |
| Node properties         | Native properties              | Additional triples                         |
| Relationship properties | Native relationship properties | Reification or RDF-star approaches         |
| Query language          | Cypher, Gremlin, GQL           | SPARQL                                     |
| Common use              | Connected application data     | Semantic web and linked data               |
| Schema                  | Often flexible                 | Can use formal vocabularies and ontologies |

Neither model is universally superior. Choose according to interoperability, query requirements, data model, and ecosystem.

---

## 5. Graph RAG Architecture

A Graph RAG system has two major workflows:

1. Offline graph construction.
2. Online graph retrieval and generation.

### 5.1 Offline indexing workflow

```text
                 SOURCE DOCUMENTS
                        |
                        v
                  DOCUMENT LOADER
                        |
                        v
                 TEXT PROCESSING
                        |
                        v
                ENTITY EXTRACTION
                        |
                        v
              RELATIONSHIP EXTRACTION
                        |
                        v
                 ENTITY RESOLUTION
                        |
                        v
                  GRAPH BUILDING
                        |
                        v
                 GRAPH DATABASE
                        |
                        v
                GRAPH INDEXING
                        |
                        v
                 READY FOR QUERY
```

### 5.2 Online query workflow

```text
                    USER QUERY
                         |
                         v
                  QUERY UNDERSTANDING
                         |
                         v
                  ENTITY RECOGNITION
                         |
                         v
                   GRAPH RETRIEVAL
                         |
                         v
                  GRAPH TRAVERSAL
                         |
                         v
                  EVIDENCE SELECTION
                         |
                         v
                  CONTEXT ASSEMBLY
                         |
                         v
                    LLM GENERATION
                         |
                         v
                    FINAL ANSWER
```

### Important distinction

Graph construction happens primarily during indexing.

Graph retrieval happens when the user asks a question.

Separating these workflows improves efficiency and makes it possible to reuse an indexed graph across many queries.

---

## 6. Document Ingestion for Graph RAG

Graph construction starts with source documents.

Supported sources can include:

- PDF.
- DOCX.
- HTML.
- Markdown.
- CSV.
- Database records.
- API responses.
- Technical documentation.
- Research papers.
- Internal enterprise documents.

### Ingestion stages

| Stage                   | Responsibility               |
| ----------------------- | ---------------------------- |
| Loading                 | Read the original source     |
| Extraction              | Extract text and structure   |
| Cleaning                | Normalize content            |
| Chunking                | Create manageable passages   |
| Metadata extraction     | Identify source metadata     |
| Entity extraction       | Detect entities              |
| Relationship extraction | Detect connections           |
| Validation              | Validate extracted facts     |
| Storage                 | Persist graph and provenance |

### Example source document

```text
Node.js is a JavaScript runtime built on Google's V8 engine.
It uses an event-driven, non-blocking I/O model.
Express is a web framework commonly used with Node.js.
```

Potential entities:

```text
Node.js
JavaScript
V8
Google
Express
```

Potential relationships:

```text
Node.js --BUILT_ON--> V8
Node.js --USES--> JavaScript
Node.js --USES_MODEL--> Event-driven I/O
Express --USED_WITH--> Node.js
```

The extracted facts should retain source references so that the final system can trace answers back to original documents.

---

## 7. Entity Extraction

Entity extraction identifies meaningful objects and concepts in text.

It is also called Named Entity Recognition (NER) when the task focuses on named entity categories.

### Common entity types

| Type         | Example        |
| ------------ | -------------- |
| PERSON       | Alice          |
| ORGANIZATION | Google         |
| LOCATION     | Mumbai         |
| TECHNOLOGY   | Python         |
| DATABASE     | PostgreSQL     |
| FRAMEWORK    | React          |
| PRODUCT      | iPhone         |
| CONCEPT      | Vector Search  |
| EVENT        | Product Launch |

### Extraction approaches

**1. Rule-based extraction**

Uses patterns, dictionaries, and regular expressions.

Useful for:

- Known technical identifiers.
- Product codes.
- Error codes.
- Standardized labels.

**2. Machine-learning NER**

Uses trained models to identify entity spans and categories.

Useful for:

- General named entity recognition.
- Large-scale text processing.
- Consistent predefined categories.

**3. LLM-based extraction**

Uses an LLM to identify entities in context.

Useful for:

- Domain-specific entities.
- Complex technical documents.
- Custom entity schemas.

### LLM extraction prompt

```text
Extract entities from the supplied passage.

Return valid JSON with:
- entity_name
- entity_type
- description
- source_text

Rules:
- Only extract entities supported by the passage.
- Do not invent entities.
- Preserve technical product names.
- Avoid duplicate entities.
```

### Example output

```json
{
  "entities": [
    {
      "entity_name": "Node.js",
      "entity_type": "TECHNOLOGY",
      "description": "JavaScript runtime",
      "source_text": "Node.js is a JavaScript runtime"
    },
    {
      "entity_name": "V8",
      "entity_type": "ENGINE",
      "description": "JavaScript engine",
      "source_text": "built on Google's V8 engine"
    }
  ]
}
```

### Entity extraction challenges

- Ambiguous names.
- Acronyms.
- Multiple meanings.
- Misspellings.
- Entity aliases.
- Nested entities.
- Domain-specific terminology.

---

## 8. Relationship Extraction

Relationship extraction identifies how two or more entities are connected.

### Example

Text:

```text
React is maintained by Meta and is used to build
user interfaces with JavaScript.
```

Extracted entities:

```text
React
Meta
JavaScript
User Interface
```

Extracted relationships:

```text
React --MAINTAINED_BY--> Meta
React --USES--> JavaScript
React --USED_FOR--> User Interface
```

### Relationship schema

```json
{
  "source": "React",
  "relationship": "MAINTAINED_BY",
  "target": "Meta",
  "confidence": 0.98,
  "source_document": "doc_101"
}
```

### Relationship extraction methods

- Rule-based patterns.
- Dependency parsing.
- Relation classification models.
- LLM-based structured extraction.
- Domain-specific extraction models.

### Relationship direction

Direction matters.

These relationships are not interchangeable:

```text
Company --ACQUIRED--> Organization
Organization --ACQUIRED_BY--> Company
```

A graph schema should define the direction and semantics of each relation consistently.

### Relationship validation

Check:

- Source entity exists.
- Target entity exists.
- Relationship type is allowed.
- Direction is correct.
- Evidence supports the relationship.
- Confidence meets the configured threshold.

---

## 9. Entity Resolution and Deduplication

Entity resolution determines whether different names refer to the same real-world entity.

Example:

```text
Node.js
NodeJS
Node JS
node.js
```

These can refer to the same entity.

But:

```text
Apple
Apple Inc.
Apple fruit
```

Do not necessarily refer to the same entity.

### Resolution techniques

| Technique               | Description                      |
| ----------------------- | -------------------------------- |
| Exact matching          | Compare normalized names         |
| Alias matching          | Use known alternative names      |
| Fuzzy matching          | Compare approximate strings      |
| Embedding similarity    | Compare semantic representations |
| Contextual matching     | Use surrounding text             |
| Knowledge-base matching | Match external identifiers       |
| Human review            | Resolve ambiguous cases          |

### Normalization example

```python
import re
import unicodedata

def normalize_entity_name(name: str) -> str:
    value = unicodedata.normalize("NFKC", name)
    value = value.strip().casefold()
    value = re.sub(r"\s+", " ", value)

    return value
```

### Entity resolution pipeline

```text
Extracted Entities
        |
        v
   Normalization
        |
        v
   Exact Matching
        |
        v
   Alias Matching
        |
        v
   Similarity Matching
        |
        v
   Context Validation
        |
        v
   Canonical Entity
```

**Important:** Similarity alone should not merge entities. False merges can corrupt the graph and create incorrect answers. Ambiguous matches should remain separate until sufficient evidence is available.

---

## 10. Knowledge Graph Construction

After extraction and resolution, entities and relationships are inserted into the graph database.

### Graph schema example

```text
(:Person)
(:Organization)
(:Technology)
(:Database)
(:Project)
(:Document)

(:Person)-[:WORKS_ON]->(:Project)
(:Project)-[:USES]->(:Technology)
(:Technology)-[:USES_DATABASE]->(:Database)
(:Entity)-[:MENTIONED_IN]->(:Document)
```

### Construction steps

1. Define entity types.
2. Define relationship types.
3. Define property schemas.
4. Extract entities.
5. Resolve canonical entities.
6. Extract relationships.
7. Validate extracted facts.
8. Insert nodes.
9. Insert relationships.
10. Preserve source provenance.
11. Build indexes.
12. Run graph consistency checks.

### Example graph

```text
(Person: Himanshu)
       |
       | WORKS_ON
       v
(Project: CodeCollab Arena)
       |
       +-------- USES --------> (Technology: Node.js)
       |
       +-------- USES --------> (Database: MongoDB)
       |
       +-------- USES --------> (Technology: React)
```

### Provenance

Every relationship should ideally retain:

- Source document ID.
- Source chunk ID.
- Exact evidence or text span.
- Extraction timestamp.
- Extraction model/version.
- Confidence score.
- Validation status.

Without provenance, it becomes difficult to verify why a relationship exists.

---

## 11. Neo4j for Graph RAG

 is a graph database commonly used to store and query property graphs.

It uses Cypher as its declarative graph query language.

<AsyncImage query="Neo4j graph database nodes relationships visualization screenshot" aspectRatio="16:9" width="100%" />

### Install Neo4j Python driver

```bash
pip install neo4j
```

### Environment configuration

`.env.example`

```env
NEO4J_URI=neo4j://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=replace_with_secure_password
```

### Connect to Neo4j

```python
import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

driver = GraphDatabase.driver(
    os.environ["NEO4J_URI"],
    auth=(
        os.environ["NEO4J_USERNAME"],
        os.environ["NEO4J_PASSWORD"]
    )
)

driver.verify_connectivity()
```

### Create nodes

```python
def create_technology(tx, name, category):
    tx.run(
        """
        MERGE (t:Technology {name: $name})
        SET t.category = $category
        """,
        name=name,
        category=category
    )

with driver.session() as session:
    session.execute_write(
        create_technology,
        "Node.js",
        "Runtime"
    )
```

`MERGE` matches an existing pattern or creates it when it does not exist. For reliable entity identity, use stable IDs rather than relying only on display names.

### Create relationships

```python
def create_relationship(tx, source, target):
    tx.run(
        """
        MATCH (a:Technology {name: $source})
        MATCH (b:Technology {name: $target})
        MERGE (a)-[:USES]->(b)
        """,
        source=source,
        target=target
    )
```

### Query the graph

```cypher
MATCH (a:Technology)-[r:USES]->(b)
RETURN a.name, type(r), b.name
```

### Find connected technologies

```cypher
MATCH (start:Technology {name: $technology})
      -[:USES*1..3]->
      (related)
RETURN DISTINCT related.name
LIMIT 20
```

**Security:** Always parameterize user-controlled values. Do not concatenate raw user queries into Cypher statements. Restrict traversal depth and result size.

---

## 12. Graph Traversal

Graph traversal explores nodes and edges to discover connected information.

### Common traversal algorithms

| Algorithm                  | Purpose                          |
| -------------------------- | -------------------------------- |
| Breadth-First Search (BFS) | Explore nodes level by level     |
| Depth-First Search (DFS)   | Explore paths deeply             |
| Dijkstra                   | Find shortest weighted paths     |
| A*                         | Heuristic-guided path search     |
| PageRank                   | Estimate node importance         |
| Community detection        | Find clusters of connected nodes |

### BFS

BFS explores neighboring nodes before moving to the next level.

Example:

```text
       A
      / \
     B   C
    / \   \
   D   E   F
```

BFS traversal:

```text
A -> B -> C -> D -> E -> F
```

Python implementation:

```python
from collections import deque

def bfs(graph: dict, start: str):
    visited = {start}
    queue = deque([start])
    result = []

    while queue:
        node = queue.popleft()
        result.append(node)

        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return result
```

### DFS

DFS explores a path as far as possible before backtracking.

```python
def dfs(graph: dict, start: str):
    visited = set()
    result = []

    def visit(node):
        if node in visited:
            return

        visited.add(node)
        result.append(node)

        for neighbor in graph.get(node, []):
            visit(neighbor)

    visit(start)
    return result
```

### Complexity

For a graph with $`V`$ vertices and $`E`$ edges:

| Algorithm                 | Time complexity                      |
| ------------------------- | ------------------------------------ |
| BFS                       | $`O(V+E)`$                           |
| DFS                       | $`O(V+E)`$                           |
| Dijkstra with binary heap | $`O((V+E)\log V)`$                   |
| A*                        | Depends on graph and heuristic       |
| PageRank                  | Depends on iterations and graph size |

Graph traversal in RAG usually requires additional constraints, including maximum depth, permitted relation types, and maximum returned nodes.

---

## 13. Graph Retrieval Strategies

### 13.1 Entity-based retrieval

Extract entities from the query and find corresponding graph nodes.

Example:

```text
Query:
Which database is used by CodeCollab Arena?

Entity:
CodeCollab Arena
```

Graph retrieval starts from the project node.

### 13.2 Relationship-based retrieval

Retrieve facts based on a relationship type.

Example:

```cypher
MATCH (p:Project)-[:USES]->(t:Technology)
WHERE p.name = $project
RETURN t.name
```

### 13.3 Path-based retrieval

Find a path connecting two entities.

Example:

```text
Person
  |
  v
Project
  |
  v
Technology
  |
  v
Database
```

The path provides a relationship chain that can help answer multi-hop questions.

### 13.4 Neighborhood retrieval

Retrieve nearby nodes around an entity.

A neighborhood may include:

- Directly connected nodes.
- Relationship types.
- Node properties.
- Supporting source documents.

### 13.5 Community-based retrieval

Retrieve a group of related entities using graph community detection.

Useful for:

- Large enterprise knowledge graphs.
- Topic-level summaries.
- Research analysis.
- Organization-wide knowledge exploration.

---

## 14. Local Search vs Global Search in Graph RAG

GraphRAG systems may answer questions at different levels.

### Local search

Focuses on specific entities and their nearby relationships.

Example:

```text
How does Redis connect to the caching architecture?
```

Typical evidence:

- Redis entity.
- Caching relationships.
- Related services.
- Supporting documents.

### Global search

Focuses on broad questions about an entire dataset.

Example:

```text
What are the major themes across all company documents?
```

Global search may use community detection and precomputed community summaries.

### Comparison

| Feature             | Local search                 | Global search             |
| ------------------- | ---------------------------- | ------------------------- |
| Scope               | Entity neighborhood          | Broad graph or corpus     |
| Query type          | Specific                     | Broad and thematic        |
| Retrieval           | Nodes, edges, paths          | Communities and summaries |
| Context             | Local evidence               | Aggregated evidence       |
| Typical application | Technical question answering | Dataset-level analysis    |

The terms local and global search are particularly associated with Microsoft's GraphRAG approach. They should not be confused with generic BFS or DFS traversal.

---

## 15. Community Detection

Community detection identifies groups of nodes that are more densely connected to one another than to the rest of the graph.

### Example

```text
       Backend Community
     ---------------------
     Node.js -- Express
        |        |
     MongoDB   Redis


       Frontend Community
     ---------------------
       React -- Vite
          |
        Tailwind
```

The graph can contain multiple communities representing different domains.

### Common algorithms

| Algorithm         | Description                                               |
| ----------------- | --------------------------------------------------------- |
| Louvain           | Modularity-based community detection                      |
| Leiden            | Improved community detection with connectivity guarantees |
| Label Propagation | Propagates community labels through graph connections     |
| Infomap           | Uses information flow to identify communities             |

### Modularity

A common measure for evaluating graph community structure is modularity.

```math
Q = \frac{1}{2m}
\sum_{ij}
\left[
A_{ij} -
\frac{k_i k_j}{2m}
\right]
\delta(c_i,c_j)
```

Where:

- $`A_{ij}`$: adjacency matrix value.
- $`k_i,k_j`$: node degrees.
- $`m`$: number of edges.
- $`c_i,c_j`$: community assignments.
- $`\delta`$: equals 1 when nodes belong to the same community.

Higher modularity can indicate stronger community structure, although it is not a universal measure of community quality.

### Community summaries

A GraphRAG indexing pipeline can:

1. Detect communities.
2. Extract important entities and relationships.
3. Generate a summary for each community.
4. Store summaries with source references.
5. Retrieve relevant summaries for broad questions.

---

## 16. Microsoft GraphRAG Approach

<Entity value="Microsoft GraphRAG" category="software" disambig="Open-source graph-based retrieval-augmented generation project"/> is an approach for using knowledge graphs and community summaries to support retrieval across large collections of text.

<AsyncImage query="Microsoft GraphRAG architecture entity relationship graph community summaries diagram" aspectRatio="16:9" width="100%"/>

### High-level indexing workflow

```text
                DOCUMENT CORPUS
                       |
                       v
                 TEXT CHUNKING
                       |
                       v
              ENTITY EXTRACTION
                       |
                       v
            RELATIONSHIP EXTRACTION
                       |
                       v
                 GRAPH CREATION
                       |
                       v
               COMMUNITY DETECTION
                       |
                       v
                COMMUNITY SUMMARIES
                       |
                       v
                  GRAPH INDEX
```

### High-level query workflow

```text
                  USER QUERY
                       |
                       v
                  QUERY ANALYSIS
                       |
             +---------+---------+
             |                   |
             v                   v
         LOCAL SEARCH        GLOBAL SEARCH
             |                   |
             v                   v
       ENTITY CONTEXT      COMMUNITY REPORTS
             |                   |
             +---------+---------+
                       |
                       v
                  CONTEXT MERGE
                       |
                       v
                   LLM ANSWER
```

### Local search

Local search combines entity-centered graph retrieval with relevant source text.

It is appropriate for specific questions about entities and their relationships.

### Global search

Global search uses community reports and broader summaries to answer dataset-level questions.

It is appropriate for questions such as:

- What are the main themes in this corpus?
- What major relationships appear across the dataset?
- What recurring patterns exist across many documents?

### Important trade-off

Graph construction can be computationally expensive because entity and relationship extraction may require LLM calls.

GraphRAG is therefore especially useful when relationship-based or global reasoning justifies the indexing cost.

---

## 17. Graph RAG vs Vector RAG

| Feature                    | Vector RAG                    | Graph RAG                                |
| -------------------------- | ----------------------------- | ---------------------------------------- |
| Primary representation     | Embeddings                    | Nodes and edges                          |
| Retrieval                  | Vector similarity             | Graph traversal and graph queries        |
| Relationships              | Mostly implicit               | Explicit                                 |
| Semantic search            | Strong                        | Depends on additional retrieval support  |
| Multi-hop relationships    | Requires additional retrieval | Naturally represented in graph paths     |
| Global analysis            | Usually requires aggregation  | Can use graph communities                |
| Exact entity relationships | Depends on retrieved text     | Explicitly queryable                     |
| Indexing complexity        | Usually lower                 | Usually higher                           |
| Storage                    | Vector index and documents    | Graph, source data, and possibly vectors |
| Main limitation            | May miss relational structure | Extraction and graph maintenance cost    |

### Important point

Graph RAG does not necessarily replace vector search.

A hybrid GraphRAG system can use:

- Vector retrieval for semantic matching.
- Graph retrieval for relationships.
- Keyword search for exact terminology.
- Reranking for evidence selection.

---

## 18. Hybrid Graph + Vector RAG

A hybrid architecture combines vector search and graph retrieval.

```text
                     USER QUERY
                          |
                          v
                   QUERY ANALYSIS
                          |
             +------------+------------+
             |                         |
             v                         v
        VECTOR SEARCH              GRAPH SEARCH
             |                         |
             v                         v
       TEXT CHUNKS              NODES AND EDGES
             |                         |
             +------------+------------+
                          |
                          v
                    RESULT FUSION
                          |
                          v
                       RERANK
                          |
                          v
                   CONTEXT BUILDER
                          |
                          v
                         LLM
                          |
                          v
                        ANSWER
```

### Example

Question:

```text
How does the authentication service connect to
the API gateway, and which database stores users?
```

Vector retrieval may find:

- Authentication documentation.
- API gateway documentation.
- User storage documentation.

Graph retrieval may find:

```text
Auth Service
    |
    | EXPOSES
    v
Auth API
    |
    | CALLED_BY
    v
API Gateway

Auth Service
    |
    | USES
    v
MongoDB
```

The combined evidence helps answer both the architecture and storage parts of the question.

### When to use hybrid Graph + Vector RAG

- Enterprise knowledge bases.
- Software architecture documentation.
- Research repositories.
- Supply-chain relationship analysis.
- Customer and product knowledge systems.
- Complex multi-hop questions.

---

## 19. Implementing a Basic Graph RAG Project

This section creates a small Neo4j-backed Graph RAG prototype.

### Project structure

```text
graph-rag/
│
├── app/
│   ├── main.py
│   ├── config.py
│   │
│   ├── ingestion/
│   │   ├── loader.py
│   │   └── extractor.py
│   │
│   ├── graph/
│   │   ├── database.py
│   │   ├── builder.py
│   │   └── retriever.py
│   │
│   ├── generation/
│   │   ├── context.py
│   │   └── answer.py
│   │
│   └── evaluation/
│       └── metrics.py
│
├── data/
├── tests/
├── .env.example
└── requirements.txt
```

### Install dependencies

```bash
pip install neo4j openai python-dotenv pydantic
```

### Step 1: Define extracted facts

```python
from pydantic import BaseModel
from typing import Literal

class Entity(BaseModel):
    id: str
    name: str
    entity_type: Literal[
        "PERSON",
        "PROJECT",
        "TECHNOLOGY",
        "DATABASE",
        "ORGANIZATION"
    ]

class Relationship(BaseModel):
    source_id: str
    target_id: str
    relation: str
    evidence: str
    confidence: float
```

### Step 2: Define sample knowledge

```python
entities = [
    Entity(
        id="person_1",
        name="Himanshu",
        entity_type="PERSON"
    ),
    Entity(
        id="project_1",
        name="CodeCollab Arena",
        entity_type="PROJECT"
    ),
    Entity(
        id="tech_1",
        name="Node.js",
        entity_type="TECHNOLOGY"
    ),
    Entity(
        id="db_1",
        name="MongoDB",
        entity_type="DATABASE"
    )
]

relationships = [
    Relationship(
        source_id="person_1",
        target_id="project_1",
        relation="WORKS_ON",
        evidence="Himanshu works on CodeCollab Arena.",
        confidence=0.99
    ),
    Relationship(
        source_id="project_1",
        target_id="tech_1",
        relation="USES",
        evidence="CodeCollab Arena uses Node.js.",
        confidence=0.99
    ),
    Relationship(
        source_id="project_1",
        target_id="db_1",
        relation="USES",
        evidence="CodeCollab Arena uses MongoDB.",
        confidence=0.99
    )
]
```

These are demonstration facts, not verified project documentation. In a real ingestion pipeline, populate them from extracted source evidence.

### Step 3: Insert nodes

```python
def insert_entity(tx, entity: Entity):
    tx.run(
        """
        MERGE (n:Entity {id: $id})
        SET n.name = $name,
            n.entity_type = $entity_type
        """,
        id=entity.id,
        name=entity.name,
        entity_type=entity.entity_type
    )
```

### Step 4: Insert relationships safely

Relationship types in Cypher are query structure, not ordinary parameter values. Validate them against an allowlist before constructing the query.

```python
ALLOWED_RELATIONS = {
    "WORKS_ON",
    "USES",
    "DEPENDS_ON"
}

def insert_relationship(tx, relationship: Relationship):
    if relationship.relation not in ALLOWED_RELATIONS:
        raise ValueError("Unsupported relationship type")

    query = f"""
        MATCH (a:Entity {{id: $source_id}})
        MATCH (b:Entity {{id: $target_id}})
        MERGE (a)-[r:{relationship.relation}]->(b)
        SET r.evidence = $evidence,
            r.confidence = $confidence
    """

    tx.run(
        query,
        source_id=relationship.source_id,
        target_id=relationship.target_id,
        evidence=relationship.evidence,
        confidence=relationship.confidence
    )
```

### Step 5: Store entities and relationships

```python
def build_graph(driver, entities, relationships):
    with driver.session() as session:
        for entity in entities:
            session.execute_write(insert_entity, entity)

        for relationship in relationships:
            session.execute_write(
                insert_relationship,
                relationship
            )
```

For large datasets, use batched writes rather than one transaction per individual record.

### Step 6: Retrieve connected information

```python
def retrieve_project_technologies(driver, project_name):
    query = """
    MATCH (p:Entity {
        name: $project_name,
        entity_type: 'PROJECT'
    })-[:USES]->(technology:Entity)
    RETURN technology.name AS technology
    LIMIT 20
    """

    with driver.session() as session:
        result = session.run(
            query,
            project_name=project_name
        )

        return [
            record["technology"]
            for record in result
        ]
```

### Step 7: Build context

```python
def build_graph_context(
    question: str,
    technologies: list[str]
):
    evidence = "\n".join(
        f"- {technology}"
        for technology in technologies
    )

    return f"""
Question:
{question}

Retrieved graph evidence:
{evidence}

Answer only using the retrieved evidence.
If the evidence is insufficient, state that clearly.
"""
```

### Step 8: Generate an answer

```python
from openai import OpenAI

client = OpenAI()

def generate_answer(context: str):
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": """
                Answer using the supplied graph evidence.
                Do not invent relationships.
                State when evidence is insufficient.
                """
            },
            {
                "role": "user",
                "content": context
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content
```

### Important production improvements

The prototype demonstrates the core concept, but a production system also needs:

- LLM-based or model-based extraction.
- Source document and chunk storage.
- Entity resolution.
- Provenance on every fact.
- Schema validation.
- Query entity linking.
- Permission-aware graph traversal.
- Retrieval limits.
- Citation generation.
- Evaluation and monitoring.

---

## 20. Graph RAG Evaluation

Graph RAG should be evaluated at both the graph-construction and answer-generation stages.

### 20.1 Graph construction evaluation

| Metric                     | Purpose                                        |
| -------------------------- | ---------------------------------------------- |
| Entity precision           | How many extracted entities are correct?       |
| Entity recall              | How many actual entities were found?           |
| Relation precision         | How many extracted relationships are correct?  |
| Relation recall            | How many actual relationships were found?      |
| Entity resolution accuracy | How accurately were duplicate entities merged? |
| Provenance coverage        | How many facts have traceable evidence?        |
| Graph consistency          | How many facts satisfy schema constraints?     |

### 20.2 Retrieval evaluation

- Recall@K.
- Precision@K.
- MRR.
- NDCG@K.
- Relevant path retrieval rate.
- Entity-linking accuracy.
- Multi-hop retrieval accuracy.

### 20.3 Generation evaluation

- Faithfulness.
- Answer relevance.
- Completeness.
- Citation correctness.
- Relationship accuracy.
- Unsupported-claim rate.

### 20.4 Operational evaluation

- Graph query latency.
- Traversal depth.
- Number of nodes visited.
- Number of relationships returned.
- Graph storage size.
- Indexing cost.
- LLM extraction cost.
- Query cost.

---

## 21. Graph RAG Optimization

### Indexing optimization

- Process documents in batches.
- Deduplicate entities before insertion.
- Use stable entity identifiers.
- Batch graph writes.
- Cache extraction results.
- Track document versions.
- Reprocess only changed documents when possible.

### Retrieval optimization

- Create indexes for frequently queried entity properties.
- Restrict traversal depth.
- Restrict relationship types.
- Apply authorization filters early.
- Limit result counts.
- Use semantic search to locate starting entities.
- Avoid traversing the entire graph for local questions.

### Generation optimization

- Limit the evidence passed to the LLM.
- Preserve source references.
- Deduplicate graph paths.
- Include relationship labels.
- Separate direct facts from inferred conclusions.
- Use structured output for citation mapping.

### Cost optimization

- Use smaller extraction models where quality permits.
- Avoid extracting the same unchanged document repeatedly.
- Cache reusable community summaries.
- Use incremental graph updates.
- Run expensive graph analytics offline.

---

## 22. Graph RAG Challenges and Failure Modes

| Failure                  | Cause                             | Mitigation                               |
| ------------------------ | --------------------------------- | ---------------------------------------- |
| Incorrect entity         | Extraction error                  | Validate against source                  |
| False entity merge       | Over-aggressive resolution        | Require stronger matching evidence       |
| Wrong relationship       | Incorrect direction or predicate  | Use schema validation                    |
| Missing relationship     | Extraction recall problem         | Improve extraction and test recall       |
| Graph explosion          | Too many weak entities and edges  | Apply type constraints and thresholds    |
| Stale graph              | Source changes not propagated     | Implement versioned incremental updates  |
| Incorrect path           | Unrelated intermediate nodes      | Apply relation constraints               |
| Unsupported answer       | LLM overinterprets graph evidence | Ground generation in evidence            |
| Slow traversal           | Unbounded graph expansion         | Restrict depth and result size           |
| Permission leakage       | Missing access filters            | Enforce authorization during traversal   |
| Poor community summaries | Low-quality graph structure       | Evaluate communities and source coverage |

### Important distinction: factual relationship vs inference

Suppose the graph contains:

```text
Node.js --USES--> V8
V8 --ASSOCIATED_WITH--> Chromium
```

It does not automatically prove every possible relationship between Node.js and Chromium.

The LLM must not invent a direct relationship merely because a path exists. It should explain the actual path and distinguish explicit facts from conclusions.

---

## 23. Graph RAG Security

Graph data can expose relationships that are sensitive even when individual node properties appear harmless.

### Security controls

**1. Entity-level access control**

Users should only retrieve entities they are authorized to access.

**2. Relationship-level access control**

Some relationships may reveal confidential associations.

**3. Tenant isolation**

Prevent graph traversal from crossing tenant boundaries.

**4. Query safety**

Use parameterized Cypher and allowlisted query structures.

**5. Prompt injection defense**

Treat extracted document text and graph properties as untrusted evidence.

**6. Provenance**

Preserve original source references and access restrictions.

**7. Graph poisoning defense**

Validate extracted facts before indexing. Untrusted documents must not automatically create privileged or authoritative relationships.

---

## 24. Graph RAG vs Knowledge Graph vs Graph Database

These terms are related but not interchangeable.

| Term                 | Meaning                                                                                         |
| -------------------- | ----------------------------------------------------------------------------------------------- |
| Knowledge Graph      | Structured representation of entities and relationships                                         |
| Graph Database       | Database designed to store and query graph structures                                           |
| Graph RAG            | RAG architecture that uses graph-based knowledge retrieval                                      |
| Graph Analytics      | Algorithms for analyzing graph structure                                                        |
| Graph Neural Network | Neural architecture that operates on graph-structured data                                      |
| GraphRAG             | Often used to refer to Microsoft's GraphRAG project, or more broadly to graph-based RAG systems |

A graph database stores graph data. A knowledge graph models knowledge. Graph RAG uses graph information to retrieve evidence for LLM generation.

---

## 25. Graph RAG Interview Questions and Answers

### Q1. What is Graph RAG?

Graph RAG combines LLM generation with graph-based knowledge representation and retrieval to answer questions involving entities and their relationships.

### Q2. What are the main components of a knowledge graph?

Nodes, edges, and properties.

### Q3. What is a knowledge triple?

A subject-predicate-object representation of a fact.

Example:

```text
(Node.js, USES, V8)
```

### Q4. What is entity extraction?

Identifying meaningful entities from text, such as people, technologies, products, and organizations.

### Q5. What is relationship extraction?

Identifying semantic connections between entities.

### Q6. What is entity resolution?

Determining whether multiple mentions refer to the same underlying entity.

### Q7. What is graph traversal?

Exploring connected nodes and relationships to retrieve relevant information.

### Q8. Explain BFS and DFS.

BFS explores level by level using a queue. DFS explores deeply using recursion or a stack.

### Q9. What is multi-hop retrieval?

Retrieving evidence through multiple connected entities or relationships to answer questions requiring several reasoning steps.

### Q10. What is community detection?

Identifying groups of densely connected nodes within a graph.

### Q11. What is the difference between local and global GraphRAG search?

Local search focuses on specific entities and neighborhoods. Global search uses broad graph structure and community-level summaries.

### Q12. What is Microsoft GraphRAG?

An approach that constructs knowledge graphs and community summaries from text collections to support local and global question answering.

### Q13. Graph RAG vs Vector RAG?

Vector RAG retrieves semantically similar text. Graph RAG retrieves structured entities and relationships. Hybrid systems combine both.

### Q14. Why is entity resolution important?

Without it, the graph may contain multiple nodes representing the same entity, fragmenting relationships and reducing retrieval accuracy.

### Q15. Why is provenance necessary?

It allows retrieved graph facts to be traced back to their original documents and verified.

### Q16. What is the biggest challenge in Graph RAG?

Accurately extracting, resolving, maintaining, and retrieving entities and relationships at scale.

### Q17. Can Graph RAG answer broad questions?

Yes. Community detection and community summaries can support corpus-level and thematic questions.

### Q18. How can Graph RAG reduce hallucinations?

It can provide explicit, source-linked relationships as evidence. However, it does not eliminate hallucinations; generation must still be grounded and validated.

### Q19. Why combine graph and vector retrieval?

Vector search provides semantic matching, while graph retrieval provides explicit relational context.

### Q20. When should Graph RAG be avoided?

When the dataset is small, relationships are not important, simple semantic retrieval is sufficient, or graph construction cost cannot be justified.

---

## 26. Practical Assignments

### Level 1 — Graph fundamentals

- [ ] Create a graph with 10 entities.
- [ ] Create at least 15 relationships.
- [ ] Understand directed and undirected edges.
- [ ] Implement BFS.
- [ ] Implement DFS.
- [ ] Write basic Cypher queries.

### Level 2 — Knowledge graph construction

- [ ] Extract entities from Markdown files.
- [ ] Extract relationships.
- [ ] Build a predefined ontology.
- [ ] Implement entity normalization.
- [ ] Implement entity resolution.
- [ ] Store source provenance.
- [ ] Insert the graph into Neo4j.

### Level 3 — Graph retrieval

- [ ] Implement entity-based retrieval.
- [ ] Implement relationship-based retrieval.
- [ ] Implement neighborhood retrieval.
- [ ] Implement path retrieval.
- [ ] Implement multi-hop retrieval.
- [ ] Add query entity linking.
- [ ] Build a graph-grounded answer generator.

### Level 4 — Advanced GraphRAG

- [ ] Implement hybrid vector and graph retrieval.
- [ ] Experiment with community detection.
- [ ] Generate community summaries.
- [ ] Implement local search.
- [ ] Implement global search.
- [ ] Add graph provenance and citations.
- [ ] Evaluate graph extraction quality.
- [ ] Benchmark retrieval latency and cost.

---

## 27. Chapter Completion Checklist

- [ ] Understand knowledge graph fundamentals.
- [ ] Understand nodes, edges, and properties.
- [ ] Understand property graphs and RDF.
- [ ] Understand Graph RAG architecture.
- [ ] Understand entity extraction.
- [ ] Understand relationship extraction.
- [ ] Understand entity resolution.
- [ ] Build a graph from documents.
- [ ] Understand Neo4j and Cypher.
- [ ] Implement graph traversal.
- [ ] Understand local and global retrieval.
- [ ] Understand community detection.
- [ ] Understand Microsoft GraphRAG.
- [ ] Implement hybrid graph and vector retrieval.
- [ ] Evaluate graph construction.
- [ ] Evaluate graph retrieval.
- [ ] Apply graph security controls.
- [ ] Understand Graph RAG failure modes.

---

## 28. References and Further Reading

1. [Microsoft GraphRAG — GitHub](https://github.com/microsoft/graphrag)
2. [Microsoft GraphRAG Documentation](https://microsoft.github.io/graphrag/)
3. [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)
4. [Neo4j Documentation](https://neo4j.com/docs/)
5. [Cypher Query Language](https://neo4j.com/docs/cypher-manual/current/)
6. [Neo4j Graph Data Science](https://neo4j.com/docs/graph-data-science/current/)
7. [RDF 1.1 Concepts](https://www.w3.org/TR/rdf11-concepts/)
8. [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/)
9. [NetworkX Documentation](https://networkx.org/documentation/stable/)
10. [GraphRAG Survey](https://arxiv.org/abs/2408.08921)

---

## 29. Final Summary

Graph RAG extends RAG by representing knowledge as connected entities and relationships.

Its key concepts are:

- **Knowledge graph:** Stores entities and their relationships.
- **Entity extraction:** Identifies important objects in documents.
- **Relationship extraction:** Identifies connections between objects.
- **Entity resolution:** Merges references to the same real-world entity when justified.
- **Graph traversal:** Retrieves connected evidence.
- **Community detection:** Identifies groups of related entities.
- **Local search:** Answers entity-focused questions.
- **Global search:** Answers broad corpus-level questions.
- **Hybrid Graph + Vector RAG:** Combines semantic and relational retrieval.

The central engineering principle is to use graph retrieval when relationships provide meaningful evidence that ordinary chunk similarity cannot reliably capture.
