

# 01. RAG Fundamentals (Retrieval-Augmented Generation)

## 1. Introduction to RAG

### 1.1 What is RAG?

Retrieval-Augmented Generation (RAG) is an AI architecture that combines information retrieval systems with Large Language Models (LLMs).

Instead of depending exclusively on the knowledge learned during model training, RAG retrieves relevant information from an external knowledge source and provides that information to the LLM as contextual input.

The LLM then generates an answer using the retrieved information.

**Definition:**

RAG = Information Retrieval + Context Augmentation + Language Generation.

### 1.2 Why was RAG introduced?

Traditional LLMs have several limitations:

1. Knowledge cutoff: Their training knowledge may not contain recent information.
2. Hallucination: They can generate plausible but incorrect information.
3. Private knowledge limitation: They cannot automatically access an organization's private documents.
4. Knowledge updating: Updating model knowledge through retraining can be expensive.
5. Source traceability: They do not inherently provide verifiable references for every answer.
6. Domain-specific limitations: They may lack specialized company or technical knowledge.

RAG addresses these limitations by retrieving relevant external evidence at inference time.

### 1.3 Traditional LLM vs RAG

| Feature              | Traditional LLM                          | RAG                                    |
| -------------------- | ---------------------------------------- | -------------------------------------- |
| Knowledge            | Primarily learned during training        | Training knowledge + retrieved context |
| External documents   | Not automatically accessible             | Retrieved from connected sources       |
| Updating information | Usually requires model or system changes | Update the knowledge index             |
| Private knowledge    | Requires additional integration          | Can retrieve authorized private data   |
| Citations            | Not inherent                             | Can provide source references          |
| Hallucination        | Possible                                 | Can be reduced, not eliminated         |
| Architecture         | Model-centric                            | Retrieval + model pipeline             |

---

## 2. Core RAG Architecture

RAG consists of two major pipelines:

1. Indexing Pipeline (Offline)
2. Retrieval and Generation Pipeline (Online)

### 2.1 Indexing Pipeline

The indexing pipeline prepares documents for retrieval.

Steps:

1. Document collection
2. Document loading
3. Text extraction
4. Text cleaning
5. Document splitting
6. Chunk creation
7. Embedding generation
8. Vector storage
9. Index creation

Example:

PDF → Extract Text → Clean Text → Chunking → Embeddings → Vector Database.

### 2.2 Retrieval and Generation Pipeline

Steps:

1. User submits a question.
2. Query preprocessing takes place.
3. Query embedding is generated.
4. Vector search retrieves relevant chunks.
5. Optional reranking improves the ordering.
6. Retrieved context is added to the prompt.
7. LLM generates an answer.
8. Answer and source references are returned.

### 2.3 Architecture Diagram

```mermaid
flowchart TB
    subgraph OFFLINE["OFFLINE INDEXING PIPELINE"]
        A["Documents: PDF / DOCX / TXT / HTML"]
        B["Document Loaders"]
        C["Text Extraction and Cleaning"]
        D["Chunking"]
        E["Embedding Model"]
        F[("Vector Database")]
        A --> B --> C --> D --> E --> F
    end

    subgraph ONLINE["ONLINE QUERY PIPELINE"]
        U["User Query"]
        Q["Query Processing"]
        QE["Query Embedding"]
        R["Vector Retrieval"]
        RR["Optional Reranking"]
        CTX["Context Construction"]
        LLM["Large Language Model"]
        ANS["Grounded Answer + Citations"]
        U --> Q --> QE --> R --> RR --> CTX --> LLM --> ANS
    end

    F --> R
```

---

## 3. Important Components of RAG

### 3.1 Document Loader

A document loader extracts information from different file formats.

Supported formats include:

- PDF
- DOCX
- TXT
- Markdown
- HTML
- CSV
- JSON
- PPTX

Common tools:

- LangChain Document Loaders
- LlamaIndex Readers
- Unstructured
- PyMuPDF
- Python-docx

Example:

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("document.pdf")
documents = loader.load()

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

### 3.2 Document Processing

Document processing prepares extracted information for indexing.

Operations:

- Text normalization
- Unicode normalization
- Whitespace cleanup
- Header and footer removal
- Duplicate detection
- Metadata extraction
- Table preservation
- OCR for scanned documents

Important: Processing must preserve meaningful structure. Removing headings, identifiers, or table relationships can damage retrieval quality.

### 3.3 Chunking

Chunking divides a large document into smaller retrievable sections.

Example:

Original document:

```text
RAG is an AI architecture.
It combines retrieval and generation.
It provides external knowledge to LLMs.
```

Possible chunks:

```text
Chunk 1:
RAG is an AI architecture.

Chunk 2:
It combines retrieval and generation.

Chunk 3:
It provides external knowledge to LLMs.
```

Common strategies:

1. Fixed-size chunking
2. Recursive character chunking
3. Sentence-based chunking
4. Semantic chunking
5. Structure-aware chunking
6. Parent-child chunking

Important parameters:

- Chunk size
- Chunk overlap
- Token limit
- Document structure
- Metadata preservation

Chunk size must be evaluated against retrieval quality rather than selected using a universal rule.

### 3.4 Embeddings

Embeddings convert text into numerical vectors.

Example:

```text
Input:
"What is Retrieval-Augmented Generation?"

Output:
[0.124, -0.321, 0.541, 0.087, ...]
```

Mathematically:

```math
f_\theta(x) = \mathbf{v} \in \mathbb{R}^{d}
```

Where:

- $`x`$ = input text
- $`f_\theta`$ = embedding model
- $`\mathbf{v}`$ = resulting vector
- $`d`$ = embedding dimension

Embedding models capture semantic representations that allow related queries and documents to be matched.

Common models:

- OpenAI embedding models
- BGE
- E5
- Sentence Transformers
- Cohere Embed
- Jina Embeddings

### 3.5 Vector Database

A vector database stores embeddings and supports similarity search.

Examples:

- Qdrant
- Pinecone
- Weaviate
- Chroma
- Milvus
- PostgreSQL with pgvector

Typical stored information:

```json
{
  "id": "chunk-001",
  "text": "RAG combines retrieval and generation.",
  "embedding": [0.124, -0.321, 0.541],
  "metadata": {
    "document": "rag-guide.pdf",
    "page": 3,
    "chunk_index": 1
  }
}
```

The vector above is illustrative.

### 3.6 Retriever

A retriever finds relevant documents or chunks for a given query.

Common methods:

- Dense vector retrieval
- Sparse retrieval
- BM25
- Hybrid retrieval
- Metadata-filtered retrieval
- Multi-query retrieval

### 3.7 Reranker

A reranker reorders retrieved candidates based on their relevance to the query.

Initial retrieval prioritizes efficient candidate discovery. Reranking uses a more expensive relevance model to improve ordering.

Common approaches:

- Cross-encoder reranking
- Cohere Rerank
- BGE Reranker
- Jina Reranker

### 3.8 LLM Generator

The LLM receives:

- User query
- Retrieved context
- System instructions
- Output requirements

It generates a response based on the supplied evidence.

Examples:

- GPT models
- Claude
- Gemini
- Llama
- Mistral

---

## 4. Mathematical Fundamentals

### 4.1 Vector Representation

A document embedding is represented as:

```math
D_i = [d_1,d_2,\ldots,d_n]
```

A query embedding is represented as:

```math
Q = [q_1,q_2,\ldots,q_n]
```

Both vectors must belong to compatible embedding spaces.

### 4.2 Cosine Similarity

Cosine similarity measures the angle between two vectors.

```math
\mathrm{cosine}(Q,D)=
\frac{Q\cdot D}{\|Q\|\|D\|}
```

Where:

- $`Q`$ = query vector
- $`D`$ = document vector
- $`Q \cdot D`$ = dot product
- $`\|Q\|`$ = query vector magnitude
- $`\|D\|`$ = document vector magnitude

Interpretation:

- 1: Same direction
- 0: Orthogonal vectors
- -1: Opposite direction

These are geometric interpretations, not universal semantic confidence levels.

### 4.3 Dot Product

```math
Q\cdot D = \sum_{i=1}^{n}q_i d_i
```

For normalized vectors, dot-product ranking and cosine-similarity ranking are equivalent.

### 4.4 Euclidean Distance

```math
d(Q,D)=\sqrt{\sum_{i=1}^{n}(q_i-d_i)^2}
```

Smaller distance indicates closer vectors.

### 4.5 Retrieval Objective

Given a query $`Q`$, retrieve the top-k documents:

```math
R(Q)=TopK(D,\mathrm{Similarity}(Q,D))
```

The retrieval stage should prioritize relevant evidence while respecting latency and context constraints.

### 4.6 RAG Generation Probability

A simplified RAG formulation is:

```math
P(y\mid x)=
\sum_{z\in R(x)}
P_\eta(z\mid x)P_\theta(y\mid x,z)
```

Where:

- $`x`$ = input query
- $`z`$ = retrieved document
- $`P_\eta`$ = retrieval probability
- $`P_\theta`$ = generation probability
- $`y`$ = generated output

This formulation is associated with the original RAG research architecture. Many practical RAG applications instead use a top-k retrieval-and-prompting workflow.

---

## 5. Types of RAG

### 5.1 Naive RAG

Basic pipeline:

```text
Documents
   ↓
Chunking
   ↓
Embeddings
   ↓
Vector Database
   ↓
Query Retrieval
   ↓
LLM
   ↓
Answer
```

Characteristics:

- Simple architecture
- Dense retrieval
- Fixed pipeline
- Easy to implement

Limitations:

- Retrieval noise
- Chunk-boundary problems
- Weak handling of complex queries

### 5.2 Advanced RAG

Adds improvements before and after retrieval.

Examples:

- Query rewriting
- Semantic chunking
- Hybrid search
- Reranking
- Contextual compression
- Parent-child retrieval

### 5.3 Modular RAG

Uses interchangeable modules for retrieval, routing, ranking, and generation.

### 5.4 Graph RAG

Uses knowledge graphs and entity relationships alongside textual retrieval.

### 5.5 Agentic RAG

Uses an agent or controller to select retrieval tools, iterate, and decide whether sufficient evidence has been found.

### 5.6 Corrective RAG

Evaluates retrieved evidence and attempts corrective retrieval when the initial results are insufficient.

### 5.7 Self-RAG

A research approach that uses learned reflection signals to determine retrieval needs and critique evidence and generation.

### 5.8 Adaptive RAG

Selects a retrieval strategy according to query complexity or other system signals.

### 5.9 Multimodal RAG

Works with multiple modalities:

- Text
- Images
- Audio
- Video
- Tables
- Diagrams

---

## 6. RAG vs Fine-Tuning

| Parameter           | RAG                                             | Fine-Tuning                              |
| ------------------- | ----------------------------------------------- | ---------------------------------------- |
| Purpose             | External knowledge retrieval                    | Model behavior adaptation                |
| Training            | No model retraining required for corpus updates | Training process required                |
| Dynamic information | Strong fit                                      | Less convenient                          |
| Private documents   | Retrieved at inference                          | Can be encoded into weights              |
| Source citations    | Supported through provenance                    | Not inherently supported                 |
| Cost                | Retrieval and inference infrastructure          | Training and inference infrastructure    |
| Best use            | Knowledge-intensive applications                | Specialized behavior and output patterns |

Use RAG when the system needs current, traceable external knowledge. Use fine-tuning when the model needs to learn a more consistent task behavior, style, or output format.

---

## 7. Advantages of RAG

1. External knowledge integration.
2. Knowledge updates without full model retraining.
3. Source-level traceability.
4. Private document search.
5. Domain-specific question answering.
6. Better control over the evidence supplied to the model.
7. Potentially lower knowledge-maintenance costs than repeated fine-tuning.

## 8. Limitations of RAG

1. Incorrect retrieval can produce incorrect answers.
2. Poor parsing damages the knowledge base.
3. Chunking can separate related information.
4. Embedding models may misunderstand domain terminology.
5. Retrieval adds latency and infrastructure costs.
6. Context windows impose limits.
7. Prompt injection can be present in retrieved content.
8. Access control must be enforced separately.
9. Evaluation requires representative labelled data.

---

## 9. Practical Applications

| Domain               | Application                                  |
| -------------------- | -------------------------------------------- |
| Healthcare           | Retrieval over authorized medical guidelines |
| Finance              | Policy and financial-document search         |
| Education            | Question answering over textbooks            |
| Legal                | Contract and regulation retrieval            |
| Software engineering | Code and technical documentation search      |
| Customer support     | Knowledge-base assistants                    |
| Enterprise           | Internal document intelligence               |
| Research             | Scientific paper discovery                   |

RAG outputs in high-impact domains require appropriate validation and human oversight.

---

## 10. Common RAG Failure Modes

| Failure                 | Cause                             | Potential solution                    |
| ----------------------- | --------------------------------- | ------------------------------------- |
| Wrong answer            | Irrelevant retrieval              | Improve retrieval and reranking       |
| Missing evidence        | Document not indexed              | Improve ingestion and synchronization |
| Broken context          | Poor chunking                     | Structure-aware chunking              |
| Semantic mismatch       | Weak embeddings                   | Benchmark embedding models            |
| Duplicate context       | Overlap and repeated results      | Deduplication and MMR                 |
| Unsupported claims      | Generation not grounded           | Evidence validation and abstention    |
| Slow responses          | Excessive retrieval or generation | Profiling and optimization            |
| Unauthorized disclosure | Missing ACL filters               | Server-side authorization             |

---

## 11. Minimal Python Implementation

This example demonstrates the conceptual flow using LangChain and an OpenAI-compatible embedding and generation setup.

Install:

```bash
pip install langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv
```

Environment variables:

```env
OPENAI_API_KEY=your_api_key
```

Implementation:

```python
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

load_dotenv()

# 1. Load documents
loader = PyPDFLoader("document.pdf")
documents = loader.load()

# 2. Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)

chunks = splitter.split_documents(documents)

# 3. Generate embeddings and build an index
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

# 4. Retrieve relevant chunks
question = "What is Retrieval-Augmented Generation?"

retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)

results = retriever.invoke(question)

# 5. Construct grounded context
context = "\n\n".join(
    result.page_content for result in results
)

# 6. Generate response
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

prompt = f"""
Answer the question using only the supplied context.

If the context does not contain the answer,
state that sufficient evidence is unavailable.

Question:
{question}

Context:
{context}
"""

response = llm.invoke(prompt)

print(response.content)

# 7. Display source metadata
for result in results:
    print(result.metadata)
```

Note: This is an educational baseline. For production, add persistent indexing, ACL enforcement, source citations, document deletion, error handling, and evaluation. Verify package and model availability against current official documentation.

---

## 12. RAG Evaluation Fundamentals

A RAG system must be evaluated at two levels.

### Retrieval evaluation

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG)
- Hit Rate

### Generation evaluation

- Answer correctness
- Faithfulness
- Answer relevance
- Citation correctness
- Hallucination rate
- Abstention quality

### RAG quality dimensions

1. Context relevance
2. Groundedness
3. Answer relevance

Useful evaluation framework: Ragas.

Official documentation: https://docs.ragas.io/

---

## 13. Important Interview Questions

### Beginner and intermediate

1. What is Retrieval-Augmented Generation?
2. Why do we need RAG?
3. Explain the complete RAG pipeline.
4. What is the difference between RAG and fine-tuning?
5. What is a document loader?
6. What is chunking and why is it required?
7. What are embeddings?
8. What is a vector database?
9. Explain cosine similarity.
10. What is top-k retrieval?
11. What is a retriever?
12. What is a reranker?
13. What is the difference between a vector index and a vector database?
14. Why can RAG still hallucinate?
15. What is grounding?

### Advanced

16. How would you optimize a RAG pipeline?
17. How do you select an embedding model?
18. What happens when chunk size is too small or too large?
19. Explain dense versus sparse retrieval.
20. Why is hybrid search useful?
21. How does HNSW work conceptually?
22. Explain parent-child retrieval.
23. How do you implement multi-tenant RAG?
24. How do you prevent prompt injection through retrieved documents?
25. How would you evaluate retrieval independently of generation?
26. Explain Graph RAG versus conventional vector RAG.
27. How would you design a production RAG service?
28. How do you update and delete indexed documents reliably?
29. How would you handle a query for which no relevant evidence exists?
30. How would you debug an answer with incorrect citations?

---

## 14. Practical Exercises

### Exercise 1: Basic RAG

- Load a PDF.
- Extract text.
- Create chunks.
- Generate embeddings.
- Store vectors.
- Retrieve top-k chunks.
- Generate an answer.

### Exercise 2: Chunking comparison

Compare:

- 256-token chunks
- 512-token chunks
- 1,024-token chunks

Measure retrieval quality and answer faithfulness using the same evaluation dataset.

### Exercise 3: Embedding comparison

Compare two or more embedding models on the same corpus and labelled queries.

### Exercise 4: Retrieval comparison

Compare:

- Dense retrieval
- BM25
- Hybrid retrieval

### Exercise 5: Production improvements

Add:

- Metadata filters
- Document versioning
- Source citations
- Reranking
- Retrieval evaluation
- Access control

---

## 15. Key Takeaways

1. RAG combines retrieval and generation.
2. Document quality is fundamental to RAG quality.
3. Chunking determines the units available for retrieval.
4. Embeddings represent semantic information numerically.
5. Vector databases enable similarity search.
6. Retrieval quality directly affects answer quality.
7. Reranking can improve candidate ordering.
8. Grounded prompts encourage evidence-based generation.
9. RAG does not eliminate hallucinations.
10. Evaluation, security, and observability are essential for production systems.

---

## 16. Official Documentation and Research References

### Original research

- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2020):
  https://arxiv.org/abs/2005.11401

### Framework documentation

- LangChain:
  https://python.langchain.com/docs/
- LlamaIndex:
  https://docs.llamaindex.ai/

### Embedding documentation

- OpenAI:
  https://platform.openai.com/docs/guides/embeddings
- Sentence Transformers:
  https://sbert.net/

### Vector database documentation

- Qdrant:
  https://qdrant.tech/documentation/
- Pinecone:
  https://docs.pinecone.io/
- pgvector:
  https://github.com/pgvector/pgvector

### Evaluation

- Ragas:
  https://docs.ragas.io/

### Security

- OWASP Top 10 for LLM Applications:
  https://genai.owasp.org/llm-top-10/

---

**End of Chapter 01 — RAG Fundamentals**

Next chapter: `02-rag-architecture.md`
