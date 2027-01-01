
# 06. Embedding Models in RAG

## 1. What Are Embedding Models?

An embedding model converts text, images, audio, or other data into numerical vectors that represent semantic information.

In Retrieval-Augmented Generation (RAG), embedding models convert documents and user queries into vectors so that semantically related content can be retrieved.

Example:

```text
Input:
"What is Retrieval-Augmented Generation?"

Embedding Model
       |
       v
[0.021, -0.183, 0.452, 0.091, ...]
       |
       v
Vector Representation
```

A vector is an ordered collection of numerical values.

```math
v = [v_1,v_2,v_3,\ldots,v_d]
```

Where:

- $`v`$ = embedding vector.
- $`d`$ = embedding dimension.
- $`v_i`$ = numerical value at position $`i`$.

For example, an embedding model might produce a vector with 384, 768, 1,024, or 3,072 dimensions. The exact dimension depends on the model and configuration.

### Why are embeddings important in RAG?

Traditional keyword search looks for matching terms.

Embedding-based retrieval can find conceptually related content even when the query and document use different words.

Example:

**User query:**

```text
How can I reduce application response time?
```

**Relevant document:**

```text
Caching frequently accessed database results
can improve API latency.
```

Although the wording differs, the concepts are related.

An embedding model helps represent this semantic relationship numerically.

---

## 2. How Embedding Models Work

A typical text embedding model uses a neural network to transform input text into a dense vector.

### Architecture

```text
Input Text
    |
    v
Tokenizer
    |
    v
Token IDs
    |
    v
Token Embeddings
    |
    v
Transformer Encoder
    |
    v
Contextualized Token Representations
    |
    v
Pooling
    |
    v
Normalization (optional)
    |
    v
Final Embedding Vector
```

### Step 1: Tokenization

The tokenizer converts text into token IDs.

Example:

```text
Text:
"Vector databases support semantic search."

Token IDs:
[101, 2485, 2220, 3371, 7784, 1012]
```

These numbers are illustrative, not the actual tokenization of a particular model.

### Step 2: Token embeddings

Each token ID is mapped to a numerical representation.

```math
E = [e_1,e_2,\ldots,e_n]
```

Where $`e_i`$ is the embedding associated with token $`i`$.

### Step 3: Transformer processing

The transformer uses attention mechanisms to capture relationships between tokens.

Self-attention:

```math
Attention(Q,K,V)=
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
```

Where:

- $`Q`$ = Query matrix.
- $`K`$ = Key matrix.
- $`V`$ = Value matrix.
- $`d_k`$ = Key dimension.

This allows token representations to incorporate information from surrounding context.

### Step 4: Pooling

A sentence can contain multiple token vectors. Pooling converts them into one fixed-dimensional vector.

Common methods:

- Mean pooling.
- CLS-token pooling.
- Max pooling.
- Weighted pooling.

Mean pooling:

```math
e_{sentence} =
\frac{1}{n}\sum_{i=1}^{n}e_i
```

In practice, attention masks must be applied so that padding tokens do not affect the result.

### Step 5: Normalization

Some models return normalized embeddings; others do not.

L2 normalization:

```math
\hat{e} =
\frac{e}{\|e\|_2}
```

Normalization is particularly useful when the retrieval system uses dot product as a cosine-similarity equivalent.

---

## 3. Embedding Dimensions

Embedding dimension refers to the number of numerical values in a vector.

Example:

```python
embedding = [
    0.12,
    -0.45,
    0.76,
    0.21
]
```

Dimension:

```math
d=4
```

Production models commonly have much larger dimensions.

### Why dimensions matter

| Factor           | Impact                                                          |
| ---------------- | --------------------------------------------------------------- |
| Higher dimension | More vector values                                              |
| Storage          | More bytes per vector                                           |
| Search           | More computation and memory bandwidth                           |
| Representation   | May provide more capacity, but not automatically better quality |
| Index size       | Affects index memory and infrastructure cost                    |

### Storage calculation

For $`N`$ vectors, dimension $`d`$, and $`b`$ bytes per component:

```math
Storage = N \times d \times b
```

For 1 million vectors, each with 768 dimensions and 4-byte float32 components:

```math
1,000,000 \times 768 \times 4
```

```math
=3,072,000,000\ bytes
```

Approximately 3.07 GB in decimal units, before index and metadata overhead.

### Dimension reduction

Some embedding models support configurable output dimensions.

Other approaches include:

- PCA.
- Truncated SVD.
- Learned projection layers.
- Matryoshka Representation Learning.

Important: Dimension reduction can reduce storage and computation, but may reduce retrieval quality. Evaluate it using the actual retrieval workload.

---

## 4. Types of Embedding Models

### 4.1 Word Embeddings

Word embedding methods represent individual words as vectors.

Examples:

- Word2Vec.
- GloVe.
- FastText.

Word2Vec has two popular training architectures:

**CBOW:** Predicts a target word from surrounding context.

**Skip-gram:** Predicts surrounding words from a target word.

These approaches learn useful word representations, but traditional static word embeddings do not fully distinguish contextual meanings.

Example:

```text
Bank of a river
Bank account
```

The word "bank" can have different meanings, but a static word vector generally uses the same representation.

### 4.2 Contextual Embeddings

Contextual embedding models generate representations influenced by surrounding text.

Examples:

- BERT.
- RoBERTa.
- DeBERTa.

Example:

```text
Sentence 1:
I deposited money in the bank.

Sentence 2:
We sat beside the river bank.
```

The contextual representations of "bank" can differ because the surrounding words differ.

### 4.3 Sentence Embeddings

Sentence embedding models map entire sentences or passages into fixed-dimensional vectors.

Examples:

- Sentence-BERT.
- E5.
- BGE.
- GTE.

These are commonly used in semantic search and RAG.

### 4.4 Document Embeddings

Document embeddings represent larger passages or documents.

They may be created using:

- Long-context encoders.
- Hierarchical pooling.
- Aggregation of paragraph embeddings.
- Learned document-level representations.

A single document vector can be useful for document discovery, but detailed RAG often benefits from chunk-level embeddings.

### 4.5 Multimodal Embeddings

Multimodal embedding models represent different data types in compatible vector spaces.

Examples:

- Text and image embeddings.
- Text and audio embeddings.
- Video and text representations.

Potential applications:

- Image search.
- Product search.
- Video retrieval.
- Multimodal knowledge bases.

---

## 5. Important Embedding Model Families

| Model family      | Main use                  | Important characteristics                         |
| ----------------- | ------------------------- | ------------------------------------------------- |
| Word2Vec          | Word similarity           | Static word vectors                               |
| GloVe             | Word representation       | Global co-occurrence statistics                   |
| FastText          | Word representation       | Character n-grams                                 |
| BERT              | Contextual representation | Bidirectional transformer encoder                 |
| Sentence-BERT     | Sentence similarity       | Siamese and triplet-style training                |
| E5                | Retrieval                 | Contrastive training and task prefixes            |
| BGE               | Retrieval                 | Embedding models with retrieval-oriented training |
| GTE               | Retrieval                 | General text embeddings                           |
| OpenAI embeddings | API-based semantic search | Managed embedding models                          |
| Jina embeddings   | Retrieval                 | General and specialized embedding models          |

Do not select a model merely because it is popular. Select it based on measured retrieval performance, language coverage, latency, licensing, cost, and deployment constraints.

---

## 6. Sentence-BERT (SBERT)

Sentence-BERT is an adaptation of BERT designed to generate useful sentence embeddings.

Ordinary BERT is not automatically optimized for efficient sentence-to-sentence similarity search.

SBERT uses a Siamese or triplet network architecture to train sentence representations.

### Architecture

```text
Sentence A                     Sentence B
    |                              |
    v                              v
 BERT Encoder                   BERT Encoder
    |                              |
    v                              v
 Embedding A                    Embedding B
    |                              |
    +---------------+--------------+
                    |
                    v
             Similarity Score
```

The encoder weights are shared.

### Cosine similarity

```math
sim(A,B)=
\frac{A\cdot B}
{\|A\|\|B\|}
```

### Example

```python
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "RAG combines retrieval with generation.",
    "Retrieval-Augmented Generation uses external knowledge.",
    "Docker packages applications into containers."
]

embeddings = model.encode(
    sentences,
    convert_to_tensor=True,
    normalize_embeddings=True
)

similarity = cos_sim(
    embeddings[0],
    embeddings[1]
)

print(similarity)
```

The result is a similarity score, not a probability.

### When to use SBERT

- Semantic search.
- Sentence similarity.
- FAQ matching.
- Document retrieval.
- Clustering.

---

## 7. Contrastive Learning

Contrastive learning is a major training approach for modern retrieval embedding models.

The objective is to bring related representations closer and push unrelated representations farther apart.

### Example training data

| Query                        | Positive document                      | Negative document                            |
| ---------------------------- | -------------------------------------- | -------------------------------------------- |
| What is RAG?                 | RAG combines retrieval and generation. | Docker is a containerization platform.       |
| How does Redis caching work? | Redis stores data in memory.           | Gradient descent optimizes model parameters. |

### Training objective

A common contrastive objective is InfoNCE.

For query $`q`$, positive document $`d^+`$, and candidate documents $`d_j`$:

```math
L =
-\log
\frac{
\exp(sim(q,d^+)/\tau)
}{
\sum_j \exp(sim(q,d_j)/\tau)
}
```

Where:

- $`sim`$ = similarity function.
- $`\tau`$ = temperature parameter.
- $`d^+`$ = positive document.
- Other documents may act as negatives.

### Intuition

```text
Before training:

Query ---- Positive Document
  |
  +------- Negative Document

After training:

Query <----> Positive Document

Query <------ Negative Document
```

The objective is to learn representations that make relevant documents easier to retrieve.

### Hard negatives

Hard negatives are documents that look relevant but do not actually answer the query.

Example:

Query:

```text
How does JWT refresh-token rotation work?
```

Positive:

```text
A refresh token is rotated after successful use.
The previous token is invalidated.
```

Hard negative:

```text
JWT access tokens are used to authenticate API requests.
```

The hard negative is related to JWT but does not answer the specific question.

Hard-negative training can improve retrieval discrimination when examples are correctly labeled.

---

## 8. Similarity and Distance Metrics

Embeddings require a comparison function to determine how close two vectors are.

### 8.1 Cosine Similarity

Measures the cosine of the angle between two vectors.

```math
Cosine(A,B)=
\frac{A\cdot B}
{\|A\|\|B\|}
```

Typical interpretation:

- Close to 1: Similar direction.
- Close to 0: Approximately orthogonal.
- Close to -1: Opposite direction.

These interpretations depend on the embedding model and data distribution. A score is not inherently a relevance probability.

### 8.2 Dot Product

```math
A\cdot B =
\sum_{i=1}^{d}A_iB_i
```

For L2-normalized vectors:

```math
A\cdot B = Cosine(A,B)
```

Dot product is efficient and is commonly used by vector databases.

For unnormalized vectors, vector magnitude affects the score.

### 8.3 Euclidean Distance

```math
D(A,B)=
\sqrt{
\sum_{i=1}^{d}(A_i-B_i)^2
}
```

Lower distance means closer vectors.

### Comparison

| Metric             | Interpretation                 | Best consideration         |
| ------------------ | ------------------------------ | -------------------------- |
| Cosine similarity  | Angular similarity             | Direction                  |
| Dot product        | Vector alignment and magnitude | Model's training objective |
| Euclidean distance | Geometric distance             | Absolute vector difference |

### Important production rule

Use the similarity function expected by the embedding model and configured in the vector database. Do not assume every embedding model performs best with cosine similarity.

---

## 9. Popular Embedding Models for RAG

The following are model families and examples to benchmark, not a universal performance ranking.

### Open-source models

| Model           | Example                                    | Considerations                                  |
| --------------- | ------------------------------------------ | ----------------------------------------------- |
| MiniLM          | `sentence-transformers/all-MiniLM-L6-v2` | Lightweight baseline                            |
| E5              | `intfloat/e5-base-v2`                    | Retrieval-oriented, uses prefixes               |
| BGE             | `BAAI/bge-base-en-v1.5`                  | Retrieval-oriented                              |
| GTE             | `thenlper/gte-base`                      | General text retrieval                          |
| Multilingual E5 | `intfloat/multilingual-e5-base`          | Multilingual retrieval                          |
| BGE-M3          | `BAAI/bge-m3`                            | Multilingual and multi-function retrieval model |

### Managed API models

Examples include:

- OpenAI embedding models.
- Cohere Embed models.
- Voyage embedding models.
- Google embedding models.

For API models, check the provider's current model catalog, supported languages, dimensions, limits, and pricing before implementation.

### Selection criteria

1. Retrieval quality on your evaluation dataset.
2. Language coverage.
3. Context-length limit.
4. Embedding dimension.
5. Inference latency.
6. Throughput.
7. Hosting and API costs.
8. License and commercial-use terms.
9. Data privacy requirements.
10. Model update and versioning policy.

---

## 10. Query and Document Embedding

In a RAG system, document chunks and user queries are converted into vectors.

### Document embedding

```text
Document
   |
   v
Chunking
   |
   v
Document Chunks
   |
   v
Embedding Model
   |
   v
Document Vectors
   |
   v
Vector Database
```

### Query embedding

```text
User Question
      |
      v
Query Preprocessing
      |
      v
Embedding Model
      |
      v
Query Vector
      |
      v
Vector Search
```

### Mathematical representation

Document chunks:

```math
D=\{d_1,d_2,\ldots,d_n\}
```

Their embeddings:

```math
E_D=\{e_1,e_2,\ldots,e_n\}
```

Query:

```math
q
```

Query embedding:

```math
e_q=Embedding(q)
```

Retrieval:

```math
TopK =
argTopK_{d_i}
sim(e_q,e_i)
```

### Critical requirement

Use compatible query and document embedding spaces.

For asymmetric retrieval models, the model may expect different query and document instructions or prefixes.

Example E5-style input:

```python
query = "query: How does vector search work?"

document = (
    "passage: Vector search retrieves "
    "similar items using embeddings."
)
```

Follow the exact model card instructions. Do not add arbitrary prefixes to models that do not require them.

---

## 11. Implementing Embeddings with Sentence Transformers

### Installation

```bash
pip install sentence-transformers numpy
```

### Basic implementation

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    "RAG retrieves relevant external documents.",
    "Embeddings represent text as numerical vectors.",
    "Redis is an in-memory data store."
]

vectors = model.encode(
    texts,
    normalize_embeddings=True,
    convert_to_numpy=True
)

print(vectors.shape)
```

### Generate a single embedding

```python
def generate_embedding(text: str):
    vector = model.encode(
        text,
        normalize_embeddings=True
    )

    return vector.tolist()
```

### Generate embeddings in batches

```python
def embed_documents(
    documents,
    batch_size=32
):
    return model.encode(
        documents,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )
```

### Similarity search

```python
import numpy as np

def cosine_similarity(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        raise ValueError("Zero vector detected")

    return float(np.dot(a, b) / denominator)
```

For normalized vectors, dot product is sufficient:

```python
import numpy as np

def similarity_search(
    query_vector,
    document_vectors,
    documents,
    top_k=3
):
    scores = np.dot(
        document_vectors,
        query_vector
    )

    indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "document": documents[i],
            "score": float(scores[i])
        }
        for i in indices
    ]
```

---

## 12. OpenAI Embedding API Integration

Managed embedding APIs are useful when you do not want to host an embedding model.

### Installation

```bash
pip install openai
```

### Environment configuration

```env
OPENAI_API_KEY=your_api_key
```

### Python implementation

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)

def create_embedding(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding
```

### Batch embedding

```python
def create_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )

    return [
        item.embedding
        for item in response.data
    ]
```

Production implementation should also handle:

- Provider request limits.
- Input token limits.
- Retry with exponential backoff.
- Rate limits.
- Network failures.
- Batch sizing.
- Usage and cost tracking.
- Model version changes.

Never commit API keys to GitHub.

---

## 13. Embedding Integration with a Vector Database

A vector database stores embedding vectors and metadata and supports nearest-neighbor retrieval.

Popular options:

- Qdrant.
- Pinecone.
- Weaviate.
- Milvus.
- Chroma.
- PostgreSQL with pgvector.

### Example: Qdrant

Install:

```bash
pip install qdrant-client sentence-transformers
```

Implementation:

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "rag_documents"

client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=model.get_sentence_embedding_dimension(),
        distance=Distance.COSINE
    )
)

documents = [
    "RAG combines retrieval and generation.",
    "Vector databases store embedding vectors.",
    "Docker provides application containerization."
]

vectors = model.encode(
    documents,
    normalize_embeddings=True
)

points = [
    PointStruct(
        id=index,
        vector=vector.tolist(),
        payload={
            "text": document,
            "source": "sample"
        }
    )
    for index, (document, vector)
    in enumerate(zip(documents, vectors))
]

client.upsert(
    collection_name=collection_name,
    points=points
)
```

### Search

```python
query = "How does RAG work?"

query_vector = model.encode(
    query,
    normalize_embeddings=True
).tolist()

results = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    limit=3
).points

for result in results:
    print(
        result.score,
        result.payload["text"]
    )
```

For a production collection, use stable IDs, document-version metadata, appropriate payload indexes, and a migration strategy. Do not recreate an existing collection on every application startup.

---

## 14. Fine-Tuning Embedding Models

Fine-tuning adapts an existing embedding model to a specific domain or retrieval task.

Examples:

- Medical terminology retrieval.
- Legal document search.
- Financial research.
- Internal enterprise documentation.
- Software engineering knowledge bases.

### When is fine-tuning useful?

Consider it when:

- A representative evaluation dataset shows persistent retrieval failures.
- Domain terminology is not represented adequately.
- You have reliable query-positive-negative training examples.
- Better results cannot be achieved through chunking, filtering, query rewriting, or reranking alone.

Do not fine-tune merely because the system has low answer quality. First identify whether the failure is caused by parsing, chunking, embeddings, retrieval, reranking, or generation.

### Training data

```json
[
  {
    "query": "How does refresh-token rotation work?",
    "positive": "A successful refresh invalidates the previous token and issues a new token.",
    "negative": "Access tokens authenticate requests to protected APIs."
  },
  {
    "query": "What is semantic search?",
    "positive": "Semantic search retrieves content based on meaning and vector similarity.",
    "negative": "A SQL index accelerates structured database queries."
  }
]
```

### Training workflow

```text
Training Dataset
       |
       v
Query-Positive-Negative Examples
       |
       v
Pretrained Embedding Model
       |
       v
Contrastive Fine-Tuning
       |
       v
Validation Dataset
       |
       v
Retrieval Benchmark
       |
       v
Model Comparison
       |
       v
Deploy if Improvement Is Measured
```

### Example with Sentence Transformers

The following is a simplified Multiple Negatives Ranking Loss training example.

```python
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments
)
from sentence_transformers.losses import (
    MultipleNegativesRankingLoss
)
from datasets import Dataset

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

train_dataset = Dataset.from_dict({
    "anchor": [
        "How does RAG work?",
        "What is vector search?"
    ],
    "positive": [
        "RAG retrieves relevant documents and uses them as context.",
        "Vector search retrieves semantically similar vectors."
    ]
})

loss = MultipleNegativesRankingLoss(model)

args = SentenceTransformerTrainingArguments(
    output_dir="./embedding-model-output",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    logging_steps=10
)

trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=loss
)

trainer.train()

model.save("./fine-tuned-embedding-model")
```

This example is illustrative. Before production training, verify the installed Sentence Transformers and Datasets versions, construct a representative dataset, and use a held-out evaluation set. Multiple Negatives Ranking Loss treats other batch positives as negatives, so duplicate or semantically equivalent examples in a batch can create false negatives.

### Fine-tuning evaluation

Compare:

- Baseline embedding model.
- Fine-tuned model.
- Retrieval Recall@K.
- MRR.
- nDCG.
- Latency.
- Cost.
- Generalization on out-of-domain queries.

---

## 15. Embedding Model Evaluation

A model that generates vectors successfully is not necessarily a good retrieval model.

Evaluate it on representative queries and labeled relevant documents.

### 15.1 Recall@K

```math
Recall@K =
\frac{\text{Relevant documents retrieved in top K}}
{\text{All relevant documents}}
```

### 15.2 Precision@K

```math
Precision@K =
\frac{\text{Relevant documents retrieved in top K}}
{K}
```

### 15.3 Mean Reciprocal Rank

```math
MRR =
\frac{1}{|Q|}
\sum_{q \in Q}
\frac{1}{rank_q}
```

### 15.4 nDCG@K

Normalized Discounted Cumulative Gain evaluates the ranking of results when relevance has multiple grades.

```math
DCG@K =
\sum_{i=1}^{K}
\frac{2^{rel_i}-1}{\log_2(i+1)}
```

```math
nDCG@K =
\frac{DCG@K}{IDCG@K}
```

### Benchmark dataset

```python
evaluation_data = [
    {
        "query": "How does RAG retrieve information?",
        "relevant_document_ids": ["doc_1", "doc_4"]
    },
    {
        "query": "How does Redis improve API performance?",
        "relevant_document_ids": ["doc_8"]
    }
]
```

Use the same corpus, query set, relevance judgments, and retrieval configuration when comparing embedding models.

### Evaluation dimensions

| Metric       | Purpose                        |
| ------------ | ------------------------------ |
| Recall@5     | Relevant content coverage      |
| Precision@5  | Top-result relevance           |
| MRR          | First relevant result position |
| nDCG@10      | Ranking quality                |
| Latency      | Query performance              |
| Throughput   | Queries processed per second   |
| Memory usage | Hosting requirements           |
| Cost         | Infrastructure or API expense  |

---

## 16. Embedding Optimization Techniques

### 16.1 Batch processing

Generate multiple embeddings in one request or model batch.

Benefits:

- Better hardware utilization.
- Reduced request overhead.
- Higher throughput.

### 16.2 GPU acceleration

Use a GPU for suitable self-hosted models when throughput justifies the infrastructure cost.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cuda"
)
```

Use CPU if CUDA is unavailable.

### 16.3 Embedding caching

Avoid re-embedding unchanged documents.

Use a cache key derived from:

```text
Document content hash
+ Embedding model identifier
+ Model revision
+ Preprocessing version
+ Embedding configuration
```

### 16.4 Quantization

Quantization reduces vector storage requirements by representing values with fewer bits.

Examples:

- float32.
- float16.
- int8.
- Binary quantization.

Trade-off:

- Lower memory use.
- Potentially faster search.
- Possible retrieval quality degradation.

Evaluate recall and ranking quality after quantization.

### 16.5 Dimensionality reduction

Reduce dimensions using model-supported output dimensions or a trained projection.

Validate retrieval performance after reduction.

### 16.6 Asynchronous processing

For large document collections, use a background job pipeline.

```text
Document Upload
      |
      v
Message Queue
      |
      v
Embedding Workers
      |
      v
Vector Database
```

Use retries, idempotency, dead-letter handling, and job status tracking.

---

## 17. Common Embedding Mistakes

| Mistake                             | Consequence                   | Solution                            |
| ----------------------------------- | ----------------------------- | ----------------------------------- |
| Incompatible query/document models  | Poor retrieval                | Use compatible embedding spaces     |
| Wrong query prefix                  | Lower retrieval quality       | Follow model instructions           |
| Different vector dimensions         | Database errors               | Match collection configuration      |
| No normalization where required     | Incorrect score behavior      | Follow model's scoring assumptions  |
| Wrong similarity metric             | Poor ranking                  | Match model and index configuration |
| Embedding entire documents          | Loss of retrieval granularity | Embed chunks                        |
| Re-embedding unchanged data         | Higher costs                  | Cache using content hashes          |
| Ignoring languages                  | Weak multilingual retrieval   | Benchmark multilingual models       |
| No retrieval evaluation             | Unknown quality               | Use labeled datasets                |
| Changing models without re-indexing | Incompatible vector spaces    | Re-embed and migrate                |
| Treating similarity as probability  | Misleading confidence         | Calibrate using labeled data        |

---

## 18. Production Embedding Architecture

```text
                  Document Sources
                         |
                         v
                  Document Processing
                         |
                         v
                    Chunking
                         |
                         v
                 Embedding Service
                         |
               +---------+---------+
               |                   |
               v                   v
           Embedding Cache     Batch Workers
               |                   |
               +---------+---------+
                         |
                         v
                  Vector Database
                         |
                         |
User Query               |
    |                    |
    v                    |
Query Embedding          |
    |                    |
    v                    |
Vector Search <----------+
    |
    v
Relevant Chunks
    |
    v
Reranking
    |
    v
LLM Generation
    |
    v
Grounded Answer
```

### Production requirements

- Consistent model and tokenizer versions.
- Explicit query/document encoding behavior.
- Batch processing.
- Retry and rate-limit handling.
- Embedding cache.
- Vector dimension validation.
- Metadata and document versioning.
- Re-indexing workflow.
- Retrieval evaluation.
- Monitoring for latency, errors, and drift.

### Model migration strategy

Never silently mix vectors generated by incompatible embedding models in the same search space.

A safer migration:

1. Create a new collection.
2. Deploy the new embedding model.
3. Re-embed the source corpus.
4. Validate retrieval quality.
5. Run shadow queries against old and new indexes.
6. Switch traffic after validation.
7. Retain rollback capability.

---

## 19. Advanced Concepts

### 19.1 Matryoshka Representation Learning

Matryoshka Representation Learning trains embeddings so that useful information is retained in prefixes of different vector lengths.

For example, one model may support evaluation at:

- 64 dimensions.
- 128 dimensions.
- 256 dimensions.
- 512 dimensions.
- Full dimensions.

This can allow a system to trade vector size for retrieval quality without training a separate model for every dimension.

Always follow the model's documented dimension truncation and normalization procedure.

### 19.2 Asymmetric Retrieval

Some models are trained with different encoders or instructions for queries and documents.

Example:

```python
query_embedding = model.encode_query(
    "How does semantic search work?"
)

document_embedding = model.encode_document(
    "Semantic search retrieves content based on meaning."
)
```

The available methods depend on the model implementation.

### 19.3 Multilingual Embeddings

Multilingual models aim to represent different languages in a shared semantic space.

This enables queries in one language to retrieve documents written in another language.

Evaluate:

- Language-specific recall.
- Cross-language retrieval.
- Script handling.
- Code-switching.
- Domain terminology.

### 19.4 Hybrid Retrieval

Dense embeddings can be combined with sparse keyword retrieval.

```text
User Query
    |
    +---------------------+
    |                     |
    v                     v
Dense Retrieval       Sparse Retrieval
    |                     |
    v                     v
Vector Results        Keyword Results
    |                     |
    +----------+----------+
               |
               v
         Result Fusion
               |
               v
           Reranking
               |
               v
        Relevant Documents
```

Hybrid retrieval is useful when exact identifiers, product codes, names, or technical terms matter alongside semantic meaning.

---

## 20. Complete Practical Project: Embedding Service

### Project objective

Build a reusable embedding service that:

- Supports local and API-based models.
- Generates document and query embeddings.
- Performs batch processing.
- Validates dimensions.
- Caches embeddings.
- Supports similarity search.
- Measures retrieval quality.

### Folder structure

```text
rag-embedding-service/
│
├── app/
│   ├── main.py
│   │
│   ├── embeddings/
│   │   ├── base.py
│   │   ├── local.py
│   │   ├── openai_provider.py
│   │   ├── cache.py
│   │   └── validator.py
│   │
│   ├── retrieval/
│   │   ├── similarity.py
│   │   ├── search.py
│   │   └── evaluation.py
│   │
│   ├── vectorstore/
│   │   └── qdrant_store.py
│   │
│   └── config/
│       └── settings.py
│
├── tests/
│   ├── test_embeddings.py
│   ├── test_similarity.py
│   └── test_retrieval.py
│
├── data/
│   └── documents.json
│
├── .env.example
├── requirements.txt
└── README.md
```

### Requirements

```text
sentence-transformers
openai
numpy
qdrant-client
python-dotenv
pytest
```

### Provider interface

```python
from abc import ABC, abstractmethod

class EmbeddingProvider(ABC):

    @abstractmethod
    def embed_documents(self, texts: list[str]):
        pass

    @abstractmethod
    def embed_query(self, text: str):
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        pass
```

### Local embedding provider

```python
from sentence_transformers import SentenceTransformer

class LocalEmbeddingProvider(EmbeddingProvider):

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def embed_query(self, text):
        return self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def get_dimension(self):
        return self.model.get_sentence_embedding_dimension()
```

### Dimension validator

```python
def validate_embedding(
    embedding,
    expected_dimension
):
    if len(embedding) != expected_dimension:
        raise ValueError(
            f"Expected {expected_dimension} dimensions, "
            f"received {len(embedding)}"
        )

    return True
```

### Application

```python
def main():
    provider = LocalEmbeddingProvider()

    documents = [
        "RAG combines retrieval and generation.",
        "Embeddings represent text as vectors.",
        "Redis is an in-memory data store."
    ]

    vectors = provider.embed_documents(documents)

    query_vector = provider.embed_query(
        "What are embeddings?"
    )

    print("Dimension:", provider.get_dimension())
    print("Document vectors:", vectors.shape)
    print("Query vector:", query_vector.shape)


if __name__ == "__main__":
    main()
```

The code is a starting implementation. Production code should add provider-specific query/document instructions, model revision pinning, batching limits, cache persistence, and integration tests.

---

## 21. Interview Questions

### Beginner

1. What is an embedding?
2. Why are embeddings used in RAG?
3. What is embedding dimension?
4. What is the difference between word and sentence embeddings?
5. What is tokenization?
6. What is cosine similarity?
7. What is a vector database?
8. Why are embeddings generated for both queries and documents?

### Intermediate

9. Explain the architecture of a sentence embedding model.
10. Compare SBERT and BERT.
11. Explain mean pooling.
12. Compare cosine similarity, dot product, and Euclidean distance.
13. What is contrastive learning?
14. What are positive and negative examples?
15. What are hard negatives?
16. What is asymmetric retrieval?
17. Why does model-specific query formatting matter?
18. How do you evaluate an embedding model?

### Advanced

19. Explain InfoNCE loss.
20. How does Sentence-BERT learn sentence similarity?
21. What is Matryoshka Representation Learning?
22. What is embedding quantization?
23. How does embedding fine-tuning work?
24. How would you migrate a production vector database to a new embedding model?
25. How would you optimize embedding generation for millions of documents?
26. How would you design a multilingual retrieval system?
27. When would hybrid retrieval outperform dense-only retrieval?
28. How do you identify whether poor RAG quality originates from the embedding model?

---

## 22. Practical Assignments

### Assignment 1: Embedding fundamentals

- Generate vectors for 20 sentences.
- Print vector dimensions.
- Compare semantically related and unrelated sentences.
- Calculate cosine similarity manually.

### Assignment 2: Model comparison

Benchmark:

- all-MiniLM-L6-v2.
- E5-base.
- BGE-base.
- A multilingual embedding model.

Compare latency, dimensions, and Recall@5 on the same dataset.

### Assignment 3: Vector database

- Generate document embeddings.
- Store them in Qdrant.
- Perform similarity search.
- Return top-k documents with scores.

### Assignment 4: Fine-tuning

- Create query-positive-negative training examples.
- Fine-tune a pretrained embedding model.
- Compare baseline and fine-tuned retrieval quality.
- Evaluate on held-out queries.

### Assignment 5: Production service

Build an embedding API with:

- Provider abstraction.
- Batch embedding.
- Caching.
- Validation.
- Retry handling.
- Metrics.
- Model versioning.

---

## 23. Final Revision Checklist

- [ ] Understand embeddings and vector representations.
- [ ] Understand tokenization and transformer encoders.
- [ ] Understand pooling and normalization.
- [ ] Understand embedding dimensions.
- [ ] Compare word, contextual, sentence, and multimodal embeddings.
- [ ] Understand SBERT.
- [ ] Understand contrastive learning and InfoNCE.
- [ ] Understand cosine similarity.
- [ ] Understand dot product and Euclidean distance.
- [ ] Compare modern embedding model families.
- [ ] Implement local embedding generation.
- [ ] Implement API-based embeddings.
- [ ] Integrate embeddings with Qdrant.
- [ ] Understand embedding fine-tuning.
- [ ] Evaluate Recall@K, Precision@K, MRR, and nDCG.
- [ ] Understand quantization and dimension reduction.
- [ ] Understand embedding caching and batching.
- [ ] Design a model migration strategy.
- [ ] Understand hybrid retrieval.

---

## 24. References and Further Reading

- [Sentence Transformers Documentation](https://sbert.net/)
- [Sentence-BERT Research Paper](https://arxiv.org/abs/1908.10084)
- [BERT Research Paper](https://arxiv.org/abs/1810.04805)
- [E5 Research Paper](https://arxiv.org/abs/2212.03533)
- [BGE Research Paper](https://arxiv.org/abs/2309.07597)
- [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Pinecone Documentation](https://docs.pinecone.io/)
- [MTEB Benchmark](https://github.com/embeddings-benchmark/mteb)

**Key takeaway:** An embedding model is the semantic representation layer of a RAG system. Its quality influences which documents can be retrieved, but retrieval performance also depends on chunking, query formulation, metadata filtering, similarity metrics, and ranking. Choose embedding models through controlled evaluation rather than model popularity or vector dimension alone.
