
# 05. Chunking Strategies in RAG

## 1. What Is Chunking?

Chunking is the process of splitting large documents into smaller, meaningful segments called **chunks** before generating embeddings and storing them in a vector database.

Most embedding models and LLMs have context limits. Sending entire documents into retrieval pipelines can also introduce irrelevant information, increase token consumption, and reduce retrieval precision.

Chunking solves this by creating smaller retrieval units while attempting to preserve semantic meaning and document structure.

### Why chunking matters

- **Retrieval precision:** Smaller, focused chunks can improve relevance.
- **Context management:** Retrieved content fits within model context limits.
- **Embedding quality:** Each embedding represents a more focused semantic unit.
- **Latency:** Smaller retrieval units can reduce unnecessary context processing.
- **Cost:** Avoids repeatedly passing entire documents to an LLM.
- **Traceability:** Metadata can identify the original document and location.

### Chunking pipeline

```text
Original Document
       |
       v
Document Parsing
       |
       v
Structure Detection
       |
       v
Chunking Strategy
       |
       v
Chunk Validation
       |
       v
Metadata Assignment
       |
       v
Embedding Generation
       |
       v
Vector Database
       |
       v
Retrieval
```

---

## 2. Important Chunking Terminology

| Term                  | Meaning                                                       |
| --------------------- | ------------------------------------------------------------- |
| Chunk                 | A segment extracted from a document                           |
| Chunk size            | Maximum or target size of a chunk                             |
| Chunk overlap         | Shared content between adjacent chunks                        |
| Token                 | A unit processed by a language model                          |
| Character count       | Number of characters in a text segment                        |
| Semantic boundary     | A logical point where the meaning or topic changes            |
| Parent document       | Original document from which chunks are generated             |
| Parent chunk          | Larger section containing smaller child chunks                |
| Child chunk           | Smaller retrieval unit associated with a parent               |
| Metadata              | Additional information describing a chunk                     |
| Boundary preservation | Keeping sentences, paragraphs, sections, or structures intact |

### Characters vs tokens

Character count and token count are not interchangeable.

For example:

```text
Text: Retrieval-Augmented Generation
Characters: 32 (including spaces)
Tokens: Depends on the tokenizer
```

Different models use different tokenizers. Therefore, production systems should measure chunk size using the tokenizer associated with the embedding model or an explicitly selected tokenizer.

---

## 3. Fixed-Size Chunking

Fixed-size chunking splits text into segments containing a predefined number of characters or tokens.

It is one of the simplest chunking methods.

### Example

Original text:

```text
Retrieval-Augmented Generation combines retrieval
systems with generative language models.

The retrieval system searches external knowledge
sources and provides relevant context to an LLM.

The LLM uses the retrieved context to generate
an answer grounded in available information.
```

With a small fixed chunk size:

```text
Chunk 1:
Retrieval-Augmented Generation combines retrieval

Chunk 2:
systems with generative language models.

Chunk 3:
The retrieval system searches external knowledge

Chunk 4:
sources and provides relevant context to an LLM.
```

### Implementation

```python
def fixed_size_chunking(text: str, chunk_size: int = 500):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    return [
        text[i:i + chunk_size]
        for i in range(0, len(text), chunk_size)
        if text[i:i + chunk_size].strip()
    ]
```

### Advantages

- Simple implementation.
- Fast processing.
- Predictable chunk lengths.
- Useful for initial prototypes and uniform text.

### Disadvantages

- Can split sentences.
- Can separate questions from their answers.
- Does not understand document structure.
- May create semantically incomplete chunks.

### When to use

- Simple text corpora.
- Initial RAG prototypes.
- Documents with relatively uniform content.
- Baseline experiments.

---

## 4. Fixed-Size Chunking With Overlap

Overlap introduces shared text between adjacent chunks.

This reduces information loss when an important sentence or concept falls near a chunk boundary.

### Example

Suppose:

- Chunk size = 100 characters.
- Overlap = 20 characters.
- Next chunk starts 80 characters after the previous chunk starts.

```text
Document:
------------------------------------------------------------

Chunk 1:
[-------------------- 100 characters ----------------]

Chunk 2:
                    [-------------------- 100 characters ----------------]

                     <--- 20 characters shared --->

Chunk 3:
                                        [--------------------]
```

### Formula

For chunk size $`C`$ and overlap $`O`$:

```math
Step = C - O
```

The next chunk starts at:

```math
Start_{i+1} = Start_i + C - O
```

Constraint:

```math
0 \leq O < C
```

### Implementation

```python
def chunk_with_overlap(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

        if start + chunk_size >= len(text):
            break

    return chunks
```

### Advantages

- Preserves some boundary context.
- Reduces loss of cross-boundary information.
- Easy to implement.
- Useful for long continuous text.

### Disadvantages

- Duplicates information.
- Increases embedding storage.
- Can return redundant retrieval results.
- Excessive overlap can reduce retrieval diversity.

### Overlap calculation

Overlap percentage:

```math
Overlap\% = \frac{O}{C} \times 100
```

For a chunk size of 500 tokens and overlap of 100 tokens:

```math
Overlap\% = \frac{100}{500} \times 100 = 20\%
```

**Important:** 10–20% overlap is a reasonable experimental starting point for some text corpora, not a universal optimum. Evaluate it against your actual retrieval workload.

---

## 5. Sentence-Based Chunking

Sentence-based chunking splits text at sentence boundaries instead of arbitrary character positions.

It attempts to preserve complete sentences.

### Example

```text
Original:
RAG retrieves external information.
The information is passed to an LLM.
The LLM generates a grounded response.

Chunks:
1. RAG retrieves external information.
2. The information is passed to an LLM.
3. The LLM generates a grounded response.
```

### Implementation

A basic implementation using spaCy:

```python
import spacy

nlp = spacy.load("en_core_web_sm")

def sentence_chunking(text: str):
    doc = nlp(text)

    return [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]
```

### Group sentences into target-sized chunks

A practical system often groups multiple sentences together instead of creating one chunk per sentence.

```python
def group_sentences(
    sentences,
    max_chars: int = 1000
):
    chunks = []
    current = []

    current_length = 0

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        added_length = len(sentence) + (1 if current else 0)

        if current and current_length + added_length > max_chars:
            chunks.append(" ".join(current))
            current = []
            current_length = 0

        current.append(sentence)
        current_length += added_length

    if current:
        chunks.append(" ".join(current))

    return chunks
```

### Advantages

- Preserves sentence integrity.
- Better semantic coherence than arbitrary splitting.
- Useful for articles, reports, and explanatory content.

### Disadvantages

- Sentence lengths vary.
- A single sentence may exceed the desired size.
- Sentence detection can be difficult with abbreviations, OCR errors, and multilingual content.

### Best applications

- Articles.
- Research papers.
- Technical documentation.
- Knowledge-base content.

---

## 6. Paragraph-Based Chunking

Paragraph-based chunking treats paragraphs as natural semantic units.

It preserves the relationship between sentences that explain the same idea.

### Example

```text
Paragraph 1:
RAG retrieves relevant information from an external
knowledge source. It combines that information with
the user's query before generating a response.

Paragraph 2:
The retriever searches a vector database using
embeddings. The most relevant chunks are passed
to the language model.
```

Output:

```python
[
    "RAG retrieves relevant information ... response.",
    "The retriever searches a vector database ... model."
]
```

### Implementation

```python
def paragraph_chunking(text: str):
    paragraphs = text.split("\n\n")

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]
```

### Advantages

- Preserves logical content.
- Simple to implement.
- Useful for well-formatted documents.
- Avoids splitting closely related sentences.

### Disadvantages

- Paragraphs can be too large.
- Paragraphs can be extremely short.
- Formatting quality affects results.
- Some documents contain very long paragraphs.

### Production recommendation

Use paragraph-based chunking with a maximum token limit. If a paragraph exceeds the limit, recursively split it using sentence boundaries.

---

## 7. Recursive Character Text Splitting

Recursive splitting is a widely used general-purpose approach.

Instead of immediately cutting text at a fixed size, it tries increasingly smaller separators.

Typical separator priority:

```python
separators = [
    "\n\n",  # Paragraph
    "\n",    # Line
    " ",     # Word
    ""       # Character
]
```

The algorithm:

1. Starts with the largest semantic boundary.
2. Splits the text using that separator.
3. Combines pieces until the target size is reached.
4. If a piece is still too large, tries the next separator.
5. Uses character-level splitting only as a last resort.

### Implementation

```python
def recursive_split(
    text: str,
    chunk_size: int = 500,
    separators=None
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if separators is None:
        separators = ["\n\n", "\n", " ", ""]

    def split_recursive(content, separator_index):
        if len(content) <= chunk_size:
            return [content] if content.strip() else []

        if separator_index >= len(separators):
            return [
                content[i:i + chunk_size]
                for i in range(0, len(content), chunk_size)
                if content[i:i + chunk_size].strip()
            ]

        separator = separators[separator_index]

        if separator == "":
            parts = list(content)
        else:
            parts = content.split(separator)

        if len(parts) <= 1:
            return split_recursive(
                content,
                separator_index + 1
            )

        result = []
        current = []

        for part in parts:
            candidate = separator.join(current + [part])

            if len(candidate) <= chunk_size:
                current.append(part)
            else:
                if current:
                    result.extend(
                        split_recursive(
                            separator.join(current),
                            separator_index + 1
                        )
                    )

                current = [part]

                if len(part) > chunk_size:
                    result.extend(
                        split_recursive(
                            part,
                            separator_index + 1
                        )
                    )
                    current = []

        if current:
            result.extend(
                split_recursive(
                    separator.join(current),
                    separator_index + 1
                )
            )

        return result

    return split_recursive(text, 0)
```

This implementation is a teaching baseline. Production implementations should also support token-based sizing, overlap, document offsets, and preservation of separators.

### Advantages

- Preserves larger semantic boundaries where possible.
- Works across many text formats.
- More robust than fixed-size character splitting.
- Good default baseline.

### Disadvantages

- Separator order matters.
- Character-based sizing may not match model token limits.
- It does not understand meaning by itself.
- Custom document structures require additional logic.

---

## 8. Structure-Aware Chunking

Structure-aware chunking uses the document's logical hierarchy.

Instead of treating every document as plain text, it recognizes:

- Titles.
- Headings.
- Subheadings.
- Sections.
- Paragraphs.
- Lists.
- Tables.
- Code blocks.
- Captions.

### Example

```markdown
# Retrieval-Augmented Generation

## Retrieval

The retriever searches a knowledge base.

### Vector Search

Vector search compares embeddings.

## Generation

The LLM generates an answer from retrieved context.
```

A structure-aware output:

```text
Chunk 1:
Heading: Retrieval-Augmented Generation
Section: Retrieval
Content: The retriever searches a knowledge base.

Chunk 2:
Heading: Retrieval-Augmented Generation
Section: Retrieval > Vector Search
Content: Vector search compares embeddings.

Chunk 3:
Heading: Retrieval-Augmented Generation
Section: Generation
Content: The LLM generates an answer from retrieved context.
```

### Metadata

```python
chunk = {
    "text": "Vector search compares embeddings.",
    "metadata": {
        "document_title": "Retrieval-Augmented Generation",
        "section": "Retrieval",
        "subsection": "Vector Search",
        "page": 2,
        "chunk_type": "paragraph"
    }
}
```

### Advantages

- Preserves document hierarchy.
- Improves retrieval context.
- Supports metadata filtering.
- Useful for technical documentation and research papers.

### Disadvantages

- Requires reliable document parsing.
- Different formats need different parsers.
- Poorly formatted documents may have incorrect heading detection.

### Recommended use

Use structure-aware chunking for enterprise knowledge bases, manuals, policies, technical documentation, and research papers.

---

## 9. Semantic Chunking

Semantic chunking splits documents according to changes in meaning rather than a fixed number of characters or tokens.

The objective is to keep semantically related sentences together.

### Core concept

Consider these sentences:

```text
Sentence 1: RAG retrieves external documents.
Sentence 2: The retriever uses vector similarity.
Sentence 3: Embeddings represent text numerically.
Sentence 4: Docker packages applications into containers.
Sentence 5: Containers provide consistent deployment environments.
```

Sentences 1–3 discuss retrieval and embeddings.

Sentences 4–5 discuss containerization.

A semantic chunker should ideally create:

```text
Chunk 1:
RAG retrieves external documents.
The retriever uses vector similarity.
Embeddings represent text numerically.

Chunk 2:
Docker packages applications into containers.
Containers provide consistent deployment environments.
```

### Semantic similarity

First, split text into sentences.

Generate an embedding for each sentence:

```math
e_i = Embedding(s_i)
```

Calculate cosine similarity between neighboring sentences:

```math
Similarity(e_i,e_{i+1}) =
\frac{e_i \cdot e_{i+1}}
{\|e_i\|\|e_{i+1}\|}
```

A semantic distance can be defined as:

```math
D_i = 1 - Similarity(e_i,e_{i+1})
```

If the distance is sufficiently high, it may indicate a topic boundary.

### Implementation

```python
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def semantic_chunking(
    sentences,
    threshold=0.35
):
    if not sentences:
        return []

    embeddings = model.encode(
        sentences,
        normalize_embeddings=True
    )

    chunks = []
    current_chunk = [sentences[0]]

    for index in range(1, len(sentences)):
        similarity = np.dot(
            embeddings[index - 1],
            embeddings[index]
        )

        distance = 1 - similarity

        if distance > threshold:
            chunks.append(" ".join(current_chunk))
            current_chunk = []

        current_chunk.append(sentences[index])

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
```

### Important limitations

- Similarity thresholds are model- and dataset-dependent.
- Neighboring sentences can be related despite low similarity.
- Similar sentences may discuss different entities or contexts.
- Embedding generation increases preprocessing cost.
- A semantic boundary is not necessarily a useful retrieval boundary.

### Advanced semantic chunking

Production implementations can use:

- Sliding windows of multiple sentences.
- Percentile-based distance thresholds.
- Local similarity smoothing.
- Minimum and maximum chunk sizes.
- Section boundaries as hard constraints.
- Embedding models optimized for the corpus language.

Do not use one universal threshold for every dataset.

---

## 10. Agentic Chunking

Agentic chunking uses an LLM or agent to make decisions about document segmentation.

The model analyzes content and identifies meaningful topic boundaries.

### Workflow

```text
Document
   |
   v
Split into manageable passages
   |
   v
LLM analyzes topics
   |
   v
Identifies semantic boundaries
   |
   v
Creates chunk groups
   |
   v
Validates chunk sizes
   |
   v
Stores chunks and metadata
```

### Example prompt

```text
You are a document segmentation system.

Analyze the supplied text.

Requirements:
1. Identify coherent topics.
2. Preserve complete sentences.
3. Do not separate a heading from its section.
4. Keep tables and their explanations together.
5. Preserve important definitions.
6. Respect the target token range.
7. Return structured JSON with:
   - chunk_id
   - topic
   - content
   - start_position
   - end_position

Do not rewrite or summarize the original content.
```

### Advantages

- Can identify complex semantic boundaries.
- Can understand relationships across paragraphs.
- Can handle irregular document structures.
- Useful for heterogeneous knowledge bases.

### Disadvantages

- Expensive compared with deterministic splitting.
- Slower preprocessing.
- Can hallucinate or omit text.
- Output can vary between model versions.
- Requires strict validation.

### Critical production rule

For knowledge-preserving RAG, verify that every source span is represented. Do not silently accept LLM-generated rewritten content as an exact replacement for source text.

Agentic chunking is useful when document complexity justifies its additional cost.

---

## 11. Document-Specific Chunking

Different document types require different segmentation strategies.

### 11.1 PDF chunking

Recommended approach:

1. Extract text and page numbers.
2. Detect headings and sections.
3. Identify tables and figures.
4. Preserve page metadata.
5. Split oversized sections into paragraphs and sentences.

Useful metadata:

```python
{
    "source": "research-paper.pdf",
    "page": 12,
    "section": "Methodology",
    "chunk_type": "paragraph"
}
```

### 11.2 HTML chunking

Preserve DOM structure.

Example:

```html
<h1>RAG Architecture</h1>
<h2>Retriever</h2>
<p>The retriever searches relevant documents.</p>
<h2>Generator</h2>
<p>The generator produces the final answer.</p>
```

Use headings to establish section context.

### 11.3 Markdown chunking

Use heading hierarchy:

```text
# H1
## H2
### H3
```

Keep headings associated with their content.

### 11.4 Code chunking

Do not split code arbitrarily.

Prefer:

- Functions.
- Classes.
- Methods.
- Modules.
- API definitions.
- Related comments and docstrings.

Example:

```python
{
    "text": "def retrieve_documents(query): ...",
    "metadata": {
        "language": "python",
        "symbol": "retrieve_documents",
        "chunk_type": "function",
        "file_path": "retrieval.py"
    }
}
```

For code retrieval, preserve imports and relevant class context where necessary.

### 11.5 Table chunking

Tables should preserve their headers with their rows.

Bad:

```text
Chunk 1:
Name | Price | Quantity

Chunk 2:
Laptop | 50000 | 5
Phone | 20000 | 10
```

Better:

```text
Chunk 1:
Table: Product Inventory
Columns: Name | Price | Quantity

Laptop | 50000 | 5
Phone | 20000 | 10
```

For large tables, split by rows while repeating the table title and column headers.

### 11.6 Conversational data chunking

For chat logs, preserve:

- Speaker.
- Message order.
- Conversation ID.
- Timestamps.
- Related turns.
- Tool call and tool result relationships.

Avoid separating a question from its answer when the relationship is important.

---

## 12. Parent-Child Chunking

Parent-child chunking uses two levels of segmentation.

- Parent chunks contain larger sections.
- Child chunks contain smaller, focused segments.

### Architecture

```text
Document
   |
   v
Parent Section
   |
   +-------------------+
   |                   |
   v                   v
Child Chunk 1      Child Chunk 2
   |                   |
   v                   v
Child Embedding     Child Embedding
   |                   |
   +---------+---------+
             |
             v
        Vector Search
             |
             v
     Retrieve Child Match
             |
             v
       Fetch Parent
             |
             v
    Return Parent Context
```

### Example

Parent:

```text
Section: Vector Database

A vector database stores embeddings and associated
metadata. It supports similarity search and filtering.

Common systems include specialized vector databases
and relational databases with vector extensions.
```

Children:

```text
Child 1:
A vector database stores embeddings and associated metadata.

Child 2:
It supports similarity search and filtering.

Child 3:
Common systems include specialized vector databases
and relational databases with vector extensions.
```

### Implementation

```python
def create_parent_child_chunks(
    text,
    parent_size=2000,
    child_size=500
):
    parents = fixed_size_chunking(
        text,
        chunk_size=parent_size
    )

    result = []

    for parent_id, parent in enumerate(parents):
        children = fixed_size_chunking(
            parent,
            chunk_size=child_size
        )

        for child_id, child in enumerate(children):
            result.append({
                "text": child,
                "parent_id": parent_id,
                "child_id": child_id,
                "parent_text": parent
            })

    return result
```

This example uses character sizes for simplicity. A production implementation should use tokenizer-based sizes and stable parent IDs.

### Advantages

- Retrieves focused child chunks.
- Provides broader context through parent retrieval.
- Helps prevent context fragmentation.
- Useful for large technical documents.

### Disadvantages

- Requires additional storage or parent-document lookup.
- Parent sections may contain irrelevant information.
- Retrieval and expansion need careful token budgeting.

---

## 13. Late Chunking

Late chunking is an embedding strategy in which the model first processes a larger context and generates token-level representations. Chunk embeddings are then pooled from the contextualized token representations.

This differs from ordinary chunk-first embedding.

### Traditional chunking

```text
Document
   |
   v
Split into chunks
   |
   +-----> Embed Chunk 1
   |
   +-----> Embed Chunk 2
   |
   +-----> Embed Chunk 3
```

Each chunk is embedded independently.

### Late chunking

```text
Full Document
      |
      v
Long-context embedding model
      |
      v
Contextualized token embeddings
      |
      v
Apply chunk boundaries
      |
      v
Pool token embeddings per chunk
      |
      v
Chunk vectors
```

### Mathematical concept

Let the contextualized token embeddings be:

```math
H = [h_1,h_2,\ldots,h_n]
```

For a chunk covering token positions $`a`$ to $`b`$:

```math
e_{chunk} =
\frac{1}{b-a+1}
\sum_{i=a}^{b} h_i
```

The resulting vector contains information influenced by the larger document context.

### Advantages

- Can preserve contextual relationships across chunk boundaries.
- Helps resolve references that depend on earlier text.
- Useful for long documents and contextual retrieval.

### Disadvantages

- Requires compatible embedding-model architecture.
- Needs token-level hidden representations.
- Higher memory and computation requirements.
- Not supported by every embedding API.

Late chunking is not simply ordinary chunking performed after embedding. It requires a model and pipeline designed to expose contextualized token embeddings.

---

## 14. Token-Based Chunking

Token-based chunking controls chunk length using tokenizer output instead of character count.

This is more reliable when model input limits are expressed in tokens.

### Why token-based chunking?

Character counts vary significantly across:

- Languages.
- Code.
- Numbers.
- Special characters.
- URLs.
- Structured data.

### Example with tiktoken

```python
import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

def token_count(text: str):
    return len(encoding.encode(text))


def token_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    tokens = encoding.encode(text)
    step = chunk_size - overlap

    chunks = []

    for start in range(0, len(tokens), step):
        chunk_tokens = tokens[start:start + chunk_size]

        if not chunk_tokens:
            continue

        chunks.append(
            encoding.decode(chunk_tokens)
        )

        if start + chunk_size >= len(tokens):
            break

    return chunks
```

### Important

Use the tokenizer appropriate to the embedding model where possible. The example tokenizer is not a universal tokenizer for all embedding models.

---

## 15. Comparing Chunking Strategies

| Strategy                | Semantic awareness        | Complexity   | Best application            |
| ----------------------- | ------------------------- | ------------ | --------------------------- |
| Fixed-size              | Low                       | Low          | Simple text                 |
| Fixed-size with overlap | Low                       | Low          | Continuous text             |
| Sentence-based          | Medium                    | Low          | Articles                    |
| Paragraph-based         | Medium                    | Low          | Reports                     |
| Recursive               | Medium                    | Medium       | General-purpose RAG         |
| Structure-aware         | High structural awareness | Medium–High | Documentation               |
| Semantic                | High                      | High         | Topic-rich documents        |
| Agentic                 | High, model-dependent     | Very High    | Complex documents           |
| Parent-child            | Hierarchical              | Medium–High | Large knowledge bases       |
| Late chunking           | Contextual embeddings     | High         | Long-context retrieval      |
| Token-based             | Depends on boundary logic | Medium       | Model-constrained pipelines |

**Important distinction:** Token-based chunking describes how size is measured. Semantic, recursive, and structure-aware chunking describe how boundaries are selected. These techniques can be combined.

---

## 16. How to Choose Chunk Size

There is no universally optimal chunk size.

It depends on:

- Document type.
- Query complexity.
- Embedding model.
- Retrieval method.
- LLM context window.
- Desired answer granularity.
- Whether parent context is available.

### Initial experimental ranges

| Content type            | Initial chunk-size experiment |
| ----------------------- | ----------------------------: |
| Short FAQ               |               100–250 tokens |
| General articles        |               250–500 tokens |
| Technical documentation |               300–700 tokens |
| Research papers         |               400–800 tokens |
| Long policy sections    |             500–1,000 tokens |
| Code                    |       Function or class based |

These are starting ranges for experiments, not fixed rules.

### Chunk size trade-off

Smaller chunks:

- More precise retrieval candidates.
- More embedding records.
- Less surrounding context.
- Greater risk of fragmented answers.

Larger chunks:

- More contextual information.
- Fewer embedding records.
- Greater risk of irrelevant content.
- Potentially lower retrieval precision.

### Experimental procedure

Test multiple configurations:

```python
chunk_sizes = [200, 300, 500, 700, 1000]
overlaps = [0, 50, 100]
```

Evaluate the same query dataset against every configuration.

Do not select a chunk size based only on intuition.

---

## 17. Chunk Metadata Design

Metadata is critical for traceability, filtering, and retrieval.

### Recommended schema

```python
chunk = {
    "chunk_id": "doc123_chunk_004",
    "document_id": "doc123",

    "text": "The retriever searches relevant documents.",

    "metadata": {
        "source": "rag-guide.pdf",
        "file_type": "pdf",
        "page_start": 4,
        "page_end": 4,
        "section": "Retrieval",
        "chunk_type": "paragraph",
        "language": "en",
        "token_count": 120,
        "parent_id": "doc123_section_02",
        "chunk_index": 4,
        "content_hash": "sha256-hash",
        "version": 1
    }
}
```

### Important metadata fields

| Field        | Purpose                      |
| ------------ | ---------------------------- |
| chunk_id     | Unique chunk identity        |
| document_id  | Original document reference  |
| source       | File or source URL           |
| page_start   | Starting page                |
| page_end     | Ending page                  |
| section      | Document section             |
| chunk_type   | Paragraph, table, code, etc. |
| language     | Language identification      |
| token_count  | Token measurement            |
| parent_id    | Parent-child relationship    |
| chunk_index  | Ordering                     |
| content_hash | Duplicate detection          |
| version      | Document revision tracking   |

Never put large or unnecessary metadata into the embedding text. Keep metadata as structured fields.

---

## 18. Chunk Quality Validation

A chunking pipeline should validate its output before embedding.

### Validation checks

1. No empty chunks.
2. No chunks exceed the configured token limit.
3. No important headings are detached.
4. Tables preserve their headers.
5. Code blocks preserve syntax boundaries.
6. Metadata references the original source.
7. Chunks retain source order.
8. Overlap is within the configured limit.
9. No unexpected source content is lost.
10. Duplicate chunks are detected.

### Example validator

```python
def validate_chunks(
    chunks,
    max_tokens,
    tokenizer_count
):
    errors = []

    for index, chunk in enumerate(chunks):
        text = chunk.get("text", "")

        if not text.strip():
            errors.append(
                f"Chunk {index}: empty content"
            )
            continue

        count = tokenizer_count(text)

        if count > max_tokens:
            errors.append(
                f"Chunk {index}: {count} tokens exceeds limit"
            )

        if not chunk.get("document_id"):
            errors.append(
                f"Chunk {index}: missing document_id"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors
    }
```

---

## 19. Chunking Evaluation Metrics

Chunking should be evaluated through downstream retrieval performance, not merely chunk size.

### Retrieval metrics

**Precision@K**

Measures the proportion of retrieved chunks that are relevant.

```math
Precision@K =
\frac{\text{Relevant retrieved chunks}}
{\text{Total retrieved chunks}}
```

**Recall@K**

Measures the proportion of relevant chunks successfully retrieved.

```math
Recall@K =
\frac{\text{Relevant retrieved chunks}}
{\text{Total relevant chunks}}
```

**F1 Score**

```math
F1 =
2 \times
\frac{Precision \times Recall}
{Precision + Recall}
```

**MRR**

Mean Reciprocal Rank measures how highly the first relevant result appears.

```math
MRR =
\frac{1}{|Q|}
\sum_{q \in Q}
\frac{1}{rank_q}
```

**nDCG@K**

Measures ranking quality while accounting for graded relevance.

### Operational metrics

| Metric                   | What it measures                   |
| ------------------------ | ---------------------------------- |
| Average chunk tokens     | Typical chunk size                 |
| Maximum chunk tokens     | Largest chunk                      |
| Chunks per document      | Segmentation density               |
| Embedding cost           | Indexing expense                   |
| Indexing latency         | Processing time                    |
| Retrieval latency        | Search speed                       |
| Duplicate retrieval rate | Redundant context                  |
| Context utilization      | How much retrieved context is used |

### Experiment table

| Experiment | Chunk size | Overlap | Precision@5 | Recall@5 |
| ---------- | ---------: | ------: | ----------: | -------: |
| A          |        200 |       0 |     Measure |  Measure |
| B          |        300 |      50 |     Measure |  Measure |
| C          |        500 |     100 |     Measure |  Measure |
| D          |        700 |     100 |     Measure |  Measure |
| E          |       1000 |     150 |     Measure |  Measure |

Fill this table using a labeled evaluation dataset. Do not treat example configurations as measured results.

---

## 20. Production Optimization Techniques

### 20.1 Preserve semantic boundaries

Prefer paragraph, sentence, heading, and structural boundaries over arbitrary character cuts.

### 20.2 Use adaptive chunk sizes

Use different segmentation rules for:

- FAQs.
- Tables.
- Code.
- Research papers.
- Policies.
- Chat logs.

### 20.3 Deduplicate overlapping chunks

Use content hashes or similarity-based deduplication carefully.

Do not remove chunks merely because their text overlaps; adjacent chunks can contain distinct context.

### 20.4 Use parent-child retrieval

Retrieve focused child chunks, then expand into parent context when necessary.

### 20.5 Preserve source offsets

Store character or token offsets so retrieved content can be traced to the original document.

### 20.6 Use batch embedding

Batch multiple chunks into embedding requests within the provider's documented input limits.

### 20.7 Version the chunking pipeline

Record:

- Chunking strategy.
- Chunk size.
- Overlap.
- Parser version.
- Tokenizer version.
- Embedding model.
- Document version.

When chunking rules change, re-index affected documents and retain a safe rollback path.

### 20.8 Cache deterministic processing

Cache parsing and chunking results using a key derived from:

```text
Document content hash
+ Parser version
+ Chunking configuration
+ Processing version
```

This prevents unnecessary reprocessing.

---

## 21. Common Chunking Mistakes

| Mistake                    | Consequence               | Correction                         |
| -------------------------- | ------------------------- | ---------------------------------- |
| Very small chunks          | Context fragmentation     | Test larger chunks                 |
| Very large chunks          | Irrelevant context        | Reduce size or use child retrieval |
| No overlap                 | Boundary information loss | Test controlled overlap            |
| Excessive overlap          | Redundant results         | Reduce overlap                     |
| Character count only       | Token-limit violations    | Use model tokenizer                |
| Ignoring headings          | Lost hierarchy            | Structure-aware parsing            |
| Splitting tables           | Missing column meaning    | Preserve headers                   |
| Splitting code arbitrarily | Broken code context       | AST or syntax-aware splitting      |
| No metadata                | Poor traceability         | Add source metadata                |
| No evaluation              | Untested assumptions      | Benchmark with real queries        |
| LLM rewriting source       | Information loss          | Preserve original text and offsets |

---

## 22. Recommended Production Architecture

A practical enterprise RAG pipeline can combine several strategies.

```text
                    Source Documents
                           |
                           v
                    Document Parsing
                           |
                           v
                 Structure Identification
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          Markdown       PDF           Code
             |             |             |
             v             v             v
        Heading-aware  Layout-aware   AST-aware
          Chunking       Chunking      Chunking
             |             |             |
             +-------------+-------------+
                           |
                           v
                  Recursive Token Split
                           |
                           v
                  Chunk Quality Checks
                           |
                           v
                   Metadata Enrichment
                           |
                           v
                    Parent-Child Links
                           |
                           v
                    Embedding Generation
                           |
                           v
                     Vector Database
                           |
                           v
                   Hybrid Retrieval
```

### Recommended baseline

For a general-purpose RAG system:

1. Parse documents while preserving structure.
2. Split using heading and paragraph boundaries.
3. Recursively split oversized sections.
4. Enforce a tokenizer-based maximum size.
5. Add controlled overlap only where useful.
6. Preserve source metadata and offsets.
7. Evaluate retrieval quality.
8. Add semantic or parent-child chunking when measurements justify it.

This is a stronger starting point than applying one fixed-size splitter to every document.

---

## 23. Complete Practical Project

### Project: Configurable RAG Chunking Engine

**Objective:** Build a reusable chunking module that supports multiple strategies.

### Folder structure

```text
rag-chunking-engine/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   │
│   ├── chunking/
│   │   ├── __init__.py
│   │   ├── fixed.py
│   │   ├── recursive.py
│   │   ├── sentence.py
│   │   ├── semantic.py
│   │   ├── structure.py
│   │   ├── parent_child.py
│   │   └── validator.py
│   │
│   ├── models/
│   │   └── chunk.py
│   │
│   └── utils/
│       ├── tokenizer.py
│       └── metadata.py
│
├── tests/
│   ├── test_fixed.py
│   ├── test_recursive.py
│   ├── test_semantic.py
│   └── test_validator.py
│
├── data/
│   └── sample.md
│
├── requirements.txt
└── README.md
```

### Requirements

```text
numpy
sentence-transformers
spacy
tiktoken
pytest
```

Install:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Chunk model

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    token_count: int
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
```

### Strategy interface

```python
from abc import ABC, abstractmethod

class ChunkingStrategy(ABC):

    @abstractmethod
    def split(self, text: str) -> list[str]:
        pass
```

### Fixed strategy

```python
class FixedChunker(ChunkingStrategy):

    def __init__(self, chunk_size=500):
        self.chunk_size = chunk_size

    def split(self, text):
        if self.chunk_size <= 0:
            raise ValueError("Invalid chunk size")

        return [
            text[i:i + self.chunk_size]
            for i in range(0, len(text), self.chunk_size)
            if text[i:i + self.chunk_size].strip()
        ]
```

### Recursive strategy

```python
class RecursiveChunker(ChunkingStrategy):

    def __init__(self, chunk_size=500):
        self.chunk_size = chunk_size

    def split(self, text):
        return recursive_split(
            text,
            chunk_size=self.chunk_size
        )
```

### Main application

```python
from app.chunking.fixed import FixedChunker
from app.chunking.recursive import RecursiveChunker

def main():
    with open(
        "data/sample.md",
        "r",
        encoding="utf-8"
    ) as file:
        text = file.read()

    strategy = RecursiveChunker(
        chunk_size=500
    )

    chunks = strategy.split(text)

    for index, chunk in enumerate(chunks):
        print(f"\nCHUNK {index + 1}")
        print(chunk)

if __name__ == "__main__":
    main()
```

The snippets illustrate the module boundaries; wire each class to its corresponding file and add the tokenizer, metadata, and validation implementations before treating the engine as production-ready.

---

## 24. Interview Questions

### Beginner

1. What is chunking in RAG?
2. Why do we need chunking?
3. What is chunk size?
4. What is chunk overlap?
5. What is fixed-size chunking?
6. What is sentence-based chunking?
7. What is recursive text splitting?
8. What is token-based chunking?

### Intermediate

9. Compare character-based and token-based chunking.
10. Explain semantic chunking.
11. Why can excessive overlap hurt retrieval?
12. What is structure-aware chunking?
13. How do you chunk PDF documents?
14. How do you preserve tables during chunking?
15. What is parent-child chunking?
16. How does chunk size affect precision and recall?

### Advanced

17. Explain late chunking.
18. Compare semantic and agentic chunking.
19. How would you design a chunking pipeline for enterprise documentation?
20. How would you evaluate chunking strategies?
21. How do you preserve document offsets and provenance?
22. How would you chunk source code?
23. How do you prevent duplicate retrieval from overlapping chunks?
24. How would you re-index a large knowledge base after changing chunking rules?
25. How would you optimize chunking for multilingual RAG?

### Scenario-based questions

**Scenario 1:** A user asks a question whose answer spans two adjacent paragraphs. Retrieval returns only one paragraph. How would you improve the pipeline?

Expected discussion:

- Controlled overlap.
- Parent-child retrieval.
- Larger contextual windows.
- Query-time adjacent chunk expansion.
- Retrieval evaluation.

**Scenario 2:** A PDF contains tables with financial values. Retrieved chunks contain values but not their column headings. What is the issue?

Expected discussion:

- Table structure was lost during parsing.
- Preserve table headers.
- Repeat headers when splitting rows.
- Attach page and table metadata.

**Scenario 3:** A RAG application retrieves technically relevant chunks but misses important context. What would you investigate?

Expected discussion:

- Chunk size.
- Semantic boundaries.
- Heading context.
- Parent-child retrieval.
- Embedding model.
- Retrieval ranking.
- Query formulation.

---

## 25. Practical Assignments

### Assignment 1 — Basic chunking

Implement:

- Fixed-size chunking.
- Overlap-based chunking.
- Sentence-based chunking.
- Paragraph-based chunking.

### Assignment 2 — Recursive chunking

Build a recursive splitter that:

- Preserves paragraphs where possible.
- Falls back to sentence boundaries.
- Enforces maximum token limits.
- Supports configurable overlap.

### Assignment 3 — Semantic chunking

Use a sentence embedding model to:

- Embed sentences.
- Calculate adjacent semantic distances.
- Detect candidate topic boundaries.
- Compare multiple threshold configurations.

### Assignment 4 — Document-aware chunking

Process:

- PDF.
- Markdown.
- HTML.
- Python source code.
- CSV tables.

Preserve document-specific metadata.

### Assignment 5 — Benchmarking

Create a labeled question-answer dataset.

Compare at least five chunking configurations using:

- Precision@5.
- Recall@5.
- MRR.
- nDCG@5.
- Indexing latency.
- Embedding cost.

Explain which configuration performs best and why.

---

## 26. Final Revision Checklist

- [ ] Understand chunking and its role in RAG.
- [ ] Understand character size versus token size.
- [ ] Implement fixed-size chunking.
- [ ] Implement overlap-based chunking.
- [ ] Understand sentence and paragraph chunking.
- [ ] Implement recursive splitting.
- [ ] Understand structure-aware chunking.
- [ ] Understand semantic chunking.
- [ ] Understand agentic chunking.
- [ ] Understand parent-child retrieval.
- [ ] Understand late chunking.
- [ ] Handle tables and code.
- [ ] Design chunk metadata.
- [ ] Validate chunk boundaries.
- [ ] Measure retrieval precision and recall.
- [ ] Benchmark different chunk sizes.
- [ ] Understand production re-indexing.

---

## 27. References and Further Reading

- [LangChain — Text Splitters](https://docs.langchain.com/oss/python/integrations/splitters)
- [LlamaIndex — Node Parser and Text Splitters](https://docs.llamaindex.ai/)
- [Hugging Face — Tokenizers](https://huggingface.co/docs/tokenizers/index)
- [Sentence Transformers](https://sbert.net/)
- [spaCy — Linguistic Features](https://spacy.io/usage/linguistic-features)
- [Late Chunking Research](https://arxiv.org/abs/2409.04701)
- [OpenAI — Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)

**Key takeaway:** Chunking is not merely splitting text into equal pieces. It is a retrieval-engineering decision that determines how information is represented, indexed, retrieved, and supplied to the language model. A strong RAG system combines document structure, token-aware boundaries, metadata, and empirical retrieval evaluation.
