# 03. Document Ingestion

> **Goal:** Master document ingestion for production-grade RAG systems, including data connectors, document loading, parsing, OCR, normalization, metadata extraction, deduplication, incremental ingestion, validation, and failure recovery.

---

## 1. What Is Document Ingestion?

Document ingestion is the process of collecting data from different sources and converting it into a structured, searchable representation that can be used by a RAG pipeline.

A RAG system cannot retrieve useful information if its source documents are incomplete, incorrectly parsed, duplicated, outdated, or poorly structured.

Document ingestion is therefore one of the most important stages of RAG engineering.

### 1.1 Ingestion pipeline

```mermaid
flowchart TD
    A[Data Sources] --> B[Source Connectors]
    B --> C[File Detection]
    C --> D[File Validation]
    D --> E[Document Parsing]
    E --> F[Text and Structure Extraction]
    F --> G[Normalization]
    G --> H[Metadata Extraction]
    H --> I[Deduplication]
    I --> J[Document Validation]
    J --> K[Document Store]
    K --> L[Chunking Pipeline]
    L --> M[Embedding Pipeline]
    M --> N[Vector Database]
```

### 1.2 Main objectives

- Collect documents from multiple sources.
- Extract text and meaningful document structure.
- Preserve headings, tables, page numbers, and references.
- Remove irrelevant noise.
- Extract metadata.
- Detect duplicate documents.
- Track document changes.
- Validate content before indexing.
- Support incremental updates.
- Handle parsing failures safely.

---

## 2. Supported Document Sources

A production RAG system may ingest data from multiple formats and systems.

### 2.1 File-based sources

| Format     | Extension          | Typical ingestion method       |
| ---------- | ------------------ | ------------------------------ |
| PDF        | `.pdf`           | PyMuPDF, Docling               |
| Word       | `.docx`          | python-docx, Docling           |
| Text       | `.txt`           | Python file reader             |
| Markdown   | `.md`            | Markdown parser                |
| CSV        | `.csv`           | Pandas, CSV parser             |
| Excel      | `.xlsx`          | openpyxl, Pandas               |
| JSON       | `.json`          | Python JSON parser             |
| XML        | `.xml`           | ElementTree, lxml              |
| HTML       | `.html`          | BeautifulSoup                  |
| PowerPoint | `.pptx`          | python-pptx                    |
| EPUB       | `.epub`          | EPUB parser                    |
| Images     | `.png`, `.jpg` | OCR or vision-based extraction |

### 2.2 Enterprise sources

- Google Drive
- SharePoint
- Confluence
- Notion
- GitHub repositories
- PostgreSQL
- MongoDB
- S3-compatible object storage
- Internal REST APIs
- Enterprise knowledge bases

### 2.3 Source connector architecture

A connector is responsible for retrieving content from a particular source.

```mermaid
flowchart TD
    A[Ingestion Orchestrator] --> B[Connector Interface]
    B --> C[PDF Connector]
    B --> D[Drive Connector]
    B --> E[Database Connector]
    B --> F[Web Connector]
    B --> G[GitHub Connector]
    C --> H[Normalized Document]
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I[Common Processing Pipeline]
```

A common document interface allows the downstream pipeline to work independently of the original source.

---

## 3. Document Data Model

Before processing documents, define a consistent internal representation.

### 3.1 Normalized document schema

```python
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    document_id: str
    content: str
    source: str
    file_name: str
    content_type: str

    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str | None = None
    version: int = 1
    status: str = "pending"
```

### 3.2 Example document

```python
document = Document(
    document_id="doc-001",
    content="Retrieval-Augmented Generation combines...",
    source="internal-knowledge-base",
    file_name="rag-guide.pdf",
    content_type="application/pdf",
    metadata={
        "title": "RAG Guide",
        "author": "Engineering",
        "page_number": 1,
        "department": "AI"
    }
)
```

### 3.3 Why a normalized schema matters

Without normalization:

- Every connector produces a different data structure.
- Downstream processing becomes tightly coupled to source formats.
- Metadata handling becomes inconsistent.
- Testing becomes more difficult.
- Changing document loaders affects multiple components.

Use a stable internal document contract between ingestion and processing stages.

---

## 4. File Detection and Validation

Before parsing, identify whether the uploaded file is supported and safe to process.

### 4.1 Validation requirements

Validate:

1. File extension.
2. MIME type.
3. File signature or magic bytes.
4. File size.
5. File readability.
6. File integrity.
7. Encryption or password protection.
8. Archive expansion limits, where applicable.
9. Malware scanning requirements.
10. Processing timeout limits.

Never trust the extension supplied by the client.

### 4.2 Supported file validation

```python
from pathlib import Path

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".html"
}


def validate_extension(file_path: str) -> bool:
    extension = Path(file_path).suffix.lower()
    return extension in ALLOWED_EXTENSIONS


def validate_file_size(
    file_path: str,
    max_size_mb: int = 25
) -> bool:
    size = Path(file_path).stat().st_size
    return size <= max_size_mb * 1024 * 1024
```

This is a basic validation example. Production systems should also validate MIME types and file signatures, handle exceptions, and scan untrusted uploads.

### 4.3 File size limits

Large files can cause:

- Memory exhaustion.
- Excessive parsing time.
- Worker starvation.
- High OCR costs.
- Queue backlogs.

Use configurable limits and process large documents asynchronously.

---

## 5. PDF Document Ingestion

PDF is one of the most common formats in enterprise RAG systems.

However, extracting text from a PDF is more complicated than reading a plain-text file.

### 5.1 PDF categories

| PDF type        | Characteristics           | Processing approach      |
| --------------- | ------------------------- | ------------------------ |
| Text-based PDF  | Contains selectable text  | Text extraction          |
| Scanned PDF     | Contains page images      | OCR                      |
| Hybrid PDF      | Contains text and images  | Text extraction plus OCR |
| Structured PDF  | Contains complex layouts  | Layout-aware parsing     |
| Table-heavy PDF | Contains important tables | Table extraction         |
| Encrypted PDF   | Requires credentials      | Authorized decryption    |

### 5.2 Extract text using PyMuPDF

Install:

```bash
pip install pymupdf
```

Implementation:

```python
import pymupdf


def extract_pdf(file_path: str) -> list[dict]:
    pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            pages.append({
                "page_number": page_number,
                "content": text
            })

    return pages
```

Usage:

```python
pages = extract_pdf("documents/rag-guide.pdf")

for page in pages:
    print(f"Page: {page['page_number']}")
    print(page["content"][:500])
```

### 5.3 Preserve page-level metadata

Do not combine all PDF pages into one string if page-level citations are important.

Preserve:

- Page number.
- Document ID.
- Source path.
- Section heading.
- Extraction method.
- Extraction timestamp.

### 5.4 Extract layout information

A PDF may contain:

- Multiple columns.
- Headers and footers.
- Tables.
- Footnotes.
- Captions.
- Images.
- Sidebars.

Plain text extraction may not preserve reading order.

For complex PDFs, consider layout-aware parsers such as Docling or Unstructured.

### 5.5 Detect scanned PDFs

A simple heuristic is to compare extracted text length with page count.

```python
import pymupdf


def detect_text_sparse_pdf(file_path: str) -> list[int]:
    pages_needing_ocr = []

    with pymupdf.open(file_path) as pdf:
        for index, page in enumerate(pdf):
            text = page.get_text("text").strip()

            if len(text) < 30:
                pages_needing_ocr.append(index + 1)

    return pages_needing_ocr
```

This is only a heuristic. A page with a diagram or table may contain little text without being scanned.

### 5.6 OCR processing

OCR means Optical Character Recognition.

It converts text present in images into machine-readable text.

Common tools:

- Tesseract OCR
- PaddleOCR
- EasyOCR
- Cloud OCR services
- Document AI services

Example with Tesseract:

```bash
pip install pytesseract pillow pymupdf
```

```python
import pymupdf
import pytesseract
from PIL import Image
from io import BytesIO


def ocr_pdf_page(file_path: str, page_index: int) -> str:
    with pymupdf.open(file_path) as pdf:
        page = pdf[page_index]

        pixmap = page.get_pixmap(
            matrix=pymupdf.Matrix(2, 2),
            alpha=False
        )

        image = Image.open(
            BytesIO(pixmap.tobytes("png"))
        )

        return pytesseract.image_to_string(image)
```

### 5.7 OCR quality issues

OCR may introduce:

- Incorrect characters.
- Missing punctuation.
- Broken words.
- Incorrect table ordering.
- Confusion between similar characters.
- Incorrect mathematical symbols.

For high-quality RAG, evaluate OCR output against representative source documents.

---

## 6. Word Document Ingestion

DOCX documents often contain more structure than plain text.

They can include:

- Headings.
- Paragraphs.
- Tables.
- Hyperlinks.
- Lists.
- Headers and footers.
- Images.
- Footnotes.

### 6.1 Extract paragraphs

Install:

```bash
pip install python-docx
```

```python
from docx import Document


def extract_docx(file_path: str) -> list[str]:
    doc = Document(file_path)

    paragraphs = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    return paragraphs
```

### 6.2 Extract tables

```python
from docx import Document


def extract_docx_tables(file_path: str) -> list[list[list[str]]]:
    doc = Document(file_path)

    extracted_tables = []

    for table in doc.tables:
        rows = []

        for row in table.rows:
            rows.append([
                cell.text.strip()
                for cell in row.cells
            ])

        extracted_tables.append(rows)

    return extracted_tables
```

### 6.3 Preserve headings

Headings are important because they establish document hierarchy.

Example:

```text
Document: Database Architecture

Heading 1: Database Systems
    Heading 2: Relational Databases
        Paragraph: ...
    Heading 2: NoSQL Databases
        Paragraph: ...
```

A structure-aware parser should preserve this hierarchy instead of flattening everything into unstructured text.

---

## 7. HTML and Web Ingestion

Web content often contains navigation elements and irrelevant text.

Typical noise includes:

- Menus.
- Advertisements.
- Cookie banners.
- Navigation bars.
- Footers.
- Related article links.
- Tracking elements.

### 7.1 Extract HTML text

Install:

```bash
pip install beautifulsoup4 requests
```

```python
import requests
from bs4 import BeautifulSoup


def extract_html(url: str) -> str:
    response = requests.get(
        url,
        timeout=15,
        headers={
            "User-Agent": "RAGKnowledgeBot/1.0"
        }
    )

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    for element in soup([
        "script",
        "style",
        "nav",
        "footer",
        "header"
    ]):
        element.decompose()

    return soup.get_text(
        separator="\n",
        strip=True
    )
```

### 7.2 Production considerations

The example above is a basic parser, not a complete web crawler.

A production web ingestion system should consider:

- Robots exclusion rules and applicable terms.
- Domain allowlists.
- URL canonicalization.
- Redirect handling.
- Crawl depth.
- Rate limits.
- JavaScript-rendered pages.
- Content freshness.
- Duplicate URLs.
- SSRF protection.
- HTML size limits.

### 7.3 URL canonicalization

The following URLs may refer to the same resource:

```text
https://example.com/article
https://example.com/article/
https://example.com/article?utm_source=newsletter
```

Canonicalization removes irrelevant URL differences while preserving meaningful query parameters.

Do not blindly remove all query parameters because some websites use them to identify content.

---

## 8. CSV and Excel Ingestion

Structured data needs different handling from ordinary prose.

### 8.1 CSV extraction

```python
import csv


def extract_csv(file_path: str) -> list[dict]:
    records = []

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            records.append(dict(row))

    return records
```

### 8.2 Excel extraction

Install:

```bash
pip install openpyxl
```

```python
from openpyxl import load_workbook


def extract_excel(file_path: str) -> dict:
    workbook = load_workbook(
        file_path,
        read_only=True,
        data_only=True
    )

    extracted = {}

    for sheet in workbook.worksheets:
        rows = list(sheet.iter_rows(values_only=True))

        if not rows:
            continue

        extracted[sheet.title] = rows

    workbook.close()

    return extracted
```

### 8.3 Convert rows into searchable documents

Example source:

| Product  | Category    | Price |
| -------- | ----------- | ----: |
| Laptop A | Electronics | 65000 |
| Laptop B | Electronics | 72000 |

Normalized representation:

```text
Product: Laptop A
Category: Electronics
Price: 65000

Product: Laptop B
Category: Electronics
Price: 72000
```

Preserve column names and units. Avoid creating chunks that contain values without their associated column labels.

### 8.4 Structured data retrieval

For relational or highly structured data, SQL queries may be more appropriate than embedding every row.

A RAG architecture can combine:

- SQL retrieval for exact structured queries.
- Vector retrieval for semantic document queries.
- LLM generation for combining results.

---

## 9. JSON and XML Ingestion

### 9.1 JSON extraction

```python
import json


def extract_json(file_path: str):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)
```

### 9.2 Flatten nested JSON

Input:

```json
{
  "employee": {
    "name": "Alex",
    "department": "Engineering",
    "skills": ["Python", "RAG"]
  }
}
```

A searchable representation:

```text
Employee Name: Alex
Department: Engineering
Skills: Python, RAG
```

### 9.3 XML extraction

```python
import xml.etree.ElementTree as ET


def extract_xml(file_path: str) -> str:
    tree = ET.parse(file_path)
    root = tree.getroot()

    return ET.tostring(
        root,
        encoding="unicode"
    )
```

For production systems, validate XML parsing configuration and disable unsafe external entity resolution when using parsers that support it.

---

## 10. Image and Multimodal Document Ingestion

Some documents contain valuable information in images, charts, diagrams, and screenshots.

Text-only extraction may discard this information.

### 10.1 Multimodal ingestion pipeline

```mermaid
flowchart TD
    A[Document] --> B[Page Rendering]
    B --> C[Layout Detection]
    C --> D[Text Extraction]
    C --> E[Image Extraction]
    C --> F[Table Extraction]
    D --> G[Text Representation]
    E --> H[OCR or Vision Model]
    F --> I[Structured Table Representation]
    H --> J[Multimodal Representation]
    G --> K[Unified Document]
    I --> K
    J --> K
```

### 10.2 Image ingestion methods

| Method                 | Purpose                           |
| ---------------------- | --------------------------------- |
| OCR                    | Extract text from images          |
| Image captioning       | Generate image descriptions       |
| Vision-language models | Interpret visual content          |
| Object detection       | Identify objects                  |
| Table extraction       | Recover table structure           |
| Diagram parsing        | Identify relationships and labels |

### 10.3 Image metadata

```python
image_metadata = {
    "document_id": "doc-101",
    "image_id": "img-004",
    "page_number": 7,
    "image_type": "architecture_diagram",
    "source": "system-design.pdf",
    "description": "Microservices communication diagram"
}
```

Store a reference to the original image and its page location so the answer can cite the original evidence.

---

## 11. Text Normalization and Cleaning

Extracted text often contains noise.

### 11.1 Common normalization tasks

- Unicode normalization.
- Whitespace normalization.
- Line-ending normalization.
- Removal of repeated page headers.
- Removal of repeated page footers.
- Handling broken words.
- Removing empty lines.
- Preserving meaningful punctuation.
- Preserving code formatting.
- Preserving mathematical expressions.

### 11.2 Unicode normalization

```python
import unicodedata


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)
```

Unicode normalization helps maintain consistent representations of equivalent characters.

### 11.3 Whitespace normalization

```python
import re


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
```

### 11.4 Header and footer removal

Repeated headers and footers can reduce retrieval quality.

A practical approach:

1. Extract text from every page.
2. Identify repeated lines.
3. Compare line frequency across pages.
4. Confirm whether repeated lines are headers or footers.
5. Remove only verified noise.

Do not remove a repeated line simply because it occurs frequently. It might be a section title, legal notice, or important warning.

### 11.5 Preserve code and technical notation

For technical documents, preserve:

- Code blocks.
- Function names.
- API routes.
- Configuration keys.
- Mathematical notation.
- Version numbers.
- File paths.
- Identifiers.

For example:

```text
POST /api/v1/documents/{document_id}/ingest
```

Aggressive cleaning that removes `/`, `{}`, `_`, or punctuation may damage the information.

---

## 12. Metadata Extraction

Metadata provides information about the document beyond its textual content.

### 12.1 Metadata categories

| Category       | Examples                  |
| -------------- | ------------------------- |
| Identity       | document_id, chunk_id     |
| Source         | filename, URL, connector  |
| Structure      | page, heading, section    |
| Temporal       | created_at, updated_at    |
| Ownership      | author, department        |
| Classification | category, tags            |
| Security       | tenant_id, access_groups  |
| Processing     | parser, extraction_status |
| Versioning     | version, content_hash     |

### 12.2 Metadata extraction example

```python
from pathlib import Path
from datetime import datetime, timezone


def build_metadata(file_path: str) -> dict:
    path = Path(file_path)
    stat = path.stat()

    return {
        "file_name": path.name,
        "extension": path.suffix.lower(),
        "file_size": stat.st_size,
        "modified_at": datetime.fromtimestamp(
            stat.st_mtime,
            tz=timezone.utc
        ).isoformat(),
        "ingested_at": datetime.now(
            timezone.utc
        ).isoformat()
    }
```

### 12.3 Metadata vs content

Do not confuse metadata with document content.

For example:

```python
{
    "content": "RAG combines retrieval with generation.",
    "metadata": {
        "source": "rag-guide.pdf",
        "page_number": 4,
        "department": "engineering"
    }
}
```

The content contains the information being searched. Metadata describes its origin and properties.

---

## 13. Deduplication

Duplicate documents increase storage costs and can distort retrieval rankings.

### 13.1 Types of duplicates

| Type                 | Description                             |
| -------------------- | --------------------------------------- |
| Exact duplicate      | Identical file contents                 |
| Near duplicate       | Slightly modified content               |
| Version duplicate    | Different versions of the same document |
| URL duplicate        | Same content under different URLs       |
| Chunk duplicate      | Identical extracted chunks              |
| Formatting duplicate | Same content with different formatting  |

### 13.2 Hash-based deduplication

```python
import hashlib


def calculate_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def is_duplicate(
    content: bytes,
    existing_hashes: set[str]
) -> bool:
    digest = calculate_hash(content)

    return digest in existing_hashes
```

SHA-256 detects exact byte-level duplicates.

For extracted text, calculate a normalized content hash separately.

### 13.3 Near-duplicate detection

Near duplicates require more advanced techniques:

- MinHash.
- Locality-Sensitive Hashing.
- SimHash.
- Shingling.
- Embedding similarity.

Example:

```text
Document A:
RAG retrieves external knowledge before generating an answer.

Document B:
Retrieval augmented generation fetches external information
before producing a response.
```

These documents are semantically similar but not byte-identical.

Use near-duplicate detection carefully. Similar documents may contain important differences, such as updated policies or revised figures.

---

## 14. Document Versioning and Change Detection

Enterprise knowledge changes over time.

A RAG system must avoid returning obsolete information.

### 14.1 Version tracking

```python
document_record = {
    "document_id": "policy-001",
    "version": 4,
    "content_hash": "sha256:example",
    "status": "published",
    "updated_at": "2026-12-15T10:30:00Z"
}
```

### 14.2 Change detection pipeline

```mermaid
flowchart TD
    A[New Source Document] --> B[Calculate Content Hash]
    B --> C{Hash Changed?}
    C -->|No| D[Skip Reprocessing]
    C -->|Yes| E[Parse Document]
    E --> F[Generate New Chunks]
    F --> G[Generate Embeddings]
    G --> H[Upsert New Version]
    H --> I[Remove Stale Chunks]
    I --> J[Update Document Manifest]
```

### 14.3 Important versioning strategies

- Stable document IDs.
- Versioned content hashes.
- Chunk-level IDs.
- Source revision tracking.
- Soft deletion.
- Atomic index updates.
- Rollback support.

### 14.4 Avoid partial document updates

If a document has 100 chunks and processing fails after updating 40, the index can become inconsistent.

Safer approaches include:

1. Process the new version separately.
2. Validate all extracted chunks.
3. Generate all required embeddings.
4. Write the new version.
5. Atomically switch the active version.
6. Retire the old version after successful activation.

The exact atomicity mechanism depends on the storage system.

---

## 15. Incremental Ingestion

Incremental ingestion processes only new or changed content.

### 15.1 Full ingestion vs incremental ingestion

| Full ingestion                | Incremental ingestion                 |
| ----------------------------- | ------------------------------------- |
| Processes all documents       | Processes changed documents           |
| Simple initial implementation | Requires change detection             |
| Higher repeated compute cost  | Lower repeated compute cost           |
| Useful for initial indexing   | Useful for production synchronization |

### 15.2 Incremental ingestion workflow

1. Retrieve the source document list.
2. Compare source revision or content hash.
3. Identify new documents.
4. Identify updated documents.
5. Identify deleted documents.
6. Process changed documents.
7. Update the document store.
8. Update the vector index.
9. Record ingestion status.

### 15.3 Change tracking fields

```python
sync_state = {
    "source_id": "sharepoint-site-01",
    "document_id": "doc-101",
    "source_revision": "revision-15",
    "content_hash": "sha256:example",
    "last_successful_sync": "2026-12-20T12:00:00Z"
}
```

Use source-native revision IDs or change tokens when available. They can be more efficient than repeatedly downloading and hashing every file.

---

## 16. Asynchronous Ingestion Architecture

Large document collections should not block API requests while parsing and indexing.

### 16.1 Queue-based architecture

```mermaid
flowchart TD
    A[Client Upload] --> B[API Service]
    B --> C[Validate File]
    C --> D[Create Ingestion Job]
    D --> E[Message Queue]
    E --> F[Worker]
    F --> G[Parse]
    G --> H[Normalize]
    H --> I[Metadata]
    I --> J[Chunk]
    J --> K[Embed]
    K --> L[Store]
    L --> M[Update Job Status]
    M --> N[Client Status API]
```

### 16.2 Why use a queue?

- Decouples uploads from processing.
- Supports retries.
- Enables horizontal worker scaling.
- Prevents long-running API requests.
- Handles ingestion spikes.
- Supports failure isolation.

### 16.3 Job status model

```python
job = {
    "job_id": "ingest-1001",
    "document_id": "doc-101",
    "status": "processing",
    "stage": "embedding",
    "progress": 75,
    "retry_count": 0,
    "error": None
}
```

Possible states:

```text
PENDING
VALIDATING
PARSING
NORMALIZING
CHUNKING
EMBEDDING
INDEXING
COMPLETED
FAILED
CANCELLED
```

### 16.4 Retry strategy

Use exponential backoff for transient failures.

\[
delay_n = \min(delay_{max}, delay_0 \times 2^n)
\]

For example, retry delays may increase from 1 second to 2, 4, and 8 seconds.

Add jitter to reduce synchronized retries.

Do not retry permanent failures such as unsupported file formats indefinitely.

### 16.5 Idempotency

A repeated job should not create duplicate documents or chunks.

Use:

- Stable job identifiers.
- Stable document identifiers.
- Stable chunk identifiers.
- Upsert operations.
- Content hashes.
- Transactional job state updates.

---

## 17. Ingestion Error Handling

### 17.1 Common errors

| Error              | Possible cause            | Handling                     |
| ------------------ | ------------------------- | ---------------------------- |
| Unsupported format | File type not allowed     | Reject                       |
| Corrupted file     | Invalid document          | Quarantine or reject         |
| OCR failure        | Image or OCR engine issue | Retry or manual review       |
| Empty extraction   | Scanned or malformed file | OCR or investigate           |
| Encoding error     | Unsupported encoding      | Detect and decode safely     |
| Timeout            | Large or complex document | Retry with bounded resources |
| Embedding failure  | Provider unavailable      | Retry                        |
| Storage failure    | Database unavailable      | Retry                        |
| Permission error   | Connector access expired  | Refresh credentials or alert |
| Duplicate file     | Repeated upload           | Skip or version              |

### 17.2 Dead-letter queue

A dead-letter queue stores jobs that cannot be processed successfully after the retry policy is exhausted.

It supports:

- Failure inspection.
- Manual retry.
- Error classification.
- Operational auditing.
- Root-cause analysis.

Do not silently discard failed ingestion jobs.

### 17.3 Ingestion observability

Track:

- Documents received.
- Documents processed.
- Documents rejected.
- Parsing failure rate.
- OCR failure rate.
- Average processing time.
- Embedding throughput.
- Queue depth.
- Retry count.
- Indexing failures.
- Stale document count.

Use structured logs and trace identifiers to connect each document to its ingestion job.

---

## 18. Production Security

Document ingestion is an important security boundary because uploaded documents and external sources are untrusted.

### 18.1 File upload security

- Allowlist supported formats.
- Validate actual file signatures.
- Enforce file-size limits.
- Scan uploaded files where appropriate.
- Store uploads outside public web roots.
- Use random server-generated filenames.
- Restrict worker filesystem permissions.
- Apply CPU, memory, and execution-time limits.
- Protect against archive bombs.
- Avoid executing uploaded content.

### 18.2 Web ingestion security

A web crawler or URL ingestion API can introduce Server-Side Request Forgery (SSRF).

Defenses include:

- Allowlist permitted domains.
- Block private and loopback IP ranges.
- Validate DNS resolution.
- Revalidate redirect destinations.
- Restrict outbound network access.
- Limit response sizes and timeouts.
- Block unsupported protocols.
- Avoid trusting user-provided URLs.

### 18.3 Tenant isolation

Every document and chunk should carry tenant ownership information.

```python
chunk_metadata = {
    "tenant_id": "tenant-001",
    "document_id": "doc-101",
    "chunk_id": "chunk-001",
    "access_groups": ["engineering"]
}
```

The retrieval layer must enforce tenant and user permissions. Never rely solely on metadata supplied by the client.

### 18.4 Sensitive information

Consider:

- Personal information.
- API keys.
- Credentials.
- Internal financial data.
- Confidential business documents.
- Regulated information.

Apply data minimization, access control, encryption, retention policies, and appropriate redaction.

---

## 19. Complete Ingestion Pipeline Example

The following is a small, extensible baseline for text-based ingestion.

### 19.1 Installation

```bash
pip install pymupdf python-docx
```

### 19.2 Implementation

```python
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import unicodedata

import pymupdf
from docx import Document as WordDocument


SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".pdf",
    ".docx"
}


def calculate_hash(content: str) -> str:
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_text(path: Path) -> list[dict]:
    content = path.read_text(encoding="utf-8-sig")

    return [{
        "content": content,
        "page_number": None
    }]


def load_pdf(path: Path) -> list[dict]:
    pages = []

    with pymupdf.open(path) as pdf:
        for index, page in enumerate(pdf, start=1):
            pages.append({
                "content": page.get_text("text"),
                "page_number": index
            })

    return pages


def load_docx(path: Path) -> list[dict]:
    doc = WordDocument(path)

    content = "\n\n".join(
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    )

    return [{
        "content": content,
        "page_number": None
    }]


def load_document(file_path: str) -> dict:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported document format")

    extension = path.suffix.lower()

    if extension == ".pdf":
        pages = load_pdf(path)
    elif extension == ".docx":
        pages = load_docx(path)
    else:
        pages = load_text(path)

    normalized_pages = []

    for page in pages:
        normalized_pages.append({
            "content": normalize_text(page["content"]),
            "page_number": page["page_number"]
        })

    full_content = "\n\n".join(
        page["content"]
        for page in normalized_pages
    )

    if not full_content.strip():
        raise ValueError("No text extracted from document")

    stat = path.stat()

    return {
        "document_id": calculate_hash(
            str(path.resolve())
        )[:24],
        "file_name": path.name,
        "content_type": extension,
        "content_hash": calculate_hash(full_content),
        "content": full_content,
        "pages": normalized_pages,
        "metadata": {
            "file_size": stat.st_size,
            "modified_at": datetime.fromtimestamp(
                stat.st_mtime,
                tz=timezone.utc
            ).isoformat(),
            "ingested_at": datetime.now(
                timezone.utc
            ).isoformat()
        },
        "status": "parsed"
    }


if __name__ == "__main__":
    result = load_document("data/rag-guide.pdf")

    print(json.dumps(
        {
            "document_id": result["document_id"],
            "file_name": result["file_name"],
            "content_hash": result["content_hash"],
            "page_count": len(result["pages"]),
            "content_length": len(result["content"]),
            "status": result["status"]
        },
        indent=2
    ))
```

### 19.3 Important implementation limitations

This example is a learning baseline, not a complete production ingestion service.

Before production deployment, add:

- Actual file signature and MIME validation.
- OCR for scanned PDF pages.
- Layout-aware extraction.
- Table and image processing.
- Secure temporary-file management.
- Stable source-native document IDs.
- Database persistence.
- Version-aware updates and deletions.
- Async workers and job tracking.
- Retry and dead-letter handling.
- Tenant-aware access controls.
- Resource limits and observability.

The example uses a path-derived document identifier for simplicity. Production systems should use stable source IDs or persisted identifiers rather than treating a local path as permanent identity.

---

## 20. Recommended Project Structure

```text
rag-system/
│
├── app/
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── manager.py
│   │   ├── registry.py
│   │   │
│   │   ├── connectors/
│   │   │   ├── local_file.py
│   │   │   ├── web.py
│   │   │   ├── database.py
│   │   │   └── cloud_storage.py
│   │   │
│   │   ├── parsers/
│   │   │   ├── pdf_parser.py
│   │   │   ├── docx_parser.py
│   │   │   ├── html_parser.py
│   │   │   ├── csv_parser.py
│   │   │   ├── excel_parser.py
│   │   │   └── image_parser.py
│   │   │
│   │   ├── processors/
│   │   │   ├── normalizer.py
│   │   │   ├── metadata.py
│   │   │   ├── deduplicator.py
│   │   │   └── validator.py
│   │   │
│   │   ├── versioning/
│   │   │   ├── hashing.py
│   │   │   ├── change_detector.py
│   │   │   └── manifest.py
│   │   │
│   │   └── workers/
│   │       ├── ingestion_worker.py
│   │       ├── retry.py
│   │       └── dead_letter.py
│   │
│   ├── chunking/
│   ├── embeddings/
│   ├── retrieval/
│   ├── storage/
│   └── api/
│
├── data/
├── tests/
├── scripts/
├── requirements.txt
└── README.md
```

---

## 21. Testing Document Ingestion

Create a test corpus containing different document types.

| Test               | Expected behavior           |
| ------------------ | --------------------------- |
| Valid PDF          | Text extracted              |
| Scanned PDF        | OCR path triggered          |
| Corrupted PDF      | Controlled failure          |
| Valid DOCX         | Paragraphs extracted        |
| DOCX with tables   | Table structure preserved   |
| Empty file         | Rejected                    |
| Unsupported format | Rejected                    |
| Duplicate document | Duplicate detected          |
| Updated document   | New version processed       |
| Deleted document   | Stale index entries removed |
| Large file         | Resource limits enforced    |
| Malicious URL      | Request blocked             |

### 21.1 Unit testing example

```python
from app.ingestion.processors.normalizer import (
    normalize_text
)


def test_normalize_text():
    source = "Hello   World\r\n\r\n\r\nRAG"

    result = normalize_text(source)

    assert result == "Hello World\n\nRAG"
```

### 21.2 Integration testing

Test the complete flow:

```text
Upload
  ↓
Validate
  ↓
Parse
  ↓
Normalize
  ↓
Extract Metadata
  ↓
Deduplicate
  ↓
Store Document
  ↓
Chunk
  ↓
Embed
  ↓
Index
  ↓
Retrieve and Verify
```

Verify not only that ingestion succeeds, but also that the resulting content can be retrieved accurately.

---

## 22. Interview Questions

### Fundamentals

1. What is document ingestion in RAG?
2. Why is ingestion separate from retrieval?
3. What is a document loader?
4. What is the difference between parsing and normalization?
5. Why should metadata be preserved?

### Parsing

6. How do you extract text from PDFs?
7. What is OCR?
8. How do you detect scanned PDFs?
9. Why can PDF text extraction produce incorrect reading order?
10. How would you extract tables from DOCX and PDF?
11. How would you ingest HTML pages?
12. How should structured CSV data be represented?

### Data quality

13. What is document normalization?
14. What is exact deduplication?
15. How does near-duplicate detection work?
16. What is a content hash?
17. How do you handle document versioning?
18. How do you prevent stale content from being retrieved?

### Production engineering

19. Why use asynchronous ingestion?
20. What is a dead-letter queue?
21. How do you make ingestion idempotent?
22. How do you handle partial indexing failures?
23. How would you process one million documents?
24. How do you implement incremental ingestion?
25. How do you monitor ingestion quality?

### Security

26. How do you protect a document upload endpoint?
27. What is SSRF in web ingestion?
28. How do you isolate tenant documents?
29. How do you handle confidential documents?
30. How do you defend ingestion workers against malicious files?

---

## 23. Practical Assignments

### Assignment 1: Multi-format document loader

Implement loaders for:

- PDF
- DOCX
- TXT
- Markdown
- HTML
- CSV

All loaders must return the same normalized document structure.

### Assignment 2: PDF OCR fallback

- Detect pages with insufficient extracted text.
- Render those pages as images.
- Run OCR.
- Preserve page numbers.
- Compare extracted text quality.

### Assignment 3: Metadata pipeline

Extract:

- File name.
- Source.
- Document ID.
- Page number.
- Content hash.
- Created timestamp.
- Updated timestamp.
- Document category.

### Assignment 4: Deduplication and versioning

- Implement SHA-256 hashing.
- Detect identical content.
- Detect changed documents.
- Maintain document versions.
- Remove stale chunks safely.

### Assignment 5: Asynchronous ingestion

Build:

- Upload endpoint.
- Job creation.
- Message queue.
- Background worker.
- Retry policy.
- Dead-letter queue.
- Job status endpoint.

### Assignment 6: Production ingestion security

Test:

- Unsupported files.
- Oversized uploads.
- Malformed files.
- Unauthorized source access.
- Unsafe URLs.
- Cross-tenant access attempts.

---

## 24. Chapter Completion Checklist

- [ ] Understand document ingestion architecture.
- [ ] Understand file-based and enterprise data sources.
- [ ] Design a normalized document schema.
- [ ] Validate file extensions, MIME types, and signatures.
- [ ] Extract PDF text using PyMuPDF.
- [ ] Understand scanned PDFs and OCR.
- [ ] Extract DOCX paragraphs and tables.
- [ ] Parse HTML safely.
- [ ] Ingest CSV and Excel data.
- [ ] Process JSON and XML.
- [ ] Understand multimodal ingestion.
- [ ] Normalize extracted text.
- [ ] Preserve technical notation and structure.
- [ ] Extract useful metadata.
- [ ] Implement exact and near-duplicate detection.
- [ ] Implement content hashing.
- [ ] Understand document versioning.
- [ ] Implement incremental ingestion.
- [ ] Understand asynchronous workers and queues.
- [ ] Implement retries and dead-letter handling.
- [ ] Apply ingestion security controls.
- [ ] Test ingestion quality and failure cases.

---

## 25. Official Documentation and References

### Document parsing

- PyMuPDF: https://pymupdf.readthedocs.io/
- python-docx: https://python-docx.readthedocs.io/
- Beautiful Soup: https://www.crummy.com/software/BeautifulSoup/bs4/doc/
- openpyxl: https://openpyxl.readthedocs.io/
- Python CSV: https://docs.python.org/3/library/csv.html
- Python XML: https://docs.python.org/3/library/xml.etree.elementtree.html

### OCR and document processing

- Tesseract OCR: https://github.com/tesseract-ocr/tesseract
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- Docling: https://docling-project.github.io/docling/
- Unstructured: https://docs.unstructured.io/

### RAG frameworks

- LangChain document loaders: https://docs.langchain.com/
- LlamaIndex ingestion: https://docs.llamaindex.ai/

### Security

- OWASP File Upload Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html
- OWASP SSRF Prevention Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html

---

## Final Takeaway

Document ingestion determines what knowledge enters your RAG system and how accurately that knowledge is represented.

A reliable ingestion pipeline must do more than extract text. It must preserve document structure, maintain provenance, detect changes, prevent duplication, handle failures, enforce security, and produce validated content for downstream indexing.

**Engineering principle:** Poor ingestion creates poor retrieval. Fix document quality and structure before attempting to optimize the embedding model or LLM


#### 03. Document Ingestion and Processing

> **Goal:** Build a reliable document ingestion pipeline that extracts, cleans, structures, validates, versions, and prepares documents for downstream RAG indexing.

#### 1. What Is Document Ingestion?

Document ingestion is the process of collecting information from different sources and transforming it into a standardized representation that can be processed by a RAG system.

A typical ingestion pipeline:

1. Connect to a data source.
2. Discover available documents.
3. Download or access document content.
4. Validate file type and size.
5. Extract text, tables, images, and structure.
6. Normalize extracted content.
7. Extract metadata.
8. Detect duplicates and document changes.
9. Split content into appropriate sections or chunks.
10. Store processed documents.
11. Send content to the embedding and indexing pipeline.

#### 1.1 Document ingestion architecture

```mermaid
flowchart TD
    A[Data Sources] --> B[Source Connectors]
    B --> C[Document Discovery]
    C --> D[Download and Validation]
    D --> E[File Type Detection]
    E --> F[Document Parser]
    F --> G[Text and Structure Extraction]
    G --> H[Normalization]
    H --> I[Metadata Extraction]
    I --> J[Deduplication]
    J --> K[Document Versioning]
    K --> L[Processed Document Store]
    L --> M[Chunking Pipeline]
    M --> N[Embedding Pipeline]
    N --> O[Vector Database]
```

#### 1.2 Why ingestion quality matters

Suppose an original document contains:

```text
Section 4: Authentication

JWT access tokens should have a short expiration period.

Refresh tokens should be rotated after successful use.
```

A poor parser might produce:

```text
Section 4 Authentication JWT access tokens short expiration
Refresh tokens rotated successful use
```

The extraction process has lost important grammatical relationships.

This can reduce retrieval quality and produce incorrect generated answers.

**Important:** Ingestion quality is an upstream dependency for every downstream RAG component.

---

#### 2. Supported Document Sources

A production RAG system may ingest information from multiple sources.

| Source      | Format                      | Extraction approach         |
| ----------- | --------------------------- | --------------------------- |
| PDF         | `.pdf`                    | PyMuPDF, pypdf              |
| Word        | `.docx`                   | python-docx                 |
| Excel       | `.xlsx`                   | openpyxl, pandas            |
| PowerPoint  | `.pptx`                   | python-pptx                 |
| Markdown    | `.md`                     | Markdown parser             |
| Text        | `.txt`                    | Python file handling        |
| HTML        | `.html`                   | BeautifulSoup               |
| Websites    | URL                         | HTTP client and HTML parser |
| CSV         | `.csv`                    | pandas                      |
| JSON        | `.json`                   | Python JSON parser          |
| XML         | `.xml`                    | XML parser                  |
| Images      | `.png`, `.jpg`          | OCR                         |
| Audio       | `.wav`, `.mp3`          | Speech-to-text              |
| Databases   | SQL records                 | Database connectors         |
| Source code | `.py`, `.js`, `.java` | Language-aware parsers      |

#### 2.1 Source connector architecture

A source connector is responsible for retrieving documents from an external system.

Examples:

- Local filesystem connector
- Google Drive connector
- SharePoint connector
- S3-compatible object storage connector
- GitHub repository connector
- Website crawler
- Database connector
- Internal API connector

A connector should provide:

- Source identification
- Document discovery
- Document retrieval
- Last-modified information
- Pagination
- Authentication
- Retry handling
- Permission metadata
- Change detection

Do not couple the document-processing pipeline to a single source provider.

---

#### 3. Project Setup

Create a Python environment:

```powershell
mkdir rag-ingestion
cd rag-ingestion

python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the initial dependencies:

```powershell
pip install pymupdf pypdf python-docx openpyxl pandas
pip install beautifulsoup4 lxml requests
pip install python-pptx
pip install pydantic python-dotenv
```

For OCR, install Tesseract separately using an appropriate installer for your operating system, then install its Python wrapper:

```powershell
pip install pytesseract pillow
```

For image processing:

```powershell
pip install pillow
```

For asynchronous HTTP processing:

```powershell
pip install httpx aiofiles
```

#### 3.1 Recommended project structure

```text
rag-ingestion/
│
├── app/
│   ├── connectors/
│   │   ├── base.py
│   │   ├── filesystem.py
│   │   ├── website.py
│   │   └── database.py
│   │
│   ├── parsers/
│   │   ├── base.py
│   │   ├── pdf_parser.py
│   │   ├── docx_parser.py
│   │   ├── excel_parser.py
│   │   ├── pptx_parser.py
│   │   ├── html_parser.py
│   │   ├── text_parser.py
│   │   └── image_parser.py
│   │
│   ├── extraction/
│   │   ├── text_extractor.py
│   │   ├── table_extractor.py
│   │   ├── image_extractor.py
│   │   └── ocr.py
│   │
│   ├── processing/
│   │   ├── normalizer.py
│   │   ├── cleaner.py
│   │   ├── metadata.py
│   │   ├── deduplicator.py
│   │   └── versioning.py
│   │
│   ├── pipeline/
│   │   ├── ingestion.py
│   │   ├── validation.py
│   │   └── jobs.py
│   │
│   ├── models/
│   │   └── document.py
│   │
│   └── config.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── rejected/
│
├── tests/
├── scripts/
├── requirements.txt
└── README.md
```

---

#### 4. Document Discovery and Validation

Before parsing, the system must identify which files should be processed.

#### 4.1 File discovery

```python
from pathlib import Path

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".html",
    ".csv",
    ".xlsx",
    ".pptx",
    ".json"
}


def discover_documents(directory: str):
    root = Path(directory)

    for file_path in root.rglob("*"):
        if (
            file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
        ):
            yield file_path


for path in discover_documents("data/raw"):
    print(path)
```

#### 4.2 File validation

Validate:

- File extension
- Actual file signature
- File size
- File readability
- Corruption
- Encryption
- Supported format
- Malware scanning requirements

Never trust the file extension alone. A file named `document.pdf` is not necessarily a valid PDF.

#### 4.3 Validation example

```python
from pathlib import Path

MAX_FILE_SIZE = 25 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".html"
}


def validate_file(file_path: str) -> None:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    if not path.is_file():
        raise ValueError("Input must be a file")

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file extension")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File exceeds maximum allowed size")

    if path.stat().st_size == 0:
        raise ValueError("Empty files are not accepted")
```

This is an initial validation layer, not a complete security scanner.

#### 4.4 Additional security controls

- Validate MIME type and file signatures.
- Scan uploaded files for malware.
- Limit decompressed archive sizes.
- Protect against path traversal.
- Avoid executing uploaded content.
- Parse untrusted files in isolated workers.
- Apply CPU, memory, and execution-time limits.
- Prevent unrestricted URL fetching and SSRF.
- Store uploaded files outside publicly accessible directories.

---

#### 5. PDF Document Extraction

PDFs are among the most common sources of enterprise knowledge.

However, PDFs are complicated because they can contain:

- Digitally generated text
- Scanned pages
- Tables
- Images
- Multi-column layouts
- Headers and footers
- Footnotes
- Mathematical expressions
- Embedded fonts
- Complex reading order

#### 5.1 PDF extraction using PyMuPDF

```python
import pymupdf


def extract_pdf(file_path: str) -> list[dict]:
    pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            pages.append({
                "page_number": page_number,
                "text": text
            })

    return pages


pages = extract_pdf("data/raw/guide.pdf")

for page in pages:
    print(page["page_number"])
    print(page["text"])
```

#### 5.2 Preserve page metadata

Do not merge all extracted pages into one anonymous text string.

Preserve:

```python
{
    "document_id": "doc-001",
    "page_number": 5,
    "text": "Extracted page content...",
    "source": "guide.pdf"
}
```

This allows later retrieval results to include accurate page citations.

#### 5.3 Detect scanned PDFs

Scanned PDFs often contain page images instead of an embedded text layer.

A simple diagnostic:

```python
import pymupdf


def inspect_pdf_text(file_path: str):
    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            print({
                "page": page_number,
                "characters": len(text),
                "needs_ocr_candidate": len(text) < 20
            })
```

A low character count is only a heuristic. A page may legitimately contain very little text.

#### 5.4 PDF OCR pipeline

```mermaid
flowchart TD
    A[PDF File] --> B[Extract Text Layer]
    B --> C{Sufficient Text?}
    C -->|Yes| D[Use Extracted Text]
    C -->|No| E[Render Page as Image]
    E --> F[Image Preprocessing]
    F --> G[OCR Engine]
    G --> H[Extracted Text]
    D --> I[Normalize]
    H --> I
```

#### 5.5 OCR with Tesseract

```python
import pymupdf
import pytesseract

from PIL import Image


def extract_pdf_with_ocr(file_path: str):
    extracted_pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if len(text) < 20:
                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2)
                )

                image = Image.frombytes(
                    "RGB",
                    [pixmap.width, pixmap.height],
                    pixmap.samples
                )

                text = pytesseract.image_to_string(image)

            extracted_pages.append({
                "page_number": page_number,
                "text": text,
                "extraction_method": (
                    "ocr" if len(page.get_text("text").strip()) < 20
                    else "text_layer"
                )
            })

    return extracted_pages
```

This example uses a basic fallback heuristic. A production implementation should separately record OCR confidence, language, extraction warnings, and page-level failures.

#### 5.6 OCR preprocessing

OCR quality can improve through:

- Deskewing
- Denoising
- Binarization
- Contrast adjustment
- Resolution improvement
- Rotation detection
- Image cropping
- Language configuration

#### 5.7 PDF tables

Tables should not be treated as ordinary paragraphs when their structure matters.

Original table:

| Service | Port | Purpose         |
| ------- | ---: | --------------- |
| Gateway | 5000 | API routing     |
| Auth    | 5001 | Authentication  |
| User    | 5002 | User management |

A poor extraction may produce:

```text
Service Port Purpose Gateway 5000 API routing Auth 5001 Authentication User 5002 User management
```

This makes relationships harder to retrieve.

A better normalized representation:

```text
Service: Gateway
Port: 5000
Purpose: API routing

Service: Auth
Port: 5001
Purpose: Authentication

Service: User
Port: 5002
Purpose: User management
```

For complex tables, use layout-aware extraction and validate the resulting row-column structure.

---

#### 6. Word Document Extraction

DOCX documents contain paragraphs, tables, headings, and other structured content.

#### 6.1 Extract paragraphs

```python
from docx import Document


def extract_docx(file_path: str):
    document = Document(file_path)

    content = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            content.append({
                "type": "paragraph",
                "style": paragraph.style.name,
                "text": text
            })

    return content
```

#### 6.2 Extract tables

```python
from docx import Document


def extract_docx_tables(file_path: str):
    document = Document(file_path)

    tables = []

    for table_index, table in enumerate(document.tables):
        rows = []

        for row in table.rows:
            rows.append([
                cell.text.strip()
                for cell in row.cells
            ])

        tables.append({
            "table_index": table_index,
            "rows": rows
        })

    return tables
```

#### 6.3 Preserve heading hierarchy

A heading hierarchy can be represented as:

```text
1. Backend Architecture
    1.1 API Gateway
        1.1.1 Authentication
        1.1.2 Rate Limiting
    1.2 Database Layer
```

Use document styles to identify headings when available.

**Important:** Basic `python-docx` extraction does not fully preserve every Word feature, such as complex layouts, text boxes, all headers and footers, or every embedded object. Use a more comprehensive document-processing solution when those elements are important.

---

#### 7. HTML and Website Extraction

Web pages contain both useful information and irrelevant elements.

Typical page elements:

- Navigation bars
- Headers
- Footers
- Sidebars
- Advertisements
- Article content
- Tables
- Code blocks
- Related links

#### 7.1 Extract HTML content

```python
from bs4 import BeautifulSoup


def extract_html(file_path: str):
    with open(file_path, "r", encoding="utf-8") as file:
        html = file.read()

    soup = BeautifulSoup(html, "html.parser")

    for element in soup([
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside"
    ]):
        element.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    return {
        "title": (
            soup.title.get_text(strip=True)
            if soup.title else None
        ),
        "text": main.get_text("\n", strip=True)
    }
```

This is a basic parser. Production website extraction often requires site-specific rules and layout-aware tools.

#### 7.2 Website crawling

A crawler retrieves pages and follows links.

A controlled crawler should implement:

- Domain allowlists
- URL normalization
- Robots Exclusion Protocol handling
- Request rate limits
- Crawl depth limits
- Duplicate URL detection
- Canonical URL handling
- Redirect handling
- Content-type validation
- Crawl timestamps

Avoid crawling arbitrary URLs without restrictions.

#### 7.3 URL normalization

These URLs may refer to the same resource:

```text
https://example.com/docs
https://example.com/docs/
https://example.com/docs?utm_source=mail
```

A canonicalization strategy can remove known tracking parameters and normalize trailing slashes.

However, do not remove query parameters that change the actual resource or its content.

#### 7.4 Website metadata

Store:

```python
website_document = {
    "source_url": "https://example.com/docs",
    "canonical_url": "https://example.com/docs/",
    "title": "Documentation",
    "crawl_timestamp": "2026-12-29T10:00:00Z",
    "content_type": "text/html"
}
```

---

#### 8. Excel, CSV, and Structured Data

Structured data should preserve relationships between columns and records.

#### 8.1 CSV extraction

```python
import pandas as pd


def extract_csv(file_path: str):
    dataframe = pd.read_csv(file_path)

    records = dataframe.to_dict(
        orient="records"
    )

    return records
```

Example:

```csv
employee_id,name,department,salary
101,Alice,Engineering,80000
102,Bob,Finance,70000
```

A record-oriented representation:

```text
employee_id: 101
name: Alice
department: Engineering
salary: 80000
```

#### 8.2 Excel extraction

```python
import pandas as pd


def extract_excel(file_path: str):
    workbook = pd.ExcelFile(file_path)

    result = {}

    for sheet_name in workbook.sheet_names:
        dataframe = pd.read_excel(
            workbook,
            sheet_name=sheet_name
        )

        result[sheet_name] = dataframe.to_dict(
            orient="records"
        )

    return result
```

#### 8.3 Structured data design decisions

For each table, decide whether to:

- Store records as structured database rows.
- Convert rows into searchable text.
- Use SQL or analytical query tools.
- Create embeddings for descriptions.
- Combine structured filtering with semantic retrieval.

Do not embed entire spreadsheets blindly. Numerical and relational questions are often better answered by structured query execution.

#### 8.4 Example: structured retrieval vs vector retrieval

Question:

```text
How many employees belong to Engineering?
```

This is naturally a database aggregation:

```sql
SELECT COUNT(*)
FROM employees
WHERE department = 'Engineering';
```

Question:

```text
What responsibilities does the Engineering department have?
```

This may require semantic retrieval from policy documents or department descriptions.

A production system may route questions to different retrieval mechanisms.

---

#### 9. PowerPoint Extraction

Presentations contain slide text, shapes, tables, and images.

```python
from pptx import Presentation


def extract_pptx(file_path: str):
    presentation = Presentation(file_path)

    slides = []

    for slide_number, slide in enumerate(
        presentation.slides,
        start=1
    ):
        slide_content = []

        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_content.append(shape.text.strip())

            if shape.has_table:
                for row in shape.table.rows:
                    slide_content.append(
                        " | ".join(
                            cell.text.strip()
                            for cell in row.cells
                        )
                    )

        slides.append({
            "slide_number": slide_number,
            "content": "\n".join(slide_content)
        })

    return slides
```

Preserve slide numbers and titles because they provide useful citation information.

Images, diagrams, and embedded charts may require additional extraction or multimodal processing.

---

#### 10. Image and Multimodal Extraction

Some documents contain information that cannot be represented by ordinary text extraction.

Examples:

- Architecture diagrams
- Flowcharts
- Screenshots
- Scanned tables
- Medical images
- Product diagrams
- Graphs and charts

#### 10.1 Image ingestion workflow

```mermaid
flowchart TD
    A[Document] --> B[Image Extraction]
    B --> C[Image Validation]
    C --> D[Image Preprocessing]
    D --> E[OCR or Vision Model]
    E --> F[Text and Visual Description]
    F --> G[Metadata Association]
    G --> H[Multimodal Index]
```

#### 10.2 OCR vs vision models

| OCR                               | Vision model                                    |
| --------------------------------- | ----------------------------------------------- |
| Extracts visible text             | Interprets visual content                       |
| Useful for scanned documents      | Useful for diagrams and images                  |
| Can preserve detected text        | Can describe relationships and visual structure |
| May struggle with complex layouts | May make visual interpretation errors           |

Use OCR when the primary requirement is accurate text extraction.

Use a vision model when visual relationships, diagrams, or scene information matter.

For critical information, validate model-generated descriptions against the original image.

#### 10.3 Preserve image references

Example:

```python
image_metadata = {
    "image_id": "img-101",
    "document_id": "doc-001",
    "page_number": 5,
    "image_path": "data/processed/doc-001/page-5.png",
    "description": "Microservices architecture diagram"
}
```

Do not discard the original image reference after extracting a textual description.

---

#### 11. Document Normalization

Normalization transforms extracted content into a consistent representation.

#### 11.1 Common normalization operations

- Unicode normalization
- Line-ending normalization
- Whitespace normalization
- Repeated header removal
- Footer removal
- Encoding correction
- Invalid character handling
- Heading normalization
- Table normalization
- Page boundary preservation

#### 11.2 Unicode normalization

Unicode can represent visually similar characters in different ways.

```python
import unicodedata


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)
```

NFC is a common normalization form for canonical composition.

Do not blindly remove non-ASCII characters. They may contain meaningful multilingual content.

#### 11.3 Whitespace normalization

```python
import re


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
```

#### 11.4 Cleaning without destroying meaning

Avoid operations such as:

- Removing all punctuation.
- Removing all numbers.
- Removing all special characters.
- Removing programming symbols.
- Removing mathematical operators.
- Removing section numbers.
- Removing table headers.

For example:

```text
C++ pointer -> nullptr
```

Removing punctuation can transform the technical meaning.

Likewise:

```text
HTTP 401 != HTTP 403
```

The inequality operator is meaningful.

---

#### 12. Metadata Extraction

Metadata describes the document and the context in which its content should be interpreted.

#### 12.1 Metadata categories

| Category   | Examples                          |
| ---------- | --------------------------------- |
| Identity   | document_id, source_id            |
| Content    | title, description, category      |
| Location   | page, section, heading            |
| Time       | created_at, updated_at            |
| Ownership  | owner, department                 |
| Security   | tenant_id, access_groups          |
| Processing | parser_version, extraction_method |
| Indexing   | embedding_model, index_version    |
| Quality    | OCR confidence, parsing warnings  |

#### 12.2 Document metadata model

```python
from pydantic import BaseModel
from typing import Optional


class DocumentMetadata(BaseModel):
    document_id: str
    title: str
    source: str

    file_type: str
    content_hash: str

    page_count: Optional[int] = None
    author: Optional[str] = None
    category: Optional[str] = None

    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    tenant_id: Optional[str] = None
    parser_version: str = "1.0"
```

#### 12.3 Metadata inheritance

Suppose a document has:

```text
Document:
    title = Backend Architecture
    department = Engineering

Section:
    heading = Authentication

Chunk:
    content = JWT refresh token rotation...
```

The chunk should retain the relevant document and section metadata.

```python
chunk_metadata = {
    "document_id": "doc-001",
    "title": "Backend Architecture",
    "department": "Engineering",
    "section": "Authentication",
    "chunk_id": "doc-001-section-auth-001"
}
```

Metadata inheritance should be explicit. Avoid overwriting chunk-specific values with document-level defaults unintentionally.

---

#### 13. Deduplication

Deduplication identifies repeated documents or repeated content.

Duplicates increase:

- Storage consumption
- Embedding costs
- Retrieval redundancy
- Indexing time
- Conflicting evidence

#### 13.1 Exact duplicate detection

Use a cryptographic content hash.

```python
import hashlib


def calculate_hash(content: str) -> str:
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


first = "RAG combines retrieval and generation."
second = "RAG combines retrieval and generation."

print(calculate_hash(first) == calculate_hash(second))
```

Identical normalized content produces the same hash.

#### 13.2 File hash vs content hash

| Hash                 | Purpose                          |
| -------------------- | -------------------------------- |
| Raw file hash        | Detect identical binary files    |
| Normalized text hash | Detect identical extracted text  |
| Page hash            | Detect unchanged pages           |
| Chunk hash           | Detect unchanged chunks          |
| Metadata fingerprint | Detect relevant metadata changes |

#### 13.3 Near-duplicate detection

Two documents may contain almost identical content with small changes.

Methods include:

- MinHash
- Locality-Sensitive Hashing (LSH)
- SimHash
- Shingling
- Embedding similarity

Do not use semantic similarity alone to delete documents. Two similar documents may contain different dates, prices, policies, or legal requirements.

A safe approach is to flag suspected duplicates for policy-based resolution rather than automatically discarding them.

---

#### 14. Document Versioning and Change Detection

Documents change over time.

Example:

```text
Version 1:
Refresh tokens expire after 7 days.

Version 2:
Refresh tokens expire after 14 days.
```

A RAG system must avoid retrieving obsolete information as if it were current.

#### 14.1 Versioning metadata

```python
version_record = {
    "document_id": "doc-001",
    "version": 2,
    "content_hash": "sha256-hash",
    "previous_version": 1,
    "status": "active",
    "updated_at": "2026-12-29T10:00:00Z"
}
```

#### 14.2 Versioning strategies

| Strategy               | Description                      |
| ---------------------- | -------------------------------- |
| Replace in place       | Replace old content              |
| Immutable versions     | Keep each version                |
| Active-version pointer | Retrieve only the active version |
| Temporal versioning    | Preserve validity periods        |
| Event-based updates    | Record each document change      |

For compliance-sensitive systems, retaining historical versions may be necessary.

#### 14.3 Incremental ingestion

Instead of processing the entire corpus repeatedly:

1. Discover documents.
2. Retrieve modification timestamps.
3. Calculate or compare content hashes.
4. Skip unchanged documents.
5. Process new documents.
6. Reprocess changed documents.
7. Remove stale chunks.
8. Mark deleted documents inactive.
9. Update the active index.

```mermaid
flowchart TD
    A[Document Discovery] --> B[Calculate Fingerprint]
    B --> C{Document Exists?}
    C -->|No| D[New Document]
    C -->|Yes| E{Content Changed?}
    E -->|No| F[Skip]
    E -->|Yes| G[Reprocess]
    D --> H[Extract and Normalize]
    G --> H
    H --> I[Update Document Store]
    I --> J[Update Chunk Index]
```

#### 14.4 Safe index updates

Avoid deleting the currently active version before the replacement is ready.

A safer process:

1. Create a new document version.
2. Extract and validate its content.
3. Generate new chunks and embeddings.
4. Write the new index records.
5. Verify indexing success.
6. Atomically switch the active-version pointer.
7. Retire old records according to retention policy.

This reduces the risk of temporarily losing searchable documents during updates.

---

#### 15. Canonical Document Representation

Different file formats should eventually produce a consistent internal representation.

#### 15.1 Why a canonical representation matters

Without standardization:

- Every parser has a different output format.
- Chunking logic becomes format-specific.
- Metadata handling becomes inconsistent.
- Retrieval becomes difficult to maintain.
- Testing becomes more complicated.

#### 15.2 Canonical document schema

```python
from pydantic import BaseModel
from typing import Any


class ExtractedDocument(BaseModel):
    document_id: str
    source_id: str
    source_uri: str | None = None

    title: str | None = None
    content: str

    file_type: str
    content_hash: str

    metadata: dict[str, Any] = {}

    extraction_method: str
    extraction_warnings: list[str] = []
```

Example output:

```json
{
  "document_id": "doc-001",
  "source_id": "filesystem-001",
  "source_uri": "data/raw/guide.pdf",
  "title": "Backend Architecture",
  "content": "Authentication is handled by the API gateway...",
  "file_type": "pdf",
  "content_hash": "sha256-value",
  "metadata": {
    "page_number": 3,
    "section": "Authentication"
  },
  "extraction_method": "pymupdf",
  "extraction_warnings": []
}
```

The schema is an application-level contract. Validate it consistently across all parsers.

---

#### 16. Parser Abstraction and Design Patterns

Use a common interface so different parsers can be substituted without rewriting the ingestion pipeline.

#### 16.1 Base parser

```python
from abc import ABC, abstractmethod


class BaseParser(ABC):

    @abstractmethod
    def parse(self, file_path: str) -> dict:
        pass
```

#### 16.2 PDF parser

```python
import pymupdf


class PDFParser(BaseParser):

    def parse(self, file_path: str) -> dict:
        pages = []

        with pymupdf.open(file_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                pages.append({
                    "page_number": page_number,
                    "text": page.get_text("text")
                })

        return {
            "file_type": "pdf",
            "pages": pages
        }
```

#### 16.3 Text parser

```python
class TextParser(BaseParser):

    def parse(self, file_path: str) -> dict:
        with open(
            file_path,
            "r",
            encoding="utf-8",
            errors="replace"
        ) as file:
            content = file.read()

        return {
            "file_type": "text",
            "content": content
        }
```

#### 16.4 Parser registry

```python
from pathlib import Path


class ParserRegistry:

    def __init__(self):
        self.parsers = {}

    def register(self, extension: str, parser):
        self.parsers[extension.lower()] = parser

    def get_parser(self, file_path: str):
        extension = Path(file_path).suffix.lower()

        parser = self.parsers.get(extension)

        if parser is None:
            raise ValueError(
                f"No parser registered for {extension}"
            )

        return parser
```

Usage:

```python
registry = ParserRegistry()

registry.register(".pdf", PDFParser())
registry.register(".txt", TextParser())

parser = registry.get_parser("guide.pdf")
result = parser.parse("guide.pdf")
```

This is an example of the Strategy and Registry patterns.

---

#### 17. Complete Ingestion Pipeline

The following example combines validation, parsing, normalization, and hashing.

```python
from pathlib import Path
import hashlib
import pymupdf
import re
import unicodedata


def sha256(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def ingest_pdf(file_path: str) -> dict:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError("Expected a PDF file")

    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            raw_text = page.get_text("text")
            normalized = normalize_text(raw_text)

            pages.append({
                "page_number": page_number,
                "text": normalized,
                "content_hash": sha256(normalized)
            })

    full_text = "\n\n".join(
        page["text"] for page in pages
    )

    return {
        "document_id": sha256(str(path.resolve())),
        "source": str(path),
        "file_type": "pdf",
        "content": full_text,
        "content_hash": sha256(full_text),
        "pages": pages,
        "page_count": len(pages)
    }


document = ingest_pdf("data/raw/guide.pdf")

print(document["document_id"])
print(document["page_count"])
print(document["content_hash"])
```

This is a learning implementation. A production pipeline also needs durable IDs, parser versioning, document metadata, OCR fallback, error isolation, persistence, and idempotent indexing.

---

#### 18. Asynchronous and Distributed Ingestion

Large document collections should not necessarily be processed inside the user's HTTP request.

A better architecture uses background jobs.

#### 18.1 Why background processing?

Document parsing and embedding can take substantial time.

If processing happens synchronously:

- API requests may time out.
- Workers remain occupied.
- Large uploads affect application responsiveness.
- Retries become difficult.
- Scaling is limited.

#### 18.2 Queue-based architecture

```mermaid
flowchart TD
    A[Upload API] --> B[File Storage]
    B --> C[Job Queue]
    C --> D[Ingestion Worker]
    D --> E[Parser]
    E --> F[Normalizer]
    F --> G[Chunker]
    G --> H[Embedding Worker]
    H --> I[Vector Database]
    D --> J[Job Status Store]
    H --> J
    J --> K[Client Status API]
```

#### 18.3 Job states

A useful state machine:

```text
QUEUED
  |
  v
VALIDATING
  |
  v
PARSING
  |
  v
NORMALIZING
  |
  v
CHUNKING
  |
  v
EMBEDDING
  |
  v
INDEXING
  |
  v
COMPLETED
```

Failure states:

```text
FAILED
RETRYING
CANCELLED
REJECTED
```

Record the current stage and error details for each job.

#### 18.4 Job record

```json
{
  "job_id": "job-001",
  "document_id": "doc-001",
  "status": "EMBEDDING",
  "progress": 70,
  "attempt": 2,
  "created_at": "2026-12-29T10:00:00Z",
  "updated_at": "2026-12-29T10:05:00Z",
  "error": null
}
```

#### 18.5 Retry strategy

Use exponential backoff:

\[
delay_n = \min(delay_{\max}, base \times 2^n)
\]

Add jitter to reduce synchronized retries.

Retry transient failures such as temporary network problems. Do not repeatedly retry permanent failures such as unsupported file formats.

#### 18.6 Idempotency

A job is idempotent when executing it repeatedly produces the same intended final state.

For ingestion, use stable identifiers:

```text
document_id + version + chunk_index
```

Or a deterministic chunk identifier derived from document identity, version, and chunk content.

Use idempotent upserts and transactional or staged index updates to avoid duplicate chunks.

---

#### 19. Data Quality and Ingestion Observability

A production ingestion pipeline needs measurable quality controls.

#### 19.1 Quality checks

| Check                 | What it detects                    |
| --------------------- | ---------------------------------- |
| Empty-content check   | Documents with no extracted text   |
| Character ratio       | Suspicious or corrupted extraction |
| Page count check      | Missing or unexpected pages        |
| OCR confidence        | Low-confidence text extraction     |
| Duplicate rate        | Repeated content                   |
| Parsing error rate    | Parser failures                    |
| Extraction coverage   | Missing expected content           |
| Metadata completeness | Missing required fields            |
| Processing duration   | Slow documents                     |
| Indexing success rate | Failed vector writes               |

#### 19.2 Ingestion metrics

Track:

```text
documents_discovered_total
documents_accepted_total
documents_rejected_total
documents_processed_total
documents_failed_total

pages_processed_total
chunks_created_total
duplicate_documents_total

ocr_pages_total
parser_errors_total
embedding_errors_total

ingestion_duration_seconds
document_processing_duration_seconds
indexing_duration_seconds
```

#### 19.3 Structured logging

Example:

```python
import logging

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("rag.ingestion")


def log_ingestion(document_id: str, status: str):
    logger.info(
        "document_ingestion",
        extra={
            "document_id": document_id,
            "status": status
        }
    )
```

In production, use structured logging compatible with your observability platform.

Avoid logging sensitive document contents, credentials, or personally identifiable information.

---

#### 20. Testing Document Ingestion

A parser that works on one PDF is not necessarily reliable.

#### 20.1 Test categories

| Test type        | Example                                 |
| ---------------- | --------------------------------------- |
| Unit test        | Normalization function                  |
| Parser test      | Extract a PDF page                      |
| Integration test | Upload through ingestion API            |
| Regression test  | Compare extraction against known output |
| Security test    | Reject malformed or oversized files     |
| Performance test | Process a large document                |
| Quality test     | Validate tables and page boundaries     |
| Idempotency test | Ingest the same document twice          |

#### 20.2 Pytest example

```python
from app.processing.normalizer import normalize_text


def test_normalize_text():
    source = "Hello\r\n\r\n\r\nWorld   "

    result = normalize_text(source)

    assert result == "Hello\n\nWorld"
```

#### 20.3 Parser regression tests

Maintain representative documents:

```text
tests/
└── fixtures/
    ├── simple.pdf
    ├── scanned.pdf
    ├── table-heavy.pdf
    ├── multi-column.pdf
    ├── sample.docx
    ├── sample.xlsx
    └── sample.html
```

For each fixture, store expected properties:

- Page count
- Required extracted phrases
- Expected headings
- Table row counts
- Metadata
- Warnings

Compare important extracted content rather than relying only on exact full-text equality. Some parser output can vary with library versions.

---

#### 21. Common Ingestion Failures and Solutions

| Problem                     | Root cause                 | Solution                                     |
| --------------------------- | -------------------------- | -------------------------------------------- |
| Empty PDF output            | Scanned PDF                | OCR fallback                                 |
| Broken reading order        | Multi-column layout        | Layout-aware extraction                      |
| Missing table relationships | Flattened table extraction | Structured table representation              |
| Duplicate documents         | Missing fingerprints       | Content hashing                              |
| Stale search results        | Old versions remain active | Version-aware indexing                       |
| Missing citations           | Page metadata discarded    | Preserve page and section metadata           |
| Corrupted characters        | Encoding issues            | Encoding detection and Unicode normalization |
| Slow ingestion              | Synchronous processing     | Background workers                           |
| Duplicate chunks            | Non-idempotent jobs        | Deterministic IDs and upserts                |
| OCR errors                  | Low-quality scans          | Image preprocessing and validation           |
| Missing permissions         | Incomplete source metadata | Permission-aware ingestion                   |
| Parser crashes              | Malformed files            | Isolated workers and error handling          |

---

#### 22. Advanced Topics

#### 22.1 Layout-aware document parsing

Traditional text extraction often ignores document layout.

Layout-aware parsing attempts to identify:

- Headings
- Paragraphs
- Tables
- Figures
- Captions
- Headers
- Footers
- Reading order

It is particularly useful for research papers, reports, financial documents, and complex PDFs.

#### 22.2 Semantic document structure

Instead of representing a document as one string, preserve its logical structure:

```text
Document
 ├── Title
 ├── Abstract
 ├── Section 1
 │    ├── Paragraph 1
 │    └── Paragraph 2
 ├── Section 2
 │    ├── Table 1
 │    └── Paragraph 3
 └── References
```

This structure can later improve section-aware chunking and citations.

#### 22.3 Knowledge extraction

Some ingestion systems extract entities and relationships:

```text
Entity: API Gateway
Entity: Authentication Service

Relationship:
API Gateway -> routes requests to -> Authentication Service
```

This structured information can support knowledge graphs and Graph RAG.

#### 22.4 Data lineage

Data lineage records where each extracted piece of information originated.

A chunk should be traceable to:

```text
Source
  -> Original Document
      -> Document Version
          -> Page
              -> Section
                  -> Chunk
```

This is essential for debugging, compliance, and citation verification.

#### 22.5 Retention and deletion

A production system should define how source documents, extracted text, embeddings, and cached content are deleted.

When a document is deleted or access is revoked:

1. Update its authorization or active status.
2. Prevent further retrieval immediately.
3. Remove or invalidate associated chunks.
4. Remove dependent cached responses.
5. Apply retention policies to historical versions.
6. Record the deletion event.

Do not rely on eventual vector deletion alone to enforce immediate access revocation.

---

#### 23. Recommended Engineering Decisions

For a first production-oriented implementation, use these defaults as starting points:

| Concern                 | Recommended starting approach                     |
| ----------------------- | ------------------------------------------------- |
| Document format         | Support PDF, DOCX, TXT, Markdown, HTML            |
| PDF parser              | PyMuPDF                                           |
| Scanned documents       | OCR fallback                                      |
| DOCX parser             | python-docx                                       |
| HTML parser             | BeautifulSoup                                     |
| Structured files        | pandas and dedicated parsers                      |
| Internal representation | Canonical document schema                         |
| Normalization           | Conservative Unicode and whitespace normalization |
| Metadata                | Document, page, section, source, tenant           |
| Duplicate detection     | SHA-256 content hashes                            |
| Versioning              | Immutable versions with active-version pointer    |
| Processing              | Background workers                                |
| Retry handling          | Exponential backoff with jitter                   |
| Index updates           | Idempotent, staged upserts                        |
| Quality                 | Parser regression tests and extraction metrics    |
| Security                | Validation, isolation, access controls            |

These are starting decisions, not universal requirements. Choose tools based on the formats, scale, security constraints, and quality expectations of the actual corpus.

---

#### 24. Interview Questions

#### Fundamentals

1. What is document ingestion in RAG?
2. Why is ingestion separate from retrieval?
3. What is the difference between a parser and a loader?
4. Why should we use a canonical document representation?
5. What is document normalization?
6. Why is metadata important?

#### Document processing

7. How do you extract text from PDFs?
8. What is the difference between text-based and scanned PDFs?
9. How does OCR work?
10. Why can PDF reading order be incorrect?
11. How would you extract tables from PDFs?
12. How would you preserve Word heading hierarchy?
13. How do you process Excel data for RAG?
14. When should structured data be queried instead of embedded?

#### Data quality

15. What is document deduplication?
16. What is the difference between file hashing and content hashing?
17. How do you detect near-duplicate documents?
18. How do you handle encoding errors?
19. How do you measure extraction quality?
20. How do you preserve citations during ingestion?

#### Production engineering

21. How do you design incremental ingestion?
22. How do you handle document versioning?
23. What is an idempotent ingestion job?
24. Why use a message queue?
25. How do you recover from failed parsing?
26. How do you process millions of documents?
27. How do you implement safe index replacement?
28. How do you support document deletion and access revocation?

#### System design

29. Design a multi-source document ingestion platform.
30. Design a PDF ingestion system supporting OCR.
31. Design an incremental ingestion system for a company knowledge base.
32. Design a fault-tolerant ingestion pipeline with background workers.
33. Design a document versioning system that prevents stale retrieval.
34. Design ingestion observability for a large RAG platform.

---

#### 25. Practical Projects

#### Project 1: Multi-format document loader

Build a parser supporting:

- PDF
- DOCX
- TXT
- Markdown
- HTML

Requirements:

- File validation
- Parser registry
- Unified output schema
- Metadata preservation
- Error handling

#### Project 2: OCR-enabled PDF ingestion

Build:

- PDF text extraction
- Scanned-page detection
- OCR fallback
- Page-level extraction metadata
- OCR quality reporting

Test with both digitally generated and scanned PDFs.

#### Project 3: Incremental ingestion engine

Implement:

- SHA-256 content hashing
- Duplicate detection
- Document versioning
- Stable chunk IDs
- Idempotent updates
- Document deletion

#### Project 4: Distributed ingestion service

Build:

- FastAPI upload endpoint
- File storage
- Redis-backed or message-broker-backed job queue
- Background workers
- Job status endpoint
- Retry and dead-letter handling
- Structured logging

#### Project 5: Enterprise document ingestion platform

Add:

- Multiple source connectors
- Tenant-aware metadata
- Permission synchronization
- OCR
- Table extraction
- Version history
- Incremental indexing
- Quality monitoring
- Audit logs

---

#### 26. Chapter Completion Checklist

- [ ] Understand the document ingestion lifecycle.
- [ ] Understand source connectors.
- [ ] Implement file discovery.
- [ ] Implement file validation.
- [ ] Extract text from PDFs.
- [ ] Detect scanned PDFs.
- [ ] Implement OCR fallback.
- [ ] Extract Word paragraphs and tables.
- [ ] Extract HTML and website content.
- [ ] Process CSV and Excel files.
- [ ] Understand PowerPoint extraction.
- [ ] Understand multimodal ingestion.
- [ ] Implement text normalization.
- [ ] Preserve headings and page boundaries.
- [ ] Design document metadata.
- [ ] Implement content hashing.
- [ ] Understand near-duplicate detection.
- [ ] Implement document versioning.
- [ ] Implement incremental ingestion.
- [ ] Design a canonical document schema.
- [ ] Implement parser abstraction.
- [ ] Understand background workers.
- [ ] Implement retry and idempotency.
- [ ] Measure ingestion quality.
- [ ] Test malformed and complex documents.
- [ ] Understand security and deletion requirements.

---

#### 27. Official Documentation and References

#### PDF and document parsing

- PyMuPDF: https://pymupdf.readthedocs.io/
- pypdf: https://pypdf.readthedocs.io/
- python-docx: https://python-docx.readthedocs.io/
- python-pptx: https://python-pptx.readthedocs.io/
- pandas: https://pandas.pydata.org/docs/
- openpyxl: https://openpyxl.readthedocs.io/

#### HTML and web processing

- Beautiful Soup: https://www.crummy.com/software/BeautifulSoup/bs4/doc/
- Requests: https://requests.readthedocs.io/
- HTTPX: https://www.python-httpx.org/
- Robots Exclusion Protocol: https://www.rfc-editor.org/rfc/rfc9309

#### OCR and image processing

- Tesseract OCR: https://github.com/tesseract-ocr/tesseract
- pytesseract: https://github.com/madmaze/pytesseract
- Pillow: https://pillow.readthedocs.io/

#### RAG frameworks and document processing

- LangChain document loaders: https://docs.langchain.com/
- LlamaIndex: https://docs.llamaindex.ai/
- Unstructured: https://docs.unstructured.io/

#### Data validation and security

- Pydantic: https://docs.pydantic.dev/
- OWASP File Upload Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html
- OWASP SSRF Prevention Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html

---

#### Final Takeaway

Document ingestion is the foundation of a reliable RAG system.

A production-quality ingestion pipeline must do more than extract text. It must preserve structure, maintain source traceability, validate data, handle different file formats, detect changes, protect sensitive information, and recover from failures.

**Engineering principle:** Preserve the meaning, structure, identity, version, and permissions of the original document before converting its content into chunks and embeddings.
