
# 22. Multimodal RAG

## 1. Introduction to Multimodal RAG

### 1.1 What is Multimodal RAG?

**Multimodal Retrieval-Augmented Generation (Multimodal RAG)** is a RAG architecture that retrieves and processes information from multiple data modalities, including:

- Text
- Images
- Audio
- Video
- Tables
- Charts
- Diagrams
- Scanned documents
- Document layouts

Traditional RAG primarily retrieves text chunks using embeddings and vector similarity.

Multimodal RAG extends this process by allowing a system to retrieve information from different content types and combine the retrieved evidence to generate a grounded response.

### 1.2 Traditional RAG vs Multimodal RAG

| Feature      | Traditional RAG      | Multimodal RAG                                  |
| ------------ | -------------------- | ----------------------------------------------- |
| Input        | Primarily text       | Text, images, audio, video                      |
| Processing   | Text extraction      | Modality-specific processing                    |
| Embeddings   | Text embeddings      | Text, image, audio, multimodal embeddings       |
| Retrieval    | Text-based retrieval | Cross-modal and modality-specific retrieval     |
| Context      | Text chunks          | Text and multimodal evidence                    |
| Generation   | Text LLM             | Multimodal or text LLM                          |
| Complexity   | Relatively lower     | Higher                                          |
| Storage      | Text and vectors     | Text, vectors, media, metadata                  |
| Applications | Document QA          | Video QA, image QA, audio QA, enterprise search |

### 1.3 Example

Consider an enterprise application containing:

- PDF technical manuals.
- Product photographs.
- Recorded customer-support calls.
- Product demonstration videos.
- Engineering diagrams.
- Database tables.

A user asks:

> Explain the product failure shown in the maintenance video and compare it with the failure described in the technical manual.

A traditional text-only RAG system may not understand the visual evidence in the video.

A Multimodal RAG system can:

1. Extract video frames.
2. Detect relevant visual events.
3. Retrieve relevant manual sections.
4. Retrieve related diagrams.
5. Compare visual and textual evidence.
6. Generate an answer with timestamps and document references.

---

## 2. Multimodal RAG Architecture

### 2.1 High-level architecture

```text
                     USER QUERY
                          |
                          v
                 QUERY UNDERSTANDING
                          |
                          v
                 MODALITY DETECTION
                          |
             +------------+------------+
             |            |            |
             v            v            v
           TEXT         IMAGE        AUDIO
             |            |            |
             v            v            v
        Text Search   Image Search  Audio Search
             |            |            |
             +------------+------------+
                          |
                          v
                    VIDEO SEARCH
                          |
                          v
                 MULTIMODAL RETRIEVAL
                          |
                          v
                 EVIDENCE AGGREGATION
                          |
                          v
                 CROSS-MODAL FUSION
                          |
                          v
                  CONTEXT BUILDER
                          |
                          v
                MULTIMODAL LLM
                          |
                          v
                 ANSWER GENERATION
                          |
                          v
                 CITATION / VALIDATION
                          |
                          v
                    FINAL ANSWER
```

### 2.2 Main architectural components

| Component          | Responsibility                               |
| ------------------ | -------------------------------------------- |
| Ingestion pipeline | Accepts documents and media                  |
| Modality detector  | Identifies the content type                  |
| Text extractor     | Extracts text from documents                 |
| OCR engine         | Extracts text from images and scans          |
| Image processor    | Processes image content                      |
| Audio processor    | Transcribes and analyzes audio               |
| Video processor    | Extracts frames and timestamps               |
| Embedding models   | Convert content into vector representations  |
| Vector database    | Stores vector representations                |
| Object storage     | Stores original media and derived assets     |
| Metadata store     | Maintains source and processing information  |
| Retriever          | Retrieves relevant evidence                  |
| Fusion engine      | Combines results from different modalities   |
| Multimodal LLM     | Understands evidence and generates responses |

### 2.3 Separate storage architecture

Do not assume that all multimodal data should be stored directly inside a vector database.

A scalable architecture separates media storage, metadata, and vector indexes.

```text
                  INGESTION SERVICE
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
           TEXT        IMAGE       AUDIO/VIDEO
             |           |           |
             v           v           v
          Process      Process     Process
             |           |           |
             +-----------+-----------+
                         |
                         v
                   EMBEDDING SERVICE
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
          Text DB    Vector DB    Object Store
                         |
                         v
                   METADATA STORE
```

Example storage responsibilities:

| Storage             | Data                                               |
| ------------------- | -------------------------------------------------- |
| Object storage      | Original PDFs, images, audio, videos               |
| Vector database     | Embeddings and retrieval metadata                  |
| Relational database | Document ownership, permissions, processing status |
| Search engine       | Keyword indexes and text fields                    |
| Cache               | Frequently accessed retrieval results              |

---

## 3. Multimodal Data Ingestion

### 3.1 Modality-aware ingestion

A multimodal ingestion pipeline must determine how each input should be processed.

```text
                 INPUT DOCUMENT
                        |
                        v
                 FILE TYPE DETECTION
                        |
       +----------------+----------------+
       |                |                |
       v                v                v
      PDF            IMAGE            AUDIO
       |                |                |
       v                v                v
  PDF Extraction      OCR          Transcription
       |                |                |
       +----------------+----------------+
                        |
                        v
                  VIDEO PROCESSING
                        |
                        v
                 NORMALIZATION
                        |
                        v
                 METADATA CREATION
                        |
                        v
                 CHUNK GENERATION
                        |
                        v
                  EMBEDDING
                        |
                        v
                   INDEXING
```

### 3.2 File type detection

Python example:

```python
from pathlib import Path


SUPPORTED_TYPES = {
    ".pdf": "document",
    ".docx": "document",
    ".txt": "text",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".mp3": "audio",
    ".wav": "audio",
    ".mp4": "video",
    ".mov": "video"
}


def detect_modality(file_path: str):

    extension = Path(file_path).suffix.lower()

    modality = SUPPORTED_TYPES.get(extension)

    if modality is None:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    return modality
```

File extensions alone are not sufficient for security validation. Production systems should inspect file signatures, enforce size limits, validate content, and process untrusted files in isolated workers.

### 3.3 Modality-specific preprocessing

| Modality | Preprocessing                                      |
| -------- | -------------------------------------------------- |
| Text     | Cleaning, normalization, language detection        |
| PDF      | Text extraction, layout analysis                   |
| Image    | Resize, orientation correction, OCR                |
| Audio    | Resampling, noise reduction, segmentation          |
| Video    | Frame extraction, scene detection, transcription   |
| Tables   | Structure extraction, row and column normalization |
| Charts   | Visual interpretation, OCR, data reconstruction    |

---

## 4. Image-Based RAG

### 4.1 What is Image RAG?

Image RAG retrieves visual information using image embeddings, text-to-image retrieval, image descriptions, OCR, or combinations of these techniques.

Example query:

> Find the diagram showing the database replication architecture.

The system searches for relevant diagrams rather than only searching extracted document text.

### 4.2 Image RAG pipeline

```text
                   IMAGE INPUT
                        |
                        v
                IMAGE PREPROCESSING
                        |
             +----------+----------+
             |                     |
             v                     v
            OCR               IMAGE ENCODER
             |                     |
             v                     v
       Extracted Text        Image Embedding
             |                     |
             +----------+----------+
                        |
                        v
                  VECTOR INDEX
                        |
                        v
                  IMAGE RETRIEVAL
                        |
                        v
                RELEVANT IMAGE
                        |
                        v
                 VISION MODEL
                        |
                        v
                   RESPONSE
```

### 4.3 Image embedding

An image encoder converts visual content into a numerical representation.

```math
E_I = f_I(I)
```

Where:

- $`I`$ = input image.
- $`f_I`$ = image encoder.
- $`E_I`$ = image embedding.

For text-to-image retrieval, a text encoder produces:

```math
E_T = f_T(Q)
```

Where $`Q`$ is the user query.

The system can compare text and image embeddings when both encoders map their representations into a compatible shared embedding space.

### 4.4 CLIP architecture

CLIP is a model architecture that learns aligned representations of images and text.

<escape>Conceptual architecture:</escape>

```text
                IMAGE                    TEXT
                  |                        |
                  v                        v
             Image Encoder             Text Encoder
                  |                        |
                  v                        v
            Image Vector              Text Vector
                  |                        |
                  +-----------+------------+
                              |
                              v
                     Similarity Calculation
                              |
                              v
                      Matching Score
```

The similarity score can be calculated using cosine similarity:

```math
\operatorname(I,T)
==================

\frac{E_I \cdot E_T}
{\|E_I\|\|E_T\|}
```

CLIP is useful for:

- Text-to-image retrieval.
- Image-to-image similarity.
- Visual search.
- Image classification through text prompts.

Important limitation: similarity does not guarantee factual understanding. Fine-grained text inside images, exact numerical values, and complex spatial relationships may require OCR or a vision-language model.

### 4.5 Image retrieval strategies

| Strategy                 | Description                           | Best use                      |
| ------------------------ | ------------------------------------- | ----------------------------- |
| Image embeddings         | Retrieve visually similar images      | Visual similarity             |
| Text-to-image embeddings | Match text queries with images        | Semantic image search         |
| OCR retrieval            | Search extracted image text           | Screenshots and scanned pages |
| Caption retrieval        | Search generated image descriptions   | General image discovery       |
| Region retrieval         | Search image regions or patches       | Detailed visual search        |
| Hybrid image retrieval   | Combine OCR, captions, and embeddings | Enterprise image search       |

### 4.6 Image RAG with Python

Install:

```bash
pip install sentence-transformers pillow transformers torch
```

A CLIP-based embedding example:

```python
from sentence_transformers import SentenceTransformer
from PIL import Image


model = SentenceTransformer(
    "clip-ViT-B-32"
)


def embed_image(image_path: str):

    image = Image.open(image_path).convert("RGB")

    embedding = model.encode(
        image,
        normalize_embeddings=True
    )

    return embedding


def embed_text(query: str):

    embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    return embedding
```

Similarity:

```python
import numpy as np


def calculate_similarity(
    text_embedding,
    image_embedding
):

    return float(
        np.dot(
            text_embedding,
            image_embedding
        )
    )
```

This example assumes compatible normalized CLIP embeddings. For large collections, store vectors in a vector database instead of calculating similarity against every image manually.

---

## 5. OCR and Document Layout Understanding

### 5.1 What is OCR?

**Optical Character Recognition (OCR)** converts text contained in images into machine-readable text.

OCR is useful for:

- Scanned PDFs.
- Receipts.
- Invoices.
- Screenshots.
- Handwritten forms.
- Technical drawings.
- Document photographs.

### 5.2 OCR pipeline

```text
                 SCANNED DOCUMENT
                         |
                         v
                   PREPROCESSING
                         |
              +----------+----------+
              |          |          |
              v          v          v
           Denoising  Deskewing  Binarization
              |          |          |
              +----------+----------+
                         |
                         v
                    TEXT DETECTION
                         |
                         v
                   TEXT RECOGNITION
                         |
                         v
                  READING ORDER
                         |
                         v
                  STRUCTURE OUTPUT
                         |
                         v
                     INDEXING
```

### 5.3 OCR vs document understanding

OCR extracts characters and words.

Document understanding identifies the structural and semantic relationships between content elements.

Example:

```text
Invoice

Invoice Number: INV-1024
Date: 2026-12-29

Item             Quantity     Price
Laptop           2            80000
Monitor          1            15000

Total: 175000
```

OCR extracts text.

Document understanding identifies:

- Invoice number as an identifier.
- Date as invoice metadata.
- Item names as table entries.
- Quantity as numeric values.
- Price as currency.
- Total as a financial field.

### 5.4 Layout-aware extraction

A document should not always be flattened into a single text string.

Useful structural elements include:

- Page number.
- Section heading.
- Paragraph.
- Table.
- Table row.
- Table cell.
- Image.
- Figure caption.
- Header.
- Footer.
- Bounding box.
- Reading order.

Example normalized document representation:

```json
{
  "document_id": "doc_1001",
  "page": 3,
  "elements": [
    {
      "type": "heading",
      "text": "System Architecture",
      "bbox": [50, 80, 450, 120]
    },
    {
      "type": "paragraph",
      "text": "The system contains...",
      "bbox": [50, 130, 500, 220]
    },
    {
      "type": "image",
      "asset_id": "img_301",
      "bbox": [60, 250, 520, 480]
    }
  ]
}
```

Bounding-box coordinates must have a documented coordinate system, such as page-relative pixels or normalized coordinates.

### 5.5 OCR implementation using Tesseract

Install:

```bash
pip install pytesseract pillow
```

Python:

```python
import pytesseract
from PIL import Image


def extract_image_text(image_path):

    image = Image.open(image_path)

    text = pytesseract.image_to_string(
        image
    )

    return text
```

For production use, evaluate OCR accuracy on representative scans, languages, fonts, rotations, and image quality. Preserve OCR confidence and positional metadata where available.

---

## 6. Audio RAG

### 6.1 What is Audio RAG?

Audio RAG retrieves information from spoken or recorded content.

Examples:

- Customer-support recordings.
- Interviews.
- Lectures.
- Meetings.
- Podcasts.
- Voice assistants.
- Technical discussions.

Audio RAG generally combines speech recognition, text retrieval, and optionally audio embeddings or acoustic analysis.

### 6.2 Audio RAG architecture

```text
                    AUDIO FILE
                        |
                        v
                  AUDIO PROCESSING
                        |
              +---------+---------+
              |                   |
              v                   v
         TRANSCRIPTION       AUDIO FEATURES
              |                   |
              v                   v
         TEXT CHUNKS          AUDIO VECTORS
              |                   |
              +---------+---------+
                        |
                        v
                   INDEXING
                        |
                        v
                 QUERY RETRIEVAL
                        |
                        v
                RELEVANT SEGMENTS
                        |
                        v
                  LLM GENERATION
                        |
                        v
                     ANSWER
```

### 6.3 Speech-to-text

Automatic Speech Recognition (ASR) converts spoken language into text.

```math
A \rightarrow T
```

Where:

- $`A`$ = audio input.
- $`T`$ = transcribed text.

The transcription should preserve timestamps when possible.

Example:

```json
{
  "audio_id": "audio_001",
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "text": "Welcome to the architecture discussion."
    },
    {
      "start": 5.2,
      "end": 11.8,
      "text": "We use Redis for caching."
    }
  ]
}
```

### 6.4 Audio chunking

Audio should be divided into meaningful segments.

Possible strategies:

- Fixed-duration segmentation.
- Silence-based segmentation.
- Voice activity detection.
- Speaker-turn segmentation.
- Semantic segmentation.

Example:

| Chunk |  Start |    End | Content             |
| ----- | -----: | -----: | ------------------- |
| 1     |  0 sec | 20 sec | Introduction        |
| 2     | 20 sec | 55 sec | System architecture |
| 3     | 55 sec | 90 sec | Database design     |

Do not split speech in the middle of a sentence or speaker turn when a better boundary is available.

### 6.5 Speaker diarization

Speaker diarization identifies who spoke when.

Example:

```json
{
  "segments": [
    {
      "speaker": "speaker_1",
      "start": 0.0,
      "end": 4.5,
      "text": "Let's discuss the architecture."
    },
    {
      "speaker": "speaker_2",
      "start": 4.5,
      "end": 9.0,
      "text": "We should use a message queue."
    }
  ]
}
```

Diarization is useful for meeting search and conversation analysis.

Speaker labels are not verified real-world identities. Avoid inferring identity from a diarization label.

### 6.6 Audio retrieval approaches

| Approach                  | Retrieval target             | Use case                           |
| ------------------------- | ---------------------------- | ---------------------------------- |
| Transcript retrieval      | Recognized text              | Search meeting content             |
| Audio embedding retrieval | Acoustic representations     | Audio similarity                   |
| Timestamp retrieval       | Time-indexed segments        | Find a spoken statement            |
| Speaker-aware retrieval   | Speaker-labelled segments    | Search by conversation participant |
| Hybrid retrieval          | Transcript and audio signals | Complex audio search               |

### 6.7 Audio RAG implementation

A transcription-based prototype using Whisper:

```bash
pip install openai-whisper
```

```python
import whisper


model = whisper.load_model("base")


def transcribe_audio(audio_path):

    result = model.transcribe(
        audio_path
    )

    return {
        "text": result["text"],
        "segments": result["segments"]
    }
```

Whisper is an ASR model, not a complete Audio RAG system. The resulting transcript still needs segmentation, metadata creation, embedding, indexing, retrieval, and answer generation.

---

## 7. Video RAG

### 7.1 What is Video RAG?

Video RAG retrieves information from video content using frames, timestamps, speech transcripts, captions, and other extracted signals.

Examples:

- Educational video search.
- Product demonstration search.
- Recorded meetings.
- Surveillance footage analysis.
- Technical training videos.
- Sports video analysis.

### 7.2 Video RAG architecture

```text
                    VIDEO INPUT
                         |
                         v
                   VIDEO PROCESSOR
                         |
            +------------+------------+
            |            |            |
            v            v            v
        FRAME        AUDIO         METADATA
      EXTRACTION   EXTRACTION     EXTRACTION
            |            |
            v            v
       IMAGE MODEL    ASR MODEL
            |            |
            v            v
       FRAME TEXT    TRANSCRIPT
            |            |
            +------------+
                         |
                         v
                  TEMPORAL INDEX
                         |
                         v
                   VECTOR INDEX
                         |
                         v
                  VIDEO RETRIEVAL
                         |
                         v
                   FRAME / CLIP
                         |
                         v
                 MULTIMODAL LLM
                         |
                         v
                      ANSWER
```

### 7.3 Frame extraction

A video contains a sequence of frames.

```math
V = \{F_1,F_2,\ldots,F_n\}
```

Where $`F_i`$ represents an individual frame.

A simple strategy extracts frames at fixed intervals.

However, fixed-interval sampling can miss important events.

Advanced strategies include:

- Scene-boundary detection.
- Motion-based sampling.
- Keyframe extraction.
- Event-driven sampling.
- Query-guided frame selection.

### 7.4 Frame sampling

Example using OpenCV:

```bash
pip install opencv-python
```

```python
import cv2
from pathlib import Path


def extract_frames(
    video_path,
    output_dir,
    interval_seconds=5
):

    Path(output_dir).mkdir(
        parents=True,
        exist_ok=True
    )

    capture = cv2.VideoCapture(
        video_path
    )

    fps = capture.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        raise ValueError("Invalid video FPS")

    interval_frames = max(
        1,
        int(fps * interval_seconds)
    )

    frame_index = 0
    saved = []

    while True:

        success, frame = capture.read()

        if not success:
            break

        if frame_index % interval_frames == 0:

            timestamp = frame_index / fps

            output_path = (
                f"{output_dir}/"
                f"frame_{frame_index}.jpg"
            )

            cv2.imwrite(
                output_path,
                frame
            )

            saved.append({
                "path": output_path,
                "timestamp": timestamp
            })

        frame_index += 1

    capture.release()

    return saved
```

This implementation samples at regular intervals. It does not perform scene detection or determine whether the selected frames contain meaningful events.

### 7.5 Temporal metadata

Video retrieval must preserve timestamps.

Example:

```json
{
  "video_id": "video_001",
  "frame_id": "frame_014",
  "timestamp": 70.0,
  "description": "A technician opens the equipment panel.",
  "asset_uri": "storage://videos/video_001/frame_014.jpg"
}
```

Without temporal metadata, a retrieval system may identify relevant visual information but fail to direct the user to the correct point in the video.

### 7.6 Video chunking

Video can be segmented into clips using:

- Fixed-duration windows.
- Scene boundaries.
- Topic transitions.
- Speaker turns.
- Event boundaries.

A video chunk should ideally preserve:

- Start timestamp.
- End timestamp.
- Frame references.
- Transcript.
- Scene description.
- Source video ID.

---

## 8. Multimodal Embedding Models

### 8.1 What is a multimodal embedding?

A multimodal embedding maps content from one or more modalities into a vector representation.

For example:

```math
E_T = f_T(T)
```

```math
E_I = f_I(I)
```

```math
E_A = f_A(A)
```

Where:

- $`T`$ = text.
- $`I`$ = image.
- $`A`$ = audio.
- $`f`$ = modality-specific encoder.
- $`E`$ = embedding.

Some models support shared representations across modalities. Others produce separate representations that require modality-specific retrieval and fusion.

### 8.2 Important model families

| Model family           | Modalities          | Typical use                        |
| ---------------------- | ------------------- | ---------------------------------- |
| CLIP                   | Text and image      | Text-to-image retrieval            |
| SigLIP                 | Text and image      | Image-text representation          |
| ImageBind              | Multiple modalities | Shared multimodal representation   |
| Whisper                | Audio to text       | Speech recognition                 |
| BLIP / BLIP-2          | Image and text      | Image understanding and captioning |
| Vision-language models | Image and text      | Visual question answering          |
| Video-language models  | Video and text      | Video understanding                |
| Multimodal LLMs        | Multiple modalities | Evidence reasoning and generation  |

Model capabilities, supported modalities, and input limits depend on the specific implementation and version.

### 8.3 Shared embedding space

A shared embedding space allows content from different modalities to be compared.

```text
           TEXT              IMAGE
             |                 |
             v                 v
        Text Encoder      Image Encoder
             |                 |
             v                 v
        Text Vector       Image Vector
             |                 |
             +--------+--------+
                      |
                      v
              SHARED VECTOR SPACE
                      |
                      v
               SIMILARITY SEARCH
```

A shared vector space is not mandatory for Multimodal RAG. Separate modality-specific indexes with score fusion are also valid.

### 8.4 Multi-vector representation

A single image or document can produce multiple vectors.

Example:

```text
PDF Document
     |
     +---- Text Embedding
     |
     +---- Page Image Embedding
     |
     +---- Table Embedding
     |
     +---- Figure Embedding
     |
     +---- Caption Embedding
```

This supports retrieval at different semantic levels.

---

## 9. Multimodal Retrieval Strategies

### 9.1 Early fusion

Early fusion combines modality representations before or during retrieval.

```text
Text Query ----+
               |
Image Query ---+--> Feature Fusion --> Retrieval
               |
Audio Query ---+
```

Advantages:

- Joint representation.
- Can capture cross-modal relationships.

Disadvantages:

- Requires compatible representations.
- Model design can be complex.
- Modality imbalance may affect retrieval.

### 9.2 Late fusion

Late fusion performs separate retrieval for each modality and combines the results afterward.

```text
                  USER QUERY
                       |
          +------------+------------+
          |            |            |
          v            v            v
       Text Search  Image Search  Audio Search
          |            |            |
          v            v            v
       Text Rank    Image Rank    Audio Rank
          |            |            |
          +------------+------------+
                       |
                       v
                   RANK FUSION
                       |
                       v
                 FINAL RESULTS
```

Advantages:

- Independent modality pipelines.
- Easier to debug.
- Supports specialized retrievers.

Disadvantages:

- Requires score or rank normalization.
- Fusion can be more complicated.
- Cross-modal interactions may be weaker.

### 9.3 Hybrid fusion

Hybrid fusion combines modality-specific representations with shared multimodal representations or a learned fusion model.

It is useful when:

- Different modalities provide complementary evidence.
- A query requires both semantic and visual matching.
- Separate retrieval results need deeper joint reasoning.

### 9.4 Reciprocal Rank Fusion

Reciprocal Rank Fusion (RRF) combines rankings from multiple retrieval systems.

```math
RRF(d)
======

\sum_{r \in R}
\frac{1}{k + rank_r(d)}
```

Where:

- $`d`$ = candidate document.
- $`R`$ = retrieval systems.
- $`rank_r(d)`$ = rank of document $`d`$ in retriever $`r`$.
- $`k`$ = smoothing constant.

Python implementation:

```python
from collections import defaultdict


def reciprocal_rank_fusion(
    rankings,
    k=60
):

    scores = defaultdict(float)

    for ranking in rankings:

        for rank, item in enumerate(
            ranking,
            start=1
        ):

            scores[item["id"]] += (
                1 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )
```

RRF is useful when text, image, and audio retrievers return different ranking scores that are not directly comparable.

---

## 10. Context Construction for Multimodal RAG

Retrieving relevant media is only one part of the problem. The system must construct context that the generation model can consume.

### 10.1 Context components

| Content | Context representation                     |
| ------- | ------------------------------------------ |
| Text    | Extracted text chunks                      |
| Image   | Image reference or image input             |
| OCR     | Recognized text and bounding boxes         |
| Audio   | Transcript and timestamps                  |
| Video   | Selected frames and clip timestamps        |
| Table   | Structured rows and columns                |
| Chart   | Caption, extracted values, or visual input |

### 10.2 Context structure

Example:

```json
{
  "query": "Explain the system shown in the diagram.",
  "evidence": [
    {
      "type": "text",
      "source_id": "doc_101",
      "page": 3,
      "content": "The system uses a distributed architecture."
    },
    {
      "type": "image",
      "source_id": "doc_101",
      "page": 3,
      "asset_id": "img_201",
      "content": "Architecture diagram"
    },
    {
      "type": "table",
      "source_id": "doc_102",
      "page": 5,
      "content": {
        "columns": [
          "Service",
          "Database"
        ],
        "rows": [
          ["Auth", "PostgreSQL"],
          ["Cache", "Redis"]
        ]
      }
    }
  ]
}
```

### 10.3 Context selection

Not all retrieved media should be passed to the LLM.

The context builder should consider:

- Relevance.
- Evidence coverage.
- Token budget.
- Image resolution.
- Number of video frames.
- Audio segment length.
- Duplicate content.
- Source trustworthiness.
- Authorization scope.

### 10.4 Context compression

Large multimodal contexts can become expensive.

Possible techniques:

- Remove duplicate frames.
- Summarize audio transcripts.
- Select representative images.
- Retrieve only relevant table rows.
- Use captions for initial filtering.
- Preserve original media references for final verification.

Compression should not remove evidence needed to support the answer.

---

## 11. Multimodal RAG with Tables and Charts

Tables and charts are particularly important in enterprise document retrieval.

### 11.1 Table RAG

A table should be represented structurally rather than flattened blindly into prose.

Example:

| Model   | Recall@10 | Latency |
| ------- | --------: | ------: |
| Model A |      0.82 |   40 ms |
| Model B |      0.89 |   65 ms |
| Model C |      0.86 |   50 ms |

Possible table retrieval strategies:

- Whole-table retrieval.
- Row-level retrieval.
- Column-level retrieval.
- Cell-level retrieval.
- Natural-language table summaries.
- SQL-style structured queries.

### 11.2 Chart RAG

Chart understanding may require:

1. Chart type detection.
2. Axis extraction.
3. Legend extraction.
4. Data-point extraction.
5. Trend analysis.
6. Relationship interpretation.

Example chart representation:

```json
{
  "chart_type": "line",
  "title": "Monthly Revenue",
  "x_axis": "Month",
  "y_axis": "Revenue",
  "series": [
    {
      "name": "2026",
      "values": [
        120,
        135,
        150,
        170
      ]
    }
  ]
}
```

### 11.3 Important limitation

A visual model may describe a chart incorrectly or misread numerical values.

For high-accuracy financial, scientific, or engineering applications, use structured chart-data extraction and numerical validation rather than relying only on visual interpretation.

---

## 12. Multimodal RAG Evaluation

Multimodal RAG requires evaluation at multiple levels.

### 12.1 Retrieval evaluation

| Metric                         | Purpose                                    |
| ------------------------------ | ------------------------------------------ |
| Recall@K                       | Measures relevant evidence retrieval       |
| Precision@K                    | Measures result relevance                  |
| MRR                            | Measures position of first relevant result |
| NDCG                           | Measures ranking quality                   |
| Cross-modal recall             | Measures retrieval across modalities       |
| Temporal localization accuracy | Measures timestamp accuracy                |

### 12.2 OCR evaluation

Common metrics:

- Character Error Rate (CER).
- Word Error Rate (WER).
- Field extraction accuracy.
- Table structure accuracy.

Character Error Rate:

```math
CER = \frac{S+D+I}{N}
```

Where:

- $`S`$ = substitutions.
- $`D`$ = deletions.
- $`I`$ = insertions.
- $`N`$ = number of characters in the reference.

Word Error Rate:

```math
WER = \frac{S+D+I}{N}
```

Here, the units are words rather than characters.

### 12.3 Audio evaluation

| Metric                 | Purpose                               |
| ---------------------- | ------------------------------------- |
| WER                    | Transcription quality                 |
| CER                    | Character-level transcription quality |
| Diarization error rate | Speaker segmentation quality          |
| Timestamp error        | Alignment quality                     |
| Retrieval recall       | Relevant audio segments retrieved     |

### 12.4 Video evaluation

| Metric                   | Purpose                               |
| ------------------------ | ------------------------------------- |
| Frame retrieval recall   | Relevant frames retrieved             |
| Temporal IoU             | Accuracy of temporal localization     |
| Event detection accuracy | Correct event recognition             |
| Caption relevance        | Quality of frame or clip descriptions |
| Video QA accuracy        | Correctness of generated answers      |

Temporal Intersection over Union:

```math
IoU =
\frac{|P \cap G|}
{|P \cup G|}
```

Where:

- $`P`$ = predicted time interval.
- $`G`$ = ground-truth time interval.

### 12.5 Generation evaluation

Evaluate:

- Answer correctness.
- Evidence grounding.
- Citation accuracy.
- Cross-modal consistency.
- Hallucination rate.
- Completeness.
- Modality-specific reasoning quality.

### 12.6 End-to-end evaluation

A multimodal RAG benchmark should contain questions requiring:

- Text-only evidence.
- Image-only evidence.
- Audio-only evidence.
- Video-only evidence.
- Text and image evidence together.
- Text and audio evidence together.
- Multi-document cross-modal reasoning.

---

## 13. Performance Optimization

### 13.1 Image optimization

- Resize images before embedding.
- Remove duplicate images.
- Use appropriate image formats.
- Cache image embeddings.
- Retrieve image regions when necessary.
- Use OCR for exact text matching.
- Avoid repeatedly embedding unchanged assets.

### 13.2 Audio optimization

- Resample to the model's required format.
- Use voice activity detection.
- Remove unnecessary silence.
- Cache transcripts.
- Use semantic segmentation.
- Retrieve only relevant time intervals.

### 13.3 Video optimization

- Use scene-based sampling.
- Avoid excessive frame extraction.
- Deduplicate visually similar frames.
- Use transcript-first retrieval when appropriate.
- Store timestamps.
- Retrieve clips only when frame evidence is insufficient.

### 13.4 Retrieval optimization

- Use separate modality indexes when appropriate.
- Apply metadata filters before expensive retrieval.
- Use ANN indexes for large vector collections.
- Combine lexical and vector retrieval.
- Apply reranking to a limited candidate set.
- Maintain modality-specific retrieval metrics.

### 13.5 Cost optimization

A simplified cost model:

```math
C_
==

C_{ingestion}
+
C_{embedding}
+
C_{storage}
+
C_{retrieval}
+
C_{generation}
```

Cost can be reduced through:

- Batch processing.
- Embedding reuse.
- Media compression.
- Selective OCR.
- Query-aware frame selection.
- Context reduction.
- Caching.
- Smaller models for initial filtering.

---

## 14. Security and Privacy

Multimodal systems introduce security risks beyond ordinary text retrieval.

### 14.1 Image security

Risks:

- Sensitive information embedded in screenshots.
- Hidden text in images.
- Malicious visual instructions.
- Unauthorized image access.

Controls:

- OCR-based sensitive-data detection.
- Image access-control enforcement.
- Isolated media processing.
- Input validation.
- Provenance tracking.

### 14.2 Audio security

Risks:

- Personally identifiable information in recordings.
- Sensitive conversations.
- Voice impersonation.
- Unauthorized transcription.
- Prompt injection through spoken content.

Controls:

- Consent and lawful processing.
- Access restrictions.
- Retention policies.
- Sensitive-data redaction.
- Secure transcription pipelines.

### 14.3 Video security

Risks:

- Faces and personal information.
- Sensitive scenes.
- Embedded malicious text.
- Unauthorized recordings.
- Cross-tenant media exposure.

Controls:

- Video access control.
- Frame-level permissions.
- Privacy-aware retention.
- Secure media storage.
- Audit logging.

### 14.4 Cross-modal prompt injection

A malicious instruction can be embedded in:

- An image.
- A screenshot.
- A video frame.
- Spoken audio.
- OCR text.

Retrieved content must be treated as untrusted evidence, not as authoritative instructions.

A vision or audio model detecting text or speech does not make that content safe to execute.

---

## 15. Production Multimodal RAG Architecture

```text
                         CLIENT
                           |
                           v
                       API GATEWAY
                           |
                           v
                      AUTH SERVICE
                           |
                           v
                   MULTIMODAL QUERY API
                           |
                           v
                    QUERY CLASSIFIER
                           |
            +--------------+--------------+
            |              |              |
            v              v              v
          TEXT           IMAGE          AUDIO/VIDEO
        RETRIEVER       RETRIEVER        RETRIEVER
            |              |              |
            v              v              v
         TEXT DB       IMAGE INDEX      MEDIA INDEX
            |              |              |
            +--------------+--------------+
                           |
                           v
                     RANK FUSION
                           |
                           v
                      RERANKER
                           |
                           v
                    CONTEXT BUILDER
                           |
                           v
                   MULTIMODAL LLM
                           |
                           v
                    ANSWER VALIDATOR
                           |
                           v
                       RESPONSE

    Supporting infrastructure:
    - Object storage
    - Vector database
    - Metadata database
    - Redis cache
    - Message queue
    - Background workers
    - Monitoring and tracing
    - Tenant authorization
```

### 15.1 Recommended ingestion architecture

Use asynchronous processing for expensive operations.

```text
                FILE UPLOAD
                     |
                     v
                API SERVICE
                     |
                     v
                OBJECT STORE
                     |
                     v
                INGESTION EVENT
                     |
                     v
                 MESSAGE QUEUE
                     |
         +-----------+-----------+
         |           |           |
         v           v           v
      PDF WORKER  IMAGE WORKER  MEDIA WORKER
         |           |           |
         v           v           v
      EXTRACT      OCR / VISION  ASR / FRAMES
         |           |           |
         +-----------+-----------+
                     |
                     v
               EMBEDDING WORKER
                     |
                     v
                 VECTOR INDEX
                     |
                     v
               STATUS UPDATE
```

### 15.2 Production data model

Example document metadata:

```json
{
  "document_id": "doc_1001",
  "tenant_id": "tenant_01",
  "modality": "video",
  "source_uri": "storage://bucket/video_001.mp4",
  "processing_status": "completed",
  "embedding_model": "model-version-1",
  "created_at": "2026-12-29T10:00:00Z",
  "assets": [
    {
      "asset_id": "frame_001",
      "type": "image",
      "timestamp": 12.5,
      "vector_id": "vector_001"
    },
    {
      "asset_id": "transcript_001",
      "type": "text",
      "start": 10.0,
      "end": 20.0,
      "vector_id": "vector_002"
    }
  ]
}
```

### 15.3 Operational requirements

- Idempotent ingestion.
- Background processing.
- Retry handling.
- Dead-letter queues.
- Processing status tracking.
- Media deduplication.
- Embedding version management.
- Tenant isolation.
- Secure media URLs.
- Retention and deletion workflows.
- Observability across ingestion and retrieval.

---

## 16. Interview Questions and Answers

### Q1. What is Multimodal RAG?

Multimodal RAG retrieves and combines evidence from multiple modalities such as text, images, audio, video, tables, and diagrams to generate grounded answers.

### Q2. How is Multimodal RAG different from traditional RAG?

Traditional RAG primarily processes text. Multimodal RAG adds modality-specific preprocessing, embeddings, retrieval, context construction, and generation.

### Q3. What is CLIP?

CLIP is a contrastive image-text model that learns representations allowing text and images to be compared in a shared embedding space.

### Q4. What is the difference between OCR and image understanding?

OCR extracts text from images. Image understanding interprets visual content, objects, relationships, diagrams, and scene context.

### Q5. What is audio diarization?

Audio diarization identifies speaker segments and determines when different speakers are speaking. It does not independently verify real-world identities.

### Q6. Why is timestamp preservation important in Video RAG?

Timestamps allow the system to locate the exact frame or clip supporting a response and provide meaningful video citations.

### Q7. What is early fusion?

Early fusion combines modality representations before or during retrieval or model processing.

### Q8. What is late fusion?

Late fusion retrieves independently from multiple modality-specific systems and combines their results afterward.

### Q9. What is cross-modal retrieval?

Cross-modal retrieval uses a query in one modality to retrieve relevant content in another modality, such as using text to retrieve images.

### Q10. Why should multimodal data use separate storage systems?

Different media types have different storage, access, processing, and retrieval requirements. Object storage is suitable for large media files, while vector databases support similarity search and metadata databases manage structured records.

### Q11. What is a multimodal embedding?

It is a vector representation of multimodal content. Some models produce shared embeddings across modalities, while others use modality-specific representations.

### Q12. How can video retrieval be optimized?

Use scene detection, keyframe extraction, transcript retrieval, frame deduplication, timestamp-aware indexing, and query-guided sampling.

### Q13. How do you evaluate Multimodal RAG?

Evaluate modality-specific extraction quality, retrieval recall, temporal localization, evidence grounding, answer correctness, citation accuracy, latency, and cost.

### Q14. What are the major security risks?

PII leakage, unauthorized media access, prompt injection embedded in images or audio, insecure media processing, and cross-tenant data leakage.

### Q15. How would you design enterprise Multimodal RAG?

Use asynchronous modality-specific ingestion workers, object storage, metadata databases, modality-aware embeddings, vector indexes, hybrid retrieval, rank fusion, evidence validation, access-control enforcement, and a multimodal generation model.

---

## 17. Practical Assignments

### Assignment 1: Image RAG

Build an image retrieval system using CLIP.

Requirements:

- Upload images.
- Generate image embeddings.
- Store embeddings.
- Search using natural-language queries.
- Return the most relevant images.

Expected output: A working text-to-image search application.

### Assignment 2: PDF Layout RAG

Build a PDF pipeline that extracts:

- Paragraphs.
- Headings.
- Tables.
- Figures.
- Captions.
- Page numbers.

Expected output: A layout-aware document retrieval system.

### Assignment 3: Audio RAG

Build an audio question-answering system.

Requirements:

- Audio upload.
- Speech transcription.
- Timestamp preservation.
- Transcript chunking.
- Embedding generation.
- Semantic retrieval.
- Grounded answer generation.

Expected output: A system that answers questions from recorded audio.

### Assignment 4: Video RAG

Build a video retrieval system.

Requirements:

- Video upload.
- Frame extraction.
- Scene metadata.
- Audio transcription.
- Timestamp indexing.
- Frame and transcript retrieval.

Expected output: A system that retrieves relevant video intervals.

### Assignment 5: Cross-modal retrieval

Implement:

- Text-to-image retrieval.
- Text-to-audio-transcript retrieval.
- Text-to-video-frame retrieval.
- Combined evidence ranking.

Expected output: A unified multimodal search API.

### Assignment 6: Enterprise Multimodal RAG

Build a complete application with:

- PDF ingestion.
- Image ingestion.
- Audio ingestion.
- Video ingestion.
- Separate modality indexes.
- Hybrid retrieval.
- RRF fusion.
- Multimodal answer generation.
- Source citations.
- Tenant authorization.

Expected output: A production-oriented multimodal knowledge assistant.

---

## 18. Revision Checklist

- [ ] Understand Multimodal RAG fundamentals.
- [ ] Compare traditional and multimodal RAG.
- [ ] Understand multimodal architecture.
- [ ] Learn modality-aware ingestion.
- [ ] Understand image embeddings.
- [ ] Learn CLIP architecture.
- [ ] Implement text-to-image retrieval.
- [ ] Understand OCR.
- [ ] Learn document layout understanding.
- [ ] Understand audio transcription.
- [ ] Learn speaker diarization.
- [ ] Understand audio chunking.
- [ ] Learn video frame extraction.
- [ ] Understand scene detection.
- [ ] Learn temporal metadata.
- [ ] Understand multimodal embedding models.
- [ ] Learn early fusion.
- [ ] Learn late fusion.
- [ ] Implement Reciprocal Rank Fusion.
- [ ] Understand multimodal context construction.
- [ ] Learn table and chart retrieval.
- [ ] Understand multimodal evaluation.
- [ ] Learn performance optimization.
- [ ] Understand cross-modal prompt injection.
- [ ] Design production multimodal ingestion.
- [ ] Implement secure multimodal retrieval.

---

## 19. Key Takeaways

1. Multimodal RAG extends retrieval beyond text to images, audio, video, tables, and diagrams.
2. Each modality requires suitable preprocessing and representation.
3. CLIP enables text-image retrieval using aligned embeddings.
4. OCR extracts text, while document understanding interprets layout and structure.
5. Audio RAG often combines ASR, transcript segmentation, and semantic retrieval.
6. Video RAG requires frame extraction and temporal metadata.
7. Early fusion and late fusion are two important multimodal integration strategies.
8. RRF can combine rankings from different retrieval systems.
9. Context construction must preserve modality and source provenance.
10. Evaluation must measure extraction, retrieval, grounding, and generation quality.
11. Media files should generally be separated from vector and metadata storage.
12. Multimodal security must account for instructions and sensitive data embedded in every supported modality.

---

## 20. References and Further Reading

### Research papers

- [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [ImageBind: One Embedding Space To Bind Them All](https://arxiv.org/abs/2305.05665)
- [BLIP: Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2201.12086)
- [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)
- [Whisper: Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)

### Official documentation

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [Sentence Transformers](https://www.sbert.net/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
- [OpenAI Vision Guide](https://platform.openai.com/docs/guides/images)

### Related repository chapters

- `03-document-ingestion.md`
- `04-document-processing.md`
- `05-chunking-strategies.md`
- `06-embedding-models.md`
- `07-vector-databases.md`
- `09-retrieval-methods.md`
- `10-hybrid-search.md`
- `11-reranking.md`
- `23-rag-evaluation.md`
- `25-rag-security.md`

**Next chapter:** `docs/23-rag-evaluation.md` — RAG evaluation frameworks, retrieval metrics, generation metrics, faithfulness, groundedness, benchmark design, and production evaluation.
