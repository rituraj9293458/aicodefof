# Hybrid RAG — Intelligent Document Retrieval

A locally powered Retrieval-Augmented Generation (RAG) system combining statistical keyword search and semantic vector retrieval to deliver context-aware, document-grounded answers.

Built from the ground up to explore information retrieval algorithms, embedding models, vector databases, ranking mechanisms, structured LLM outputs, and conversational AI.

## Overview

Traditional keyword-based retrieval struggles with semantic relationships, while purely vector-based retrieval can overlook exact keywords, names, and numerical details.

This project combines both approaches through **Hybrid Search**, using BM25 for lexical retrieval, BGE-M3 for semantic retrieval, and Reciprocal Rank Fusion (RRF) to consolidate their rankings.

The system runs locally using Ollama and Qdrant without requiring external LLM APIs.

## Features

- **PDF Processing** — Text extraction using PyMuPDF.
- **Recursive Chunking** — Configurable chunk sizes, overlap, and text separators.
- **BM25 Retrieval** — Statistical keyword-based document ranking.
- **Stopword Removal** — Filters unnecessary words during lexical retrieval.
- **Stemming** — Normalizes grammatical word variations using Snowball stemming.
- **Fuzzy Search** — Vocabulary-based spelling correction using Levenshtein similarity.
- **Dense Retrieval** — Semantic search using BGE-M3 embeddings.
- **Vector Storage** — Persistent local Qdrant database.
- **Hybrid Search** — Combines lexical and semantic retrieval.
- **Reciprocal Rank Fusion** — Merges and deduplicates independently ranked results.
- **Structured Output** — Pydantic-based response validation.
- **Conversation History** — In-memory conversational context.
- **Local Inference** — Model execution through Ollama.

## System Architecture

```mermaid
flowchart TD
    A[PDF Document] --> B[PyMuPDF]
    B --> C[Recursive Text Chunking]
    C --> D[Raw Vocabulary]
    C --> E[Stemmed BM25 Index]
    C --> F[BGE-M3 Embeddings]
    F --> G[(Qdrant Vector Database)]

    Q[User Query] --> H[Fuzzy Query Correction]
    D --> H
    H --> I[Stemming and Tokenization]
    I --> J[BM25 Retrieval]
    E --> J

    Q --> K[Query Embedding]
    K --> L[Dense Retrieval]
    G --> L

    J --> M[Reciprocal Rank Fusion]
    L --> M

    M --> N[Top Ranked Chunks]
    N --> O[Context Preparation]
    Q --> P[LangChain Prompt]
    O --> P
    R[Conversation History] --> P

    P --> S[Local LLM]
    S --> T[Pydantic Structured Output]
    T --> U[Final Answer]
    U --> R
```

## Retrieval Mechanisms

### 1. BM25 — Sparse Retrieval

BM25 ranks document chunks using statistical relevance signals:

- Term frequency
- Inverse document frequency
- Document length normalization
- Term frequency saturation

Configuration:

| Parameter | Value |
|---|---|
| k1 | 1.5 |
| b | 0.75 |
| Stopwords | English |
| Stemmer | Snowball English |

The BM25 index is constructed during module initialization and reused across subsequent queries.

### 2. Fuzzy Search

Fuzzy matching handles spelling mistakes by comparing unknown query terms against the document's unstemmed vocabulary.

The implementation uses RapidFuzz with normalized Levenshtein similarity.

```text
Original query:  Who was Henric?
Corrected query: Who was henrik?
```

Similarity is calculated as:

```text
Similarity = 1 - (Edit Distance / Maximum Word Length)
```

The current similarity threshold is `0.8`.

Spelling correction is performed before stemming to preserve useful character-level information.

### 3. Stemming

Snowball stemming reduces related grammatical word forms into common searchable representations.

```text
stopped  → stop
stopping → stop
stops    → stop
```

The same stemming configuration is applied to both corpus and query tokenization.

### 4. Dense Retrieval

Dense retrieval uses BGE-M3 to represent natural-language text as numerical vectors.

| Configuration | Value |
|---|---|
| Embedding model | bge-m3:latest |
| Dimensions | 1024 |
| Vector database | Qdrant |
| Similarity metric | Cosine similarity |
| Storage | Local persistent storage |

Each Qdrant point contains:

```json
{
    "id": 1,
    "vector": [0.021, -0.034, 0.057],
    "payload": {
        "id": 1,
        "text": "Original document chunk"
    }
}
```

The vector above is abbreviated for illustration. Actual embeddings contain 1024 dimensions.

Document embeddings are generated during initial ingestion and reused from persistent storage during subsequent executions.

Dense retrieval receives the original natural-language query without manual stemming or stopword removal.

### 5. Reciprocal Rank Fusion

BM25 scores and cosine similarity scores operate on different numerical scales.

Instead of directly combining incompatible scores, RRF assigns a new score based on each chunk's ranking position.

```math
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
```

Current configuration:

- RRF constant: `60`
- Equal retriever importance
- Final context: Top 3 chunks

Example:

```text
BM25 ranking:  [3, 1, 5]
Dense ranking: [1, 7, 3]

RRF ranking:   [1, 3, 7, 5]

Final chunks:  [1, 3, 7]
```

The fusion mechanism is implemented manually using Python dictionaries, score accumulation, and sorting.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| LangChain | Prompt templates and LLM integration |
| Ollama | Local model inference |
| BGE-M3 | Dense text embeddings |
| Qdrant | Vector storage and similarity search |
| BM25S | Sparse keyword retrieval |
| RapidFuzz | Fuzzy spelling correction |
| PyStemmer | Snowball stemming |
| PyMuPDF | PDF text extraction |
| Pydantic | Structured response validation |

## Project Structure

```text
.
├── main.py             # BM25 chatbot
├── main2.py            # Dense retrieval chatbot
├── main3.py            # Hybrid retrieval chatbot
├── chunking.py         # PDF processing, BM25, stemming, fuzzy search
├── embeddings.py       # BGE-M3 and Qdrant integration
├── ranking.py          # Reciprocal Rank Fusion
├── model.py            # Local LLM configuration
├── prompt.py           # LangChain prompt templates
├── aistructured.py     # Pydantic output schema
├── story/
│   └── clock.pdf       # Sample retrieval corpus
├── vector_db/          # Generated local vector storage
├── .gitignore
└── README.md
```

The three entry points allow independent testing of lexical, semantic, and hybrid retrieval.

## Installation

### 1. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install langchain langchain-core langchain-ollama
pip install langchain-text-splitters pymupdf
pip install bm25s PyStemmer rapidfuzz
pip install qdrant-client pydantic
```

### 3. Configure Ollama

Install Ollama and download the embedding model:

```bash
ollama pull bge-m3:latest
```

Download the conversational model configured in `model.py`.

Ensure Ollama is running before starting the application.

### 4. Run the application

BM25 retrieval:

```bash
python main.py
```

Dense retrieval:

```bash
python main2.py
```

Hybrid retrieval:

```bash
python main3.py
```

Qdrant's local storage directory is automatically initialized when required.

## Example Queries

Exact keyword retrieval:

```text
What time did the Meridian Keeper stop?
```

Fuzzy retrieval:

```text
Who was Henric?
```

Semantic retrieval:

```text
What instruments did the elderly craftsman manufacture for sailors?
```

Multi-fact retrieval:

```text
How many times did Henrik read the lines,
and how many lines was the verse?
```

## Structured LLM Output

Responses are validated using a Pydantic schema containing:

| Field | Description |
|---|---|
| found | Whether supporting information was found |
| answer | Generated document-grounded answer |
| confidence | Model-estimated confidence |
| relevance_score | Estimated relevance |
| search_mode | Retrieval strategy |
| keywords | Relevant query terms |
| algo_scores | Retrieval algorithm scores |
| citations | Supporting chunk references |

Structured output enforces response types and constraints. It does not independently guarantee factual correctness.

Retrieval metadata, confidence estimates, and citations require further validation.

## Design Decisions

- Implement retrieval and fusion logic independently rather than relying entirely on high-level RAG abstractions.
- Preserve consistent chunk IDs across sparse and dense retrieval.
- Maintain separate unstemmed and stemmed vocabularies for spelling correction and lexical retrieval.
- Preserve natural-language queries for semantic retrieval.
- Use persistent vector storage to avoid unnecessary document embedding generation.
- Separate retrieval, ranking, prompting, and generation into reusable modules.

## Development Roadmap

### Retrieval and Ranking

- [x] PDF extraction and chunking
- [x] BM25 sparse retrieval
- [x] Stopword removal
- [x] Snowball stemming
- [x] Fuzzy spelling correction
- [x] BGE-M3 dense embeddings
- [x] Qdrant vector storage
- [x] Reciprocal Rank Fusion implementation
- [ ] Weighted RRF
- [ ] Distribution-Based Score Fusion (DBSF)
- [ ] Cross-encoder reranking
- [ ] Query rewriting
- [ ] Query expansion
- [ ] Parent-child retrieval
- [ ] Adaptive retrieval routing

### AI Evaluation

- [ ] Golden evaluation dataset
- [ ] Recall@K
- [ ] Precision@K
- [ ] Mean Reciprocal Rank (MRR)
- [ ] nDCG
- [ ] Answer correctness
- [ ] Faithfulness and groundedness
- [ ] Citation validation
- [ ] Latency benchmarking
- [ ] Comparative retrieval experiments

### System Architecture and Optimization

- [ ] LangGraph orchestration
- [ ] Redis-backed conversational memory
- [ ] Semantic caching
- [ ] KV-cache optimization
- [ ] Cost-aware model routing
- [ ] Role-based document retrieval
- [ ] Prompt injection resistance
- [ ] Multimodal document retrieval
- [ ] Docker deployment

## Current Limitations

- Retrieval parameters have not yet been optimized using a labelled evaluation dataset.
- BM25 may return zero-score candidates.
- Fuzzy correction can incorrectly replace unfamiliar words.
- Conversation history is temporary and grows during the session.
- Follow-up questions are not yet rewritten before retrieval.
- Persistent embeddings require rebuilding when documents, chunking settings, or embedding models change.
- Local Qdrant mode is intended primarily for development and smaller datasets.
- Structured response metadata and citations are not yet independently validated.
- End-to-end hybrid retrieval testing is in progress.

## Project Philosophy

The objective is not simply to build a chatbot that answers questions from PDFs.

This project explores how modern retrieval systems work internally, how different algorithms complement one another, and how retrieval quality, generation accuracy, latency, and reliability can be measured and improved.

**Build. Understand. Evaluate. Optimize.**
