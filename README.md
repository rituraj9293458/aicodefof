# Local Structured Chatbot (Hybrid RAG Foundation)

A lightweight, offline-first terminal chatbot built with **Ollama**, **LangChain**, and **Pydantic**. It serves as the modular foundation for a hybrid retrieval-augmented generation (RAG) pipeline designed to query long-form texts such as stories and poems without relying on cloud APIs.

---

## Features

- **100% local inference** — runs locally through Ollama with no external API keys required.
- **Modular separation** — keeps model config, prompt template, output schema, and runtime loop in separate files.
- **Multi-turn memory** — maintains conversation context in RAM using `HumanMessage`, `AIMessage`, and `MessagesPlaceholder`.
- **Validated structured outputs** — uses `ChatOllama.with_structured_output(RAGOutput)` to enforce typed JSON responses instead of unparsed plain text.

---

## Project Structure

```text
.
├── main.py            # Entry point: input loop, history tracking, and chain execution
├── model.py           # Local Ollama model configuration (ChatOllama)
├── prompt.py          # ChatPromptTemplate with system prompt and history placeholder
├── schema.py          # Pydantic RAGOutput blueprint for structured responses
├── requirements.txt   # Python dependencies
├── .gitignore         # Excludes venv/, cache files, secrets, and local artefacts
└── README.md
```

---

## Structured Output Schema (`RAGOutput`)

Every response from the model is validated against `RAGOutput` in `schema.py`:

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `found` | `bool` | `True` | `True` only when the answer is supported by the text |
| `answer` | `str` | *(required)* | Final grounded answer (`min_length=1`) |
| `confidence` | `Literal["low", "medium", "high"]` | *(required)* | Model's reported confidence level |
| `relevance_score` | `float` | *(required)* | Relevance score constrained between `0.0` and `1.0` |
| `search_mode` | `Literal["bm25", "vector", "hybrid"]` | `"hybrid"` | Retrieval mode used |
| `keywords` | `list[str]` | `[]` | Matched keywords (up to 5 items) |
| `algo_scores` | `dict[str, float]` | `{}` | Score breakdown per retrieval algorithm |
| `citations` | `list[str]` | `[]` | Supporting source lines or chunk IDs |

---

## Prerequisites

- **Python 3.10+**
- **Ollama** installed and running locally
- At least one pulled Ollama model (for example, `llama3`)

---

## Setup & Usage

Open a terminal inside the project folder and follow these steps:

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Git Bash) / Linux / macOS:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull the local model

```bash
ollama pull llama3
```

To use a different local model, run `ollama list` and update the `model=` value inside `model.py`.

### 4. Run the chatbot

```bash
python main.py
```

Type your message at the `You:` prompt. Type `exit` to stop the session.

---

## How It Works

1. `main.py` reads the user's input (`q`) inside a `while True` loop and passes `{"history": history, "q": q}` into `chain.invoke(...)`.
2. `prompt.py` combines the system instruction, past turns injected via `MessagesPlaceholder("history")`, and the latest user message.
3. `model.py` sends that formatted message list to the local Ollama model wrapped with `.with_structured_output(RAGOutput)` from `schema.py` (`temperature=0` for steadier JSON output).
4. `main.py` prints the parsed fields (`result.answer`, `result.found`, `result.confidence`, etc.) and appends `HumanMessage(content=q)` and `AIMessage(content=result.answer)` back into `history` for the next turn.

---

## Notes & Troubleshooting

- **Parsing failures on smaller local models:** If a model occasionally breaks the schema rules, pass `include_raw=True` to `llm.with_structured_output(RAGOutput, include_raw=True)` to inspect `response["raw"].content` and `response["parsing_error"]` without crashing the loop.
- **Session memory:** Conversation history lives in a Python list in RAM and resets whenever `main.py` restarts.
- **Populating retrieval metrics later:** Once retrieval is connected, overwrite `result.search_mode` and `result.algo_scores` in Python with actual retriever values instead of relying on the LLM to estimate them.

---

## Roadmap

- [ ] Document ingestion and chunking tailored for long stories and poems (with neighbour chunk IDs)
- [ ] Hybrid retrieval combining BM25 keyword search and dense vector search (FAISS)
- [ ] Score fusion and reranking, populating `algo_scores` and `citations` directly from retrieved chunks
- [ ] Local, offline trace observability with Arize Phoenix or MLflow Tracing
