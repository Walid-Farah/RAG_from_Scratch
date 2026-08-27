# Lightweight RAG System 🚀

A modular, zero-framework **Retrieval-Augmented Generation (RAG)** pipeline built from scratch in Python.

This project demonstrates the fundamental mechanics of a RAG system without relying on high-level orchestration frameworks such as **LangChain** or **LlamaIndex**.

The pipeline covers document loading, text extraction, word-level chunking with overlap, semantic embeddings, cosine similarity search, Top-K retrieval, context construction, and LLM generation.

---

## 📌 Architecture & Workflow

```text
                    ┌─────────────────────────┐
                    │   Documents (.txt/.pdf)│
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │    Document Loader      │
                    │       TXT / PDF         │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │   Sliding Window        │
                    │   Word-Level Chunking   │
                    │   60 words / 30 overlap │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ Sentence Transformer   │
                    │ all-MiniLM-L6-v2       │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │   Chunk Embeddings     │
                    │    384 dimensions      │
                    └────────────┬────────────┘
                                 │
                                 │
User Question ──────┐           │
                    │           │
                    ▼           │
          ┌──────────────────┐  │
          │ Sentence         │  │
          │ Transformer      │  │
          └────────┬─────────┘  │
                   │            │
                   ▼            ▼
          ┌─────────────────────────────┐
          │     Cosine Similarity       │
          │  NumPy + scikit-learn       │
          └──────────────┬──────────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │ Top-K + Threshold    │
              │ Filtering            │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │   Context Builder    │
              │ + Source Metadata    │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │     Groq API         │
              │ openai/gpt-oss-120b  │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │   Grounded Answer    │
              └──────────────────────┘
```

---

## ✨ Key Features

### 📄 Multi-Format Document Parsing

The system automatically scans the `data/` directory and loads all supported documents.

Currently supported formats:

* `.txt`
* `.pdf`

PDF text extraction is handled using `PyPDF`.

You can add as many `.txt` and `.pdf` files as you want to the `data/` directory without modifying the RAG pipeline.

---

### ✂️ Sliding Window Chunking

Documents are split into overlapping chunks using a custom **word-level** chunking algorithm.

Default configuration:

```text
Chunk size: 60 words
Overlap:     30 words
```

The overlap helps preserve semantic context between consecutive chunks.

For example:

```text
Chunk 1:
word 1 → word 60

Chunk 2:
word 31 → word 90

Chunk 3:
word 61 → word 120
```

The chunking implementation is intentionally simple and built from scratch.

---

### 🧬 Semantic Vector Embeddings

Each text chunk is converted into a dense vector using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The resulting embeddings have **384 dimensions**.

The same model is also used to encode the user's question.

This allows the system to compare the semantic meaning of the question with the meaning of the document chunks.

---

### 🔍 Cosine Similarity Search

The system performs exact in-memory vector similarity search using:

* `scikit-learn`
* `numpy`

The similarity between the question embedding and every document chunk embedding is calculated using **cosine similarity**.

The results are then sorted by similarity score.

The retrieval process supports:

* **Top-K retrieval**
* **Similarity threshold filtering**

Current configuration:

```text
Top-K:              5
Score threshold:    0.4
```

Only chunks whose similarity score is above the threshold are considered.

No external vector database is currently used.

Embeddings are kept directly in memory using NumPy-compatible arrays.

---

### 📚 Multi-Document Retrieval

All supported files inside `data/` are automatically processed.

For example:

```text
data/
├── cat_facts.txt
├── dog.pdf
├── animals.txt
└── biology.pdf
```

The system combines the chunks from all documents into a single searchable collection.

Each chunk keeps its original source filename:

```python
{
    "text": "...",
    "source": "dog.pdf"
}
```

This allows the retrieval system to keep track of where each piece of information came from.

---

### 🤖 LLM Generation

After retrieving the most relevant chunks, the system builds a context containing both the retrieved text and its source.

Example:

```text
[Source: dog.pdf]
Dogs have whiskers...

[Source: cat_facts.txt]
Cats have...
```

This context is then sent to the Groq API.

The current model used by the project is:

```text
openai/gpt-oss-120b
```

The prompt instructs the model to answer using the retrieved context and to correct incorrect assumptions when the context provides contradictory information.

---

### 🛠️ Modern Python Tooling

The project uses [`uv`](https://github.com/astral-sh/uv) for dependency management and environment handling.

---

## 📁 Repository Structure

```text
RAG/
│
├── data/
│   ├── cat_facts.txt
│   └── dog.pdf
│
├── src/
│   └── rag/
│       ├── __init__.py
│       ├── document_loader.py
│       └── main.py
│
├── .env
├── .env.example
├── pyproject.toml
├── uv.lock
└── README.md
```

### File responsibilities

#### `data/`

Contains the documents used by the RAG system.

Supported formats:

```text
.txt
.pdf
```

---

#### `document_loader.py`

Responsible for loading and extracting text from supported document formats.

It automatically selects the appropriate loader based on the file extension.

---

#### `main.py`

Contains the complete RAG pipeline:

1. Document discovery
2. Document loading
3. Text chunking
4. Embedding generation
5. Question embedding
6. Cosine similarity search
7. Top-K retrieval
8. Threshold filtering
9. Context construction
10. Prompt construction
11. LLM generation

---

## 🛠️ Tech Stack

| Component              | Technology              |
| ---------------------- | ----------------------- |
| Language               | Python 3.12+            |
| Package Manager        | `uv`                    |
| Document Formats       | TXT, PDF                |
| PDF Extraction         | `pypdf`                 |
| Embeddings             | `sentence-transformers` |
| Embedding Model        | `all-MiniLM-L6-v2`      |
| Vector Size            | 384 dimensions          |
| Similarity             | Cosine Similarity       |
| Numerical Computing    | `numpy`                 |
| Similarity Computation | `scikit-learn`          |
| LLM Provider           | Groq                    |
| LLM Model              | `openai/gpt-oss-120b`   |
| Environment Variables  | `python-dotenv`         |

---

## 🚀 Getting Started

### Prerequisites

You need:

* Python `>= 3.12`
* [`uv`](https://github.com/astral-sh/uv)
* A Groq API key

---

### 1. Clone the Repository

```bash
git clone https://github.com/Walid-Farah/RAG.git

cd RAG
```

---

### 2. Install Dependencies

Using `uv`:

```bash
uv sync
```

Alternatively, using `pip`:

```bash
pip install .
```

---

### 3. Configure Environment Variables

Create a `.env` file in the root of the project.

You can use `.env.example` as a template:

```bash
cp .env.example .env
```

Then add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never commit your real API key to Git.

---

### 4. Add Your Documents

Place your `.txt` and `.pdf` files inside the `data/` directory.

For example:

```text
data/
├── cat_facts.txt
├── dog.pdf
├── animals.pdf
└── biology.txt
```

The program automatically detects and processes all supported files.

You do **not** need to manually specify each document in the code.

---

## 💻 Usage

Run the RAG pipeline with:

```bash
uv run python src/rag/main.py
```

The program will automatically:

1. Scan the `data/` directory.
2. Find all `.txt` and `.pdf` files.
3. Extract their text.
4. Split the text into overlapping chunks.
5. Generate embeddings for every chunk.
6. Generate an embedding for each question.
7. Calculate cosine similarity.
8. Retrieve the most relevant chunks.
9. Build the context.
10. Send the context and question to the Groq LLM.
11. Display the generated answer.

---

## 🔎 Example Retrieval Output

The debug search displays information about every retrieved chunk:

```text
============================================================
QUESTION
What is the technical term for a dog's whiskers?

============================================================
RESULTATS

--- RESULTAT 1 ---
Score  : 0.7421
Source : dog.pdf
Chunk :
Dogs have whiskers...

--- RESULTAT 2 ---
Score  : 0.5312
Source : cat_facts.txt
Chunk :
Cats have...
```

The source filename is preserved during retrieval so it is possible to identify which document provided the information.

---

## 🧠 How It Works Under the Hood

### 1. Document Ingestion

The system scans the `data/` directory:

```python
for file_path in os.listdir(data_folder):
```

Only `.txt` and `.pdf` files are processed.

Each document is loaded using the document loader.

---

### 2. Chunking

Each document is split into 60-word chunks with a 30-word overlap.

```text
60 words
30 words overlap
```

This produces a collection of smaller text segments that can be independently embedded and searched.

---

### 3. Embedding Generation

All chunks are encoded using:

```python
SentenceTransformer("all-MiniLM-L6-v2")
```

The resulting vectors contain 384 dimensions.

The user's question is encoded using the same model.

---

### 4. Query & Retrieval

The question embedding is compared with all document embeddings using cosine similarity.

The results are sorted from the most similar to the least similar.

The system then:

```text
1. Sorts similarity scores
2. Removes results below 0.4
3. Keeps up to 5 results
```

---

### 5. Context Construction

The retrieved chunks are combined into a single context.

Each chunk contains its source:

```text
[Source: dog.pdf]
Dogs have whiskers...

[Source: cat_facts.txt]
Cats have...
```

This context is inserted into the LLM prompt.

---

### 6. LLM Generation

The final prompt contains:

```text
Context
+
Question
```

The prompt instructs the LLM to use the retrieved context to answer the question.

The response is generated using:

```text
Groq API
openai/gpt-oss-120b
```

---

## 🎯 Design Goals

This project intentionally avoids high-level RAG frameworks.

The goal is to understand the individual components that make up a RAG system:

```text
Document Loading
       ↓
Chunking
       ↓
Embedding
       ↓
Vector Search
       ↓
Retrieval
       ↓
Context Augmentation
       ↓
LLM Generation
```

Instead of hiding these steps behind a framework, each stage is implemented explicitly in Python.

This makes the project useful for learning how RAG systems work internally.


## 🔮 Possible Improvements

Future improvements could include:

* Persistent vector storage
* FAISS or another vector index
* Better semantic chunking
* PDF page metadata
* Source citations in generated answers
* Reranking retrieved chunks
* Hybrid keyword + semantic search
* Query rewriting
* Conversation history
* Streaming LLM responses
* OCR support for scanned PDFs
* Caching embeddings
* Batch document ingestion
* Web interface or API

---

## 📜 License

This project is intended for educational and experimental purposes.
