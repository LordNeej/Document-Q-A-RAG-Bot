# Document Q&A RAG Bot

Ask questions about any PDF document and get cited, grounded answers powered by
OpenAI embeddings and GPT-4o.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI  (app.py)                   │
│  ┌──────────────┐   PDF upload    ┌───────────────────────────┐ │
│  │  Sidebar     │ ─────────────►  │  embedder.process_pdf()   │ │
│  │  (upload)    │                 │  PyPDF2 → tiktoken chunks │ │
│  └──────────────┘                 │  → OpenAI embeddings      │ │
│                                   └────────────┬──────────────┘ │
│                                                │ (chunks, vecs) │
│                                   ┌────────────▼──────────────┐ │
│                                   │  retriever.build_index()  │ │
│                                   │  FAISS IndexFlatIP        │ │
│                                   └────────────┬──────────────┘ │
│  ┌──────────────┐  question       ┌────────────▼──────────────┐ │
│  │  Chat input  │ ─────────────►  │  retriever.search()       │ │
│  └──────────────┘                 │  embed query → top-3      │ │
│                                   │  chunks + re-rank scores  │ │
│                                   └────────────┬──────────────┘ │
│                                                │ (chunks)       │
│                                   ┌────────────▼──────────────┐ │
│                                   │  generator.generate()     │ │
│                                   │  GPT-4o, temp=0, cited    │ │
│                                   └────────────┬──────────────┘ │
│  ┌──────────────┐  answer +       ┌────────────▼──────────────┐ │
│  │  Chat window │ ◄─────────────  │  Display answer + source  │ │
│  │  + sources   │                 │  chunks expander          │ │
│  └──────────────┘                 └───────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| PDF parsing | PyPDF2 |
| Tokenization & chunking | tiktoken (cl100k_base) |
| Embeddings | OpenAI `text-embedding-3-small` (1536-dim) |
| Vector search | FAISS `IndexFlatIP` (cosine similarity) |
| Answer generation | OpenAI `gpt-4o`, temperature=0 |
| Env management | python-dotenv |

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd document-qa-rag
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...your-key-here...
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---
## Screenshot
<img width="1913" height="1072" alt="image" src="https://github.com/user-attachments/assets/3a8289ba-adf1-473e-b6a6-de2bcb2dc829" />

<img width="1917" height="1075" alt="image" src="https://github.com/user-attachments/assets/c057c18c-7ad1-4ca4-a17e-23cea5ddcb25" />

## How it works

1. **Upload** — Drop a PDF into the sidebar. The app extracts all text with PyPDF2.
2. **Chunk** — Text is split into 500-token windows with 50-token overlap using tiktoken, preserving context across chunk boundaries.
3. **Embed** — Each chunk is embedded with `text-embedding-3-small` and stored in a FAISS inner-product index (cosine similarity via L2 normalisation).
4. **Ask** — Type a question. It is embedded with the same model and the top 3 most similar chunks are retrieved.
5. **Answer** — GPT-4o reads the chunks and produces a cited answer. Every claim is tagged `[Source N]` referencing the matching passage shown below the answer.

---

## Project structure

```
document-qa-rag/
├── app.py           # Streamlit UI and session management
├── embedder.py      # PDF parsing, chunking, embedding
├── retriever.py     # FAISS index, semantic search, re-ranking
├── generator.py     # GPT-4o answer generation with citations
├── requirements.txt
├── .gitignore
└── README.md
```

---

Built by **Neeraj R**
