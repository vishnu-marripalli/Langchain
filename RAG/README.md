# RAG — Letting the Model Read Your Own Documents

## What is RAG?

**RAG = Retrieval-Augmented Generation.**
In plain words: **find the right information first, then let the model answer using it.**

A model only knows what it learned during training. It doesn't know:
- your company's documents
- your PDF notes
- anything that happened after it was trained

RAG fixes that by **handing the model the relevant pages** together with the question.

> **Analogy:** A closed-book exam vs an **open-book exam**. Without RAG, the model answers from memory (and sometimes makes things up). With RAG, it looks things up in your book first.

---

## The RAG pipeline

```
   INDEXING (do once, or when documents change)        QUERYING (every question)
   ────────────────────────────────────────────        ─────────────────────────
1. LOAD     read files (PDF, web, CSV...)       ──┐
2. SPLIT    cut into small chunks                 │   5. RETRIEVE  find chunks similar to the question
3. EMBED    turn each chunk into numbers          │   6. AUGMENT   paste those chunks into the prompt
4. STORE    save in a vector database           ──┘   7. GENERATE  the model answers using them
```

### Pseudo code (the whole thing in 10 lines)
```
# indexing
docs    = load("my_files/")
chunks  = split(docs, size=800, overlap=100)
store   = vector_db.add(chunks, embedding_model)

# querying
question = "Can I get a refund?"
context  = store.search(question, top=4)
prompt   = "Answer ONLY from this context: {context}\nQuestion: {question}"
answer   = model.invoke(prompt)
```

---

## Folder map (read in this order)

| # | Folder | Pipeline step | What you learn |
|---|---|---|---|
| 1 | [`Document Loaders/`](Document%20Loaders/README.md) | 1. Load | Text, PDF, CSV, folders, web pages, your own custom loader, cleaning |
| 2 | [`Text Splitter/`](Text%20Splitter/README.md) | 2. Split | Length, structure, code, Markdown headers, tokens, semantic, choosing chunk size |
| 3 | [`Vector store/`](Vector%20store/README.md) | 3–4. Embed + Store | Chroma, FAISS, in-memory, Qdrant, PGVector, Pinecone |
| 4 | [`Retrievers/`](Retrievers/README.md) | 5. Retrieve | Similarity, MMR, multi-query, compression, BM25, hybrid, parent-document, self-query, re-ranking |
| 5 | [`Youtube Chatbot/`](Youtube%20Chatbot/README.md) | All steps | A complete project: chat with any YouTube video |
| 6 | [`Production/`](Production/README.md) | All steps, done properly | Safe re-ingestion, citations, streaming, chat memory, agents, evaluation, an API |
| — | `data/` | — | Sample files used by every script |

---

## Setup

```bash
cd C:\Users\vishnu\Desktop\Langchain
venv\Scripts\activate
pip install -r requirements.txt
```

Keys go in the `.env` file (see `.env.example` in the project folder). You need at least `OPENAI_API_KEY`.

Run any script from the project folder:
```bash
python "RAG/Document Loaders/pdf_loader.py"
python RAG/Production/01_ingest.py
```
(Use quotes around paths with spaces.)

---

## ⚠️ Important: `langchain-community` is frozen

LangChain stopped maintaining the `langchain-community` package in 2026 (it no longer gets fixes).
Many loaders and retrievers (PDF, CSV, web, FAISS, BM25, Wikipedia) still live there and **still work**, so the learning scripts use them — but you will see a `DeprecationWarning`.

For production, prefer **dedicated packages** that are still maintained:

| Use | Maintained package |
|---|---|
| Core pieces (documents, prompts, retrievers, in-memory store) | `langchain-core` |
| Text splitters | `langchain-text-splitters` |
| Models + embeddings | `langchain-openai`, `langchain-anthropic`, `langchain-huggingface` |
| Vector stores | `langchain-chroma`, `langchain-qdrant`, `langchain-postgres`, `langchain-pinecone` |
| Advanced retrievers (multi-query, ensemble, parent-doc...) | `langchain-classic` |
| Document parsing | partner loaders like Docling or Unstructured, or your own loader |

The [`Production/`](Production/README.md) folder follows this rule and does **not** use `langchain-community`.

---

## Production checklist

Use this before you ship a RAG app. Each item links to where it's shown.

| ✅ | Topic | Why it matters | Where |
|---|---|---|---|
| ☐ | Clean text + rich metadata | Garbage in = garbage out; metadata enables citations and filters | `Document Loaders/clean_and_enrich.py` |
| ☐ | Sensible chunking | Wrong chunk size is the #1 cause of bad answers | `Text Splitter/` |
| ☐ | Persistent vector DB | Don't re-embed everything on every start | `Vector store/`, `Production/config.py` |
| ☐ | No duplicate chunks on re-ingest | Duplicates waste money and skew answers | `Production/01_ingest.py` |
| ☐ | Embedding cache | Never pay twice for the same text | `Production/config.py` |
| ☐ | Better retrieval (MMR / hybrid / re-rank) | Plain similarity is often not enough | `Retrievers/` |
| ☐ | Grounded prompt + "I don't know" | Stops made-up answers | `Production/rag_chain.py` |
| ☐ | Citations | Users can check answers | `Production/02_ask_with_citations.py` |
| ☐ | Prompt-injection guard | Documents may contain malicious instructions | `Production/rag_chain.py` |
| ☐ | Access control (metadata filters) | Users must only see documents they're allowed to | `Production/02_ask_with_citations.py` |
| ☐ | PII protection | Don't send personal data to the LLM unnecessarily | `Production/05_agentic_rag.py` |
| ☐ | Streaming + async | Feels fast, handles many users | `Production/03_streaming_and_async.py` |
| ☐ | Chat memory / follow-ups | "What about it?" must make sense | `Production/04_conversational_rag.py` |
| ☐ | Timeouts, retries, fallback model | Providers have outages | `Production/config.py` |
| ☐ | Evaluation | Know if a change made things better or worse | `Production/06_evaluate_rag.py` |
| ☐ | Monitoring / tracing | See what happened when a user complains | LangSmith (see `Production/README.md`) |
| ☐ | API with validation + health check | How apps actually use your bot | `Production/07_api_server.py` |
| ☐ | Secrets in `.env`, never in code | Leaked keys get abused | `.env`, `.gitignore` |
