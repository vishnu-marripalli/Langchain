# Vector Stores — Steps 3 & 4: Embedding and Storing Chunks

## What is a vector store?

A **vector store** (or vector database) saves your chunks **together with their embeddings** (the lists of numbers that capture meaning — see [`../../EmbeddedModels/`](../../EmbeddedModels/README.md)), and can quickly find the chunks **closest in meaning** to a question.

> **Analogy:** A normal database is like a phone book — you look things up by **exact name**.
> A vector store is like a librarian who understands **what you mean**: ask for "books about space travel" and you also get "rocket science" and "the Moon landing", even though the words differ.

```
add:     "Bumrah is a fast bowler"  →  embed  →  [0.12, -0.4, ...]  →  saved
search:  "Who bowls fast?"          →  embed  →  [0.11, -0.39, ...] →  find nearest  →  "Bumrah is a fast bowler"
```

---

## Pseudo code (same for every store)

```
store = SomeVectorStore(embedding_model)
store.add_documents(docs, ids=[...])                 # embed + save
results = store.similarity_search("question", k=2)   # top 2 closest chunks
results = store.similarity_search("question", k=2, filter={"team": "CSK"})   # + metadata filter
store.update_document(id, new_doc)                   # replace
store.delete(ids=[...])                              # remove
retriever = store.as_retriever()                     # plug into chains
```

LangChain gives **every vector store the same methods**, so switching from Chroma to Pinecone is mostly changing one line.

---

## The stores in this folder

All scripts use the **same 5 IPL players** (`sample_docs.py`) so you can compare them.

| File | Store | Runs where | Setup | Best for |
|---|---|---|---|---|
| `inmemory_store.py` | `InMemoryVectorStore` | RAM (in your program) | Nothing! Built into `langchain-core` | Tests, demos |
| `chroma_store.py` ⭐ | **Chroma** | Folder on your PC, or a server | `pip install langchain-chroma` | Learning, prototypes, small–medium apps |
| `faiss_store.py` | **FAISS** (Meta) | Inside your program, saved to files | `pip install faiss-cpu` | Very fast local search, offline |
| `qdrant_store.py` | **Qdrant** | Memory, Docker, or Qdrant Cloud | `pip install langchain-qdrant` | Production, strong filtering, hybrid search |
| `pgvector_store.py` | **PGVector** | Inside PostgreSQL | Docker + `pip install langchain-postgres` | Teams already using Postgres |
| `pinecone_store.py` | **Pinecone** | Fully managed cloud | API key + `pip install langchain-pinecone` | Production with zero servers to manage |
| `langchain_chroma.ipynb` | Chroma (notebook) | — | — | Step-by-step version of `chroma_store.py` |

`pgvector_store.py` and `pinecone_store.py` need a database or an account, so they won't run until you set those up (instructions are at the top of each file).

---

## Chroma — the full life cycle (`chroma_store.py`)

```python
vector_store = Chroma(
    collection_name="ipl_players",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory="chroma_db",          # saved to disk → survives restarts
)

vector_store.add_documents(IPL_DOCS, ids=IDS)                      # 1. add (with your own ids!)
vector_store.get(include=["documents", "metadatas"])               # 2. view
vector_store.similarity_search("Who is a bowler?", k=2)            # 3. search
vector_store.similarity_search_with_score("Who is a bowler?", k=2) # 4. search + score
vector_store.similarity_search("best player", filter={"team": "Chennai Super Kings"})  # 5. filter
vector_store.update_document(document_id="kohli", document=new_doc)  # 6. update
vector_store.delete(ids=["kohli"])                                 # 7. delete
retriever = vector_store.as_retriever(search_kwargs={"k": 2})      # 8. use in chains
```

### 💡 Always give your own ids

Without ids, the store invents random ones like `09a39dc6-3ba6-...` — that's why the old notebook's update/delete code broke on every new run. With ids like `"kohli"` you can always find, update or delete a document.
(Exception: **Qdrant** only accepts UUIDs or numbers — see how `qdrant_store.py` uses `uuid5` to turn names into stable UUIDs.)

### Combining filters (Chroma)
```python
{"$and": [{"team": "Mumbai Indians"}, {"role": "batsman"}]}
```
Other operators: `$or`, `$eq`, `$ne`, `$in`, `$nin`, `$gt`, `$lt`.

---

## ⚠️ Scores mean different things in different stores

| Store | Score type | Better match = |
|---|---|---|
| Chroma, FAISS | **Distance** | **lower** number |
| InMemory, Qdrant, Pinecone | **Similarity** | **higher** number |

Always check which one your store returns before setting thresholds.

---

## FAISS: saving and loading (`faiss_store.py`)

```python
vector_store = FAISS.from_documents(docs, embeddings, ids=ids)
vector_store.save_local("faiss_index")
loaded = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
```

⚠️ `allow_dangerous_deserialization=True` is needed because FAISS files use Python's `pickle`. **Only load index files you created yourself** — a malicious file could run code on your computer.

---

## Metadata filters: each store speaks its own dialect

```python
# Chroma / FAISS
filter={"team": "Chennai Super Kings"}
# PGVector / Pinecone
filter={"team": {"$eq": "Chennai Super Kings"}}
# InMemoryVectorStore — a Python function
filter=lambda doc: doc.metadata["team"] == "Chennai Super Kings"
# Qdrant — Filter objects
models.Filter(must=[models.FieldCondition(key="metadata.team", match=models.MatchValue(value="Chennai Super Kings"))])
```

---

## Which vector store should I use?

```
Just learning / a quick demo           → InMemoryVectorStore or Chroma
Local app, want it saved on disk       → Chroma
Need maximum speed, single machine     → FAISS
Production, self-hosted                → Qdrant (or Chroma server)
Already have PostgreSQL                → PGVector
Production, don't want to run servers  → Pinecone (or Qdrant Cloud / Chroma Cloud)
```

## Run them

```bash
python "RAG/Vector store/chroma_store.py"
python "RAG/Vector store/faiss_store.py"
python "RAG/Vector store/qdrant_store.py"
```

## Remember

- A vector store = chunks + embeddings + fast "find similar" search.
- Every store has the same LangChain methods: `add_documents`, `similarity_search`, `delete`, `as_retriever`.
- **Give documents your own ids** so you can update/delete them.
- Distance (lower = better) vs similarity (higher = better) — check your store!
- Use the **same embedding model** for adding and searching.
- FAISS lives in `langchain-community` (no longer maintained); Chroma, Qdrant, PGVector and Pinecone have their own maintained packages.
