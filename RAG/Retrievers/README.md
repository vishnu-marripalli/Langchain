# Retrievers — Step 5: Finding the Right Chunks

## What is a retriever?

A **retriever** takes a **question** and returns the **most relevant Documents**.

```
"Can I get a refund?"  →  retriever  →  [Document, Document, Document]
```

> **Analogy:** The vector store is the library. The retriever is the **librarian** — and different librarians have different search strategies. Some search by meaning, some by exact keywords, some ask you clarifying questions first, some double-check their picks.

### Retriever vs vector store

A vector store is **one** way to retrieve. A retriever is anything with `.invoke(question) → list of Documents` — it could search a vector store, Wikipedia, keywords, or combine several of them. Because retrievers are **Runnables**, they plug straight into chains:

```python
chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | model
```

---

## Pseudo code

```
retriever = make_a_retriever(...)
docs      = retriever.invoke("my question")
context   = join(doc.page_content for doc in docs)
answer    = model.invoke(prompt(context, question))
```

---

## All the retrievers in this folder

| File | Retriever | Strategy in one line | Extra cost |
|---|---|---|---|
| `vectorstore_retriever.py` | Vector store retriever | Closest in meaning (+ score threshold, filters) | — |
| `mmr_retriever.py` | MMR | Relevant **and** not repeating each other | — |
| `wikipedia_retriever.py` | `WikipediaRetriever` | Search Wikipedia live | — |
| `bm25_retriever.py` | `BM25Retriever` | Exact **keywords** (no AI) | — |
| `hybrid_ensemble_retriever.py` ⭐ | `EnsembleRetriever` | Keywords **+** meaning combined | — |
| `multiquery_retriever.py` | `MultiQueryRetriever` | LLM rewrites the question several ways | 1 LLM call |
| `contextual_compression_retriever.py` | `ContextualCompressionRetriever` | Retrieve, then cut out irrelevant parts | LLM calls (or cheap filter) |
| `parent_document_retriever.py` | `ParentDocumentRetriever` | Search small chunks, return big ones | — |
| `self_query_retriever.py` | `SelfQueryRetriever` | LLM turns the question into search + **filter** | 1 LLM call |
| `reranking_retriever.py` ⭐ | Cross-encoder re-ranker | Fetch many, let a smarter model re-order | Local model or API |
| `langchain_retrievers.ipynb` | (notebook) | Step-by-step versions of several of these | — |

> **LangChain 1.x imports:** the "advanced" retrievers (`MultiQueryRetriever`, `ContextualCompressionRetriever`, `EnsembleRetriever`, `ParentDocumentRetriever`, `SelfQueryRetriever`) moved to **`langchain_classic.retrievers`**.
> The old `from langchain.retrievers...` imports no longer work.

---

## 1. Vector store retriever — `vectorstore_retriever.py`

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
```

Three search types:

| `search_type` | What it does |
|---|---|
| `"similarity"` (default) | Top **k** closest chunks |
| `"similarity_score_threshold"` | Only chunks **above a minimum score** — returns nothing if nothing is relevant (great for "I don't know") |
| `"mmr"` | Relevant + diverse (next section) |

```python
vector_store.as_retriever(search_type="similarity_score_threshold",
                          search_kwargs={"score_threshold": 0.3, "k": 4})
vector_store.as_retriever(search_kwargs={"k": 2, "filter": {"topic": "embeddings"}})
```

## 2. MMR — `mmr_retriever.py`

**Problem:** plain similarity often returns 3 chunks that all say "LangChain is for LLM apps".
**MMR (Maximal Marginal Relevance):**
```
pick the most relevant chunk
then repeatedly pick the chunk that is relevant BUT most different from those already picked
```
```python
vector_store.as_retriever(search_type="mmr",
                          search_kwargs={"k": 3, "fetch_k": 6, "lambda_mult": 0.5})
```
`lambda_mult`: `1.0` = only relevance, `0.0` = only diversity.

## 3. Wikipedia — `wikipedia_retriever.py`

```python
retriever = WikipediaRetriever(top_k_results=2, lang="en")
docs = retriever.invoke("the geopolitical history of india and pakistan")
```
No vector store at all — the "database" is Wikipedia. Shows that a retriever is **any** source of relevant documents.

## 4. BM25 (keywords) — `bm25_retriever.py`

Embeddings understand **meaning** but can miss **exact words**: error codes, product IDs, names.

```python
retriever = BM25Retriever.from_documents(docs, k=2)
retriever.invoke("ERR-4032")      # finds the exact code instantly
```
Classic search-engine math: rare words that appear in a document score high. No AI, no API, free.

## 5. Hybrid search — `hybrid_ensemble_retriever.py` ⭐

Get the **best of both**: keywords (BM25) + meaning (vectors).

```python
hybrid = EnsembleRetriever(retrievers=[keyword_retriever, meaning_retriever], weights=[0.5, 0.5])
hybrid.invoke("my card got ERR-4032, why did my payment fail?")
```
Results are merged with **Reciprocal Rank Fusion**: chunks ranked high by **both** win. One of the most effective upgrades for real-world RAG.

## 6. Multi-query — `multiquery_retriever.py`

```
user:  "How to improve energy levels and maintain balance?"
LLM →  "How to boost energy?"  /  "Ways to stay balanced?"  /  "Tips for more energy?"
search with EACH version → merge results, remove duplicates
```
```python
MultiQueryRetriever.from_llm(retriever=vector_store.as_retriever(), llm=ChatOpenAI(model="gpt-4o-mini"))
```
Helps with **vague questions**. The plain search returns "energy" docs about solar panels and black holes; multi-query leans towards the health docs.

## 7. Contextual compression — `contextual_compression_retriever.py`

**Problem:** a chunk about the Grand Canyon contains one sentence about photosynthesis. Sending the whole chunk wastes tokens.

```python
# A: LLM extracts only the relevant sentences (accurate, costs LLM calls)
compressor = LLMChainExtractor.from_llm(llm)
# B: drop chunks below a similarity score (cheap, fast)
compressor = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.3)

retriever = ContextualCompressionRetriever(base_retriever=base_retriever, base_compressor=compressor)
```

## 8. Parent document — `parent_document_retriever.py`

**The chunk-size dilemma:** small chunks search better; big chunks answer better.

```
store SMALL "child" chunks (150 chars) in the vector store  → used for searching
store BIG "parent" chunks (600 chars) in a docstore          → returned to the model
search finds a child → return its parent
```
```python
ParentDocumentRetriever(vectorstore=..., docstore=InMemoryStore(),
                        child_splitter=RecursiveCharacterTextSplitter(chunk_size=150),
                        parent_splitter=RecursiveCharacterTextSplitter(chunk_size=600))
```

## 9. Self-query — `self_query_retriever.py`

The LLM splits a question into **what to search for** + **a metadata filter**:

```
"science fiction movies from before 2000"
   → search: "science fiction"     filter: genre == "science fiction" AND year < 2000
```
```python
SelfQueryRetriever.from_llm(llm=..., vectorstore=chroma,
                            document_contents="Brief summary of a movie",
                            metadata_field_info=[AttributeInfo(name="year", type="integer", ...), ...],
                            structured_query_translator=ChromaTranslator())
```
Needs `pip install lark`. Passing `structured_query_translator` explicitly works around a bug in `langchain-classic`.

## 10. Re-ranking — `reranking_retriever.py` ⭐

```
step 1 (fast, rough):  vector search → top 6–20 candidates
step 2 (slow, smart):  a CROSS-ENCODER reads (question + chunk) together and scores each
step 3:                keep the top 3
```
```python
reranker = CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base"), top_n=3)
retriever = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)
```
Why it's better: embeddings compare question and chunk **separately**; a cross-encoder reads them **together**, like a human would. Free local model (~1 GB download the first time), or hosted options like Cohere Rerank.

---

## Which retriever should I use?

```
Start here                                  → vector store retriever (similarity or MMR)
Users search for codes, IDs, exact names    → hybrid (BM25 + vectors)
Results are repetitive                      → MMR
Questions are vague / short                 → multi-query
Answers need more surrounding context       → parent document
Questions mention filters ("after 2020")    → self-query
Want the biggest quality boost              → add re-ranking on top of any of these
Chunks are long and noisy                   → contextual compression
```

A strong production setup is often: **hybrid search → re-ranker → top 3–5 chunks**.

## Run them

```bash
python RAG/Retrievers/mmr_retriever.py
python RAG/Retrievers/hybrid_ensemble_retriever.py
python RAG/Retrievers/reranking_retriever.py
```

## Remember

- A retriever = question in → relevant Documents out. It's a Runnable, so it fits in chains.
- **Similarity** finds meaning, **BM25** finds exact words, **hybrid** does both.
- **MMR** removes repetition, **multi-query** handles vague questions.
- **Re-ranking** is one of the biggest quality wins.
- Advanced retrievers live in `langchain_classic` in LangChain 1.x.
