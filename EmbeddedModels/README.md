# Embedding Models — Turning Meaning into Numbers

## What is an embedding?

An **embedding** turns a piece of text into a **list of numbers** (a "vector").
The clever part: texts with **similar meaning** get **similar numbers**.

```
"Delhi is the capital of India"   →  [0.12, -0.45, 0.88, ... ]
"New Delhi is India's capital"    →  [0.11, -0.44, 0.86, ... ]   ← very close!
"I like eating pizza"             →  [-0.70, 0.31, 0.05, ... ]  ← far away
```

> **Analogy:** Imagine a giant map where every sentence is a dot. Sentences about cricket sit in one neighbourhood, sentences about food in another. An embedding is the sentence's **GPS location** on that map.

---

## Why is this useful?

Computers can't understand meaning, but they're great at comparing numbers. Embeddings let you:

- 🔍 **Search by meaning** — "tell me about bumrah" finds the sentence about Jasprit Bumrah, even if the words don't match exactly
- 📚 **RAG** — find the right page of your documents to give the model (see [`../RAG/`](../RAG/README.md))
- 🗂️ Group similar items, recommend similar products, find duplicates

---

## Two methods to know

| Method | Use it for | Returns |
|---|---|---|
| `embed_query("one text")` | A **single** text (usually the user's question) | one vector `[...]` |
| `embed_documents([text1, text2, ...])` | **Many** texts (your documents) | a list of vectors `[[...], [...], ...]` |

---

## 1. Embed one sentence — `1_embedding_openai_query.py`

```python
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)
result = embedding.embed_query("Delhi is the capital of India")
print(result)       # → a list of 32 numbers
```

`dimensions` = **how many numbers** in the list.
More numbers = more detail about the meaning, but more storage. (32 is tiny, just for demos.)

## 2. Embed many sentences — `2_embedding_openai_docs.py`

```python
documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]
result = embedding.embed_documents(documents)    # → 3 lists of 32 numbers
```

## 3. Free, on your own computer — `3_embedding_hf_local.py`

```python
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
vector = embedding.embed_documents(documents)
```

No API key, no cost. It downloads a small model the first time.

---

## 4. Find the most similar document — `4_document_similarity.py` ⭐

This is a **mini search engine**.

### Pseudo code
```
documents = 5 sentences about cricketers
question  = "tell me about bumrah"

turn every document into numbers
turn the question into numbers
compare the question with each document  (cosine similarity)
pick the document with the highest score
```

### Code
```python
doc_embeddings  = embedding.embed_documents(documents)
query_embedding = embedding.embed_query('tell me about bumrah')

scores = cosine_similarity([query_embedding], doc_embeddings)[0]
# scores → [0.21, 0.19, 0.18, 0.20, 0.67]   (one score per document)

index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]   # the highest
print(documents[index])
# → "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
```

### What is cosine similarity?

It measures **how much two vectors point in the same direction**:

| Score | Meaning |
|---|---|
| close to **1** | almost the same meaning |
| around **0** | unrelated |
| close to **-1** | opposite |

> Picture two arrows from the same starting point. If they point the same way → similar. If they're at a right angle → unrelated.

---

## Files in this folder

| File | What it shows | API key? |
|---|---|---|
| `1_embedding_openai_query.py` | Embed one sentence | ✅ OpenAI |
| `2_embedding_openai_docs.py` | Embed many sentences | ✅ OpenAI |
| `3_embedding_hf_local.py` | Free local embeddings | ❌ |
| `4_document_similarity.py` | Find the best-matching document | ✅ OpenAI |

## Run them

```bash
python EmbeddedModels/4_document_similarity.py
python EmbeddedModels/3_embedding_hf_local.py
```

## Remember

- Embedding = text → list of numbers that captures **meaning**.
- `embed_query` for one text, `embed_documents` for many.
- **Cosine similarity** compares two embeddings: closer to 1 = more similar.
- Always use the **same embedding model** for your documents and your questions, or the numbers won't match.
