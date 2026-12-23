# Text Splitters — Step 2: Cutting Documents into Chunks

## Why split at all?

You can't just give the model a whole 300-page book:

1. **Models have a size limit** (the "context window").
2. **Search works better on small pieces.** A small chunk is about one thing, so it matches a question precisely.
3. **Cost.** You pay per token — sending only the relevant 4 chunks is far cheaper than the whole book.

> **Analogy:** You don't photocopy a whole textbook to answer one question. You find the right **paragraph**. Splitting creates those paragraphs ahead of time.

---

## Two settings you'll always see

| Setting | Meaning | Typical value |
|---|---|---|
| `chunk_size` | Max size of each chunk | 500–1000 characters |
| `chunk_overlap` | How much neighbouring chunks share | 10–20% of chunk_size |

**Why overlap?** If an important sentence sits on the border between two chunks, overlap makes sure it appears **whole** in at least one of them.

```
chunk 1: [..........AAAA]
chunk 2:            [AAAA..........]     ← "AAAA" is in both
```

---

## Pseudo code

```
splitter = SomeSplitter(chunk_size=500, chunk_overlap=50)
chunks   = splitter.split_documents(docs)   # Documents in → smaller Documents out (metadata kept!)
# or
chunks   = splitter.split_text("some long string")   # string in → list of strings out
```

---

## The splitters in this folder

| File | Type | Cuts at | Best for |
|---|---|---|---|
| `length_based.py` | `CharacterTextSplitter` | every N characters | Understanding the basics |
| `text_structure_based.py` | `RecursiveCharacterTextSplitter` ⭐ | paragraphs → lines → words | **Default choice for most text** |
| `markdown_splitting.py` | `RecursiveCharacterTextSplitter.from_language(MARKDOWN)` | headings, code blocks | Markdown files |
| `python_code_splitting.py` | `from_language(PYTHON)` | classes, functions | Source code |
| `markdown_header_splitting.py` | `MarkdownHeaderTextSplitter` | headings, **saves them as metadata** | Docs, wikis, help centres |
| `token_based.py` | `from_tiktoken_encoder` | N **tokens** | Matching model limits exactly |
| `semantic_meaning_based.py` | `SemanticChunker` | where the **topic changes** | Mixed-topic text |
| `choosing_chunk_size.py` | (experiment) | — | Comparing chunk sizes |

> In LangChain 1.x, import splitters from **`langchain_text_splitters`**.
> The old `from langchain.text_splitter import ...` no longer works.

---

## 1. Length-based — `length_based.py`

```python
splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=0, separator="")
chunks = splitter.split_documents(docs)
```

Cuts every 200 characters — even in the middle of a word ("...activation f" | "unction..."). Simple, but rough.

## 2. Structure-based (recursive) — `text_structure_based.py` ⭐

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_text(text)
```

**How "recursive" works:**
```
try to cut at paragraphs ("\n\n")
    still too big? → cut at lines ("\n")
        still too big? → cut at spaces (" ")
            still too big? → cut anywhere ("")
```
It always prefers the **most natural** cut. That's why it's the best default.

## 3. Language-aware — `markdown_splitting.py`, `python_code_splitting.py`

```python
splitter = RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, chunk_size=300)
```

Knows the "natural cut points" of a language: `class` and `def` for Python, `#` headings for Markdown. Keeps functions in one piece. Supports JS, Java, Go, HTML, and many more.

## 4. Markdown headers → metadata — `markdown_header_splitting.py` ⭐ (production)

```python
header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "h2")])
sections = header_splitter.split_text(markdown_text)

size_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
chunks = size_splitter.split_documents(sections)
```

Result:
```
{'h1': 'CloudNest Refund Policy', 'h2': 'Monthly plans'} -> "Monthly plans are not refundable..."
```

The chunk now **knows its section title**. Great for citations ("from Refund Policy › Monthly plans") and for search quality.

## 5. Token-based — `token_based.py`

```python
splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base", chunk_size=40, chunk_overlap=8   # sizes in TOKENS
)
```

Models count **tokens**, not characters (1 token ≈ ¾ of a word). Measuring in tokens means you never accidentally exceed a model's limit.

## 6. Semantic — `semantic_meaning_based.py`

```python
splitter = SemanticChunker(OpenAIEmbeddings(), breakpoint_threshold_type="standard_deviation")
docs = splitter.create_documents([text])
```

```
embed every sentence
compare each sentence with the next one
big difference in meaning? → start a new chunk here
```
Smart (farming text and cricket text end up in different chunks), but **slower and costs embedding calls**. Lives in `langchain-experimental`.

## 7. Choosing a chunk size — `choosing_chunk_size.py`

```
chunk_size  overlap  chunks  avg chars
       200       20      19        127
       500       50       8        304
      1000      100       4        610
```

| Small chunks | Large chunks |
|---|---|
| ✅ precise search | ✅ more context per chunk |
| ❌ may miss surrounding context | ❌ fuzzier search, bigger prompts |

**Start with 500–1000 characters and 10–20% overlap**, then measure with `../Production/06_evaluate_rag.py` and adjust.

---

## Which splitter should I use?

```
Normal text (articles, PDFs)   → RecursiveCharacterTextSplitter   ⭐
Markdown / docs / wikis        → MarkdownHeaderTextSplitter + Recursive
Source code                    → RecursiveCharacterTextSplitter.from_language(...)
Must respect token limits       → from_tiktoken_encoder
Mixed topics, quality matters  → SemanticChunker (costs more)
```

## Run them

```bash
python "RAG/Text Splitter/text_structure_based.py"
python "RAG/Text Splitter/markdown_header_splitting.py"
```

## Remember

- Split because of **model limits**, **search precision** and **cost**.
- `RecursiveCharacterTextSplitter` is the default — it cuts at natural places.
- **Overlap** protects sentences that sit on a border.
- `split_documents()` keeps metadata; `split_text()` works on plain strings.
- There's no perfect chunk size — **test and measure**.
