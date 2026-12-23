# Document Loaders — Step 1: Reading Your Files

## What is a document loader?

A **document loader** reads data from somewhere (a file, a folder, a website...) and turns it into LangChain **`Document`** objects.

> **Analogy:** A loader is like a scanner. You feed in paper of any kind (PDF, spreadsheet, web page), and it gives you clean digital pages that the rest of the pipeline understands.

### Every `Document` has 2 parts

```python
Document(
    page_content = "The actual text...",                  # what the model will read
    metadata     = {"source": "notes.pdf", "page": 3}     # extra info ABOUT the text
)
```

💡 **Metadata is gold.** Later it lets you:
- show **where** an answer came from ("page 3 of notes.pdf")
- **filter** searches ("only search billing documents")

---

## Pseudo code

```
loader = PickTheRightLoader("my_file")
docs   = loader.load()          → list of Document
for each doc:
    look at doc.page_content    (the text)
    look at doc.metadata        (where it came from)
```

---

## The loaders in this folder

| File | Loader | Reads | You get |
|---|---|---|---|
| `text_loader.py` | `TextLoader` | `.txt` | 1 Document per file |
| `pdf_loader.py` | `PyPDFLoader` | `.pdf` | 1 Document **per page** |
| `csv_loader.py` | `CSVLoader` | `.csv` | 1 Document **per row** |
| `directory_loader.py` | `DirectoryLoader` | a whole folder | Documents from every matching file |
| `webbase_loader.py` | `WebBaseLoader` | a web page | 1 Document per URL |
| `custom_loader.py` | your own `BaseLoader` | anything | whatever you decide |
| `clean_and_enrich.py` | (production step) | output of any loader | cleaner text + better metadata |

All sample files are in [`../data/`](../data).

---

## 1. TextLoader — `text_loader.py`

```python
loader = TextLoader(DATA / "cricket.txt", encoding="utf-8")
docs = loader.load()

print(len(docs))              # 1
print(docs[0].page_content)   # the poem
print(docs[0].metadata)       # {'source': '.../cricket.txt'}

chain = prompt | model | parser
chain.invoke({"poem": docs[0].page_content})    # summarize it
```

Always pass `encoding="utf-8"` on Windows, or special characters can crash it.

## 2. PyPDFLoader — `pdf_loader.py`

```python
docs = PyPDFLoader(DATA / "dl-curriculum.pdf").load()
print(len(docs))          # 4  → one Document per page
print(docs[1].metadata)   # {..., 'page': 1, 'total_pages': 4}
```

⚠️ It only reads **text**. Scanned PDFs (photos of pages) need OCR. Tables and complex layouts work better with stronger parsers like **PyMuPDF**, **Unstructured** or **Docling**.

## 3. CSVLoader — `csv_loader.py`

```python
loader = CSVLoader(file_path=DATA / "Social_Network_Ads.csv", source_column="User ID")
docs = loader.load()      # 40 rows → 40 Documents
```

Each row becomes text like:
```
User ID: 15600137
Gender: Male
Age: 59
...
```

## 4. DirectoryLoader — `directory_loader.py`

```python
loader = DirectoryLoader(
    path=str(DATA / "books"),
    glob="**/*.pdf",          # which files (** = include sub-folders)
    loader_cls=PyPDFLoader,   # which loader for each file
)
for document in loader.lazy_load():
    print(document.metadata["source"])
```

### `load()` vs `lazy_load()`

| | `load()` | `lazy_load()` |
|---|---|---|
| How | Reads **everything** into memory at once | Gives you **one Document at a time** |
| Good for | Small folders | Big folders (thousands of files) |
| Analogy | Carrying all the groceries in one trip | Carrying one bag at a time |

## 5. WebBaseLoader — `webbase_loader.py`

```python
loader = WebBaseLoader("https://en.wikipedia.org/wiki/Retrieval-augmented_generation")
docs = loader.load()
chain.invoke({"question": "What is the page talking about?", "text": docs[0].page_content[:8000]})
```

- Many shopping sites (Amazon, Flipkart) **block bots** — that's why the URL was changed.
- Pages built with JavaScript look empty to this loader → use `PlaywrightURLLoader` / `SeleniumURLLoader`.
- Set a `USER_AGENT` so websites know who is visiting, and respect each site's rules.

## 6. Custom loader — `custom_loader.py` ⭐

When no ready-made loader fits your data, write one. You only need **one method**:

```python
class FAQLoader(BaseLoader):
    def __init__(self, file_path):
        self.file_path = file_path

    def lazy_load(self):                     # yield one Document at a time
        for line in open(self.file_path):
            item = json.loads(line)
            yield Document(
                page_content=f"Q: {item['question']}\nA: {item['answer']}",
                metadata={"category": item["category"]},
            )

docs = FAQLoader("faqs.jsonl").load()        # load() comes for free!
```

## 7. Clean and enrich — `clean_and_enrich.py` (production)

Real files are messy. Fix them **right after loading**:

```
for each document:
    remove weird characters, extra spaces, broken words ("learn-\ning" → "learning")
    skip pages that are empty
    add metadata: file_name, doc_type, ingested_at, char_count
```

Bad text in = bad answers out. This small step pays off a lot.

---

## Which loader should I use?

```
.txt file              → TextLoader
.pdf file              → PyPDFLoader   (complex/scanned → PyMuPDF, Unstructured, Docling)
.csv file              → CSVLoader
a whole folder         → DirectoryLoader
a web page             → WebBaseLoader (JavaScript-heavy → Playwright/Selenium loader)
my own format / an API → write a custom BaseLoader
```

## Run them

```bash
python "RAG/Document Loaders/pdf_loader.py"
python "RAG/Document Loaders/custom_loader.py"
```

Packages: `langchain-community pypdf beautifulsoup4` (all in `requirements.txt`).

## Remember

- A loader turns any source into `Document`s = **text + metadata**.
- PDF → one Document per **page**, CSV → one per **row**.
- Use `lazy_load()` for big folders.
- Clean the text and add good metadata — it improves everything later.
- ⚠️ These loaders live in `langchain-community`, which is no longer maintained. They still work; for long-term production, consider partner loaders (Docling, Unstructured) or a custom loader.
