# YouTube Chatbot — A Complete RAG Project

Ask questions about **any YouTube video** that has captions, and get answers with **timestamps**.

```
You: Is nuclear fusion discussed in this video?
Bot: Yes — around [41:20] they talk about using AI to control the plasma in fusion reactors... [43:05]
```

This project uses **every RAG step** from the earlier folders.

---

## How it works

```
1. LOAD      download the video's captions (youtube-transcript-api)
2. SPLIT     group caption lines into ~1000-character chunks, remembering each chunk's start time
3. EMBED     turn each chunk into numbers (OpenAI embeddings)
4. STORE     save them in a vector store
5. RETRIEVE  find the 4 chunks closest to the question
6. AUGMENT   put them in the prompt: "answer ONLY from this transcript"
7. GENERATE  the model answers
```

### Pseudo code
```
video_id   = get_id_from(url)
transcript = download_captions(video_id)
chunks     = split(transcript)                    # keep timestamps!
store      = vector_store(chunks)                 # skip if this video was indexed before

loop:
    question = ask user
    context  = store.search(question, top=4)
    answer   = model("Answer only from: {context}. Question: {question}")
    print answer (streaming)
```

---

## Two versions

| File | What it is | Use it for |
|---|---|---|
| `rag_using_langchain.ipynb` | The step-by-step notebook | **Learning** each step, looking at intermediate results |
| `youtube_chatbot.py` | A clean, reusable script | **Actually using** it, and seeing production habits |

### What the script adds over the notebook

| Feature | Notebook | Script |
|---|---|---|
| Accepts a full URL (`youtube.com/watch?v=...`, `youtu.be/...`) | ❌ id only | ✅ |
| Timestamps in answers `[12:34]` | ❌ | ✅ |
| Saves the index, so each video is embedded **once** | ❌ re-embeds every run | ✅ (Chroma on disk) |
| Retrieval | similarity | **MMR** (less repetition) |
| Streaming answers | ❌ | ✅ |
| Clear errors (no captions, private video) | partly | ✅ |
| Interactive chat loop | ❌ | ✅ |

---

## Key code (script)

### Keep timestamps while chunking
```python
Document(
    page_content="...caption text of this chunk...",
    metadata={"start": 2480.5, "timestamp": "41:20",
              "url": "https://www.youtube.com/watch?v=Gfr50f6ZBvo&t=2480s"},
)
```
Each chunk knows **when** it happens, so the answer can point to the exact moment.

### Only embed a video once
```python
store = Chroma(collection_name=f"video_{video_id}", persist_directory="video_indexes", ...)
if store.get(limit=1)["ids"]:
    print("Using saved index")          # free and instant
else:
    store.add_documents(chunks, ids=...) # first time only
```

### The chain
```python
chain = (
    RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),   # chunks with [mm:ss] labels
        "question": RunnablePassthrough(),
    })
    | PROMPT | llm | StrOutputParser()
)
for token in chain.stream(question):
    print(token, end="")
```

---

## What changed in the notebook (bug fix)

The notebook crashed with:
```
AttributeError: type object 'YouTubeTranscriptApi' has no attribute 'get_transcript'
```
`youtube-transcript-api` version 1.x changed how it works. Old vs new:

```python
# OLD (broken)
transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
transcript = " ".join(chunk["text"] for chunk in transcript_list)

# NEW
fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
transcript = " ".join(snippet.text for snippet in fetched)
```

Other notebook fixes: the API key was removed from the code (it now loads from `.env`), the old `langchain.text_splitter` import was updated, and hard-coded chunk ids were replaced.

---

## Run it

```bash
pip install youtube-transcript-api langchain-chroma langchain-openai
python "RAG/Youtube Chatbot/youtube_chatbot.py" https://www.youtube.com/watch?v=Gfr50f6ZBvo
```
Type `exit` to quit.

## Good to know

- Only works for videos **with captions** (auto-generated captions count).
- YouTube often **blocks requests from cloud servers**. It works fine from your own PC; if you deploy it, read the youtube-transcript-api docs about proxies.
- Long videos = more chunks = higher one-time embedding cost (still small with `text-embedding-3-small`).

## Remember

- This one project uses the whole RAG pipeline: load → split → embed → store → retrieve → answer.
- **Metadata (timestamps)** turns a good answer into a checkable answer.
- **Save your index** so you never pay to embed the same thing twice.
