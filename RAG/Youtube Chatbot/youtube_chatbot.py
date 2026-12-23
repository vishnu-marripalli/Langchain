"""
YouTube Chatbot - the notebook turned into a reusable, production-style script.

Improvements over the notebook:
  * works with a full YouTube URL or just the video id
  * keeps TIMESTAMPS, so every answer can say where in the video it came from: [12:34]
  * saves the index to disk (Chroma), so each video is embedded only ONCE (saves money and time)
  * uses MMR retrieval (less repetitive context)
  * streams the answer word by word
  * clear error messages when a video has no captions

Run:
    python "RAG/Youtube Chatbot/youtube_chatbot.py" https://www.youtube.com/watch?v=Gfr50f6ZBvo
"""
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled, VideoUnavailable, YouTubeTranscriptApi

load_dotenv()

INDEX_DIR = Path(__file__).parent / "video_indexes"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)


# ---------- 1. Get the transcript ----------
def get_video_id(url_or_id: str) -> str:
    """Accepts 'Gfr50f6ZBvo', 'https://www.youtube.com/watch?v=Gfr50f6ZBvo' or 'https://youtu.be/Gfr50f6ZBvo'."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([\w-]{11})", url_or_id)
    return match.group(1) if match else url_or_id.strip()


def fetch_transcript(video_id: str) -> list[dict]:
    """Returns a list of {'text', 'start', 'duration'} snippets."""
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en", "en-US", "en-GB"])
        return fetched.to_raw_data()
    except TranscriptsDisabled:
        sys.exit("This video has captions turned off.")
    except NoTranscriptFound:
        sys.exit("No English captions found for this video.")
    except VideoUnavailable:
        sys.exit("Video not found or private.")
    # Note: YouTube often blocks requests from cloud servers. If you deploy this, see the
    # youtube-transcript-api docs on proxies.


# ---------- 2. Chunk it, keeping the start time ----------
def to_timestamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def chunk_transcript(snippets: list[dict], video_id: str, max_chars: int = 1000, overlap: int = 2) -> list[Document]:
    """Group caption snippets into ~max_chars chunks. Each chunk remembers when it starts."""
    chunks, current = [], []
    for snippet in snippets:
        current.append(snippet)
        if sum(len(s["text"]) + 1 for s in current) >= max_chars:
            chunks.append(current)
            current = current[-overlap:]          # repeat the last few lines for context
    if current and (not chunks or current != chunks[-1][-len(current):]):
        chunks.append(current)

    return [
        Document(
            page_content=" ".join(s["text"].replace("\n", " ") for s in group),
            metadata={
                "video_id": video_id,
                "start": group[0]["start"],
                "timestamp": to_timestamp(group[0]["start"]),
                "url": f"https://www.youtube.com/watch?v={video_id}&t={int(group[0]['start'])}s",
            },
        )
        for group in chunks
    ]


# ---------- 3. Embed + store (only once per video) ----------
def get_vector_store(video_id: str) -> Chroma:
    store = Chroma(
        collection_name=f"video_{video_id}".replace("-", "_"),
        embedding_function=embeddings,
        persist_directory=str(INDEX_DIR),
    )
    if store.get(limit=1)["ids"]:
        print("Using saved index for this video.")
    else:
        print("First time seeing this video: downloading captions and building the index...")
        docs = chunk_transcript(fetch_transcript(video_id), video_id)
        store.add_documents(docs, ids=[f"{video_id}-{i}" for i in range(len(docs))])
        print(f"Indexed {len(docs)} chunks.")
    return store


# ---------- 4. The RAG chain ----------
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a YouTube video using ONLY the transcript excerpts below.\n"
     "Each excerpt starts with its timestamp in square brackets.\n"
     "Rules:\n"
     "- If the excerpts do not contain the answer, say \"I couldn't find that in the video.\"\n"
     "- Cite the timestamps you used, like [12:34].\n"
     "- Keep answers short and clear.\n\n"
     "Transcript excerpts:\n{context}"),
    ("human", "{question}"),
])


def format_docs(docs: list[Document]) -> str:
    docs = sorted(docs, key=lambda d: d.metadata["start"])      # in video order
    return "\n\n".join(f"[{d.metadata['timestamp']}] {d.page_content}" for d in docs)


def build_chain(store: Chroma):
    retriever = store.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 12})
    return (
        RunnableParallel({
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        })
        | PROMPT
        | llm
        | StrOutputParser()
    )


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else input("YouTube URL or video id: ")
    video_id = get_video_id(url)
    chain = build_chain(get_vector_store(video_id))

    print("\nAsk anything about the video (type 'exit' to quit).")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("Bot: ", end="", flush=True)
        for token in chain.stream(question):       # stream the answer as it is generated
            print(token, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
