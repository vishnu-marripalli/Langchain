"""
Shared settings and building blocks for every production script.

Production rule #1: keep settings in ONE place, and read secrets/models from environment
variables (.env), so you can change them without editing code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

# ---------- Paths ----------
HERE = Path(__file__).resolve().parent
KB_DIR = HERE.parent / "data" / "knowledge_base"     # the documents we answer questions about
STORAGE_DIR = HERE / "storage"                        # vector DB, caches, record manager
STORAGE_DIR.mkdir(exist_ok=True)

# ---------- Models (override any of these in .env) ----------
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
FALLBACK_MODEL = os.getenv("RAG_FALLBACK_MODEL", "claude-haiku-5-5")   # used if OpenAI is down
COLLECTION = os.getenv("RAG_COLLECTION", "cloudnest_kb")

# ---------- Retrieval settings ----------
TOP_K = int(os.getenv("RAG_TOP_K", "4"))


def get_embeddings():
    """OpenAI embeddings with a disk cache: the same text is never embedded (or paid for) twice."""
    underlying = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return CacheBackedEmbeddings.from_bytes_store(
        underlying,
        LocalFileStore(str(STORAGE_DIR / "embedding_cache")),
        namespace=EMBEDDING_MODEL,         # different model = different cache
        key_encoder="sha256",
    )


def get_vector_store() -> Chroma:
    """The persistent vector database (Chroma saved in Production/storage/chroma)."""
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(STORAGE_DIR / "chroma"),
    )


def get_retriever(k: int = TOP_K, metadata_filter: dict | None = None):
    """MMR retriever: relevant AND non-repetitive chunks. Optional metadata filter for access control."""
    search_kwargs = {"k": k, "fetch_k": k * 5}
    if metadata_filter:
        search_kwargs["filter"] = metadata_filter
    return get_vector_store().as_retriever(search_type="mmr", search_kwargs=search_kwargs)


def get_chat_model(temperature: float = 0) -> ChatOpenAI:
    """Main chat model with a timeout and automatic retries on temporary errors."""
    return ChatOpenAI(model=CHAT_MODEL, temperature=temperature, timeout=30, max_retries=2)


def get_llm(structured_output=None, temperature: float = 0):
    """
    Chat model + FALLBACK: if the main model fails (outage, rate limit), try a backup provider.
    Pass a Pydantic class as structured_output to get typed answers from both models.
    """
    primary = get_chat_model(temperature)
    if structured_output is not None:
        primary = primary.with_structured_output(structured_output)

    if not os.getenv("ANTHROPIC_API_KEY"):
        return primary                                  # no backup key -> no fallback

    from langchain_anthropic import ChatAnthropic
    backup = ChatAnthropic(model=FALLBACK_MODEL, temperature=temperature, timeout=30, max_retries=2)
    if structured_output is not None:
        backup = backup.with_structured_output(structured_output)
    return primary.with_fallbacks([backup])
