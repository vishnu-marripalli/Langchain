"""
STEP 1 - INGESTION PIPELINE: load -> clean -> split -> embed -> store.  Safe to run again and again.

Production problems this solves:
  * Running ingestion twice must NOT create duplicate chunks.
  * If a document is edited, only ITS chunks should be re-embedded.
  * If a document is deleted, its chunks should disappear from the vector store.

LangChain's index() + a RecordManager handle all three. The record manager is a small SQLite
database that remembers a fingerprint (hash) of every chunk already stored.

Run it twice and compare the output: the second run adds 0 and skips everything.
Then edit a file in RAG/data/knowledge_base and run again: only that file's chunks update.
"""
import re
from datetime import datetime, timezone

from langchain_classic.indexes import SQLRecordManager, index
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from config import COLLECTION, KB_DIR, STORAGE_DIR, get_vector_store


def load_documents() -> list[Document]:
    """Read every Markdown file in the knowledge base."""
    docs = []
    for path in sorted(KB_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"[ \t]+", " ", text).strip()          # light cleaning
        docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Split by headings first (keeps the section title in metadata), then by size."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")],
        strip_headers=False,
    )
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    chunks = []
    for doc in docs:
        for section in header_splitter.split_text(doc.page_content):
            section.metadata.update(doc.metadata)            # keep "source" on every chunk
            chunks.extend(size_splitter.split_documents([section]))

    now = datetime.now(timezone.utc).date().isoformat()
    for chunk in chunks:
        chunk.metadata["ingested_on"] = now
    return chunks


def main():
    docs = load_documents()
    chunks = split_documents(docs)
    print(f"Loaded {len(docs)} files -> {len(chunks)} chunks")

    record_manager = SQLRecordManager(
        namespace=f"chroma/{COLLECTION}",
        db_url=f"sqlite:///{STORAGE_DIR / 'record_manager.sqlite'}",
    )
    record_manager.create_schema()

    result = index(
        chunks,
        record_manager,
        get_vector_store(),
        cleanup="full",          # "full": remove chunks of files that no longer exist in this batch.
                                 # Use "incremental" when you ingest only SOME files at a time.
        source_id_key="source",  # which metadata field says which file a chunk came from
    )
    print(result)   # {'num_added': ..., 'num_updated': ..., 'num_skipped': ..., 'num_deleted': ...}


if __name__ == "__main__":
    main()
