"""
Production step: CLEAN the text and ENRICH the metadata right after loading.

Real files are messy: extra spaces, empty pages, page headers... Bad text in = bad answers out.
Good metadata lets you show sources ("page 3 of dl-curriculum.pdf") and filter searches.
"""
import re
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

DATA = Path(__file__).resolve().parents[1] / "data"


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")              # remove null characters some PDFs contain
    text = re.sub(r"-\n(\w)", r"\1", text)        # join words broken across lines: "learn-\ning"
    text = re.sub(r"[ \t]+", " ", text)           # many spaces -> one space
    text = re.sub(r"\n{3,}", "\n\n", text)        # many blank lines -> one blank line
    return text.strip()


def clean_and_enrich(docs: list[Document], doc_type: str) -> list[Document]:
    cleaned = []
    for doc in docs:
        text = clean_text(doc.page_content)
        if len(text) < 20:                        # drop empty / nearly empty pages
            continue
        cleaned.append(Document(
            page_content=text,
            metadata={
                **doc.metadata,                                   # keep what the loader gave us
                "file_name": Path(doc.metadata["source"]).name,   # short name for citations
                "doc_type": doc_type,                             # handy for filtering
                "ingested_at": datetime.now(timezone.utc).isoformat(),
                "char_count": len(text),
            },
        ))
    return cleaned


if __name__ == "__main__":
    raw_docs = PyPDFLoader(DATA / "dl-curriculum.pdf").load()
    docs = clean_and_enrich(raw_docs, doc_type="curriculum")

    print(f"{len(raw_docs)} pages loaded -> {len(docs)} pages kept")
    print(docs[0].metadata)
