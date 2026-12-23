"""
Production tip: there is no perfect chunk size. TRY a few and LOOK at the results.

Small chunks  -> precise search, but each chunk may lack context.
Large chunks  -> more context, but search is fuzzier and prompts cost more.
Common start: 500-1000 characters with 10-20% overlap, then tune using evaluation
(see ../Production/06_evaluate_rag.py).
"""
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA = Path(__file__).resolve().parents[1] / "data"

docs = DirectoryLoader(
    str(DATA / "knowledge_base"), glob="*.md",
    loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"},
).load()

print(f"{'chunk_size':>10} {'overlap':>8} {'chunks':>7} {'avg chars':>10}")
for size in (200, 500, 1000):
    overlap = size // 10
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = splitter.split_documents(docs)
    avg = sum(len(c.page_content) for c in chunks) / len(chunks)
    print(f"{size:>10} {overlap:>8} {len(chunks):>7} {avg:>10.0f}")
