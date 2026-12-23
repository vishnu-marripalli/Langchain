"""
ParentDocumentRetriever: SEARCH with small chunks, but RETURN the bigger chunk they came from.

The chunk-size dilemma:
  small chunks -> precise search, but too little context to answer well
  big chunks   -> lots of context, but search becomes fuzzy
This retriever gives you both: small "child" chunks are embedded for searching,
and the bigger "parent" chunk is what the model actually reads.
"""
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

KB = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"
docs = [
    Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
    for p in sorted(KB.glob("*.md"))
]

retriever = ParentDocumentRetriever(
    vectorstore=InMemoryVectorStore(OpenAIEmbeddings(model="text-embedding-3-small")),  # holds CHILD chunks
    docstore=InMemoryStore(),                                                           # holds PARENT chunks
    child_splitter=RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0),
    parent_splitter=RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=0),
)
retriever.add_documents(docs)

results = retriever.invoke("How long does a password reset link last?")
print(f"Got {len(results)} parent chunk(s). First one ({len(results[0].page_content)} chars):\n")
print(results[0].page_content)

# Production: replace InMemoryStore with a persistent store (e.g. LocalFileStore or Redis)
# so parents survive restarts.
