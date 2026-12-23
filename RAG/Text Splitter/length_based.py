"""
Length-based splitting: cut text every N characters, no matter what.
Simple and fast, but it can cut words and sentences in half.
"""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter     # LangChain 1.x import

DATA = Path(__file__).resolve().parents[1] / "data"

loader = PyPDFLoader(DATA / "dl-curriculum.pdf")
docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=200,      # max characters per chunk
    chunk_overlap=0,     # characters repeated between neighbouring chunks
    separator="",        # "" = cut anywhere, even in the middle of a word
)

result = splitter.split_documents(docs)   # keeps each page's metadata on its chunks

print(len(result))
print(result[1].page_content)
print(result[1].metadata)
