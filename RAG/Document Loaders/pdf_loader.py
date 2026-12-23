"""
PyPDFLoader: read a PDF. You get ONE Document PER PAGE.
pip install pypdf
"""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

DATA = Path(__file__).resolve().parents[1] / "data"

loader = PyPDFLoader(DATA / "dl-curriculum.pdf")

docs = loader.load()

print(len(docs))               # 4 -> the PDF has 4 pages

print(docs[0].page_content)    # text of page 1
print(docs[1].metadata)        # {'source': ..., 'page': 1, 'total_pages': 4, ...}

# Tip: PyPDFLoader only reads text. For scanned PDFs (images), tables or complex layouts,
# use a stronger parser such as PyMuPDFLoader, UnstructuredPDFLoader or an OCR service.
