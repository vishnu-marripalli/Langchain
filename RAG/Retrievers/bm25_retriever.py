"""
BM25Retriever: classic KEYWORD search (the kind Google used before AI). No embeddings, no API.

Vector search understands MEANING but can miss exact words: product codes, error codes,
names, IDs like "ERR-4032". BM25 is great at exact words.
pip install rank_bm25
"""
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

docs = [
    Document(page_content="Error ERR-4032 means the payment card was declined by the bank."),
    Document(page_content="Error ERR-5001 means the server is temporarily unavailable."),
    Document(page_content="If your payment fails, check that your card has not expired."),
    Document(page_content="To reset your password, open Settings and choose Security."),
]

retriever = BM25Retriever.from_documents(docs, k=2)

for doc in retriever.invoke("ERR-4032"):
    print("-", doc.page_content)
# BM25 finds the exact code instantly. A pure vector search might rank
# "payment fails" equally high because it is similar in meaning.
