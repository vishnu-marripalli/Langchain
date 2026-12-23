"""
Re-ranking: fetch MANY candidates quickly, then let a smarter model re-order them and keep the best few.

Step 1 (fast, rough):  vector search returns the top 10
Step 2 (slow, smart):  a cross-encoder reads (question, chunk) PAIRS and scores each one
Step 3:                keep the top 3

A cross-encoder reads the question and the chunk TOGETHER, so it judges relevance much better
than comparing two separate embeddings. Re-ranking is one of the biggest quality wins in production RAG.

This uses a free local model (downloads ~1 GB the first time):
pip install sentence-transformers
Hosted alternatives: Cohere Rerank (langchain-cohere), Voyage, Jina.
"""
from dotenv import load_dotenv
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

load_dotenv()

docs = [
    Document(page_content="Annual plans can be refunded in full within 30 days of purchase."),
    Document(page_content="Monthly plans are not refundable but can be cancelled any time."),
    Document(page_content="Refunds are sent to the original payment method in 5-7 business days."),
    Document(page_content="Our office has a refundable parking deposit for visitors."),
    Document(page_content="Students get 50% off the Pro plan."),
    Document(page_content="Two-factor authentication can be turned on in Settings."),
]

vector_store = InMemoryVectorStore.from_documents(docs, OpenAIEmbeddings(model="text-embedding-3-small"))
base_retriever = vector_store.as_retriever(search_kwargs={"k": 6})     # step 1: many candidates

reranker = CrossEncoderReranker(
    model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base"),
    top_n=3,                                                             # step 3: keep the best 3
)

retriever = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)

for doc in retriever.invoke("Can I get my money back on a monthly subscription?"):
    print("-", doc.page_content)
