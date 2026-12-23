"""
Hybrid search with EnsembleRetriever = KEYWORD search (BM25) + MEANING search (vectors).

Each retriever returns its own ranked list; EnsembleRetriever merges them with
Reciprocal Rank Fusion (documents ranked high by BOTH retrievers win).
This is one of the most effective upgrades for real-world RAG.
"""
from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

load_dotenv()

docs = [
    Document(page_content="Error ERR-4032 means the payment card was declined by the bank."),
    Document(page_content="Error ERR-5001 means the server is temporarily unavailable."),
    Document(page_content="If your payment fails, check that your card has not expired."),
    Document(page_content="To reset your password, open Settings and choose Security."),
    Document(page_content="Our refund policy allows full refunds within 30 days."),
]

keyword_retriever = BM25Retriever.from_documents(docs, k=3)

vector_store = InMemoryVectorStore.from_documents(docs, OpenAIEmbeddings(model="text-embedding-3-small"))
meaning_retriever = vector_store.as_retriever(search_kwargs={"k": 3})

hybrid_retriever = EnsembleRetriever(
    retrievers=[keyword_retriever, meaning_retriever],
    weights=[0.5, 0.5],      # tune: more weight to keywords for codes/IDs, to vectors for natural questions
)

for doc in hybrid_retriever.invoke("my card got ERR-4032, why did my payment fail?"):
    print("-", doc.page_content)
