"""
MMR (Maximal Marginal Relevance): results that are relevant AND not repeating each other.

Problem: plain similarity often returns 3 chunks that say the same thing.
MMR picks the best match, then prefers the next results that add NEW information.
"""
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

load_dotenv()

docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]

vector_store = InMemoryVectorStore.from_documents(docs, OpenAIEmbeddings(model="text-embedding-3-small"))

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,              # how many results to return
        "fetch_k": 6,        # how many candidates to look at first
        "lambda_mult": 0.5,  # 1.0 = only relevance, 0.0 = only diversity
    },
)

for i, doc in enumerate(retriever.invoke("What is langchain?"), start=1):
    print(f"{i}. {doc.page_content}")
