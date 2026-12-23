"""
Vector store retriever: the most common retriever. It turns any vector store into a Retriever.

Why not just call vector_store.similarity_search()? Because a Retriever is a Runnable:
it has .invoke() and plugs straight into chains with |.

Three search types:
  "similarity"                  -> top k most similar (default)
  "similarity_score_threshold"  -> only results above a minimum score
  "mmr"                         -> similar AND different from each other (see mmr_retriever.py)
"""
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

documents = [
    Document(page_content="LangChain helps developers build LLM applications easily.", metadata={"topic": "framework"}),
    Document(page_content="Chroma is a vector database optimized for LLM-based search.", metadata={"topic": "database"}),
    Document(page_content="Embeddings convert text into high-dimensional vectors.", metadata={"topic": "embeddings"}),
    Document(page_content="OpenAI provides powerful embedding models.", metadata={"topic": "embeddings"}),
]

# No persist_directory -> Chroma keeps it in memory only
vector_store = Chroma.from_documents(
    documents,
    OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_name="retriever_demo",
    collection_metadata={"hnsw:space": "cosine"},   # cosine distance -> relevance scores between 0 and 1
)

# 1. Plain similarity: top 2
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
print("similarity:", [d.page_content for d in retriever.invoke("What is Chroma used for?")])

# 2. Score threshold: drop weak matches (good for "I don't know" answers)
#    Not every store supports this (the built-in InMemoryVectorStore doesn't).
threshold_retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.3, "k": 4},
)
print("threshold:", [d.page_content for d in threshold_retriever.invoke("What is Chroma used for?")])

# 3. With a metadata filter
filtered = vector_store.as_retriever(search_kwargs={"k": 2, "filter": {"topic": "embeddings"}})
print("filtered:", [d.page_content for d in filtered.invoke("vectors")])
