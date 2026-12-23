"""
Pinecone: a fully managed CLOUD vector database. No servers to run; scales automatically.
Best for: production apps where you don't want to manage infrastructure.
pip install langchain-pinecone
Needs PINECONE_API_KEY in .env (free tier available at pinecone.io).
"""
import os
import time

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from sample_docs import IDS, IPL_DOCS

load_dotenv()

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = "ipl-players"

# Create the index once. dimension MUST match the embedding model (text-embedding-3-small = 1536).
if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(1)

vector_store = PineconeVectorStore(
    index=pc.Index(index_name),
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    namespace="demo",          # namespaces = separate sections of one index (e.g. one per customer)
)

vector_store.add_documents(IPL_DOCS, ids=IDS)

print([d.id for d in vector_store.similarity_search("best bowler", k=2)])
print([d.id for d in vector_store.similarity_search("player", k=5, filter={"team": {"$eq": "Chennai Super Kings"}})])

vector_store.delete(ids=["kohli"])
