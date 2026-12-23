"""
Qdrant: a production vector database (open source, self-host with Docker, or Qdrant Cloud).
Strong at filtering and supports hybrid (keyword + meaning) search.
pip install langchain-qdrant

This example runs Qdrant IN MEMORY so it works with no server.
For a real server:  docker run -p 6333:6333 qdrant/qdrant   then use url="http://localhost:6333"
"""
import uuid

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from sample_docs import IPL_DOCS

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Qdrant only accepts UUIDs or numbers as ids (not "kohli").
# uuid5 turns a name into the SAME uuid every time -> stable ids you can update/delete later.
docs = [Document(page_content=d.page_content, metadata=d.metadata) for d in IPL_DOCS]
ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, d.id)) for d in IPL_DOCS]

vector_store = QdrantVectorStore.from_documents(
    docs,
    embeddings,
    ids=ids,
    location=":memory:",            # server: url="http://localhost:6333", api_key=... for Qdrant Cloud
    collection_name="ipl_players",
)

# Search (Qdrant returns a SIMILARITY: higher = more similar)
for doc, score in vector_store.similarity_search_with_score("Who bowls in the death overs?", k=2):
    print(f"similarity {score:.3f} -> {doc.page_content[:50]}")

# Qdrant filters use its own Filter objects. Metadata lives under "metadata.<field>".
csk_filter = models.Filter(
    must=[models.FieldCondition(key="metadata.team", match=models.MatchValue(value="Chennai Super Kings"))]
)
for doc in vector_store.similarity_search("player", k=5, filter=csk_filter):
    print("CSK:", doc.page_content[:40])

retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 2})
print("Retriever:", [d.page_content[:30] for d in retriever.invoke("captain")])

# Hybrid search: pass retrieval_mode=RetrievalMode.HYBRID plus a sparse embedding model
# (e.g. FastEmbedSparse from langchain_qdrant). See the Qdrant integration docs.
