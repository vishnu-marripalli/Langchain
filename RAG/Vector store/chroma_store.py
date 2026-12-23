"""
Chroma: a free, open-source vector database that saves to a folder on your computer.
Best for: learning, prototypes, small/medium apps.
pip install langchain-chroma

Shows the full life cycle: create -> add -> view -> search -> filter -> update -> delete.
"""
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from sample_docs import IDS, IPL_DOCS

load_dotenv()

# 1. Create (or open) a collection that is saved in a folder
vector_store = Chroma(
    collection_name="ipl_players",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory=str(Path(__file__).parent / "chroma_db"),   # saved here, survives restarts
)
vector_store.reset_collection()       # start fresh every run (remove this line in real apps)

# 2. Add documents WITH ids (so we can update/delete them later)
vector_store.add_documents(IPL_DOCS, ids=IDS)

# 3. View what is stored
stored = vector_store.get(include=["documents", "metadatas"])
print("Stored ids:", stored["ids"])

# 4. Search by meaning -> top k most similar documents
results = vector_store.similarity_search("Who among these is a bowler?", k=2)
for doc in results:
    print("similar:", doc.id, "-", doc.page_content[:60])

# 5. Search WITH a score (Chroma returns a DISTANCE: lower = more similar)
for doc, score in vector_store.similarity_search_with_score("Who among these is a bowler?", k=2):
    print(f"distance {score:.3f} -> {doc.id}")

# 6. Metadata filter: only search inside Chennai Super Kings players
for doc in vector_store.similarity_search("best player", k=5, filter={"team": "Chennai Super Kings"}):
    print("CSK:", doc.id)

# Several conditions: Mumbai Indians AND batsman
both = {"$and": [{"team": "Mumbai Indians"}, {"role": "batsman"}]}
print("MI batsmen:", [d.id for d in vector_store.similarity_search("captain", k=5, filter=both)])

# 7. Update a document (same id = replace it)
vector_store.update_document(
    document_id="kohli",
    document=Document(
        page_content="Virat Kohli, former RCB captain, holds the record for the most runs in IPL history.",
        metadata={"team": "Royal Challengers Bangalore", "role": "batsman"},
    ),
)
print("After update:", vector_store.get(ids=["kohli"])["documents"][0])

# 8. Delete a document
vector_store.delete(ids=["kohli"])
print("After delete:", vector_store.get()["ids"])

# 9. Turn it into a retriever so it can be used inside chains
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
print("Retriever:", [d.id for d in retriever.invoke("death-over bowling")])

# Production: run Chroma as a server and connect with chromadb.HttpClient(host=..., port=8000),
# or use Chroma Cloud. Pass it as Chroma(client=..., collection_name=..., embedding_function=...).
