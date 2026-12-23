"""
InMemoryVectorStore: built into langchain-core. Zero setup, nothing to install.
Everything lives in RAM and disappears when the program stops (unless you dump it to a file).
Best for: tests, demos, tiny datasets.
"""
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from sample_docs import IDS, IPL_DOCS

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = InMemoryVectorStore(embedding=embeddings)
vector_store.add_documents(IPL_DOCS, ids=IDS)

# Search (this store returns a SIMILARITY: higher = more similar)
for doc, score in vector_store.similarity_search_with_score("best captain", k=2):
    print(f"similarity {score:.3f} -> {doc.id}")

# Filters here are plain Python functions
only_csk = lambda doc: doc.metadata["team"] == "Chennai Super Kings"
print("CSK:", [d.id for d in vector_store.similarity_search("player", k=5, filter=only_csk)])

# Save / load as a JSON file
path = Path(__file__).parent / "inmemory_store.json"
vector_store.dump(str(path))
restored = InMemoryVectorStore.load(str(path), embedding=embeddings)
print("Restored:", restored.similarity_search("yorkers", k=1)[0].id)
