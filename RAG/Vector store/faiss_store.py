"""
FAISS (by Meta): a very fast similarity-search LIBRARY that runs inside your Python program.
It is not a server. You save it to files and load it back.
Best for: fast local search, offline apps, millions of vectors on one machine.
pip install faiss-cpu
"""
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS    # note: langchain-community is frozen (see README)
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from sample_docs import IDS, IPL_DOCS

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
INDEX_DIR = Path(__file__).parent / "faiss_index"

# 1. Build the index from documents
vector_store = FAISS.from_documents(IPL_DOCS, embeddings, ids=IDS)

# 2. Search (FAISS returns a DISTANCE by default: lower = more similar)
for doc, score in vector_store.similarity_search_with_score("Who is a great finisher?", k=2):
    print(f"distance {score:.3f} -> {doc.id}")

# 3. Metadata filter
print("MI:", [d.id for d in vector_store.similarity_search("player", k=5, filter={"team": "Mumbai Indians"})])

# 4. Add and delete
vector_store.add_documents(
    [Document(page_content="Hardik Pandya is a fast-bowling all-rounder.", metadata={"team": "Mumbai Indians"})],
    ids=["hardik"],
)
vector_store.delete(ids=["hardik"])

# 5. Save to disk, then load it back (e.g. when your app restarts)
vector_store.save_local(str(INDEX_DIR))
loaded = FAISS.load_local(
    str(INDEX_DIR),
    embeddings,
    allow_dangerous_deserialization=True,   # FAISS uses pickle: ONLY load index files YOU created
)
print("Loaded store finds:", loaded.similarity_search("captain cool", k=1)[0].id)

# 6. Merge two indexes into one
other = FAISS.from_documents([Document(page_content="KL Rahul is a stylish opener.")], embeddings, ids=["rahul"])
loaded.merge_from(other)
print("Total vectors after merge:", loaded.index.ntotal)
