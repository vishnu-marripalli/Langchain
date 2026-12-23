"""
PGVector: vector search INSIDE PostgreSQL.
Best for: teams that already use Postgres -> one database for normal data AND vectors.
pip install langchain-postgres "psycopg[binary]"

Start a local Postgres with pgvector (needs Docker):
    docker run --name pgvector -e POSTGRES_USER=langchain -e POSTGRES_PASSWORD=langchain \
        -e POSTGRES_DB=langchain -p 6024:5432 -d pgvector/pgvector:pg16

Then put this in your .env:
    PG_CONNECTION=postgresql+psycopg://langchain:langchain@localhost:6024/langchain
"""
import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

from sample_docs import IDS, IPL_DOCS

load_dotenv()

connection = os.getenv("PG_CONNECTION", "postgresql+psycopg://langchain:langchain@localhost:6024/langchain")

vector_store = PGVector(
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_name="ipl_players",
    connection=connection,
    use_jsonb=True,          # store metadata as JSONB -> fast filtering
)

vector_store.add_documents(IPL_DOCS, ids=IDS)       # same id again = update (upsert)

print([d.metadata["team"] for d in vector_store.similarity_search("great captain", k=2)])

# Filters support operators: $eq, $ne, $in, $nin, $gt, $lt, $like, $and, $or ...
mi = vector_store.similarity_search("player", k=5, filter={"team": {"$eq": "Mumbai Indians"}})
print("MI:", [d.id for d in mi])

vector_store.delete(ids=["kohli"])
