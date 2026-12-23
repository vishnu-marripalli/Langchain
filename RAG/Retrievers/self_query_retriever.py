"""
SelfQueryRetriever: the LLM turns a natural question into a SEARCH + a METADATA FILTER.

"Movies about dinosaurs rated above 8"  ->  search: "dinosaurs"   filter: rating > 8
You describe your metadata fields once; the LLM writes the filter for each question.
pip install lark
"""
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_community.query_constructors.chroma import ChromaTranslator
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

docs = [
    Document(page_content="A bunch of scientists bring back dinosaurs and mayhem breaks loose",
             metadata={"year": 1993, "rating": 7.7, "genre": "science fiction"}),
    Document(page_content="Leo DiCaprio gets lost in a dream within a dream within a dream",
             metadata={"year": 2010, "rating": 8.2, "genre": "science fiction"}),
    Document(page_content="A psychologist gets lost in a series of dreams and Inception reused the idea",
             metadata={"year": 2006, "rating": 8.6, "genre": "anime"}),
    Document(page_content="A group of normal-sized women are supremely wholesome and some men pine after them",
             metadata={"year": 2019, "rating": 8.3, "genre": "drama"}),
    Document(page_content="Toys come alive and have a blast doing so",
             metadata={"year": 1995, "rating": 8.3, "genre": "animated"}),
]

# Self-query needs a store that supports filters translated by LangChain (Chroma, Qdrant, PGVector, Pinecone...)
vector_store = Chroma.from_documents(docs, OpenAIEmbeddings(model="text-embedding-3-small"),
                                     collection_name="movies_self_query")

metadata_field_info = [
    AttributeInfo(name="genre", description="The genre of the movie", type="string"),
    AttributeInfo(name="year", description="The year the movie was released", type="integer"),
    AttributeInfo(name="rating", description="A 1-10 rating for the movie", type="float"),
]

retriever = SelfQueryRetriever.from_llm(
    llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
    vectorstore=vector_store,
    document_contents="Brief summary of a movie",
    metadata_field_info=metadata_field_info,
    # Tell it how to write filters for Chroma. Passing this explicitly avoids a bug where
    # langchain-classic's auto-detection imports removed classes from the frozen langchain-community.
    structured_query_translator=ChromaTranslator(),
)

for question in ["movies rated higher than 8.5", "science fiction movies from before 2000"]:
    print(f"\nQ: {question}")
    for doc in retriever.invoke(question):
        print("  -", doc.metadata, doc.page_content[:50])
