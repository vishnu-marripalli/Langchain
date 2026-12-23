"""
ContextualCompressionRetriever: retrieve chunks, then SHRINK them to only the parts that matter.

Problem: a chunk about the Grand Canyon has one sentence about photosynthesis hiding inside it.
Sending the whole chunk wastes tokens and distracts the model.

Two compressors shown:
  LLMChainExtractor -> an LLM cuts out the irrelevant sentences (accurate, costs LLM calls)
  EmbeddingsFilter  -> drops whole chunks below a similarity score (cheap and fast, no LLM)
"""
from dotenv import load_dotenv
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import EmbeddingsFilter, LLMChainExtractor
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

docs = [
    Document(page_content=(
        "The Grand Canyon is one of the most visited natural wonders in the world. "
        "Photosynthesis is the process by which green plants convert sunlight into energy. "
        "Millions of tourists travel to see it every year. The rocks date back millions of years."
    ), metadata={"source": "Doc1"}),
    Document(page_content=(
        "In medieval Europe, castles were built primarily for defense. "
        "The chlorophyll in plant cells captures sunlight during photosynthesis. "
        "Knights wore armor made of metal. Siege weapons were often used to breach castle walls."
    ), metadata={"source": "Doc2"}),
    Document(page_content=(
        "Basketball was invented by Dr. James Naismith in the late 19th century. "
        "It was originally played with a soccer ball and peach baskets. NBA is now a global league."
    ), metadata={"source": "Doc3"}),
    Document(page_content=(
        "The history of cinema began in the late 1800s. Silent films were the earliest form. "
        "Thomas Edison was among the pioneers. Photosynthesis does not occur in animal cells. "
        "Modern filmmaking involves complex CGI and sound design."
    ), metadata={"source": "Doc4"}),
]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = InMemoryVectorStore.from_documents(docs, embeddings)
base_retriever = vector_store.as_retriever(search_kwargs={"k": 4})

query = "What is photosynthesis?"

# Option A: LLM extracts only the relevant sentences
llm_compressor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini", temperature=0))
llm_retriever = ContextualCompressionRetriever(base_retriever=base_retriever, base_compressor=llm_compressor)

print("LLM extractor:")
for doc in llm_retriever.invoke(query):
    print(f"  [{doc.metadata['source']}] {doc.page_content}")

# Option B: cheap filter - keep only chunks similar enough to the question
embeddings_filter = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.3)
filter_retriever = ContextualCompressionRetriever(base_retriever=base_retriever, base_compressor=embeddings_filter)

print("\nEmbeddings filter:")
for doc in filter_retriever.invoke(query):
    print(f"  [{doc.metadata['source']}] {doc.page_content[:70]}...")
