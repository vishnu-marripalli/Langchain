"""
MultiQueryRetriever: the LLM rewrites your question in several ways, searches with EACH version,
and combines the results (without duplicates).

Why: users ask vague questions. "How to improve energy levels?" could mean diet, sleep, exercise...
Several phrasings = more chances to find the right chunks.
Cost: one extra LLM call per question.
"""
from dotenv import load_dotenv
from langchain_classic.retrievers import MultiQueryRetriever   # LangChain 1.x: lives in langchain-classic
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

all_docs = [
    Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression.", metadata={"source": "H1"}),
    Document(page_content="Consuming leafy greens and fruits helps detox the body and improve longevity.", metadata={"source": "H2"}),
    Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation.", metadata={"source": "H3"}),
    Document(page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity.", metadata={"source": "H4"}),
    Document(page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy.", metadata={"source": "H5"}),
    Document(page_content="The solar energy system in modern homes helps balance electricity demand.", metadata={"source": "I1"}),
    Document(page_content="Python balances readability with power, making it a popular system design language.", metadata={"source": "I2"}),
    Document(page_content="Photosynthesis enables plants to produce energy by converting sunlight.", metadata={"source": "I3"}),
    Document(page_content="The 2022 FIFA World Cup was held in Qatar and drew global energy and excitement.", metadata={"source": "I4"}),
    Document(page_content="Black holes bend spacetime and store immense gravitational energy.", metadata={"source": "I5"}),
]

vector_store = InMemoryVectorStore.from_documents(all_docs, OpenAIEmbeddings(model="text-embedding-3-small"))

similarity_retriever = vector_store.as_retriever(search_kwargs={"k": 5})

multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
    llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
)

query = "How to improve energy levels and maintain balance?"

print("Plain similarity:")
for doc in similarity_retriever.invoke(query):
    print("  ", doc.metadata["source"], doc.page_content)

print("\nMulti-query:")
for doc in multiquery_retriever.invoke(query):
    print("  ", doc.metadata["source"], doc.page_content)
# Notice: plain search grabs "energy" docs about solar panels and black holes (I1, I5).
# Multi-query leans towards the health documents (H1-H5).
