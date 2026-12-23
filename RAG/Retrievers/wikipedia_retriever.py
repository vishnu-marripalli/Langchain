"""
WikipediaRetriever: searches Wikipedia live and returns matching articles as Documents.
No vector store needed - the "database" is Wikipedia itself.
pip install wikipedia
"""
from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(
    top_k_results=2,           # how many articles
    lang="en",
    doc_content_chars_max=2000,  # cut each article (keeps prompts small)
)

docs = retriever.invoke("the geopolitical history of india and pakistan")

for i, doc in enumerate(docs, start=1):
    print(f"\n--- Result {i}: {doc.metadata['title']} ---")
    print(doc.page_content[:300], "...")
