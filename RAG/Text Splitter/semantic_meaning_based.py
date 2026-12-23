"""
Semantic splitting: cut where the TOPIC changes, using embeddings.

It embeds each sentence and starts a new chunk when two neighbouring sentences
are very different in meaning. Smart, but slower and costs embedding calls.
pip install langchain-experimental
"""
from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

load_dotenv()

text_splitter = SemanticChunker(
    OpenAIEmbeddings(model="text-embedding-3-small"),
    breakpoint_threshold_type="standard_deviation",   # other options: "percentile", "interquartile"
    breakpoint_threshold_amount=3,
)

sample = """
Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. The sun was bright, and the air smelled of earth and fresh grass. The Indian Premier League (IPL) is the biggest cricket league in the world. People all over the world watch the matches and cheer for their favourite teams.


Terrorism is a big danger to peace and safety. It causes harm to people and creates fear in cities and villages. When such attacks happen, they leave behind pain and sadness. To fight terrorism, we need strong laws, alert security forces, and support from people who care about peace and safety.
"""

docs = text_splitter.create_documents([sample])
print(len(docs))
for doc in docs:
    print("---", doc.page_content)
