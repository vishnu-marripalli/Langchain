"""
TextLoader: read a .txt file into a LangChain Document, then summarize it with a chain.
"""
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

DATA = Path(__file__).resolve().parents[1] / "data"   # RAG/data, works from any folder

model = ChatOpenAI(model="gpt-4o-mini")

prompt = PromptTemplate(
    template="Write a summary for the following poem - \n {poem}",
    input_variables=["poem"],
)

parser = StrOutputParser()

# 1. Load the file -> a list of Document objects
loader = TextLoader(DATA / "cricket.txt", encoding="utf-8")
docs = loader.load()

print(type(docs))              # <class 'list'>
print(len(docs))               # 1  (one text file = one Document)
print(docs[0].page_content)    # the text inside the file
print(docs[0].metadata)        # {'source': '.../cricket.txt'}

# 2. Use the loaded text in a normal chain
chain = prompt | model | parser
print(chain.invoke({"poem": docs[0].page_content}))
