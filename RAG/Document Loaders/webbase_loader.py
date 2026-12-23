"""
WebBaseLoader: download a web page and keep only its text.
pip install beautifulsoup4
"""
import os

os.environ.setdefault("USER_AGENT", "langchain-learning-bot/1.0")   # polite: tell sites who you are

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

prompt = PromptTemplate(
    template="Answer the following question \n {question} from the following text - \n {text}",
    input_variables=["question", "text"],
)

parser = StrOutputParser()

# Many shopping sites (Amazon, Flipkart) block bots, so we use a page that allows it.
url = "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"
loader = WebBaseLoader(url)          # you can also pass a list of URLs

docs = loader.load()
print(docs[0].metadata)              # {'source': url, 'title': ..., 'language': ...}

chain = prompt | model | parser

print(chain.invoke({
    "question": "What is the page talking about?",
    "text": docs[0].page_content[:8000],    # keep it short: very long pages cost more tokens
}))

# WebBaseLoader only sees the raw HTML. For pages that build their content with JavaScript,
# use a browser-based loader such as PlaywrightURLLoader or SeleniumURLLoader.
# Always check a site's terms / robots.txt before scraping it.
