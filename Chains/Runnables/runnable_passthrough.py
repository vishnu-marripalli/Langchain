from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()  # needs ANTHROPIC_API_KEY in your .env

model = ChatAnthropic(model="claude-haiku-5-5")
parser = StrOutputParser()

prompt1 = PromptTemplate.from_template("Write a joke about {topic}")
prompt2 = PromptTemplate.from_template("Explain the following joke - {text}")

joke_gen_chain = prompt1 | model | parser

parallel_chain = RunnableParallel({
    "joke2": RunnablePassthrough(),
    "explanation": prompt2 | model | parser,
})

final_chain = joke_gen_chain | parallel_chain

print(final_chain.invoke({"topic": "cricket"}))