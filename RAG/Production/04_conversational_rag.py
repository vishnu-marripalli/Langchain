"""
STEP 4 - CONVERSATIONAL RAG: follow-up questions that depend on earlier messages.

Problem: the user asks "How much is the Pro plan?" and then "Is there a discount on it?"
Searching for "Is there a discount on it?" finds nothing useful - what is "it"?

Fix: before searching, the LLM REWRITES the follow-up into a standalone question
("Is there a discount on the Pro plan?") using the chat history. Then normal RAG runs.

Run with --chat to talk to it yourself.
"""
import sys

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import get_chat_model, get_retriever
from rag_chain import PROMPT, format_docs

llm = get_chat_model()
retriever = get_retriever()

# 1. Rewrite the latest question so it makes sense on its own
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, rewrite the question so it can be "
     "understood WITHOUT the history. Do not answer it. If it is already standalone, return it unchanged."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])
rewrite_chain = rewrite_prompt | llm | StrOutputParser()

# 2. Normal RAG answer, but the prompt also sees the history
answer_prompt = ChatPromptTemplate.from_messages([
    PROMPT.messages[0],                      # same grounded system prompt as rag_chain.py
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])
answer_chain = answer_prompt | llm | StrOutputParser()


def ask(question: str, chat_history: list) -> str:
    standalone = rewrite_chain.invoke({"question": question, "chat_history": chat_history}) if chat_history else question
    docs = retriever.invoke(standalone)
    answer = answer_chain.invoke({
        "question": question,
        "chat_history": chat_history[-10:],   # keep only recent turns -> prompt stays small
        "context": format_docs(docs),
    })
    chat_history += [HumanMessage(question), AIMessage(answer)]
    print(f"   (searched for: {standalone!r})")
    return answer


if __name__ == "__main__":
    history: list = []
    if "--chat" in sys.argv:
        while (q := input("\nYou: ").strip()).lower() not in {"exit", "quit"}:
            print("Bot:", ask(q, history))
    else:
        for q in ["How much is the Pro plan?", "Is there a discount on it for students?", "And can I get my money back if I pay yearly?"]:
            print(f"\nYou: {q}")
            print("Bot:", ask(q, history))
