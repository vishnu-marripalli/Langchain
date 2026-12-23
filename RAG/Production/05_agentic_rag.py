"""
STEP 5 - AGENTIC RAG with LangChain v1's create_agent.

Normal RAG ALWAYS searches, once, before answering.
An agent DECIDES: it can skip searching for "hi", search once, or search several times
with different queries for a complicated question. The retriever becomes a TOOL.

Also shows v1 features you need in production:
  * checkpointer  -> memory per conversation (thread_id), like a chat app
  * middleware    -> PII redaction, retry, model fallback, a limit on model calls
"""
import os

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
)
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from config import FALLBACK_MODEL, get_chat_model, get_retriever
from rag_chain import format_docs

retriever = get_retriever()


@tool
def search_knowledge_base(query: str) -> str:
    """Search CloudNest's help-center documents (pricing, refunds, security, support).
    Use a short, specific search query. Call it again with a different query if the first results are not enough."""
    return format_docs(retriever.invoke(query))


middleware = [
    PIIMiddleware("email", strategy="redact", apply_to_input=True),   # don't send customer emails to the LLM
    ModelRetryMiddleware(max_retries=2),                              # retry temporary model errors
    ModelCallLimitMiddleware(run_limit=6),                            # stop runaway loops (and bills)
]
if os.getenv("ANTHROPIC_API_KEY"):
    middleware.append(ModelFallbackMiddleware(f"anthropic:{FALLBACK_MODEL}"))   # backup provider

agent = create_agent(
    model=get_chat_model(),
    tools=[search_knowledge_base],
    system_prompt=(
        "You are CloudNest's support assistant. Use the search_knowledge_base tool to find facts. "
        "Answer only from what the tool returns and mention the source file names. "
        "If the documents don't have the answer, say so."
    ),
    middleware=middleware,
    checkpointer=InMemorySaver(),   # production: a database checkpointer (e.g. Postgres) so memory survives restarts
)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "customer-42"}}    # one thread = one conversation

    for message in [
        "Hi! My email is priya@example.com. What's the cheapest paid plan?",
        "Can I get my money back on it if I cancel after 2 weeks? I pay monthly.",
    ]:
        print(f"\nUser: {message}")
        result = agent.invoke({"messages": [{"role": "user", "content": message}]}, config)
        # result["messages"] holds the WHOLE conversation; look only at this turn (after the last user message)
        last_user = max(i for i, m in enumerate(result["messages"]) if m.type == "human")
        tool_calls = [tc["args"] for m in result["messages"][last_user:] for tc in getattr(m, "tool_calls", [])]
        print(f"Agent searched: {tool_calls}")
        print(f"Agent: {result['messages'][-1].content}")
