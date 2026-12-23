"""
STEP 3 - STREAMING and ASYNC: how real apps stay fast.

  stream()  -> show the answer word by word (users see progress instead of waiting)
  ainvoke() -> async version: a web server can handle other users while waiting for the LLM
  abatch()  -> answer many questions at the same time, with a concurrency limit
"""
import asyncio
import time

from rag_chain import build_streaming_chain

chain = build_streaming_chain()


def demo_stream():
    print("Streaming answer:\n")
    for token in chain.stream({"question": "What are the support response times for each plan?"}):
        print(token, end="", flush=True)
    print("\n")


async def demo_async_batch():
    questions = [
        {"question": "Is there a student discount?"},
        {"question": "How do I turn on two-factor authentication?"},
        {"question": "What is the uptime target?"},
    ]
    start = time.perf_counter()
    answers = await chain.abatch(questions, config={"max_concurrency": 3})   # all 3 at once
    print(f"Answered {len(answers)} questions in {time.perf_counter() - start:.1f}s (in parallel)")
    for q, a in zip(questions, answers):
        print(f"- {q['question']}\n  {a}")


if __name__ == "__main__":
    demo_stream()
    asyncio.run(demo_async_batch())
