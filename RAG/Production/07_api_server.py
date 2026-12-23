"""
STEP 7 - SERVE IT AS AN API with FastAPI, so a website or mobile app can use your RAG bot.

Run:     python RAG/Production/07_api_server.py
Try it:  open http://localhost:8000/docs  (interactive page to send test questions)

Production features:
  * input validation (empty or very long questions are rejected)
  * async endpoint (one slow LLM call doesn't block other users)
  * streaming endpoint for chat UIs
  * health check for your hosting platform / load balancer
  * clean error messages instead of crashes
  * tracing with LangSmith (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env)
pip install fastapi uvicorn
"""
import logging

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import get_vector_store
from rag_chain import build_rag_chain, build_streaming_chain

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag-api")

app = FastAPI(title="CloudNest RAG API", version="1.0")

rag_chain = build_rag_chain()               # build once at startup, reuse for every request
streaming_chain = build_streaming_chain()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Can I get a refund on a monthly plan?"])


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    found_in_context: bool


@app.get("/health")
def health():
    """Used by hosting platforms to check the service is alive and the index is loaded."""
    chunks = len(get_vector_store().get(limit=1)["ids"])
    return {"status": "ok" if chunks else "empty_index", "index_ready": bool(chunks)}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    try:
        result = await rag_chain.ainvoke({"question": request.question})
    except Exception:
        log.exception("RAG chain failed")
        raise HTTPException(status_code=503, detail="The assistant is temporarily unavailable. Please try again.")
    answer = result["answer"]
    log.info("question=%r sources=%s", request.question, answer.sources)
    return AskResponse(answer=answer.answer, sources=answer.sources, found_in_context=answer.found_in_context)


@app.post("/ask/stream")
async def ask_stream(request: AskRequest):
    async def token_stream():
        async for token in streaming_chain.astream({"question": request.question}):
            yield token
    return StreamingResponse(token_stream(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
