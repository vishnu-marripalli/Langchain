"""
STEP 2 - ASK QUESTIONS and get answers WITH SOURCES (run 01_ingest.py first).

Look at the three kinds of questions:
  1. answer is in the documents          -> answer + sources
  2. answer is NOT in the documents      -> "I don't know" instead of a made-up answer
  3. access control with a metadata filter -> search only allowed documents
"""
from config import get_retriever
from rag_chain import build_rag_chain

chain = build_rag_chain()

questions = [
    "Can I get a refund on a monthly plan?",
    "How much does the Pro plan cost per year?",
    "Who won the 2022 FIFA World Cup?",          # not in our documents -> should say "I don't know"
]

for question in questions:
    result = chain.invoke({"question": question})
    answer = result["answer"]
    print(f"\nQ: {question}")
    print(f"A: {answer.answer}")
    print(f"   sources: {answer.sources} | found_in_context: {answer.found_in_context}")
    print(f"   retrieved: {[d.metadata['source'] for d in result['docs']]}")

# Access control: a user who may only see billing docs.
# In a real app the filter comes from the logged-in user's permissions, never from their question.
billing_only = build_rag_chain(get_retriever(metadata_filter={"source": {"$in": ["pricing.md", "refund_policy.md"]}}))
result = billing_only.invoke({"question": "Where is my data stored?"})
print("\n[billing-only user] Q: Where is my data stored?")
print("A:", result["answer"].answer, "| retrieved:", [d.metadata["source"] for d in result["docs"]])
