"""
STEP 6 - EVALUATION: measure quality with numbers, so you know if a change made things better.

Never change chunk size, k, prompts or models in production without re-running an evaluation.

Two parts:
  A. RETRIEVAL - did we fetch the right document?   (cheap, no LLM needed)
       hit rate = % of questions where the right file was in the top k
       MRR      = how high the right file ranked (1.0 = always first)
  B. GENERATION - is the answer correct and grounded?   ("LLM-as-a-judge")
       correct  = matches the reference answer
       grounded = only uses facts from the retrieved context (no hallucination)

For bigger projects, look at LangSmith evaluations or the RAGAS library.
"""
from pydantic import BaseModel, Field

from config import get_llm, get_retriever
from rag_chain import build_rag_chain

# A small "golden" test set. In real projects, write 30-100 of these from real user questions.
EVAL_SET = [
    {"question": "Can monthly plans be refunded?", "source": "refund_policy.md",
     "reference": "No. Monthly plans are not refundable, but you can cancel any time."},
    {"question": "How long do I have to get a full refund on an annual plan?", "source": "refund_policy.md",
     "reference": "30 days from purchase."},
    {"question": "What does the Business plan cost?", "source": "pricing.md",
     "reference": "$25 per user per month."},
    {"question": "How much is the student discount?", "source": "pricing.md",
     "reference": "50% off the Pro plan."},
    {"question": "Which regions is data stored in?", "source": "security.md",
     "reference": "Frankfurt (EU) and Virginia (US)."},
    {"question": "When does a password reset link expire?", "source": "security.md",
     "reference": "After 30 minutes."},
    {"question": "How fast does support reply on the Pro plan?", "source": "support.md",
     "reference": "Within 24 hours."},
    {"question": "What happens if uptime drops below 99.9%?", "source": "support.md",
     "reference": "Business customers get a 10% service credit for that month."},
]


class Grade(BaseModel):
    correct: bool = Field(description="True if the answer has the same meaning as the reference answer.")
    grounded: bool = Field(description="True if every fact in the answer is supported by the context.")
    reason: str = Field(description="One short sentence explaining the grade.")


JUDGE_PROMPT = """You are grading a support bot.
Question: {question}
Reference answer: {reference}
Context the bot saw:
{context}
Bot answer: {answer}
Grade the bot answer."""


def evaluate_retrieval(k: int = 4):
    retriever = get_retriever(k=k)
    hits, reciprocal_ranks = 0, []
    for item in EVAL_SET:
        sources = [d.metadata["source"] for d in retriever.invoke(item["question"])]
        rank = sources.index(item["source"]) + 1 if item["source"] in sources else None
        hits += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0)
    print(f"Retrieval  hit rate@{k}: {hits / len(EVAL_SET):.0%}   MRR: {sum(reciprocal_ranks) / len(EVAL_SET):.2f}")


def evaluate_generation():
    chain = build_rag_chain()
    judge = get_llm(structured_output=Grade)
    correct = grounded = 0
    for item in EVAL_SET:
        result = chain.invoke({"question": item["question"]})
        grade = judge.invoke(JUDGE_PROMPT.format(
            question=item["question"], reference=item["reference"],
            context=result["context"], answer=result["answer"].answer,
        ))
        correct += grade.correct
        grounded += grade.grounded
        mark = "PASS" if grade.correct and grade.grounded else "FAIL"
        print(f"  [{mark}] {item['question']}  -> {grade.reason}")
    n = len(EVAL_SET)
    print(f"Generation correct: {correct / n:.0%}   grounded: {grounded / n:.0%}")


if __name__ == "__main__":
    evaluate_retrieval()
    evaluate_generation()
