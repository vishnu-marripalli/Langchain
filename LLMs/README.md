# LLMs — Plain Text Models

## What is it?

An **LLM** (Large Language Model) is a program that has read a huge amount of text and learned to **continue text**.

You give it some text → it gives you more text back.

> **Analogy:** It's like the "suggest next word" on your phone keyboard, but extremely smart — it can suggest a whole essay.

---

## LLM vs Chat Model (the important difference)

| | LLM (this folder) | Chat Model (next folder) |
|---|---|---|
| **Input** | one plain string | a list of messages (system / human / AI) |
| **Output** | a plain string | a message object (`.content` holds the text) |
| **Remembers roles?** | No | Yes — knows who said what |
| **Used today?** | Rarely (older style) | **Almost always** |

👉 This folder exists to show the *old* way, so you understand why chat models are better.

---

## Pseudo code

```
load my API key
model = connect to an LLM
answer = model.invoke("my question")
print answer             ← answer is just a string
```

---

## Example: `llm_demo.py`

```python
from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()                                   # read API key from .env

llm = OpenAI(model='gpt-3.5-turbo-instruct')    # an old "text completion" model

result = llm.invoke("What is the capital of India")

print(result)                                   # → "New Delhi..."  (a plain string)
```

**What happens step by step:**
1. `load_dotenv()` reads `OPENAI_API_KEY` from `.env`.
2. `OpenAI(...)` creates the model connection (note: `OpenAI`, **not** `ChatOpenAI`).
3. `.invoke(...)` sends the text and waits for the answer.
4. The answer is a normal string, so we print it directly.

---

## Run it

```bash
python LLMs/llm_demo.py
```

---

## Remember

- `invoke()` is the word LangChain uses for **"run this"**. You'll see it everywhere.
- LLMs take **text** and return **text**.
- For real projects, use **Chat Models** instead → see [`../ChatModels/`](../ChatModels/README.md).
