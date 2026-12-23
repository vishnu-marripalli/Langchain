# Chat Models — Talking to Any AI Provider

## What is it?

A **chat model** is an AI model built for conversations. Instead of one block of text, it understands **messages with roles**:

| Role | Who is talking | Example |
|---|---|---|
| `system` | Rules for the AI | "You are a helpful teacher." |
| `human` | You, the user | "What is gravity?" |
| `ai` | The model's reply | "Gravity is the force that..." |

> **Analogy:** An LLM is like reading a note. A chat model is like a WhatsApp chat — it knows who sent each message.

---

## The magic of LangChain here

Every provider has a different library and a different style. LangChain hides that.
**You write the same code for all of them** — only the first line changes:

```python
model = ChatOpenAI(...)                 # OpenAI (GPT)
model = ChatAnthropic(...)              # Anthropic (Claude)
model = ChatGoogleGenerativeAI(...)     # Google (Gemini)
model = ChatHuggingFace(llm=...)        # Hugging Face (open-source models)

result = model.invoke("What is the capital of India")   # ← same for all
print(result.content)                                   # ← same for all
```

---

## Pseudo code

```
load API keys
model = pick a chat model (OpenAI / Claude / Gemini / Hugging Face)
reply = model.invoke("my question")
print reply.content       ← the text lives inside .content
```

---

## Files in this folder

| File | Provider | Runs where? | Needs API key? |
|---|---|---|---|
| `chatmodel_openai.py` | OpenAI GPT-4 | Cloud | ✅ `OPENAI_API_KEY` |
| `chatmodel_anthropic.py` | Anthropic Claude | Cloud | ✅ `ANTHROPIC_API_KEY` |
| `chatmodel_google.py` | Google Gemini | Cloud | ✅ `GOOGLE_API_KEY` |
| `4_chatmodel_hf_api.py` | TinyLlama via Hugging Face | Cloud (HF servers) | ✅ `HUGGINGFACEHUB_API_TOKEN` |
| `chatmodel_hf_local.py` | TinyLlama | **Your own computer** | ❌ No key (downloads the model) |

---

## Example 1: OpenAI with settings — `chatmodel_openai.py`

```python
model = ChatOpenAI(model='gpt-4', temperature=1.5, max_completion_tokens=200)
result = model.invoke("Write a 5 line poem on cricket")
print(result.content)
```

### Two settings you'll use a lot

| Setting | What it means | Simple rule |
|---|---|---|
| `temperature` | How **creative / random** the answer is | `0` = same answer every time (facts, code). `0.7` = balanced. `1.5` = wild and creative (poems). |
| `max_completion_tokens` | The **maximum length** of the answer | 1 token ≈ ¾ of a word. Too small and the answer gets cut off mid-sentence. |

---

## Example 2: Claude — `chatmodel_anthropic.py`

```python
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model='claude-haiku-5-5')
result = model.invoke('What is the capital of India')
print(result.content)
```

Exactly the same pattern — only the import and model name changed.

---

## Example 3: Run a model on your own computer — `chatmodel_hf_local.py`

```python
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',   # small free model
    task='text-generation',
    pipeline_kwargs=dict(temperature=1.5, max_new_tokens=100)
)
model = ChatHuggingFace(llm=llm)     # wrap it so it behaves like a chat model
result = model.invoke("create a website for school using html and css")
```

**Cloud vs Local:**

| | Cloud (API) | Local |
|---|---|---|
| Cost | Pay per use | Free |
| Speed | Fast | Depends on your computer |
| Quality | Very high | Lower (small models) |
| Privacy | Data leaves your PC | Data stays on your PC |
| First run | Instant | Slow — downloads the model first |

---

## Run them

```bash
python ChatModels/chatmodel_openai.py
python ChatModels/chatmodel_anthropic.py
python ChatModels/chatmodel_hf_local.py
```

---

## Common mistakes

- ❌ `print(result)` → prints a big object. ✅ Use `print(result.content)`.
- ❌ Missing key in `.env` → "authentication error". Check the key name is spelled exactly right.
- ❌ Old model names (like `gemini-1.5-pro`) stop working when providers retire them. Check the provider's model list if you get "model not found".

## Remember

- Chat models take **messages**, return a **message**.
- Same code works for every provider — that's LangChain's superpower.
- `temperature` = creativity, `max_completion_tokens` = length limit.
