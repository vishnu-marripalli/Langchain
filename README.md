# LangChain Learning Project

This folder is my hands-on notes for learning **LangChain**: one small script per idea.
Every folder has its own `README.md` that explains the idea in plain words, with pseudo code and real examples.

---

## What is LangChain? (in one minute)

An **LLM** (Large Language Model, like GPT, Claude or Gemini) is a very smart text machine:
you give it text, it gives you text back.

**LangChain** is a toolbox that helps you *build apps* around that machine. It helps you:

- talk to **any** model with the same code (OpenAI, Claude, Gemini, Hugging Face)
- build **prompts** from templates instead of gluing strings together
- get **clean, structured answers** (JSON, Python objects) instead of messy text
- connect steps together into **chains** (step 1 → step 2 → step 3)
- give the model **your own documents** to read (RAG)

Think of it like LEGO: the model is one brick, and LangChain gives you the other bricks plus the way to snap them together.

---

## The big picture

Almost every script in this project follows the same shape:

```
input  →  PROMPT  →  MODEL  →  PARSER  →  output
         (build    (think)   (clean up
         the text)            the answer)
```

In LangChain code, that looks like this:

```python
chain = prompt | model | parser
result = chain.invoke({"topic": "cricket"})
```

The `|` symbol (a "pipe") means **"send the output of the left side into the right side"**.

---

## Learning path (read the folders in this order)

| # | Folder | What you learn | One-line idea |
|---|--------|----------------|---------------|
| 1 | [`LLMs/`](LLMs/README.md) | Plain text models | Text in → text out |
| 2 | [`ChatModels/`](ChatModels/README.md) | Chat models from 4 providers | Messages in → message out |
| 3 | [`Prompts/`](Prompts/README.md) | Templates, messages, chat history, a chatbot, a Streamlit app | Fill-in-the-blank instructions |
| 4 | [`Structured_Outputs/`](Structured_Outputs/README.md) | Make the model return a fixed shape | "Answer in this form" |
| 5 | [`Output_parsers/`](Output_parsers/README.md) | Clean up the model's text answer | Turn text into Python data |
| 6 | [`Chains/`](Chains/README.md) | Join steps together | Step 1 → step 2 → step 3 |
| 7 | [`Chains/Runnables/`](Chains/Runnables/README.md) | The building blocks behind chains | The LEGO pieces of chains |
| 8 | [`EmbeddedModels/`](EmbeddedModels/README.md) | Turn text into numbers and compare meaning | "How similar are these two sentences?" |
| 9 | [`RAG/`](RAG/README.md) | Let the model read your own documents | Open-book exam for the model |

---

## Setup (Windows)

```bash
# 1. Go to the project folder
cd C:\Users\vishnu\Desktop\Langchain

# 2. Turn on the virtual environment
venv\Scripts\activate

# 3. Install everything
pip install -r requirements.txt
```

### API keys

Keys live in the `.env` file (it is **never** shared — `.gitignore` keeps it out of Git).
It should look like this (with your real keys):

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
HUGGINGFACEHUB_API_TOKEN=hf_...
```

Each script calls `load_dotenv()`, which reads this file so the model libraries can find the keys.

### Running a script

Always run from the project folder:

```bash
python Chains/simple_chain.py
streamlit run Prompts/prompt_ui.py      # the web app
```

---

## Cheat sheet

| I want to... | Use | Folder |
|---|---|---|
| Ask a model a question | `model.invoke("question")` | ChatModels |
| Reuse a prompt with blanks | `PromptTemplate` / `ChatPromptTemplate` | Prompts |
| Keep a conversation going | a list of messages / `MessagesPlaceholder` | Prompts |
| Get back a Python object | `model.with_structured_output(MyClass)` | Structured_Outputs |
| Get back plain text | `StrOutputParser()` | Output_parsers |
| Run steps one after another | `prompt \| model \| parser` | Chains |
| Run steps at the same time | `RunnableParallel` | Chains/Runnables |
| Choose a path with if/else | `RunnableBranch` | Chains/Runnables |
| Compare meaning of texts | embeddings + cosine similarity | EmbeddedModels |
| Load a file for the model | Document Loaders | RAG |

---

## Versions

This project runs on **LangChain 1.x** (`langchain 1.4`, `langchain-core 1.7`).
Old tutorials use imports like `from langchain.schema.runnable import ...` — those **no longer work**.
Use `from langchain_core.runnables import ...` instead.
