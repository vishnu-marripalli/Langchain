# Prompts — Giving the Model Good Instructions

## What is a prompt?

A **prompt** is the text you send to the model. Better prompt → better answer.

A **prompt template** is a prompt with **blanks** you fill in later.

> **Analogy:** A prompt template is like a form letter:
> "Dear `{name}`, thank you for buying `{product}`."
> You write it once and fill in the blanks for each person.

---

## Why not just use normal Python strings?

You *could* write `f"Tell me about {topic}"`. Templates are better because they:

- ✅ check that you filled **every** blank (no missing values)
- ✅ can be **saved to a file** and reused (`template.json`)
- ✅ plug straight into **chains** (`template | model`)
- ✅ handle **chat messages** with roles, not just one string

---

## This folder covers 5 ideas

1. `PromptTemplate` — one string with blanks
2. Messages — `SystemMessage`, `HumanMessage`, `AIMessage`
3. `ChatPromptTemplate` — a list of messages with blanks
4. `MessagesPlaceholder` — a slot to drop in past chat history
5. A real chatbot and a real web app that use all of this

---

## 1. PromptTemplate (string with blanks)

### Pseudo code
```
template = "Summarize the paper {paper} in {style} style, {length} long"
filled   = template.fill(paper="Attention Is All You Need", style="simple", length="short")
send filled to model
```

### Example: `prompt_generator.py` + `template.json`
```python
template = PromptTemplate(
    template="Please summarize the research paper titled \"{paper_input}\" ...",
    input_variables=['paper_input', 'style_input', 'length_input'],
    validate_template=True        # complain if a blank is missing
)

template.save('template.json')    # save it to reuse later
```

Later, another script loads it back:
```python
template = load_prompt('template.json')
```

> 💡 **Why save to a file?** You can change the prompt without touching your Python code.

---

## 2. Messages (who said what)

There are 3 message types:

| Class | Role | Example |
|---|---|---|
| `SystemMessage` | Rules / personality for the AI | "You are a helpful assistant" |
| `HumanMessage` | What the user says | "Tell me about LangChain" |
| `AIMessage` | What the AI replied | "LangChain is a framework..." |

### Example: `messages.py`
```python
messages = [
    SystemMessage(content='You are a helpful assistant'),
    HumanMessage(content='Tell me about LangChain')
]

result = model.invoke(messages)                     # send the whole list
messages.append(AIMessage(content=result.content))  # save the AI's reply
```

---

## 3. ChatPromptTemplate (messages with blanks)

### Example: `chat_prompt_template.py`
```python
chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful {domain} expert'),
    ('human',  'Explain in simple terms, what is {topic}')
])

prompt = chat_template.invoke({'domain': 'cricket', 'topic': 'Dusra'})
```

**Result:**
```
system: You are a helpful cricket expert
human:  Explain in simple terms, what is Dusra
```

Notice the blanks can be in **any** message — even the system one.

---

## 4. MessagesPlaceholder (a slot for chat history)

Sometimes you don't know **how many** old messages there will be. A placeholder is an empty slot that can hold **any number** of messages.

### Pseudo code
```
template:
    [system]  You are a customer support agent
    [ SLOT for all past messages ]           ← MessagesPlaceholder
    [human]   {query}

fill SLOT with the saved conversation
fill query with "Where is my refund?"
```

### Example: `message_placeholder.py`
```python
chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human', '{query}')
])

# chat_history is loaded from chat_history.txt as real message objects
prompt = chat_template.invoke({'chat_history': chat_history, 'query': 'Where is my refund'})
```

Now the model sees the **old refund conversation** before the new question, so it can answer "Your refund for order #12345 is being processed..."

---

## 5a. A memory chatbot — `chatbot.py`

### Pseudo code
```
history = [system message]
loop forever:
    ask user for input
    if input is "exit": stop
    add user message to history
    reply = model.invoke(history)       ← send the WHOLE history every time
    add AI reply to history
    print reply
```

> 💡 **Key insight:** The model has **no memory** by itself. It "remembers" only because we send the full conversation every single time.

## 5b. A web app — `prompt_ui.py`

A small **Streamlit** website: pick a research paper, a style and a length from dropdowns, click **Summarize**.

```python
template = load_prompt('template.json')     # the saved template from step 1
if st.button('Summarize'):
    chain = template | model                # template → model
    result = chain.invoke({'paper_input': ..., 'style_input': ..., 'length_input': ...})
    st.write(result.content)
```

Run it with:
```bash
streamlit run Prompts/prompt_ui.py
```

---

## Files in this folder

| File | What it shows |
|---|---|
| `prompt_generator.py` | Build a `PromptTemplate` and save it as `template.json` |
| `template.json` | The saved template |
| `prompt_ui.py` | Streamlit web app that uses the saved template |
| `messages.py` | System / Human / AI messages |
| `chat_prompt_template.py` | `ChatPromptTemplate` with blanks |
| `message_placeholder.py` | `MessagesPlaceholder` + loading old chat history |
| `chat_history.txt` | Sample saved conversation |
| `chatbot.py` | Terminal chatbot with memory (type `exit` to quit) |

## Remember

- **Template** = prompt with blanks. Fill them with `.invoke({...})`.
- **System** = rules, **Human** = user, **AI** = model reply.
- The model has no memory → **you** send the history every time.
- **MessagesPlaceholder** = a slot for "any number of old messages".
