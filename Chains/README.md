# Chains — Connecting Steps Together

## What is a chain?

A **chain** joins several steps so the **output of one step becomes the input of the next**.

> **Analogy:** A factory assembly line. Raw material goes in one end, each station does one job, and a finished product comes out the other end.

In LangChain you build a chain with the **pipe symbol `|`**:

```python
chain = prompt | model | parser
```

Read it left to right: *"fill the prompt → send it to the model → clean up the answer"*.

---

## The 4 kinds of chains in this folder

```
1. SIMPLE        A → B → C

2. SEQUENTIAL    A → B → C → D → E → F        (a longer line: one answer feeds the next question)

3. PARALLEL           ┌→ B ┐
                  A ──┤     ├→ D              (two jobs at the same time, then merge)
                      └→ C ┘

4. CONDITIONAL        ┌→ (if positive) → B
                  A ──┤
                      └→ (if negative) → C    (choose a path, like if/else)
```

---

## 1. Simple chain — `simple_chain.py`

### Pseudo code
```
prompt = "Generate 5 interesting facts about {topic}"
chain  = prompt → model → text parser
answer = chain.run(topic = "cricket")
```

### Code
```python
prompt = PromptTemplate(template='Generate 5 interesting facts about {topic}',
                        input_variables=['topic'])
model  = ChatOpenAI()
parser = StrOutputParser()

chain  = prompt | model | parser
result = chain.invoke({'topic': 'cricket'})
print(result)

chain.get_graph().print_ascii()     # draws the chain as a picture in the terminal
```

---

## 2. Sequential chain — `sequential_chain.py`

Two model calls in a row: first write a report, then summarize that report.

### Pseudo code
```
step 1: "Generate a detailed report on {topic}"        → long report
step 2: "Give a 5 point summary of: {report}"          → short summary
```

### Code
```python
chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({'topic': 'Unemployment in India'})
```

The `parser` in the middle is important — it turns the first answer into plain text so it can fill `{text}` in `prompt2`.

---

## 3. Parallel chain — `parallel_chain.py`

Give the **same text** to two jobs at once, then merge the results.

### Pseudo code
```
input: some text about SVMs

at the same time:
    job A (GPT):    make short notes from the text
    job B (Claude): make 5 quiz questions from the text

merge: "combine these notes and this quiz into one document"
```

### Code
```python
parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,     # GPT makes notes
    'quiz':  prompt2 | model2 | parser      # Claude makes a quiz
})

merge_chain = prompt3 | model1 | parser     # combine {notes} + {quiz}

chain = parallel_chain | merge_chain
result = chain.invoke({'text': text})
```

**Why parallel?** Both jobs run **at the same time**, so it's faster than doing them one after the other.
Also notice: you can use **different models** for different jobs in the same chain.

---

## 4. Conditional chain — `conditional_chain.py`

Read customer feedback, decide if it's positive or negative, then write the right kind of reply.

### Pseudo code
```
feedback = "This is a beautiful phone"

step 1: ask model → is this positive or negative?
step 2: if positive → write a thank-you reply
        if negative → write an apology reply
        otherwise   → "could not find sentiment"
```

### Code
```python
class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative']

parser2 = PydanticOutputParser(pydantic_object=Feedback)

# Keep the original feedback AND add the sentiment next to it
classifier_chain = RunnablePassthrough.assign(
    sentiment = prompt1 | model | parser2 | RunnableLambda(lambda x: x.sentiment)
)
# after this step the data looks like:
# {'feedback': 'This is a beautiful phone', 'sentiment': 'positive'}

branch_chain = RunnableBranch(
    (lambda x: x['sentiment'] == 'positive', prompt2 | model | parser),
    (lambda x: x['sentiment'] == 'negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment")      # default
)

chain = classifier_chain | branch_chain
print(chain.invoke({'feedback': 'This is a beautiful phone'}))
```

> 💡 **Why `RunnablePassthrough.assign`?** If the classifier only returned `"positive"`, the reply step would lose the actual feedback text. `.assign` **adds** the sentiment while **keeping** the original input.

---

## Seeing your chain

Every chain can draw itself:

```python
chain.get_graph().print_ascii()
```

```
     +-------------+
     | PromptInput |
     +-------------+
            *
    +----------------+
    | PromptTemplate |
    +----------------+
            *
      +------------+
      | ChatOpenAI |
      +------------+
            *
   +-----------------+
   | StrOutputParser |
   +-----------------+
```

(Needs the `grandalf` package — already in `requirements.txt`.)

---

## Files in this folder

| File | Chain type |
|---|---|
| `simple_chain.py` | prompt → model → parser |
| `sequential_chain.py` | report → summary (two model calls in a row) |
| `parallel_chain.py` | notes + quiz at the same time, then merge |
| `conditional_chain.py` | classify feedback, then pick the right reply |
| `Runnables/` | The building blocks that make all of this work → [read next](Runnables/README.md) |

## Run them

```bash
python Chains/simple_chain.py
python Chains/conditional_chain.py
```

## Remember

- `|` means "send the output into the next step".
- **Sequential** = one after another, **Parallel** = at the same time, **Conditional** = if/else.
- Put a **parser** between steps so the next prompt gets clean text.
