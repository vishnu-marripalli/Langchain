# Runnables — The Building Blocks of Chains

## What is a Runnable?

In LangChain, almost **everything** is a **Runnable**: prompts, models, parsers and chains.

A Runnable is anything that has an `.invoke()` method:

```
give it an input  →  .invoke()  →  get an output
```

Because they all follow the same rule, you can **snap any of them together** with `|`.

> **Analogy:** LEGO bricks. Every brick has the same bumps on top and holes underneath, so any brick fits on any other brick. Runnables are LangChain's LEGO bricks.

---

## The 5 special Runnables

| Runnable | What it does | Everyday example |
|---|---|---|
| `RunnableSequence` | Run steps **one after another** | A recipe: step 1, step 2, step 3 |
| `RunnableParallel` | Run steps **at the same time** | Two cooks making two dishes at once |
| `RunnablePassthrough` | Pass the input through **unchanged** | Photocopying a page so you keep the original |
| `RunnableLambda` | Turn **any Python function** into a step | Adding your own custom tool to the line |
| `RunnableBranch` | **Choose** a path (if / elif / else) | A traffic light: green go, red stop |

Import them all from:
```python
from langchain_core.runnables import (
    RunnableSequence, RunnableParallel, RunnablePassthrough,
    RunnableLambda, RunnableBranch
)
```

---

## 1. RunnableSequence — one after another

`runnable_sequence.py`: write a joke, then explain it.

### Pseudo code
```
joke        = model("Write a joke about {topic}")
explanation = model("Explain the following joke - {joke}")
```

### Code
```python
chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)
print(chain.invoke({'topic': 'AI'}))
```

💡 This is **exactly the same** as:
```python
chain = prompt1 | model | parser | prompt2 | model | parser
```
The `|` pipe is just a shortcut for `RunnableSequence`.

---

## 2. RunnableParallel — at the same time

`runnable_parallel.py`: make a tweet **and** a LinkedIn post about the same topic.

### Pseudo code
```
input: topic = "AI"
at the same time:
    tweet    = model("Generate a tweet about AI")
    linkedin = model("Generate a LinkedIn post about AI")
output: { tweet: ..., linkedin: ... }
```

### Code
```python
parallel_chain = RunnableParallel({
    'tweet':    RunnableSequence(prompt1, model, parser),
    'linkedin': RunnableSequence(prompt2, model, parser)
})

result = parallel_chain.invoke({'topic': 'AI'})
print(result['tweet'])
print(result['linkedin'])
```

👉 Every branch gets the **same input**. The output is a **dictionary** with one key per branch.

---

## 3. RunnablePassthrough — keep the original

`runnable_passthrough.py`: show the joke **and** its explanation.

### The problem
If you do `joke → explain`, you only get the explanation at the end. The joke is lost!

### The fix
```
joke = make a joke
at the same time:
    joke2       = the joke, UNCHANGED      ← RunnablePassthrough
    explanation = explain the joke
output: { joke2: ..., explanation: ... }
```

### Code
```python
joke_gen_chain = prompt1 | model | parser

parallel_chain = RunnableParallel({
    "joke2":       RunnablePassthrough(),        # just copy the joke
    "explanation": prompt2 | model | parser,     # explain it
})

final_chain = joke_gen_chain | parallel_chain
print(final_chain.invoke({"topic": "cricket"}))
# → {'joke2': 'Why did the cricket...', 'explanation': 'The joke plays on...'}
```

---

## 4. RunnableLambda — use your own Python function

`runnable_lambda.py`: make a joke, then **count its words** with a normal Python function.

### Code
```python
def word_count(text):
    return len(text.split())

parallel_chain = RunnableParallel({
    'joke':       RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)      # your function becomes a step
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)
result = final_chain.invoke({'topic': 'AI'})
print(result['joke'], "\n word count -", result['word_count'])
```

👉 Use `RunnableLambda` for anything that isn't AI: cleaning text, counting, formatting, calling a database...

---

## 5. RunnableBranch — choose a path

`runnable_branch.py`: write a report. **If** it's longer than 300 words, summarize it. **Otherwise**, keep it as is.

### Pseudo code
```
report = model("Write a detailed report on {topic}")
if words(report) > 300:
    return model("Summarize: {report}")
else:
    return report
```

### Code
```python
branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, prompt2 | model | parser),   # (condition, what to do)
    RunnablePassthrough()                                          # default (else)
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)
print(final_chain.invoke({'topic': 'Russia vs Ukraine'}))
```

**How to read `RunnableBranch`:**
```
RunnableBranch(
    (condition_1, run_this_if_true),
    (condition_2, run_this_if_true),
    run_this_otherwise                 ← always last, no condition
)
```

---

## Quick comparison

```
Sequence:     A → B → C

Parallel:        ┌→ B
              A ─┤
                 └→ C          (output: {b: ..., c: ...})

Passthrough:  A → A            (nothing changes)

Lambda:       A → my_function(A)

Branch:          ┌→ B  (if condition)
              A ─┤
                 └→ C  (else)
```

## Files in this folder

| File | Runnable shown |
|---|---|
| `runnable_sequence.py` | `RunnableSequence` |
| `runnable_parallel.py` | `RunnableParallel` |
| `runnable_passthrough.py` | `RunnablePassthrough` |
| `runnable_lambda.py` | `RunnableLambda` |
| `runnable_branch.py` | `RunnableBranch` |

## Run them

```bash
python Chains/Runnables/runnable_sequence.py
python Chains/Runnables/runnable_branch.py
```

## Remember

- Everything with `.invoke()` is a Runnable, so everything can be joined with `|`.
- **Sequence** = in order, **Parallel** = together, **Passthrough** = keep a copy,
  **Lambda** = your own function, **Branch** = if/else.
- In LangChain 1.x, import from `langchain_core.runnables` (the old `langchain.schema.runnable` is gone).
