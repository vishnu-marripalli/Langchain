# Output Parsers — Cleaning Up the Model's Answer

## What is it?

A model's answer comes back as a **message object** full of extra info. An **output parser** takes that answer and turns it into something useful: plain text, a dictionary, or a Python object.

> **Analogy:** The model hands you a parcel with lots of packaging. The parser **unwraps it** and gives you just what's inside, in the shape you want.

---

## Structured Output vs Output Parser — which one?

Both get you clean data. The difference is **who does the work**:

| | `with_structured_output` (previous folder) | Output Parser (this folder) |
|---|---|---|
| How it works | The **model provider** forces the shape | **You** add instructions to the prompt, then parse the text |
| Works with | Big models (GPT, Claude, Gemini) | **Any** model — even small open-source ones |
| Reliability | Very high | Good, but small models can make mistakes |

👉 That's why most files here use **Gemma-2** (a small Hugging Face model): it's the kind of model where parsers are needed.

---

## The 4 parsers

| Parser | Gives you | File |
|---|---|---|
| `StrOutputParser` | plain **string** | `stroutputparser.py`, `stroutputparser1.py` |
| `JsonOutputParser` | a **dict** (any shape) | `jsonoutputparser.py` |
| `StructuredOutputParser` | a **dict** with fixed keys | `structuredoutputparser.py` |
| `PydanticOutputParser` | a **Pydantic object** (checked!) | `pydanticoutputparser.py` |

---

## The trick behind JSON / Structured / Pydantic parsers

These parsers do **two** jobs:

```
1. BEFORE the model:  parser.get_format_instructions()
                      → text like "Return JSON with keys name, age, city..."
                      → we paste it into the prompt

2. AFTER the model:   parser reads the reply text and converts it to Python data
```

### Pseudo code
```
parser   = make a parser
prompt   = "Give me 5 facts about {topic}  \n  {format_instruction}"
                                               ↑ filled by parser.get_format_instructions()
chain    = prompt | model | parser
result   = chain.invoke({"topic": "black hole"})   → Python data, not text
```

`partial_variables` fills the `{format_instruction}` blank **once, ahead of time**, so you only pass `topic` later.

---

## 1. StrOutputParser — just give me the text

### Without a parser — `stroutputparser.py`
```python
prompt1 = template1.invoke({'topic': 'black hole'})
result  = model.invoke(prompt1)

prompt2 = template2.invoke({'text': result.content})   # must dig out .content by hand
result1 = model.invoke(prompt2)
print(result1.content)
```
Lots of manual steps. 😩

### With a parser — `stroutputparser1.py`
```python
parser = StrOutputParser()
chain  = template1 | model | parser | template2 | model | parser
result = chain.invoke({'topic': 'black hole'})
print(result)          # already a plain string
```
Same job, **one line**. The parser pulls out `.content` for you, so the output of step 1 flows straight into step 2. 🎉

---

## 2. JsonOutputParser — give me a dict

```python
parser = JsonOutputParser()

template = PromptTemplate(
    template='Give me 5 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain  = template | model | parser
result = chain.invoke({'topic': 'black hole'})   # → a Python dict
```

⚠️ You **can't control the keys** — the model picks them. Fine for quick tests.

---

## 3. StructuredOutputParser — dict with keys I choose

```python
schema = [
    ResponseSchema(name='fact_1', description='Fact 1 about the topic'),
    ResponseSchema(name='fact_2', description='Fact 2 about the topic'),
    ResponseSchema(name='fact_3', description='Fact 3 about the topic'),
]
parser = StructuredOutputParser.from_response_schemas(schema)
```

Result: `{"fact_1": "...", "fact_2": "...", "fact_3": "..."}` — always these keys.

⚠️ It doesn't **check types** (an age of "twenty" would pass).
ℹ️ In LangChain 1.x this lives in `langchain_classic` (the "old tools" package).

---

## 4. PydanticOutputParser — dict with keys AND checking ✅

```python
class Person(BaseModel):
    name: str = Field(description='Name of the person')
    age:  int = Field(gt=18, description='Age of the person')   # must be over 18
    city: str = Field(description='Name of the city the person belongs to')

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template='Generate the name, age and city of a fictional {place} person \n {format_instruction}',
    input_variables=['place'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain = template | model | parser
print(chain.invoke({'place': 'sri lankan'}))
# → name='Nimal Perera' age=34 city='Colombo'
```

If the model returns `age: 12` → **error**, because the rule says `gt=18`. Bad data gets caught. 👍

---

## Which one should I pick?

```
Need only text?                         → StrOutputParser
Need a dict, don't care about keys?      → JsonOutputParser
Need fixed keys, no type checks?         → StructuredOutputParser
Need fixed keys + type checks?           → PydanticOutputParser   ⭐ best
Using GPT / Claude / Gemini?             → consider with_structured_output instead
```

## Run them

```bash
python Output_parsers/stroutputparser1.py
python Output_parsers/pydanticoutputparser.py
```

## Remember

- Parsers **unwrap** the model's reply into useful Python data.
- `get_format_instructions()` tells the model **how** to answer; the parser then **reads** that answer.
- `StrOutputParser` is the one you'll use in almost every chain.
