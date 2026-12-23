# Structured Outputs — Getting Answers in a Fixed Shape

## What is it?

Normally a model replies with **free text**, like a person talking. That's hard for code to use.

**Structured output** means you tell the model: *"Answer in exactly this shape"* — and you get back clean data, like a Python dictionary or object.

> **Analogy:** Instead of asking someone *"tell me about yourself"* (free text), you hand them a **form** with boxes: Name ___, Age ___, City ___.

### Free text vs structured

**Free text (hard for code):**
```
The review is mostly positive. The user loves the camera and battery,
but thinks the phone is too heavy and expensive...
```

**Structured (easy for code):**
```python
{
  "sentiment": "pos",
  "summary": "Powerful phone with great camera, but heavy and pricey",
  "pros": ["fast processor", "200MP camera", "long battery"],
  "cons": ["heavy", "bloatware", "expensive"],
  "name": "Nitish Singh"
}
```

Now your code can do `result["sentiment"]` or save it to a database. 🎉

---

## How it works (pseudo code)

```
1. describe the shape I want  (a "schema")
2. structured_model = model.with_structured_output(shape)
3. result = structured_model.invoke("some text")
4. result is now a dict / object — not a string
```

---

## 3 ways to describe the shape

All three files analyze the **same Samsung phone review**, just with a different way of describing the shape.

| Way | File | You get back | Checks the data? | Best for |
|---|---|---|---|---|
| **TypedDict** | `with_structured_output_typeddict.py` | a `dict` | ❌ No | Quick and simple |
| **Pydantic** | `with_structured_output_pydantic.py` | a Pydantic object | ✅ Yes | **Real projects (recommended)** |
| **JSON Schema** | `with_structured_output_json.py` | a `dict` | ❌ No (in Python) | Sharing with other languages |

---

### Way 1: TypedDict

```python
class Review(TypedDict):
    key_themes: Annotated[list[str], "Write down all the key themes discussed in the review"]
    summary:    Annotated[str, "A brief summary of the review"]
    sentiment:  Annotated[Literal["pos", "neg"], "Return sentiment: pos or neg"]
    pros:       Annotated[Optional[list[str]], "Write down all the pros inside a list"]
    name:       Annotated[Optional[str], "Write the name of the reviewer"]

structured_model = model.with_structured_output(Review)
result = structured_model.invoke(review_text)
print(result['name'])      # → "Nitish Singh"
```

- `Annotated[type, "description"]` — the description tells the model **what to put** in that box.
- `Literal["pos", "neg"]` — only these exact values are allowed.
- `Optional[...]` — this box can be empty (`None`).

### Way 2: Pydantic (recommended)

```python
class Review(BaseModel):
    key_themes: list[str] = Field(description="Key themes discussed in the review")
    summary:    str       = Field(description="A brief summary of the review")
    sentiment:  Literal["pos", "neg"] = Field(description="pos or neg")
    pros: Optional[list[str]] = Field(default=None, description="All the pros")
    name: Optional[str]       = Field(default=None, description="Name of the reviewer")

structured_model = model.with_structured_output(Review)
result = structured_model.invoke(review_text)
print(result.name)         # → "Nitish Singh"   (use a dot, not ["name"])
```

### Way 3: JSON Schema

```python
json_schema = {
  "title": "Review",
  "type": "object",
  "properties": {
    "summary":   {"type": "string", "description": "A brief summary"},
    "sentiment": {"type": "string", "enum": ["pos", "neg"]},
    ...
  },
  "required": ["key_themes", "summary", "sentiment"]
}
structured_model = model.with_structured_output(json_schema)
```

Same idea, written as plain JSON. Useful when a JavaScript/Java app needs the same shape.

---

## Learning the tools first (the two demo files)

### `typeddict_demo.py` — TypedDict does NOT check anything

```python
class Person(TypedDict):
    name: str
    age: int

new_person: Person = {'name': 32, 'age': '35'}   # wrong types!
print(new_person)                                # Python doesn't complain 😬
```

TypedDict is only a **hint** for your editor. At runtime, anything goes.

### `pydantic_demo.py` — Pydantic DOES check and fix

```python
class Student(BaseModel):
    name: str = 'nitish'                 # default value
    age: Optional[int] = None            # can be empty
    email: EmailStr                      # must look like an email
    cgpa: float = Field(gt=0, lt=10, default=5)   # must be between 0 and 10

student = Student(age='32', email='abc@gmail.com')
print(student.age)        # → 32   (the string '32' was converted to a number!)
```

Pydantic:
- ✅ **converts** types when it can (`'32'` → `32`)
- ✅ **rejects** bad data (`cgpa=15` → error, `email='hello'` → error)
- ✅ fills in **defaults**
- ✅ turns into JSON with `student.model_dump_json()`

That's why Pydantic is the safest choice for real apps.

---

## Run them

```bash
python Structured_Outputs/pydantic_demo.py
python Structured_Outputs/with_structured_output_pydantic.py
```

## Common mistakes

- ❌ Description says "positive, negative or neutral" but `Literal` only allows `"pos"` / `"neg"`. Keep descriptions and allowed values **matching**, or the model gets confused.
- ❌ Using `result["name"]` on a Pydantic result → use `result.name`.
- ❌ Some small/open-source models don't support `with_structured_output`. For those, use **Output Parsers** instead → [`../Output_parsers/`](../Output_parsers/README.md).

## Remember

- `with_structured_output(shape)` = "answer using this form".
- **TypedDict** = simple hint, **Pydantic** = hint + checking, **JSON Schema** = language-neutral.
- Field **descriptions matter** — they are instructions to the model.
