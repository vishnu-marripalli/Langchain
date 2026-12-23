"""
Token-based splitting: measure chunk size in TOKENS instead of characters.

Models and embedding APIs have limits (and prices) in tokens, not characters.
1 token is roughly 3/4 of an English word. Measuring in tokens = no surprises.
pip install tiktoken
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Retrieval-Augmented Generation (RAG) gives a language model extra knowledge at question time.
First, documents are split into chunks and stored in a vector database. When a user asks a question,
the most similar chunks are retrieved and pasted into the prompt. The model then answers using that
context instead of relying only on what it memorised during training. This reduces made-up answers
and lets the model use private or very recent information.
"""

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",   # the tokenizer used by modern OpenAI models
    chunk_size=40,                 # max 40 TOKENS per chunk
    chunk_overlap=8,
)

chunks = splitter.split_text(text)

print(len(chunks))
for chunk in chunks:
    print("---", chunk)
