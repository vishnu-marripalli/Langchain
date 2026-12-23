"""
Structure-based splitting with RecursiveCharacterTextSplitter  <- the best default choice.

It tries to cut at the most natural place first:
  1. paragraphs ("\n\n")  2. lines ("\n")  3. words (" ")  4. characters ("")
and only moves to a smaller cut if a piece is still too big.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Space exploration has led to incredible scientific discoveries. From landing on the Moon to exploring Mars, humanity continues to push the boundaries of what's possible beyond our planet.

These missions have not only expanded our knowledge of the universe but have also contributed to advancements in technology here on Earth. Satellite communications, GPS, and even certain medical imaging techniques trace their roots back to innovations driven by space programs.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,     # overlap keeps a bit of context when a sentence spans two chunks
)

chunks = splitter.split_text(text)

print(len(chunks))
for i, chunk in enumerate(chunks):
    print(f"--- chunk {i} ({len(chunk)} chars)\n{chunk}")
