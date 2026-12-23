"""
Header-aware splitting (great for docs, wikis, READMEs).

Step 1: MarkdownHeaderTextSplitter cuts at headings AND saves the headings in metadata.
Step 2: RecursiveCharacterTextSplitter cuts any section that is still too long.

Why it matters: a chunk that says "Monthly plans are not refundable" is much more useful
when its metadata also says {"h1": "Refund Policy", "h2": "Monthly plans"}.
"""
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

DATA = Path(__file__).resolve().parents[1] / "data"

markdown_text = (DATA / "knowledge_base" / "refund_policy.md").read_text(encoding="utf-8")

# Step 1: split by headings
header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2")],
    strip_headers=False,      # keep the heading text inside the chunk too
)
sections = header_splitter.split_text(markdown_text)

# Step 2: make sure no section is too big
size_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
chunks = size_splitter.split_documents(sections)

for chunk in chunks:
    print(chunk.metadata, "->", chunk.page_content.replace("\n", " ")[:70], "...")
