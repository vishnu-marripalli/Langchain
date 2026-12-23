"""
Custom loader: when no built-in loader fits your data, write your own.

You only need to subclass BaseLoader and write lazy_load(), which yields Documents.
load() comes for free (it just collects everything lazy_load() yields).

Here we load data/faqs.jsonl (one JSON object per line) and make one Document per FAQ.
"""
import json
from pathlib import Path
from typing import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

DATA = Path(__file__).resolve().parents[1] / "data"


class FAQLoader(BaseLoader):
    """Loads a JSON-lines file of {"question", "answer", "category"} into Documents."""

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

    def lazy_load(self) -> Iterator[Document]:
        with open(self.file_path, encoding="utf-8") as f:
            for line_number, line in enumerate(f):
                if not line.strip():
                    continue                      # skip empty lines
                item = json.loads(line)
                yield Document(
                    # What the model will read:
                    page_content=f"Q: {item['question']}\nA: {item['answer']}",
                    # Extra info we can filter on later:
                    metadata={
                        "source": self.file_path.name,
                        "line": line_number,
                        "category": item.get("category", "general"),
                    },
                )


if __name__ == "__main__":
    docs = FAQLoader(DATA / "faqs.jsonl").load()
    print(len(docs))
    for doc in docs:
        print(doc.metadata["category"], "->", doc.page_content.splitlines()[0])
