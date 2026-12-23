"""
DirectoryLoader: load every matching file in a folder.
lazy_load() reads ONE file at a time instead of all at once -> saves memory for big folders.
"""
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

DATA = Path(__file__).resolve().parents[1] / "data"

loader = DirectoryLoader(
    path=str(DATA / "books"),
    glob="**/*.pdf",            # ** = also look inside sub-folders
    loader_cls=PyPDFLoader,     # which loader to use for each file
    show_progress=False,        # set True to see a progress bar (needs tqdm)
)

# load()      -> reads everything into memory at once (fine for small folders)
# lazy_load() -> a generator: gives you one Document at a time (better for big folders)
for document in loader.lazy_load():
    print(document.metadata["source"], "| page", document.metadata["page"])
