"""
CSVLoader: read a CSV file. You get ONE Document PER ROW.
"""
from pathlib import Path

from langchain_community.document_loaders import CSVLoader

DATA = Path(__file__).resolve().parents[1] / "data"

loader = CSVLoader(
    file_path=DATA / "Social_Network_Ads.csv",
    source_column="User ID",     # optional: use this column as the "source" in metadata
)

docs = loader.load()

print(len(docs))     # 40 -> 40 rows
print(docs[1])
# page_content='User ID: 15600137\nGender: Female\nAge: ...' metadata={'source': '15600137', 'row': 1}
