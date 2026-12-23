"""
The same 5 IPL documents used by every vector store example, so you can compare stores fairly.
Each Document has a stable id -> needed to UPDATE or DELETE it later.
"""
from langchain_core.documents import Document

IPL_DOCS = [
    Document(
        id="kohli",
        page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
        metadata={"team": "Royal Challengers Bangalore", "role": "batsman"},
    ),
    Document(
        id="rohit",
        page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
        metadata={"team": "Mumbai Indians", "role": "batsman"},
    ),
    Document(
        id="dhoni",
        page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
        metadata={"team": "Chennai Super Kings", "role": "wicketkeeper"},
    ),
    Document(
        id="bumrah",
        page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
        metadata={"team": "Mumbai Indians", "role": "bowler"},
    ),
    Document(
        id="jadeja",
        page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
        metadata={"team": "Chennai Super Kings", "role": "all-rounder"},
    ),
]

IDS = [doc.id for doc in IPL_DOCS]
