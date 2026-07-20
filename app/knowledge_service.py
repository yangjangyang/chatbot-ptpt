from pathlib import Path

KNOWLEDGE_FILE = Path("app/knowledge.txt")


def read_knowledge_file():

    if not KNOWLEDGE_FILE.exists():
        return ""

    return KNOWLEDGE_FILE.read_text(
        encoding="utf-8"
    )