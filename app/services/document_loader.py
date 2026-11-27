from pathlib import Path

from pydantic import BaseModel


class Document(BaseModel):
    doc_id: str
    title: str
    text: str
    source_path: str


def load_documents(directory: str | Path) -> list[Document]:
    """Load UTF-8 .txt and .md files from a directory, ignoring unsupported files."""
    root = Path(directory)
    if not root.exists():
        return []
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append(
                    Document(
                        doc_id=path.stem,
                        title=path.stem.replace("_", " ").title(),
                        text=text,
                        source_path=str(path),
                    )
                )
    return docs
