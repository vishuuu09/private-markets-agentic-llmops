from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.document_loader import Document


class TfidfRetriever:
    """Small lexical retrieval baseline; scores are relevance proxies, not truth scores."""

    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        if documents:
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.matrix = self.vectorizer.fit_transform([d.text for d in documents])

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not query.strip() or not self.documents or self.vectorizer is None or self.matrix is None:
            return []
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        ranked = scores.argsort()[::-1][: max(1, top_k)]
        results = []
        for idx in ranked:
            score = float(scores[idx])
            if score <= 0:
                continue
            doc = self.documents[int(idx)]
            results.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source_path": doc.source_path,
                "score": round(score, 6),
                "snippet": doc.text[:500],
            })
        return results
