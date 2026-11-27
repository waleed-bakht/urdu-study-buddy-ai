from dataclasses import asdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from study_buddy.documents import Chunk


class FaissRetriever:
    """FAISS cosine search; multilingual encoder is pretrained and used for inference only."""
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        import faiss
        self.faiss = faiss
        self.encoder = SentenceTransformer(model_name)
        self.chunks: list[Chunk] = []
        self.index = None

    def add(self, chunks: list[Chunk]):
        if not chunks:
            return
        embeddings = self.encoder.encode([c.text for c in chunks], normalize_embeddings=True,
                                         convert_to_numpy=True).astype("float32")
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> list[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        vector = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [{**asdict(self.chunks[i]), "score": float(score)} for score, i in zip(scores[0], ids[0]) if i >= 0]


class TfidfRetriever:
    """Lexical TF-IDF retrieval baseline used for comparison and offline tests."""
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), strip_accents="unicode")
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks]) if chunks else None

    def search(self, query: str, k: int = 4) -> list[dict]:
        if self.matrix is None:
            return []
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        order = np.argsort(scores)[::-1][:k]
        return [{**asdict(self.chunks[i]), "score": float(scores[i])} for i in order if scores[i] > 0]

