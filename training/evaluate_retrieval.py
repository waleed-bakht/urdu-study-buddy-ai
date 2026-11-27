"""Evaluate lexical and multilingual retrieval on the documented miniature benchmark."""
import json
import os
from pathlib import Path
from study_buddy.documents import Chunk
from study_buddy.retrieval import FaissRetriever, TfidfRetriever
from study_buddy.config import ARTIFACT_DIR, EMBEDDING_MODEL, ROOT


def ranking_metrics(ranked_ids, relevant_ids, k=3):
    top = ranked_ids[:k]
    relevant = set(relevant_ids)
    hits = sum(item in relevant for item in top)
    first = next((rank for rank, item in enumerate(ranked_ids, 1) if item in relevant), None)
    return {"precision_at_k": hits / k, "recall_at_k": hits / len(relevant), "reciprocal_rank": 1 / first if first else 0.0}


def main():
    # Use the already cached model deterministically; indexing requires internet on first app use.
    os.environ["HF_HUB_OFFLINE"] = "1"
    data = json.loads((ROOT / "evaluation" / "retrieval_cases.json").read_text(encoding="utf-8"))
    chunks = [Chunk(d["text"], d["id"]) for d in data["documents"]]
    results = {}
    systems = {"tfidf_character_ngram": TfidfRetriever(chunks)}
    try:
        embedder = FaissRetriever(EMBEDDING_MODEL)
        embedder.add(chunks)
        systems["multilingual_embedding_faiss"] = embedder
    except Exception as exc:
        print(f"Embedding evaluation unavailable: {exc}")
    for name, system in systems.items():
        per_query = []
        for item in data["questions"]:
            ranked = system.search(item["query"], k=3)
            per_query.append(ranking_metrics([r["source"] for r in ranked], item["relevant_ids"]))
        results[name] = {key: sum(row[key] for row in per_query) / len(per_query)
                         for key in ("precision_at_k", "recall_at_k", "reciprocal_rank")}
    ARTIFACT_DIR.mkdir(exist_ok=True)
    (ARTIFACT_DIR / "retrieval_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

