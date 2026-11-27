from pathlib import Path
import joblib

from study_buddy.config import ARTIFACT_DIR


def load_classifier(path: Path | None = None):
    model_path = path or ARTIFACT_DIR / "query_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Trained classifier not found. Run: python -m training.train_model")
    return joblib.load(model_path)


def classify_query(text: str, model=None) -> str:
    if not text or not text.strip():
        raise ValueError("Query cannot be empty")
    if model is None:
        model = load_classifier()
    return str(model.predict([text])[0])

