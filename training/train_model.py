"""Train TF-IDF + Logistic Regression and Multinomial Naive Bayes."""
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from study_buddy.config import ARTIFACT_DIR
from training.data_utils import LABELS, SEED, load_clean_dataset, stratified_split


def main():
    frame, near_duplicates_removed = load_clean_dataset()
    train, test = stratified_split(frame)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    candidates = {
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")),
            ("classifier", LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", random_state=SEED)),
        ]),
        "multinomial_nb": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")),
            ("classifier", MultinomialNB(alpha=0.3)),
        ]),
    }
    cv_summary = {}
    for name, pipeline in candidates.items():
        fold_scores = cross_val_score(
            pipeline, train.text, train.label, groups=train.split_group, cv=cv, scoring="f1_macro"
        )
        cv_summary[name] = {"macro_f1_mean": float(fold_scores.mean()),
                            "macro_f1_std": float(fold_scores.std())}
        pipeline.fit(train.text, train.label)

    # Choose the app's default by training-only CV, never by held-out test scores.
    selected_name = max(cv_summary, key=lambda name: cv_summary[name]["macro_f1_mean"])
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(candidates["logistic_regression"], ARTIFACT_DIR / "logistic_regression_model.joblib")
    joblib.dump(candidates["multinomial_nb"], ARTIFACT_DIR / "multinomial_nb_model.joblib")
    joblib.dump(candidates[selected_name].named_steps["tfidf"], ARTIFACT_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(candidates[selected_name], ARTIFACT_DIR / "query_classifier.joblib")
    summary = {
        "dataset_rows": len(frame), "train_rows": len(train), "test_rows": len(test),
        "split": "stratified 80/20 group holdout", "random_seed": SEED,
        "cross_validation": "3-fold stratified group CV on training partition",
        "near_duplicates_removed": near_duplicates_removed,
        "train_class_counts": {k: int(v) for k, v in train.label.value_counts().sort_index().items()},
        "test_class_counts": {k: int(v) for k, v in test.label.value_counts().sort_index().items()},
        "training_cross_validation": cv_summary, "selected_for_application": selected_name,
        "classes": LABELS,
    }
    (ARTIFACT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved both model pipelines, the vectorizer, and the default classifier under {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()

