"""Compare both saved classifiers on the untouched, stratified 20% test split."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from study_buddy.config import ARTIFACT_DIR
from training.data_utils import LABELS, load_clean_dataset, stratified_split


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=LABELS,
                                                        output_dict=True, zero_division=0),
    }


def main():
    frame, near_duplicates_removed = load_clean_dataset()
    train, test = stratified_split(frame)
    models = {
        "Logistic Regression": joblib.load(ARTIFACT_DIR / "logistic_regression_model.joblib"),
        "Multinomial Naive Bayes": joblib.load(ARTIFACT_DIR / "multinomial_nb_model.joblib"),
    }
    predictions = {name: model.predict(test.text) for name, model in models.items()}
    results = {name: metrics(test.label, predicted) for name, predicted in predictions.items()}
    baseline = DummyClassifier(strategy="most_frequent").fit(train.text, train.label)
    results["Majority baseline"] = metrics(test.label, baseline.predict(test.text))

    training = json.loads((ARTIFACT_DIR / "training_summary.json").read_text(encoding="utf-8"))
    report = {
        "dataset_rows": len(frame), "train_rows": len(train), "test_rows": len(test),
        "split": "stratified 80/20 group holdout", "random_seed": 42,
        "near_duplicates_removed": near_duplicates_removed,
        "class_order": LABELS,
        "selected_for_application_by_train_cv": training["selected_for_application"],
        "training_cross_validation": training["training_cross_validation"],
        "test_results": results,
    }
    ARTIFACT_DIR.mkdir(exist_ok=True)
    (ARTIFACT_DIR / "classifier_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    selected_title = ("Multinomial Naive Bayes" if training["selected_for_application"] == "multinomial_nb"
                      else "Logistic Regression")
    (ARTIFACT_DIR / "independent_test_metrics.json").write_text(json.dumps({
        "test_size": len(test), "model": selected_title,
        "metrics": {key: results[selected_title][key] for key in
                    ("accuracy", "precision_macro", "recall_macro", "macro_f1", "weighted_f1")},
        "classes": LABELS,
    }, indent=2), encoding="utf-8")
    errors = []
    for name, predicted in predictions.items():
        for row, actual, guess in zip(test.to_dict("records"), test.label, predicted):
            if actual != guess:
                errors.append({"model": name, "example_id": row.get("example_id", ""),
                               "text": row["text"], "expected": actual, "predicted": guess})
    pd.DataFrame(errors, columns=["model", "example_id", "text", "expected", "predicted"]).to_csv(
        ARTIFACT_DIR / "classifier_errors.csv", index=False
    )
    rows = [{"model": name, **{key: values[key] for key in
             ("accuracy", "precision_macro", "recall_macro", "macro_f1", "weighted_f1")}}
            for name, values in results.items()]
    pd.DataFrame(rows).to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
    write_markdown_report(report)
    plot_confusion_matrices(results, training["selected_for_application"])
    print((ARTIFACT_DIR / "model_comparison.md").read_text(encoding="utf-8"))


def write_markdown_report(report):
    results = report["test_results"]
    lines = [
        "# Classifier comparison (held-out test set)", "",
        f"Dataset: {report['dataset_rows']} unique examples; stratified 80/20 split "
        f"({report['train_rows']} train / {report['test_rows']} test), seed {report['random_seed']}; "
        "known translation groups are kept intact.",
        "The default integrated model was selected from training-only cross-validation: "
        f"**{report['selected_for_application_by_train_cv']}**. The held-out test scores were not used to choose it.",
        "", "## Test metrics", "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in results.items():
        lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
            name, values["accuracy"], values["precision_macro"], values["recall_macro"],
            values["macro_f1"], values["weighted_f1"]))
    lines.extend(["", "## Training-only cross-validation", "", "| Model | Mean macro F1 | Standard deviation |",
                  "|---|---:|---:|"])
    for name, values in report["training_cross_validation"].items():
        lines.append(f"| {name} | {values['macro_f1_mean']:.3f} | {values['macro_f1_std']:.3f} |")
    lines.extend(["", "## Confusion matrices", "",
                  "Rows are actual intents and columns are predicted intents, in this order:",
                  "`" + "`, `".join(report["class_order"]) + "`.", "See `model_comparison_confusion_matrices.png`.",
                  "", "The majority baseline is included as a simple reference. Scores are measured on this small "
                  "project dataset; do not interpret them as broad real-world performance."])
    (ARTIFACT_DIR / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_confusion_matrices(results, selected_model):
    names = ["Logistic Regression", "Multinomial Naive Bayes"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for axis, name in zip(axes, names):
        matrix = np.asarray(results[name]["confusion_matrix"])
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(name)
        axis.set_xticks(range(len(LABELS)), labels=LABELS, rotation=40, ha="right")
        axis.set_yticks(range(len(LABELS)), labels=LABELS)
        axis.set(xlabel="Predicted", ylabel="Actual")
        for row in range(len(LABELS)):
            for col in range(len(LABELS)):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle("Held-out test confusion matrices")
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "model_comparison_confusion_matrices.png", dpi=160)
    plt.close(fig)
    # Keep the pre-existing artifact name available for existing references.
    selected_title = ("Multinomial Naive Bayes" if selected_model == "multinomial_nb"
                      else "Logistic Regression")
    matrix = np.asarray(results[selected_title]["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set_title(f"{selected_title} confusion matrix (test set)")
    axis.set_xticks(range(len(LABELS)), labels=LABELS, rotation=40, ha="right")
    axis.set_yticks(range(len(LABELS)), labels=LABELS)
    axis.set(xlabel="Predicted", ylabel="Actual")
    for row in range(len(LABELS)):
        for col in range(len(LABELS)):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "classifier_confusion_matrix.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
