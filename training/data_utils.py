"""Shared, deterministic dataset cleaning and stratified split helpers."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from study_buddy.config import DATA_DIR
from training.prepare_dataset import drop_near_duplicates

SEED = 42
TEST_SIZE = 0.20
LABELS = ["concept_explanation", "definition", "summary", "mcq", "notes", "comparison"]


def load_clean_dataset(path: Path | None = None) -> tuple[pd.DataFrame, int]:
    frame = pd.read_csv(path or DATA_DIR / "classifier_queries.csv", encoding="utf-8")
    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip()
    frame = frame[frame.text.ne("")].drop_duplicates(subset=["text", "label"])
    if set(frame.label) != set(LABELS):
        raise ValueError(f"Dataset classes must match {LABELS}; got {sorted(frame.label.unique())}")
    frame, near_duplicates_removed = drop_near_duplicates(frame)
    return frame.reset_index(drop=True), near_duplicates_removed


def stratified_split(frame: pd.DataFrame):
    # Keep known translations and close cross-script paraphrases in one partition.
    if "split_group" not in frame or frame.label.value_counts().min() < 5:
        train_indices, test_indices = train_test_split(
            frame.index.to_numpy(), test_size=TEST_SIZE, random_state=SEED, stratify=frame.label
        )
        return frame.loc[train_indices].reset_index(drop=True), frame.loc[test_indices].reset_index(drop=True)

    groups = frame.split_group.fillna(frame.example_id).astype(str)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    target_size = round(len(frame) * TEST_SIZE)
    full_distribution = frame.label.value_counts(normalize=True)
    candidates = []
    for train_positions, test_positions in splitter.split(frame.text, frame.label, groups):
        test = frame.iloc[test_positions]
        test_distribution = test.label.value_counts(normalize=True)
        label_error = sum(
            (test_distribution.get(label, 0.0) - proportion) ** 2
            for label, proportion in full_distribution.items()
        )
        size_error = abs(len(test) - target_size) / len(frame)
        candidates.append((label_error + size_error**2, train_positions, test_positions))
    _, train_positions, test_positions = min(candidates, key=lambda item: item[0])
    train = frame.iloc[train_positions].reset_index(drop=True)
    test = frame.iloc[test_positions].reset_index(drop=True)
    return train, test
