"""Combine the original examples with reviewed, documented public examples."""
from difflib import SequenceMatcher
from pathlib import Path
import re
import unicodedata

import pandas as pd

from study_buddy.config import DATA_DIR

ROMAN_URDU_MARKERS = re.compile(
    r"\b(?:kia|kya|kyun|kaise|kaisay|kese|hota|hoti|hotay|hai|hain|han|mein|main|mai|"
    r"ka|ki|ke|ko|se|nahi|nahin|batao|bataye|samjhao|samjhaen|chahiye|karta|karti|"
    r"karte|karna|karo|mujhe|aap|yeh|woh|aur|kuch|khulasa|farq|muqabla|likho|bana|banaye)\b",
    re.IGNORECASE,
)
URDU_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")

LABEL_ALIASES = {
    "summarization": "summary",
    "mcq_generation": "mcq",
    "short_notes": "notes",
}


def canonical_label(label: str) -> str:
    """Map original project wording to the six canonical intent IDs."""
    value = str(label).strip()
    return LABEL_ALIASES.get(value, value)


def detect_language(text: str) -> str:
    if URDU_SCRIPT.search(text):
        return "Urdu script"
    if ROMAN_URDU_MARKERS.search(text):
        return "Roman Urdu"
    return "English"


def detect_script(language: str) -> str:
    return "Urdu" if language == "Urdu script" else "Latin"


TRANSLATION_GROUPS = {
    "bst_insertion": {
        "Help me picture how a binary search tree changes after an insertion.",
        "Binary search tree insertion ka process aik choti misaal ke sath samjha dein.",
    },
    "gradient_descent": {
        "How does gradient descent adjust a model's parameters during training?",
        "آپ سادہ مثال سے سمجھا سکتے ہیں کہ gradient descent ماڈل کو کیسے سیکھاتا ہے؟",
    },
    "database_transaction": {
        "Break down how a database transaction moves from start to commit.",
        "ڈیٹابیس ٹرانزیکشن کے شروع ہونے سے commit ہونے تک کیا ہوتا ہے؟",
    },
    "deadlock_explanation": {
        "Show me how a deadlock can happen when two threads acquire locks in different orders.",
        "Deadlock ka concept do threads ki misaal se asaan alfaaz mein batao.",
    },
    "garbage_collection": {
        "How does garbage collection find memory that a program no longer needs?",
        "Garbage collection program ki unused memory kaise pehchanti hai?",
    },
    "compiler_conversion": {
        "Explain the steps a compiler performs between source code and machine code.",
        "کمپائلر سورس کوڈ کو مشین کوڈ میں کیسے تبدیل کرتا ہے، مرحلہ وار سمجھائیں۔",
    },
    "foreign_key_definition": {
        "What is a foreign key constraint?",
        "Foreign key ka matlab database ki misaal ke sath samjhayen.",
    },
    "normalization_notes": {
        "Write a revision guide to database normalization with key terms highlighted.",
        "Database normalization ke notes ko key terms aur examples ke sath tarteeb dein.",
    },
    "graph_algorithm_notes": {
        "Turn the lesson on graph algorithms into concise notes with time complexities.",
        "Mujhe graph algorithms ki revision sheet chahiye, time complexity bhi shamil karein.",
    },
    "distributed_system_notes": {
        "Create an exam-focused outline for the chapter on distributed systems.",
        "امتحان کی تیاری کے لیے distributed systems کے اہم نکات لکھیں۔",
    },
    "array_linked_list_comparison": {
        "Compare arrays and linked lists for insertion, access time, and memory use.",
        "Array aur linked list ka muqabla insertion aur access ke hawale se karein.",
    },
    "tcp_udp_comparison": {
        "How do TCP and UDP differ in reliability and typical use cases?",
        "TCP aur UDP mein reliability ka kya farq hai? Dono ke uses bhi batayen.",
    },
    "process_thread_comparison": {
        "What are the practical differences between a process and a thread?",
        "Explain the difference between a process and a thread",
        "Process aur thread ka comparison memory aur execution ke hawale se samjhao.",
        "Thread aur process ke darmiyan farq samjha dein, khaas taur par memory ke hawale se.",
        "Thread aur process ke darmiyan farq samjha dein, khaas taur par memory ke hawale se.",
    },
    "compiler_interpreter_comparison": {
        "Compare a compiler and an interpreter for program execution.",
        "Roman Urdu mein compiler aur interpreter ka farq wazeh kar dein.",
    },
    "primary_unique_comparison": {
        "How does a primary key differ from a unique constraint?",
        "Primary key aur unique constraint ke darmiyan kya difference hai?",
    },
    "bfs_dfs_comparison": {
        "Explain the trade-offs between breadth-first search and depth-first search.",
        "Breadth-first aur depth-first search ka muqabla example ke sath karein.",
    },
    "auth_comparison": {
        "What is different about authentication and authorization?",
        "Authentication aur authorization mein farq seedhi misaal se bata dein.",
    },
    "stack_queue_comparison": {
        "Contrast a stack with a queue using one practical example for each.",
        "Stack aur queue mein farq kya hai, aur kis kaam mein kaunsa behtar hai?",
    },
    "database_model_comparison": {
        "Compare relational databases with document databases for a small web application.",
        "Relational database aur document database ka comparison kar ke samjhayen.",
    },
    "paging_segmentation_comparison": {
        "Roman Urdu mein paging aur segmentation ke darmiyan farq wazeh karein.",
        "Operating System mein paging aur segmentation ka تقابل واضح مثال سے کریں۔",
    },
    "mutex_semaphore_comparison": {
        "Contrast a mutex and a semaphore in concurrent programming.",
        "Mutex aur semaphore ke uses ka muqabla simple example se karein.",
        "Mutex اور semaphore کے فرق کو concurrent programming کے تناظر میں بتائیں۔",
    },
}
TRANSLATION_GROUP_BY_TEXT = {
    text: group for group, texts in TRANSLATION_GROUPS.items() for text in texts
}


def split_group_for(text: str, example_id: str) -> str:
    return TRANSLATION_GROUP_BY_TEXT.get(text, example_id)


def normalize(text: str) -> str:
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def drop_near_duplicates(frame: pd.DataFrame, threshold: float = 0.92) -> tuple[pd.DataFrame, int]:
    """Keep first occurrence; reject close examples with conflicting labels."""
    kept_indices = []
    removed = 0
    normalized = []
    for index, row in frame.iterrows():
        candidate = normalize(str(row["text"]))
        match = next((i for i, previous in enumerate(normalized)
                      if SequenceMatcher(None, candidate, previous).ratio() >= threshold), None)
        if match is None:
            kept_indices.append(index)
            normalized.append(candidate)
            continue
        kept_row = frame.loc[kept_indices[match]]
        if str(row["label"]) != str(kept_row["label"]):
            raise ValueError(
                "Near-duplicate examples have conflicting labels; review them before training: "
                f"{kept_row['text']!r} / {row['text']!r}"
            )
        removed += 1
    return frame.loc[kept_indices].reset_index(drop=True), removed


def main():
    original_path = DATA_DIR / "classifier_queries_original.csv"
    public_path = DATA_DIR / "public_intent_examples.csv"
    supplement_path = DATA_DIR / "manual_supplement_examples.csv"
    original = pd.read_csv(original_path, encoding="utf-8").dropna(subset=["text", "label"])
    public = pd.read_csv(public_path, encoding="utf-8").dropna(subset=["text", "label"])
    supplement = pd.read_csv(supplement_path, encoding="utf-8").dropna(subset=["text", "label"])

    rows = []
    for number, row in enumerate(original.to_dict("records"), start=1):
        original_label = str(row["label"])
        reviewed_label = "comparison" if number == 6 else canonical_label(original_label)
        review_note = (
            "Manual label review: this explicitly asks to explain differences, so comparison is the correct intent; "
            "the original label is preserved in source_original_label."
            if number == 6 else
            "Retained from the original 72 manually authored examples; legacy intent names are normalized to the six canonical IDs."
        )
        rows.append({
            "example_id": f"manual-{number:03d}", "text": row["text"],
            "label": reviewed_label,
            "language": detect_language(row["text"]),
            "script": detect_script(detect_language(row["text"])), "provenance": "original_manual",
            "source_name": "Study Buddy original query set", "source_url": "",
            "source_original_label": original_label, "license": "Project-authored; no external license",
            "mapping_note": review_note,
            "collection_method": "Original manually authored query retained; label reviewed against the current intent definitions.",
            "source_preview_identifier": "",
            "split_group": split_group_for(row["text"], f"manual-{number:03d}"),
        })
    for number, row in enumerate(public.to_dict("records"), start=1):
        rows.append({
            "example_id": f"dolly-{number:03d}", "text": row["text"], "label": row["label"],
            "language": row["language"], "script": "Latin", "provenance": "internet_human_authored",
            "source_name": row["source_name"], "source_url": row["source_url"],
            "source_original_label": row["source_original_label"], "license": row["license"],
            "mapping_note": row["mapping_note"],
            "collection_method": "Copied from the public Hugging Face viewer prompt after manual intent review.",
            "source_preview_identifier": row["source_preview_identifier"],
            "split_group": split_group_for(row["text"], f"dolly-{number:03d}"),
        })
    for number, row in enumerate(supplement.to_dict("records"), start=1):
        original_label = str(row["label"])
        label = "comparison" if row["text"] == "Thread aur process ke darmiyan farq samjha dein, khaas taur par memory ke hawale se." else original_label
        rows.append({
            "example_id": f"supplement-{number:03d}", "text": row["text"], "label": label,
            "language": row["language"], "script": row["script"],
            "provenance": "assistant_authored_supplement",
            "source_name": "Study Buddy assistant-authored manual supplement", "source_url": "",
            "source_original_label": original_label if label != original_label else "",
            "license": "No external license claimed; project supplementary draft",
            "mapping_note": (
                "Relabeled from concept_explanation to comparison: the prompt explicitly asks for the difference between two concepts."
                if label != original_label else
                "Assistant-authored student-style example; manually assigned to the matching project intent. Not collected from the internet."
            ),
            "collection_method": "Assistant-authored supplementary example; not collected from an Internet source; intent checked against project definitions. Native-speaker review of Urdu variants is recommended.",
            "source_preview_identifier": "",
            "split_group": split_group_for(row["text"], f"supplement-{number:03d}"),
        })

    frame = pd.DataFrame(rows)
    frame, removed = drop_near_duplicates(frame)
    final_path = DATA_DIR / "classifier_queries.csv"
    provenance_path = DATA_DIR / "dataset_provenance.csv"
    frame.to_csv(final_path, index=False, encoding="utf-8")
    provenance_columns = ["example_id", "source_name", "source_url", "source_original_label",
                          "label", "language", "script", "provenance", "license", "collection_method",
                          "source_preview_identifier", "split_group", "mapping_note"]
    frame[provenance_columns].to_csv(provenance_path, index=False, encoding="utf-8")

    category_counts = frame.label.value_counts().sort_index()
    language_counts = frame.language.value_counts().sort_index()
    script_counts = frame.script.value_counts().sort_index()
    sources = pd.read_csv(DATA_DIR / "dataset_sources.csv", encoding="utf-8")
    lines = [
        "# Study Buddy intent dataset",
        "",
        f"Final size: **{len(frame)} examples** ({len(original)} original manual; "
        f"{int((frame.provenance == 'internet_human_authored').sum())} public human-authored; "
        f"{int((frame.provenance == 'assistant_authored_supplement').sum())} assistant-authored manual additions; "
        f"{removed} exact/near duplicates removed).",
        "",
        "## Categories",
        "",
        "| Intent | Examples |",
        "|---|---:|",
    ]
    lines.extend(f"| {label} | {int(count)} |" for label, count in category_counts.items())
    lines.extend(["", "## Language/script distribution", "", "| Language/script | Examples |", "|---|---:|"])
    lines.extend(f"| {language} | {int(count)} |" for language, count in language_counts.items())
    lines.extend(["", "## Script distribution", "", "| Script | Examples |", "|---|---:|"])
    lines.extend(f"| {script} | {int(count)} |" for script, count in script_counts.items())
    lines.extend([
        "", "## Source audit", "",
        "`dataset_sources.csv` records exact fields, original labels, inspected examples, download availability, "
        "licenses, and inclusion decisions for each reviewed source.", "",
        "| Dataset | Published size | Languages | License | Included rows | Decision / fit |",
        "|---|---|---|---|---:|---|",
    ])
    lines.extend(
        f"| {row.dataset_name} | {row.published_size} | {row.languages} | {row.license} | "
        f"{row.accepted_examples} | {row.status}: {row.reason} |"
        for row in sources.itertuples()
    )
    lines.extend([
        "", "## Provenance and preparation", "",
        "`dataset_provenance.csv` has one row per retained example. The 72 original examples are preserved in "
        "`classifier_queries_original.csv`. The public Dolly prompts are copied from the dataset viewer with their "
        "original categories preserved; they are mapped only where the actual instruction directly asks for one "
        "of the six Study Buddy intents. "
        "The final CSV uses exactly `concept_explanation`, `definition`, `summary`, `mcq`, `notes`, and `comparison`; "
        "legacy raw labels remain in `source_original_label`. "
        "A separate `manual_supplement_examples.csv` contains assistant-authored prompts. They are explicitly "
        "marked as supplemental, not Internet-collected, and are not represented as native-speaker authored. "
        "No Urdu or Roman Urdu examples were added from public sources whose labels did not fit these intents. "
        "Manual row `manual-006` was corrected from concept explanation to comparison because it explicitly asks "
        "for differences; its original label is retained in provenance.",
        "", "Near-duplicate check uses normalized text and a SequenceMatcher ratio threshold of 0.92. The first source "
        "occurrence is retained; a near-duplicate with a conflicting label stops preparation for manual review. "
        "Known translations and close paraphrases are manually assigned shared `split_group` values; the group-aware "
        "test split and cross-validation keep each group on only one side.",
        "Known English/Roman Urdu/Urdu translations and close paraphrases share `split_group` IDs. "
        "The group-aware held-out split and training-only cross-validation keep each group together.",
        "", "The Dolly examples were copied from public viewer previews; the full source file could not be downloaded "
        "in this environment because outbound downloads fail DNS resolution. Each included prompt records its "
        "viewer identifier in `public_intent_examples.csv`; this is a small reviewed sample, not an exhaustive extraction.",
    ])
    (DATA_DIR / "DATASET_DOCUMENTATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Prepared {len(frame)} examples ({len(original)} original, "
          f"{int((frame.provenance == 'internet_human_authored').sum())} public, "
          f"{int((frame.provenance == 'assistant_authored_supplement').sum())} assistant-authored, "
          f"{removed} near-duplicates removed).")
    print("By intent:\n" + category_counts.to_string())
    print("By language/script:\n" + language_counts.to_string())


if __name__ == "__main__":
    main()
