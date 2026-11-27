# Urdu / Roman Urdu Study Buddy

A multilingual study assistant that searches a student's PDF and TXT course materials, then uses a Groq-compatible language model to draft an answer with source references. It also trains and compares TF-IDF + Logistic Regression and TF-IDF + Multinomial Naive Bayes query-intent classifiers.

> The classifier is trained in this project. The multilingual sentence-embedding model and the Groq language model are pretrained services/models used for inference; this repository does not claim to train them.

## Problem and objectives

Students often have course notes in English and Urdu, while their questions may be written in Urdu script or Roman Urdu. Keyword search alone can miss paraphrases. This prototype aims to (1) recognize six study intents, (2) retrieve relevant passages from uploaded notes across languages, (3) provide document-grounded study responses with source details, and (4) make the classifier and retrieval comparisons reproducible.

## Architecture

```text
PDF/TXT upload -> text extraction + page metadata -> overlapping chunks
  -> multilingual sentence embeddings -> FAISS cosine search -> prompt with source labels
  -> Groq chat completion -> response and document/page citations

Question -> TF-IDF word n-grams -> Logistic Regression intent -> response format
```

## Project layout

```text
app.py                     Streamlit launch point
study_buddy/               UI, ingestion, classifier, retrieval and generation
training/                  classifier and retrieval experiment commands
data/classifier_queries.csv prepared intent dataset with per-row provenance
data/classifier_queries_original.csv preserved original 72 examples
data/dataset_provenance.csv per-example source, license, language, and label mapping
data/dataset_sources.csv public dataset inspection and inclusion decisions
data/DATASET_DOCUMENTATION.md generated size, class, and language summary
evaluation/                documented retrieval benchmark questions and corpus
tests/                     offline unit tests
artifacts/                 generated models, scores, plots and error cases (not committed)
```

## Setup

Requires Python 3.10 or newer. FAISS and PyTorch/Sentence Transformers can require platform-specific wheels; use a supported 64-bit Python environment.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your own Groq key in `.env` as `GROQ_API_KEY=...`. Keep `.env` private; it is ignored by Git. The model name can be changed with `GROQ_MODEL` if your account supports a different Groq model. The embedding model is downloaded on first indexing; an internet connection is needed at that time.

## Prepare, train, and evaluate the intent classifiers

```powershell
python -m training.prepare_dataset
python -m training.train_model
python -m training.evaluate_model
```

`prepare_dataset` preserves the initial 79 rows and adds a separate supplement of assistant-authored examples because the inspected public datasets did not contain enough matching user-task requests. The prepared set has 305 examples: 72 original manually authored rows, seven internet-collected Dolly prompts, and 226 clearly marked assistant-authored supplementary prompts. The supplementary CSV records each intent, language, and script and is not represented as Internet-collected or native-speaker-authored. It contains 154 English, 48 Roman Urdu, and 24 Urdu-script prompts; native-speaker review of the Urdu variants is still recommended. One original prompt that explicitly asks to explain differences was relabeled from concept explanation to comparison, with the old label retained in provenance.

The fixed-seed workflow deduplicates before a stratified, group-aware 80/20 train/test split. Known translated equivalents and close paraphrases stay in one partition. Both models share TF-IDF preprocessing and train on the same rows. Three-fold stratified group macro-F1 cross-validation on training data chooses the app's default model; held-out test scores are not used to choose it. Both models and the fitted vectorizer are saved in `artifacts/`. Run `evaluate_model` for Accuracy, macro Precision/Recall/F1, weighted F1, per-class reports, confusion matrices, and a majority baseline. The comparison report is `artifacts/model_comparison.md`.

Dataset caution: most of the expansion is assistant-authored and must not be described as collected data. Evaluation on this small project corpus does not estimate performance on real students. Known translated equivalents and close paraphrases are grouped so they cannot cross the train/test boundary. Source schemas, size, license, availability, inspected samples, and exclusion reasons are recorded in `data/dataset_sources.csv`; per-example provenance, script, and split groups are in `data/dataset_provenance.csv`.

## Retrieval evaluation

```powershell
python -m training.evaluate_retrieval
```

This compares character n-gram TF-IDF against multilingual embeddings with FAISS on six documented, hand-authored questions and four tiny sample passages. It reports Precision@3, Recall@3, and MRR. Embedding evaluation downloads the configured model if it is not cached. The benchmark is a smoke test; results should not be presented as evidence for broad course-material retrieval quality. Increase the corpus and use independently annotated relevant passage IDs for a meaningful evaluation. The retrieval script also labels all questions as a single `k=3` experiment; change the evaluation code and record the configuration before making a top-k ablation claim.

## Run the app

```powershell
streamlit run app.py
```

Train the classifier first. In the app, upload PDF/TXT notes, select **Index documents**, then ask in English, Urdu script, or Roman Urdu. The app uses the classifier's intent to format answers as explanations, definitions, summaries, MCQs, notes, or comparisons. It declines when no relevant material is retrieved or when the prompt indicates the notes do not contain the answer. It shows the actual uploaded filename and PDF page number when available.

Only text-based PDFs are extracted. Image-only scanned PDFs need OCR preprocessing and are reported as unsupported. Uploads live in the current app session and are not written to the repository. If no API key is configured, the UI reports how to configure it.

## Tests

```powershell
pytest
```

The automated tests avoid paid API calls and model downloads. They cover dataset provenance/deduplication and split logic, TXT/PDF extraction, chunk metadata and boundaries, TF-IDF retrieval, prompt source labeling, and invalid input handling.

## Limitations and honest reporting

- The small intent dataset needs more examples and external review; Urdu-script coverage is especially limited.
- Scanned PDFs are not OCR'd. Urdu text extraction depends on the PDF's embedded fonts and text layer.
- Semantic retrieval quality depends on the pretrained embedding model and notes. FAISS `IndexFlatIP` gives exact search, but the app's similarity cutoff is a configurable heuristic, not a calibrated confidence score.
- The language model is an external pretrained service. Its output can still be wrong; verify important answers against cited notes.
- `evaluation/retrieval_cases.json` is a miniature development benchmark, not an independently sampled academic test set.
- No performance result is asserted in this README. Run the commands and report the generated metrics with their dataset sizes and limitations.

## GitHub preparation

The `.gitignore` excludes secrets, environments, uploaded data, and generated artifacts. Commit source, benchmark definitions, and dataset documentation. Do not commit `.env`, private course PDFs, API keys, or downloaded model caches. Keep the generated metrics locally or commit reviewed, reproducible artifacts only if appropriate for your course submission.

