# Study Buddy intent dataset

Final size: **305 examples** (72 original manual; 7 public human-authored; 226 assistant-authored manual additions; 0 exact/near duplicates removed).

## Categories

| Intent | Examples |
|---|---:|
| comparison | 55 |
| concept_explanation | 50 |
| definition | 50 |
| mcq | 50 |
| notes | 50 |
| summary | 50 |

## Language/script distribution

| Language/script | Examples |
|---|---:|
| English | 201 |
| Roman Urdu | 68 |
| Urdu script | 36 |

## Script distribution

| Script | Examples |
|---|---:|
| Latin | 269 |
| Urdu | 36 |

## Source audit

`dataset_sources.csv` records exact fields, original labels, inspected examples, download availability, licenses, and inclusion decisions for each reviewed source.

| Dataset | Published size | Languages | License | Included rows | Decision / fit |
|---|---|---|---|---:|---|
| Study Buddy original query set | 72 | English; Roman Urdu; Urdu script | Project-authored | 72 | Included as received: Original 72 manually authored rows retained; final labels normalize old names to canonical IDs. |
| databricks/databricks-dolly-15k | ~15,000 (viewer shows train ? 15k; no exact count exposed) | English | CC BY-SA 3.0 | 7 | Partially included from public viewer rows: Only actual prompts that directly express a target intent were mapped; unrelated prompt types excluded. |
| PaDaS-Lab/nfqa-multilingual-dataset | 35,863 balanced; 63,647 high-quality full file | 49 languages including English, Urdu (Urdu script); no Roman Urdu identified | Apache-2.0 | 0 | Inspected and excluded: Labels classify question types (e.g., REASON/COMPARISON), not requests for Study Buddy actions; 46% of full source is AI-generated per card. We do not force-map them. |
| MBZUAI/UrduMMLU | 26,431 | Urdu script | CC BY 4.0 | 0 | Inspected and excluded: Exam MCQ stems ask for subject answers; they are not requests to generate MCQs. |
| haroon-ahmad/legal-uqa-formatted | 990 formatted (495 bilingual source rows per card); original LEGAL-UQA has 619 total / 495 train | English; Urdu script | MIT as stated by formatted dataset card; original source license not declared on its HF page | 0 | Inspected and excluded: Legal factual questions with contexts and answers, not study-task instructions. License of original source data remains unclear; do not redistribute based only on formatted card. |
| goenkalokesh/NCERT_MCQs | Row count not reported in card; one CSV file, 1.83 MB | English | CC BY-SA 4.0 per dataset card; HF metadata currently displays Apache-2.0 (license metadata conflict) | 0 | Inspected and excluded: Dataset contains passages and generated MCQs, not user requests to create MCQs; license mismatch must be resolved before reuse. |
| umar178/UrduMultiDomainClassification | 34,819 | Urdu script | CC0 1.0 | 0 | Inspected and excluded: Labels describe sentiment/domain/conversational intent, not six study-task intents. |
| hassanyra/roman_urdu | 20,229 | Roman Urdu | Unknown (HF metadata) | 0 | Inspected and excluded: Sentiment labels do not fit target intents; use conditions are not clear from the card. |
| masoodd/roman-urdu-retrieval-queries | 300 queries; 3,674 passages | English; Urdu script; three Roman Urdu forms | CC BY 4.0 for queries; CC BY-SA 4.0 for Wikipedia corpus | 0 | Inspected and excluded: Questions ask about facts in known passages, not Study Buddy task requests. Roman Urdu was AI-written and not native-speaker reviewed; translated variants are useful as a reminder to group equivalents when testing. |
| OpenAssistant/oasst1 | 161,443 messages in 35 languages (HF viewer train split: 84.4k) | 35 languages incl. English; no Urdu listed | Apache-2.0 | 0 | Inspected; not added: Human-authored assistant conversation prompts are broad and lack target-intent annotations. Adding rows would require substantial per-example manual extraction/review; downloading was blocked here. |
| Study Buddy assistant-authored manual supplement | 226 authored examples | English; Roman Urdu; Urdu script | No external license claimed; project supplementary draft | 226 | Included as clearly marked assistant-authored manual supplement: Added because relevant public sources did not provide enough matching task requests; not represented as Internet-collected or native-speaker-authored. |

## Provenance and preparation

`dataset_provenance.csv` has one row per retained example. The 72 original examples are preserved in `classifier_queries_original.csv`. The public Dolly prompts are copied from the dataset viewer with their original categories preserved; they are mapped only where the actual instruction directly asks for one of the six Study Buddy intents. The final CSV uses exactly `concept_explanation`, `definition`, `summary`, `mcq`, `notes`, and `comparison`; legacy raw labels remain in `source_original_label`. A separate `manual_supplement_examples.csv` contains assistant-authored prompts. They are explicitly marked as supplemental, not Internet-collected, and are not represented as native-speaker authored. No Urdu or Roman Urdu examples were added from public sources whose labels did not fit these intents. Manual row `manual-006` was corrected from concept explanation to comparison because it explicitly asks for differences; its original label is retained in provenance.

Near-duplicate check uses normalized text and a SequenceMatcher ratio threshold of 0.92. The first source occurrence is retained; a near-duplicate with a conflicting label stops preparation for manual review. Known translations and close paraphrases are manually assigned shared `split_group` values; the group-aware test split and cross-validation keep each group on only one side.
Known English/Roman Urdu/Urdu translations and close paraphrases share `split_group` IDs. The group-aware held-out split and training-only cross-validation keep each group together.

The Dolly examples were copied from public viewer previews; the full source file could not be downloaded in this environment because outbound downloads fail DNS resolution. Each included prompt records its viewer identifier in `public_intent_examples.csv`; this is a small reviewed sample, not an exhaustive extraction.
