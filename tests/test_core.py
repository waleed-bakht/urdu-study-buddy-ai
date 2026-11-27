from pathlib import Path
import pytest
from study_buddy.chatbot import build_prompt, detect_response_language
from study_buddy.chatbot import generate_answer
from study_buddy.classifier import classify_query
from study_buddy.documents import Chunk, chunk_pages, extract_document
from study_buddy.retrieval import FaissRetriever, TfidfRetriever
from training.data_utils import load_clean_dataset, stratified_split
from training.prepare_dataset import canonical_label, drop_near_duplicates


def test_chunking_preserves_source_and_page():
    result = chunk_pages([Chunk("word " * 300, "lecture.pdf", 2)], size=100, overlap=20)
    assert len(result) > 1
    assert all(part.source == "lecture.pdf" and part.page == 2 for part in result)
    assert all(len(part.text) <= 100 for part in result)


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_pages([Chunk("some text", "notes.txt")], size=10, overlap=10)


def test_txt_extraction(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Study notes", encoding="utf-8")
    assert extract_document(path)[0].text == "Study notes"


def test_pdf_extraction_preserves_page_number(tmp_path):
    import pymupdf
    path = tmp_path / "lecture.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Binary search divides a sorted range")
    document.save(path)
    document.close()
    extracted = extract_document(path)
    assert extracted[0].page == 1
    assert "Binary search" in extracted[0].text


def test_uploaded_pdf_bytes_preserve_source_and_page():
    import pymupdf
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Uploaded PDF content")
    pdf_bytes = document.tobytes()
    document.close()

    extracted = extract_document(pdf_bytes, source="lecture.pdf")

    assert extracted[0].source == "lecture.pdf"
    assert extracted[0].page == 1
    assert "Uploaded PDF content" in extracted[0].text


def test_corrupted_uploaded_pdf_has_clear_error():
    with pytest.raises(ValueError, match="invalid or corrupted"):
        extract_document(b"not a valid PDF", source="broken.pdf")


def test_unsupported_document_type(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_text("x")
    with pytest.raises(ValueError):
        extract_document(path)


def test_tfidf_retrieval_returns_relevant_text():
    retriever = TfidfRetriever([Chunk("Binary search halves sorted data", "algo"),
                               Chunk("Database keys connect tables", "db")])
    assert retriever.search("sorted binary search", 1)[0]["source"] == "algo"


def test_prompt_contains_provided_source_and_does_not_invent_one():
    _, messages, sources = build_prompt("Explain this", [{"text": "A test concept", "source": "notes.txt", "page": 3}], "concept_explanation")
    assert "Source 1: notes.txt, page 3" in messages[1]["content"]
    assert sources == [{"number": 1, "source": "notes.txt", "page": 3}]


@pytest.mark.parametrize(("question", "language", "required_instruction"), [
    ("What is an algorithm?", "english", "answer in English using the Latin alphabet"),
    ("algorithm kia hota hai?", "roman_urdu", "Roman Urdu using Latin/English characters only"),
    ("الگورتھم کیا ہوتا ہے؟", "urdu_script", "Urdu using Urdu script"),
])
def test_question_language_and_script_are_preserved(question, language, required_instruction):
    assert detect_response_language(question) == language
    _, messages, _ = build_prompt(
        question,
        [{"text": "An algorithm is a sequence of steps to solve a problem.", "source": "notes.txt"}],
        "definition",
    )
    system_prompt = messages[0]["content"]
    assert required_instruction in system_prompt
    assert "takes priority over the source material's language" in system_prompt


def test_roman_urdu_prompt_forbids_hindi_and_devanagari():
    _, messages, _ = build_prompt(
        "algorithm kia hota hai?",
        [{"text": "An algorithm is a sequence of steps.", "source": "notes.txt"}],
        "definition",
    )
    assert "not Hindi" in messages[0]["content"]
    assert "Never write Devanagari" in messages[0]["content"]
    assert "Keep technical terms" in messages[0]["content"]


def test_classifier_predicts_with_pipeline():
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    model = make_pipeline(CountVectorizer(), LogisticRegression())
    model.fit(["make quiz questions", "define a term", "write a quiz"], ["mcq", "definition", "mcq"])
    assert classify_query("make quiz", model) == "mcq"


def test_missing_groq_key_is_explained(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        generate_answer("question", [{"text": "context", "source": "notes.txt"}], "definition")


def test_empty_retrieval_is_rejected():
    with pytest.raises(ValueError, match="No relevant material"):
        build_prompt("question", [], "definition")


def test_empty_document_has_no_chunks():
    assert chunk_pages([Chunk("  \n ", "empty.txt")]) == []


def test_response_generation_uses_groq_client(monkeypatch):
    from types import SimpleNamespace
    import study_buddy.chatbot as chatbot
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    class FakeClient:
        def __init__(self, api_key):
            assert api_key == "test-only"
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs:
                SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer [Source 1]"))])))
    monkeypatch.setattr(chatbot, "Groq", FakeClient)
    answer, sources = chatbot.generate_answer("Define it", [{"text": "A concept", "source": "notes.txt"}], "definition")
    assert answer == "Answer [Source 1]"
    assert sources[0]["source"] == "notes.txt"


def test_faiss_vector_indexing_with_stub_encoder():
    class FakeFaiss:
        class IndexFlatIP:
            def __init__(self, dimensions):
                self.vectors = []
                self.ntotal = 0
            def add(self, vectors):
                self.vectors.extend(vectors)
                self.ntotal = len(self.vectors)
            def search(self, vector, k):
                import numpy as np
                values = np.array([float(vector[0] @ candidate) for candidate in self.vectors])
                order = np.argsort(values)[::-1][:k]
                return values[order].reshape(1, -1), order.reshape(1, -1)
    class FakeEncoder:
        def encode(self, texts, **kwargs):
            import numpy as np
            return np.array([[1., 0.] if "binary" in t.lower() else [0., 1.] for t in texts])
    retriever = FaissRetriever.__new__(FaissRetriever)
    retriever.faiss = FakeFaiss
    retriever.encoder = FakeEncoder()
    retriever.chunks = []
    retriever.index = None
    retriever.add([Chunk("binary search", "algo"), Chunk("database keys", "db")])
    assert retriever.search("binary question", 1)[0]["source"] == "algo"


def test_dataset_has_provenance_and_expected_intent_counts():
    frame, near_duplicates_removed = load_clean_dataset()
    assert len(frame) == 305
    assert near_duplicates_removed == 0
    assert frame.provenance.value_counts().to_dict() == {
        "original_manual": 72, "internet_human_authored": 7,
        "assistant_authored_supplement": 226,
    }
    assert frame.label.value_counts().to_dict() == {
        "definition": 50, "concept_explanation": 50, "summary": 50,
        "mcq": 50, "notes": 50, "comparison": 55,
    }
    assert {"English", "Roman Urdu", "Urdu script"}.issubset(set(frame.language))
    assert frame.language.value_counts().to_dict() == {
        "English": 201, "Roman Urdu": 68, "Urdu script": 36,
    }
    assert frame.script.value_counts().to_dict() == {"Latin": 269, "Urdu": 36}
    corrected = frame.loc[frame.example_id.eq("manual-006")].iloc[0]
    assert corrected.label == "comparison"
    assert corrected.source_original_label == "concept_explanation"
    assert frame.collection_method.notna().all()
    public_rows = frame.loc[frame.provenance.eq("internet_human_authored")]
    assert public_rows.source_preview_identifier.fillna("").str.len().gt(0).all()
    supplement_rows = frame.loc[frame.provenance.eq("assistant_authored_supplement")]
    assert supplement_rows.collection_method.str.contains(
        "not collected from an Internet source", case=False
    ).all()


def test_near_duplicate_cleanup_and_stratified_holdout():
    import pandas as pd
    frame = pd.DataFrame({
        "text": ["Define an algorithm", "Define an algorithm!", "Compare arrays", "Compare lists"],
        "label": ["definition", "definition", "comparison", "comparison"],
    })
    cleaned, removed = drop_near_duplicates(frame)
    assert removed == 1
    full, _ = load_clean_dataset()
    train, test = stratified_split(full)
    assert len(train) == 244 and len(test) == 61
    assert set(test.label) == set(full.label)
    assert set(train.split_group).isdisjoint(set(test.split_group))


def test_default_model_loader_predicts_only_canonical_intents():
    from study_buddy.classifier import load_classifier
    from training.data_utils import LABELS
    model = load_classifier()
    assert set(model.classes_) == set(LABELS)
    for question in ["Explain binary search", "algorithm kia hota hai?", "الگورتھم کیا ہوتا ہے؟"]:
        assert classify_query(question, model) in LABELS


def test_legacy_labels_normalize_to_canonical_intents():
    assert canonical_label("summarization") == "summary"
    assert canonical_label("mcq_generation") == "mcq"
    assert canonical_label("short_notes") == "notes"
    assert canonical_label("concept_explanation") == "concept_explanation"


def test_chatbot_and_training_use_same_six_canonical_labels():
    from study_buddy.chatbot import MODES
    from training.data_utils import LABELS
    assert set(MODES) == set(LABELS) == {
        "concept_explanation", "definition", "summary", "mcq", "notes", "comparison"
    }

