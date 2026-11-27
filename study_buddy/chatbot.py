import os
import re
from groq import Groq


MODES = {
    "concept_explanation": "Explain the concept simply, using a short example when supported.",
    "definition": "Give a concise definition and clarify key terms.",
    "summary": "Summarize the provided material in a few clear points.",
    "mcq": "Create useful multiple-choice questions with four options and mark the correct answer.",
    "notes": "Create concise revision notes with clear bullet points.",
    "comparison": "Compare the items in a compact, accurate structure.",
}

ROMAN_URDU_MARKERS = re.compile(
    r"\b(?:kia|kya|kyun|kaise|kaisay|kesay|kese|hota|hoti|hotay|hai|hain|han|"
    r"mein|main|mai|ka|ki|ke|ko|se|nahi|nahin|batao|bataye|samjhao|samjhaen|"
    r"chahiye|karta|karti|karte|karna|karo|mujhe|aap|yeh|woh|aur|kuch)\b",
    re.IGNORECASE,
)


def detect_response_language(question: str) -> str:
    """Choose answer language and writing script from explicit script/phrase cues.

    Roman Urdu has no reliable universal language detector, so recognize Urdu
    script first, then use common Roman Urdu function words and verb forms.
    """
    if any("\u0600" <= character <= "\u06ff" or
           "\u0750" <= character <= "\u077f" or
           "\u08a0" <= character <= "\u08ff" or
           "\ufb50" <= character <= "\ufdff" or
           "\ufe70" <= character <= "\ufeff" for character in question):
        return "urdu_script"
    if ROMAN_URDU_MARKERS.search(question):
        return "roman_urdu"
    return "english"


def _response_language_instruction(question: str) -> str:
    language = detect_response_language(question)
    instructions = {
        "english": (
            "Write the answer in English using the Latin alphabet. Keep appropriate technical terms in English."
        ),
        "roman_urdu": (
            "Write the answer in Roman Urdu using Latin/English characters only. Use Urdu phrasing, not Hindi. "
            "Never write Devanagari or Urdu/Arabic script. Do not translate Roman Urdu into Hindi. "
            "Keep technical terms such as Algorithm, Data Structure, and Time Complexity in English."
        ),
        "urdu_script": (
            "Write the answer in Urdu using Urdu script. Never write Hindi or Devanagari. "
            "Keep standard technical terms such as Algorithm, Data Structure, and Time Complexity in English where appropriate."
        ),
    }
    return instructions[language]


def build_prompt(question: str, retrieved: list[dict], mode: str) -> tuple[str, list[dict], list[dict]]:
    if mode not in MODES:
        mode = "concept_explanation"
    if not retrieved:
        raise ValueError("No relevant material was retrieved")
    context_parts, sources = [], []
    for idx, item in enumerate(retrieved, start=1):
        location = f", page {item['page']}" if item.get("page") else ""
        context_parts.append(f"[Source {idx}: {item['source']}{location}]\n{item['text']}")
        sources.append({"number": idx, "source": item["source"], "page": item.get("page")})
    system = (
        "You are Study Buddy, a careful tutor. "
        f"{_response_language_instruction(question)} "
        "This language and script requirement takes priority over the source material's language and study mode. "
        "Use only the supplied study material for factual claims. If it does not contain the answer, say so plainly. "
        "Do not invent quotations, source names, or page numbers. Cite supported claims with [Source N]. " + MODES[mode]
    )
    context = "\n\n".join(context_parts)
    user = f"Study material:\n\n{context}\n\nQuestion: {question}"
    return system, [{"role": "system", "content": system}, {"role": "user", "content": user}], sources


def generate_answer(question: str, retrieved: list[dict], mode: str) -> tuple[str, list[dict]]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Groq API key is missing. Add GROQ_API_KEY to your local .env file.")
    _, messages, sources = build_prompt(question, retrieved, mode)
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages=messages, temperature=0.2,
    )
    return response.choices[0].message.content or "I could not produce an answer.", sources

