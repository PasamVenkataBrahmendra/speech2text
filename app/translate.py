"""Translation layer: any spoken language -> any target language (Groq LLM first, Google as fallback).

Speech recognition (faster-whisper) handles ~99 languages. For the *output* script we use
deep-translator (free, no API key). Swap `translate_text` for Argos/NLLB/Gemini to go fully offline.
"""
import os

import requests
from deep_translator import GoogleTranslator

LANGS = {
    "en": "English", "hi": "Hindi (हिन्दी)", "te": "Telugu (తెలుగు)", "ta": "Tamil (தமிழ்)",
    "kn": "Kannada (ಕನ್ನಡ)", "ml": "Malayalam (മലയാളം)", "mr": "Marathi (मराठी)", "bn": "Bengali (বাংলা)",
    "gu": "Gujarati (ગુજરાતી)", "pa": "Punjabi (ਪੰਜਾਬੀ)", "ur": "Urdu (اردو)", "ne": "Nepali (नेपाली)",
    "es": "Spanish (Español)", "fr": "French (Français)", "de": "German (Deutsch)", "it": "Italian (Italiano)",
    "pt": "Portuguese (Português)", "ru": "Russian (Русский)", "uk": "Ukrainian (Українська)", "pl": "Polish (Polski)",
    "nl": "Dutch (Nederlands)", "sv": "Swedish (Svenska)", "tr": "Turkish (Türkçe)", "el": "Greek (Ελληνικά)",
    "ar": "Arabic (العربية)", "fa": "Persian (فارسی)", "he": "Hebrew (עברית)", "zh": "Chinese (中文)",
    "ja": "Japanese (日本語)", "ko": "Korean (한국어)", "th": "Thai (ไทย)", "vi": "Vietnamese (Tiếng Việt)",
    "id": "Indonesian", "ms": "Malay", "sw": "Swahili", "af": "Afrikaans", "ro": "Romanian", "cs": "Czech",
    "hu": "Hungarian", "fi": "Finnish", "da": "Danish", "no": "Norwegian",
}
_FIX = {"zh": "zh-CN", "he": "iw"}   # whisper code -> google code
LAST_ERROR = ""
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = [
    m for m in (
        os.getenv("GROQ_TRANSLATE_MODEL"),
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b"
    ) if m
]


def _groq_translate(text: str, target: str) -> str | None:
    """LLM translation via the free Groq key. Handles Hinglish (Roman-script Hindi + English) well."""
    global LAST_ERROR
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    lang = LANGS.get(target, target).split(" (")[0]
    system = (f"You are a precise translator. Translate the user's text into {lang}. The text may mix Hindi and "
              f"English (Hinglish, possibly written in Roman script) or be in any language: translate the full "
              f"meaning faithfully and naturally. Output ONLY the translation, written in {lang}'s native script, "
              f"with no notes, quotes or explanations.")
    for model in GROQ_MODELS:
        try:
            r = requests.post(GROQ_CHAT_URL, headers={"Authorization": f"Bearer {key}"}, timeout=40, json={
                "model": model, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]})
            if r.status_code == 200:
                out = r.json()["choices"][0]["message"]["content"].strip()
                if out:
                    return out
            LAST_ERROR = f"groq {model}: HTTP {r.status_code} {r.text[:120]}"
        except Exception as e:
            LAST_ERROR = f"groq {model}: {str(e)[:120]}"
    return None


def _google_translate(text: str, target: str) -> str | None:
    global LAST_ERROR
    tgt = _FIX.get(target, target)
    try:
        tr = GoogleTranslator(source="auto", target=tgt)
        # service limit is ~5000 chars per call: chunk on word boundaries
        chunks, cur = [], ""
        for part in text.replace("\n", " \n ").split(" "):
            if len(cur) + len(part) > 4000:
                chunks.append(cur); cur = ""
            cur += part + " "
        if cur.strip():
            chunks.append(cur)
        return " ".join((tr.translate(c.strip()) or "") for c in chunks).strip() or None
    except Exception as e:
        LAST_ERROR = f"google: {str(e)[:150]}"
        return None


def translate_text(text: str, target: str) -> str | None:
    """Returns translated text, or None on failure (reason in LAST_ERROR)."""
    global LAST_ERROR
    text = (text or "").strip()
    if not text:
        return ""
    LAST_ERROR = ""
    out = _groq_translate(text, target)
    if out is None:
        out = _google_translate(text, target)
    return out
