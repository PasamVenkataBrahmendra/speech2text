"""Translation layer: any spoken language -> any target language.

Speech recognition (faster-whisper) handles ~99 languages. For the *output* script we use
deep-translator (free, no API key). Swap `translate_text` for Argos/NLLB/Gemini to go fully offline.
"""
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


def translate_text(text: str, target: str) -> str | None:
    """Returns translated text, or None on failure."""
    text = (text or "").strip()
    if not text:
        return ""
    tgt = _FIX.get(target, target)
    try:
        tr = GoogleTranslator(source="auto", target=tgt)
        # service limit is ~5000 chars per call: chunk on sentence boundaries
        chunks, cur = [], ""
        for part in text.replace("\n", " \n ").split(" "):
            if len(cur) + len(part) > 4000:
                chunks.append(cur); cur = ""
            cur += part + " "
        if cur.strip():
            chunks.append(cur)
        return " ".join((tr.translate(c.strip()) or "") for c in chunks).strip()
    except Exception:
        return None
