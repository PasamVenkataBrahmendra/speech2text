"""Speech-to-text engines (Whisper family), selectable by env var.

STT_ENGINE=groq   -> Groq's hosted open-source Whisper large-v3-turbo (free API key, tiny RAM footprint,
                     great for free hosts such as Render).  Needs GROQ_API_KEY.
STT_ENGINE=local  -> self-hosted faster-whisper on CPU (needs ~1 GB+ RAM; `pip install -r requirements-local.txt`).
Default: groq if GROQ_API_KEY is set, else local.

Hinglish trick: when script == "roman" the decoder is biased with a Roman-script Hinglish prompt so Hindi
words come out as "kya haal hai" instead of Devanagari.
"""
import io
import os
import threading
import time
import wave

import numpy as np
import requests

SAMPLE_RATE = 16000
ENGINE = (os.getenv("STT_ENGINE") or ("groq" if os.getenv("GROQ_API_KEY") else "local")).lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "whisper-large-v3-turbo")
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MODEL_SIZE = GROQ_MODEL if ENGINE == "groq" else os.getenv("WHISPER_MODEL", "small")
COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

HINGLISH_PROMPT = (
    "Haan bhai, main kal office gaya tha aur meeting bahut achhi rahi. "
    "Let's discuss the project timeline, kya lagta hai?"
)

# Whisper's API returns full language names; map them to ISO codes
_NAME2CODE = {
    "english": "en", "hindi": "hi", "telugu": "te", "tamil": "ta", "kannada": "kn", "malayalam": "ml",
    "marathi": "mr", "bengali": "bn", "gujarati": "gu", "punjabi": "pa", "urdu": "ur", "nepali": "ne",
    "spanish": "es", "french": "fr", "german": "de", "italian": "it", "portuguese": "pt", "russian": "ru",
    "ukrainian": "uk", "polish": "pl", "dutch": "nl", "swedish": "sv", "turkish": "tr", "greek": "el",
    "arabic": "ar", "persian": "fa", "hebrew": "he", "chinese": "zh", "japanese": "ja", "korean": "ko",
    "thai": "th", "vietnamese": "vi", "indonesian": "id", "malay": "ms", "swahili": "sw", "afrikaans": "af",
    "romanian": "ro", "czech": "cs", "hungarian": "hu", "finnish": "fi", "danish": "da", "norwegian": "no",
}

STATE = {"status": "idle", "error": "", "engine": ENGINE}   # idle | loading | ready | error
_model = None
_lock = threading.Lock()


def get_model():
    """Local engine: load faster-whisper once. Groq engine: nothing to load."""
    global _model
    with _lock:
        if ENGINE == "groq":
            if not os.getenv("GROQ_API_KEY"):
                STATE.update(status="error", error="GROQ_API_KEY is not set")
                raise RuntimeError("GROQ_API_KEY is not set")
            STATE.update(status="ready", error="")
            return None
        if _model is None:
            STATE.update(status="loading", error="")
            try:
                from faster_whisper import WhisperModel   # heavy import only for the local engine
                _model = WhisperModel(MODEL_SIZE, device="cpu", compute_type=COMPUTE,
                                      cpu_threads=int(os.getenv("CPU_THREADS", "2")))
                STATE["status"] = "ready"
            except Exception as e:
                STATE.update(status="error", error=str(e)[:300])
                raise
    return _model


def _wav_bytes(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _groq_transcribe(audio, language, prompt):
    data = {"model": GROQ_MODEL, "response_format": "verbose_json", "temperature": "0"}
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    wav = _wav_bytes(audio)
    for attempt in range(2):
        r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                          files={"file": ("speech.wav", wav, "audio/wav")}, data=data, timeout=40)
        if r.status_code == 429 and attempt == 0:      # free-tier rate limit: wait briefly and retry once
            time.sleep(min(float(r.headers.get("retry-after", 3)), 6))
            continue
        break
    if r.status_code == 429:
        raise RuntimeError("Groq free-tier rate limit reached - pause a few seconds")
    if r.status_code == 401:
        raise RuntimeError("Invalid GROQ_API_KEY")
    r.raise_for_status()
    j = r.json()
    segs = j.get("segments") or []
    if segs and all(s.get("no_speech_prob", 0) > 0.6 for s in segs):   # silence / noise -> drop
        return "", language or ""
    lang = (j.get("language") or language or "").lower()
    return (j.get("text") or "").strip(), _NAME2CODE.get(lang, lang if len(lang) == 2 else lang[:2])


def transcribe(audio: np.ndarray, language: str | None, script: str, final: bool):
    """audio: float32 mono 16 kHz. Returns (text, detected_language_code)."""
    if audio.size < SAMPLE_RATE * 0.3:
        return "", language or ""
    prompt = HINGLISH_PROMPT if (script == "roman" and language in (None, "hi", "en")) else None
    if ENGINE == "groq":
        return _groq_transcribe(audio, language, prompt)

    model = get_model()
    segments, info = model.transcribe(
        audio, language=language, task="transcribe",
        beam_size=5 if final else 1, vad_filter=True, vad_parameters={"min_silence_duration_ms": 400},
        initial_prompt=prompt, condition_on_previous_text=False, temperature=0.0,
    )
    return " ".join(s.text.strip() for s in segments).strip(), info.language
