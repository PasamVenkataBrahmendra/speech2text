import asyncio
import json
from collections import Counter
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from . import stt
from . import translate as _tr
from .translate import LANGS, translate_text
from .db import DB_KIND, Base, SessionLocal, engine, get_db
from .models import Transcription

Base.metadata.create_all(engine)


def _migrate():
    """Add new columns to an existing table (keeps old transcripts working)."""
    from sqlalchemy import inspect, text
    cols = {c["name"] for c in inspect(engine).get_columns("transcriptions")}
    with engine.begin() as c:
        if "translated_text" not in cols:
            c.execute(text("ALTER TABLE transcriptions ADD COLUMN translated_text TEXT DEFAULT ''"))
        if "target_lang" not in cols:
            c.execute(text("ALTER TABLE transcriptions ADD COLUMN target_lang VARCHAR(10) DEFAULT ''"))


_migrate()
app = FastAPI(title="Speech to Text - Hinglish Live Transcriber")

# Frontend may be hosted elsewhere (e.g. Netlify). Set CORS_ORIGINS="https://your-site.netlify.app" to lock down.
import os as _os
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _os.getenv("CORS_ORIGINS", "*").split(",")],
    allow_methods=["*"], allow_headers=["*"],
)

SR = stt.SAMPLE_RATE
SILENCE_RMS = 0.012          # energy threshold for the lightweight VAD
END_SILENCE_SEC = 0.9        # pause that closes a sentence
MAX_SEGMENT_SEC = 20         # force-finalize long monologues
PARTIAL_EVERY_SEC = 1.2


# ---------- schemas ----------
class TranscriptionIn(BaseModel):
    title: str = Field("Untitled", max_length=200)
    text: str = ""
    languages: str = ""
    script: str = "roman"


class TranscriptionUpdate(BaseModel):
    title: Optional[str] = Field(None, max_length=200)
    text: Optional[str] = None
    starred: Optional[bool] = None
    translated_text: Optional[str] = None


def to_dict(t: Transcription):
    return {
        "id": t.id, "title": t.title, "text": t.text, "languages": t.languages,
        "script": t.script, "segments": t.segments, "duration_sec": round(t.duration_sec, 1),
        "engine": t.engine, "starred": t.starred,
        "translated_text": t.translated_text or "", "target_lang": t.target_lang or "",
        "word_count": len(t.text.split()),
        "created_at": t.created_at.isoformat() + "Z", "updated_at": t.updated_at.isoformat() + "Z",
    }


# ---------- CRUD ----------
@app.get("/api/transcriptions")
def list_items(q: str = "", starred: bool = False, limit: int = Query(50, le=200),
               offset: int = 0, db: Session = Depends(get_db)):
    stmt = select(Transcription).order_by(Transcription.created_at.desc())
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Transcription.text.ilike(like), Transcription.title.ilike(like)))
    if starred:
        stmt = stmt.where(Transcription.starred.is_(True))
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(stmt.limit(limit).offset(offset)).all()
    return {"total": total, "items": [to_dict(r) for r in rows]}


@app.post("/api/transcriptions", status_code=201)
def create_item(body: TranscriptionIn, db: Session = Depends(get_db)):
    t = Transcription(**body.model_dump(), engine="manual")
    db.add(t); db.commit()
    return to_dict(t)


@app.get("/api/transcriptions/{tid}")
def read_item(tid: int, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Not found")
    return to_dict(t)


@app.put("/api/transcriptions/{tid}")
def update_item(tid: int, body: TranscriptionUpdate, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(t, k, v)
    t.updated_at = datetime.utcnow()
    db.commit()
    return to_dict(t)


@app.delete("/api/transcriptions/{tid}", status_code=204)
def delete_item(tid: int, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Not found")
    db.delete(t); db.commit()


@app.get("/api/transcriptions/{tid}/export", response_class=PlainTextResponse)
def export_item(tid: int, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Not found")
    return PlainTextResponse(f"{t.title}\n{t.created_at:%Y-%m-%d %H:%M}\n\n{t.text}\n" + (f"\n[{LANGS.get(t.target_lang, t.target_lang)}]\n{t.translated_text}\n" if t.translated_text else ""),
                             headers={"Content-Disposition": f'attachment; filename="transcript-{t.id}.txt"'})


@app.get("/api/languages")
def languages():
    return LANGS


@app.post("/api/transcriptions/{tid}/translate")
def translate_item(tid: int, to: str, db: Session = Depends(get_db)):
    """Generate the script of a saved transcript in any supported language."""
    if to not in LANGS:
        raise HTTPException(400, "Unsupported language")
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Not found")
    out = translate_text(t.text, to)
    if out is None:
        raise HTTPException(502, f"Translation failed: {_tr.LAST_ERROR or 'service unavailable'}")
    t.translated_text, t.target_lang, t.updated_at = out, to, datetime.utcnow()
    db.commit()
    return to_dict(t)


@app.get("/api/stats")
def stats(db: Session = Depends(get_db)):
    rows = db.scalars(select(Transcription)).all()
    langs = Counter(l for r in rows for l in r.languages.split(",") if l)
    return {"count": len(rows), "words": sum(len(r.text.split()) for r in rows),
            "minutes": round(sum(r.duration_sec for r in rows) / 60, 1), "languages": langs}


@app.get("/api/health")
def health():
    return {"ok": True, "model": stt.MODEL_SIZE, "db": DB_KIND, **stt.STATE}


@app.on_event("startup")
def preload_model():
    """Download/load the model in the background so the first mic press isn't stuck."""
    import threading

    def _load():
        try:
            stt.get_model()
        except Exception as e:
            print("MODEL LOAD FAILED:", e)

    threading.Thread(target=_load, daemon=True).start()


# ---------- real-time transcription over WebSocket ----------
@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    """Protocol:
    client -> text JSON {"type":"start","language":"auto|hi|en|...","script":"roman|native"}
    client -> binary frames: int16 little-endian PCM, mono, 16 kHz
    client -> text JSON {"type":"stop"}
    server -> {"type":"partial","text":..} | {"type":"final","text":..,"lang":..}
              | {"type":"saved","id":..}
    """
    await ws.accept()
    cfg = {"language": None, "script": "roman", "target": None}
    buf = np.zeros(0, dtype=np.float32)
    seg_id = 0
    silence = 0.0
    voiced = 0.0
    last_partial_len = 0
    marker_sent = False
    decode_lock = asyncio.Lock()
    finals: list[dict] = []
    total_samples = 0
    partial_task: Optional[asyncio.Task] = None

    async def run_partial(audio: np.ndarray, my_seg: int):
        try:
            async with decode_lock:
                text, _ = await asyncio.to_thread(stt.transcribe, audio, cfg["language"], cfg["script"], False)
        except Exception as e:
            print("partial decode error:", e)
            return
        if text and my_seg == seg_id:   # drop stale partials
            await ws.send_json({"type": "partial", "text": text})

    async def finalize():
        nonlocal buf, seg_id, silence, voiced, last_partial_len, marker_sent
        audio = buf
        buf = np.zeros(0, dtype=np.float32)
        seg_id += 1
        silence = voiced = 0.0
        last_partial_len = 0
        marker_sent = False
        if audio.size < SR * 0.4:
            return
        try:
            async with decode_lock:
                text, lang = await asyncio.to_thread(stt.transcribe, audio, cfg["language"], cfg["script"], True)
        except Exception as e:
            print("final decode error:", e)
            await ws.send_json({"type": "error", "message": f"Transcription error: {e}"[:300]})
            return
        if text:
            item = {"text": text, "lang": lang, "t": round(total_samples / SR, 1)}
            if cfg["target"] and cfg["target"] in LANGS and cfg["target"] != lang:
                tr = await asyncio.to_thread(translate_text, text, cfg["target"])
                if tr:
                    item["translated"] = tr
            finals.append(item)
            await ws.send_json({"type": "final", "text": text, "lang": lang,
                                "translated": item.get("translated", ""), "target": cfg["target"] or ""})

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                data = json.loads(msg["text"])
                if data["type"] == "start":
                    lang = data.get("language", "auto")
                    cfg["language"] = None if lang in ("auto", "", None) else lang
                    cfg["script"] = data.get("script", "roman")
                    cfg["target"] = data.get("target") or None
                    try:
                        await asyncio.to_thread(stt.get_model)  # waits if still loading
                    except Exception as e:
                        await ws.send_json({"type": "error", "message": f"Speech model failed to load: {e}"[:300]})
                        break
                    await ws.send_json({"type": "ready"})
                elif data["type"] == "stop":
                    break
                continue

            chunk = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
            total_samples += chunk.size
            dur = chunk.size / SR
            rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
            if rms > SILENCE_RMS:
                silence = 0.0
                voiced += dur
                buf = np.concatenate([buf, chunk])
            elif voiced > 0:
                silence += dur
                buf = np.concatenate([buf, chunk])   # keep trailing silence for natural decoding

            buf_sec = buf.size / SR
            if voiced > 0 and (silence >= END_SILENCE_SEC or buf_sec >= MAX_SEGMENT_SEC):
                if partial_task:
                    await partial_task
                await finalize()
            elif voiced > 0.5 and stt.ENGINE != "local" and not marker_sent:
                # hosted engine: no streaming partials (API rate limits) - just show a 'listening' marker
                marker_sent = True
                await ws.send_json({"type": "partial", "text": "…"})
            elif voiced > 0.5 and stt.ENGINE == "local" and (buf.size - last_partial_len) / SR >= PARTIAL_EVERY_SEC \
                    and (partial_task is None or partial_task.done()):
                last_partial_len = buf.size
                partial_task = asyncio.create_task(run_partial(buf[-int(12 * SR):].copy(), seg_id))

        # flush whatever is left, then persist
        if partial_task:
            await partial_task
        await finalize()
    except WebSocketDisconnect:
        pass
    finally:
        if finals:
            text = " ".join(f["text"] for f in finals)
            langs = ",".join(l for l, _ in Counter(f["lang"] for f in finals).most_common())
            with SessionLocal() as db:
                t = Transcription(
                    title=text[:50] + ("…" if len(text) > 50 else ""), text=text, languages=langs,
                    script=cfg["script"], segments=finals,
                    translated_text=" ".join(f.get("translated", "") for f in finals).strip(),
                    target_lang=cfg["target"] or "", duration_sec=total_samples / SR,
                    engine=("groq-" if stt.ENGINE == "groq" else "faster-whisper-") + stt.MODEL_SIZE,
                )
                db.add(t); db.commit()
                try:
                    await ws.send_json({"type": "saved", "id": t.id})
                    await ws.close()
                except Exception:
                    pass


app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
def index():
    return FileResponse("app/static/index.html")
