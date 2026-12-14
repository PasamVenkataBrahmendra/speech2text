# Bol — Hinglish Real-time Speech-to-Text

Speak Hindi, English, or a mix — see words appear live, then browse / edit / delete your history.

**Live demo:** <your-deployed-url>

## Stack
- **STT:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (open-source Whisper, self-hosted on CPU, int8)
- **Backend:** FastAPI + WebSockets, SQLAlchemy
- **DB:** PostgreSQL (SQLite fallback for zero-config local dev)
- **Frontend:** Vanilla JS, AudioWorklet mic capture (no build step)

## What makes it different
- **Any language in, any language out:** auto-detects 99 spoken languages (Whisper), then writes the script in any of 40+ target languages — live while speaking, or later with one click from history. Original text is always kept alongside.
- **True streaming:** browser → AudioWorklet → 16 kHz PCM16 → WebSocket. Fast greedy *partial* results every ~1.2 s, then an accurate beam-search *final* when you pause.
- **Hinglish script control:** Roman ("kal meeting hai, let's discuss") or Devanagari — switchable per session via decoder biasing.
- **Per-sentence language tags** (hi / en) stored with each segment; code-switching detected automatically.
- **Energy VAD + Silero VAD** to skip silence and cut hallucinations.
- **Full CRUD dashboard:** search, star, inline edit, export .txt, usage stats.
- Stale-partial protection, 20 s max segment, graceful flush on disconnect.

## Run locally
```bash
docker compose up --build        # http://localhost:7860
# or without Docker (SQLite):
pip install -r requirements.txt && uvicorn app.main:app --reload
```
Mic access needs `localhost` or HTTPS.

## Config
| Env | Default | Notes |
|---|---|---|
| `DATABASE_URL` | sqlite | `postgresql://user:pass@host/db` |
| `WHISPER_MODEL` | small | `base` (fast) · `small` · `medium` / `large-v3` (accurate, needs more RAM) |

## API
`GET/POST /api/transcriptions` · `GET/PUT/DELETE /api/transcriptions/{id}` · `GET .../export` · `GET /api/stats` · `WS /ws/transcribe`

## Roadmap
GPU deployment, speaker diarization, Gemini Live as pluggable engine, auth.

## Troubleshooting
| Symptom | Fix |
|---|---|
| Status stuck on "Loading speech model…" | First run downloads the model (~150 MB base / ~460 MB small). Wait, or set `WHISPER_MODEL=base`. Needs internet once. |
| "WebSocket failed" | `pip install "uvicorn[standard]"` (needs the `websockets` package), then restart. |
| "Mic permission denied" | Click the 🔒 in the address bar → allow Microphone. Use `http://localhost:8000`, not an IP address. |
| Nothing transcribed | Speak for >1 s, then pause ~1 s; check the waveform moves (mic input selected in OS). |

## Free deployment (Render + Groq + Neon — no credit card)
Speech recognition: Groq's hosted **open-source Whisper large-v3-turbo** (free API key). Hosting: Render free web service.
Database: Neon free Postgres.
1. Get a free key at console.groq.com -> API Keys.
2. Create a free Postgres at neon.tech and copy the connection string.
3. Render -> New -> Web Service -> connect this GitHub repo. Runtime **Python 3**, plan **Free**,
   build `pip install -r requirements.txt`, start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
4. Environment variables: `GROQ_API_KEY`, `DATABASE_URL`, `STT_ENGINE=groq`, `PYTHON_VERSION=3.11.9`.
5. Open the `onrender.com` URL (free instances sleep after 15 min idle; first load takes ~1 min).
6. Verify: `python scripts/smoke_test.py https://<your-service>.onrender.com`

### Self-hosted mode (no external ASR)
`pip install -r requirements-local.txt` and set `STT_ENGINE=local` (faster-whisper on CPU; Docker image included).
