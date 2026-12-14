"""Post-deploy check:  python scripts/smoke_test.py https://YOUR-USER-YOUR-SPACE.hf.space
Verifies health, model, database, CRUD, translation endpoint and the WebSocket."""
import json, sys, time, urllib.request, urllib.error, asyncio

base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:7860").rstrip("/")
ok = True


def call(method, path, body=None):
    req = urllib.request.Request(base + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}")


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, extra)


print("Waiting for model to be ready (first request can take a minute if the Space was asleep)...")
h = {}
for _ in range(60):
    try:
        h = call("GET", "/api/health")[1]
        if h.get("status") in ("ready", "error"):
            break
    except Exception:
        pass
    time.sleep(5)
check("server up + model ready", h.get("status") == "ready", f"model={h.get('model')} status={h.get('status')} {h.get('error','')}")
check("database is Postgres (persistent)", h.get("db") == "postgres", f"db={h.get('db')}")

s, langs = call("GET", "/api/languages"); check("languages endpoint", s == 200 and len(langs) > 20, f"{len(langs)} languages")
s, t = call("POST", "/api/transcriptions", {"title": "smoke", "text": "kal meeting hai"}); check("create", s == 201)
tid = t["id"]
s, t = call("PUT", f"/api/transcriptions/{tid}", {"text": "kal meeting hai, ok?"}); check("update", t["text"].endswith("ok?"))
s, l = call("GET", "/api/transcriptions?q=meeting"); check("search", l["total"] >= 1)
try:
    s, t = call("POST", f"/api/transcriptions/{tid}/translate?to=te"); check("translate -> Telugu", bool(t["translated_text"]), t["translated_text"])
except Exception as e:
    check("translate -> Telugu", False, str(e))
s, _ = call("DELETE", f"/api/transcriptions/{tid}"); check("delete", s == 204)

try:
    import websockets
    async def ws_test():
        async with websockets.connect(base.replace("http", "ws", 1) + "/ws/transcribe", open_timeout=30) as w:
            await w.send(json.dumps({"type": "start", "language": "auto", "script": "roman"}))
            return json.loads(await asyncio.wait_for(w.recv(), 120))
    m = asyncio.run(ws_test()); check("websocket handshake", m.get("type") == "ready", str(m))
except ImportError:
    print("SKIP websocket (pip install websockets)")
except Exception as e:
    check("websocket handshake", False, str(e))

print("\nALL GOOD - safe to submit" if ok else "\nSOME CHECKS FAILED - see above")
sys.exit(0 if ok else 1)
