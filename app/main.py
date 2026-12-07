"""
main.py - The web server (FastAPI). It connects everything:

    Browser mic -> /api/voice -> STT (ears) -> Agent (brain + tools) -> TTS (mouth) -> Browser speaker

Run it with:
    uvicorn app.main:app --reload
Then open:
    http://localhost:8000            (voice agent)
    http://localhost:8000/dashboard  (live bookings for clinic staff)
"""
import base64
import re
import threading
import time
from collections import deque
from datetime import datetime

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.agent import ClinicAgent, check_brain
from app.config import BASE_DIR, LANGUAGES, PRELOAD_MODELS
from app.database import get_conn, init_db
from app.tools import _schedule_text
from app.stt import SpeechToText
from app.tts import TextToSpeech

app = FastAPI(title="MediVoice - Trilingual AI Clinic Receptionist")
STATIC_DIR = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

agent = ClinicAgent()
stt = SpeechToText()
tts = TextToSpeech()
model_lock = threading.Lock()          # one request uses the models at a time
events = deque(maxlen=50)              # recent turns, shown on the dashboard


@app.on_event("startup")
def startup():
    init_db()
    print("[DB] Ready.", check_brain())
    if PRELOAD_MODELS:
        print("[Models] Preloading speech models (first time may take a while)...")
        stt.preload()          # cloud mode: only the local Sinhala/Tamil ears
        tts.preload()
        print("[Models] All loaded.")


# ------------------------------------------------------------------ helpers
def detect_script(text: str) -> str:
    """For typed text: Sinhala letters are U+0D80-0DFF, Tamil letters U+0B80-0BFF."""
    if re.search(r"[඀-෿]", text):
        return "si"
    if re.search(r"[஀-௿]", text):
        return "ta"
    return "en"


def run_turn(session_id: str, user_text: str, lang: str, stt_info: dict | None = None) -> dict:
    """Brain + mouth. Shared by voice and text endpoints."""
    result = agent.respond(session_id, user_text, lang)
    speech = tts.synthesize(result["reply"], lang)
    timings = {
        "stt_ms": (stt_info or {}).get("stt_ms", 0),
        "llm_ms": result["llm_ms"],
        "tts_ms": speech["tts_ms"],
    }
    timings["total_ms"] = sum(timings.values())

    events.appendleft({
        "time": datetime.now().strftime("%H:%M:%S"),
        "session": session_id[-6:],
        "language": lang,
        "user": user_text,
        "reply": result["reply"],
        "tools": [t["tool"] for t in result["tools"]],
        "total_ms": timings["total_ms"],
    })
    return {
        "user_text": user_text,
        "language": lang,
        "language_name": LANGUAGES[lang],
        "confidence": (stt_info or {}).get("confidence", 1.0),
        "reply": result["reply"],
        "tools": result["tools"],
        "audio_b64": base64.b64encode(speech["wav"]).decode(),
        "timings": timings,
        "brain": result["brain"],
        "ears": (stt_info or {}).get("ears"),
        # Shown in the UI when Gemini failed and the local models answered instead.
        "fallback": result.get("fallback_reason") or (stt_info or {}).get("fallback_reason"),
        # Shown in the UI when the reply had letters of another script and was cleaned.
        "script_fix": result.get("script_fix") or "",
    }


# ------------------------------------------------------------------ pages
@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(STATIC_DIR / "dashboard.html")


# ------------------------------------------------------------------ API
@app.post("/api/voice")
def voice_turn(audio: UploadFile = File(...), session_id: str = Form(...),
               language: str = Form("auto")):
    """One spoken turn: WAV in -> JSON (text + reply + reply audio) out."""
    wav_bytes = audio.file.read()
    with model_lock:
        heard = stt.transcribe(wav_bytes, language)
        if not heard["text"]:
            return {"error": "I could not hear anything. Please hold the button and speak again."}
        return run_turn(session_id, heard["text"], heard["language"], heard)


class TextIn(BaseModel):
    session_id: str
    text: str
    language: str = "auto"


@app.post("/api/text")
def text_turn(body: TextIn):
    """Typed turn - useful for testing without a microphone."""
    lang = detect_script(body.text) if body.language == "auto" else body.language
    t0 = time.perf_counter()
    with model_lock:
        out = run_turn(body.session_id, body.text.strip(), lang)
    out["timings"]["wall_ms"] = int((time.perf_counter() - t0) * 1000)
    return out


@app.post("/api/reset")
def reset(session_id: str = Form(...)):
    agent.reset(session_id)
    return {"ok": True}


@app.get("/api/bookings")
def bookings():
    conn = get_conn()
    rows = conn.execute(
        """SELECT b.*, d.name AS doctor, d.specialty FROM bookings b
           JOIN doctors d ON d.id = b.doctor_id ORDER BY b.created_at DESC"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/doctors")
def doctors():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM doctors ORDER BY id").fetchall()
    result = []
    for d in rows:
        # The next session that has not started yet, and how full it is
        nxt = conn.execute(
            """SELECT s.*, (SELECT COUNT(*) FROM bookings b
                            WHERE b.session_id=s.id AND b.status='confirmed') AS booked
               FROM sessions s
               WHERE s.doctor_id=? AND (s.date > date('now','localtime')
                     OR (s.date = date('now','localtime') AND s.start_time > time('now','localtime')))
               ORDER BY s.date LIMIT 1""", (d["id"],)).fetchone()
        result.append({**dict(d), "schedule": _schedule_text(d),
                       "next_session": dict(nxt) if nxt else None})
    conn.close()
    return result


@app.get("/api/events")
def recent_events():
    return list(events)


@app.get("/api/staff/data")
def staff_data():
    """Everything the staff dashboard needs, in one call: doctors, every session
    (past 7 days + the coming days) with how full it is, all bookings, and recent calls.
    The dashboard builds its patient list and statistics from this."""
    conn = get_conn()
    doctors_rows = conn.execute("SELECT * FROM doctors ORDER BY id").fetchall()
    sessions_rows = conn.execute(
        """SELECT s.*,
                  (SELECT COUNT(*) FROM bookings b WHERE b.session_id=s.id AND b.status='confirmed') AS booked,
                  (SELECT COUNT(*) FROM bookings b WHERE b.session_id=s.id AND b.status='cancelled') AS cancelled
           FROM sessions s
           WHERE s.date >= date('now','localtime','-7 day')
           ORDER BY s.date, s.start_time""").fetchall()
    booking_rows = conn.execute(
        """SELECT b.*, d.name AS doctor, d.specialty, d.fee_lkr,
                  s.start_time AS session_start, s.end_time AS session_end
           FROM bookings b
           JOIN doctors d ON d.id = b.doctor_id
           LEFT JOIN sessions s ON s.id = b.session_id
           ORDER BY b.created_at DESC""").fetchall()
    conn.close()
    return {
        "now": datetime.now().isoformat(timespec="seconds"),
        "doctors": [{**dict(d), "schedule": _schedule_text(d)} for d in doctors_rows],
        "sessions": [dict(s) for s in sessions_rows],
        "bookings": [dict(b) for b in booking_rows],
        "events": list(events),
    }


@app.post("/api/bookings/{booking_id}/cancel")
def staff_cancel(booking_id: str):
    """Staff cancels a booking from the dashboard (same rules as the voice agent)."""
    import json as _json

    from app.tools import cancel_appointment
    return _json.loads(cancel_appointment(booking_id))


@app.get("/api/health")
def health():
    return {"status": "ok", **check_brain()}
