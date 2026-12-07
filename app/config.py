"""
config.py - All settings for MediVoice in ONE place.

You can change any value here, or set an environment variable with the
same name (for example:  set OLLAMA_MODEL=qwen3:4b  on Windows).
"""
import os
from pathlib import Path

# ---------- Folders ----------
BASE_DIR = Path(__file__).resolve().parent.parent      # the project folder


def _load_env_file(path: Path) -> None:
    """Read KEY=value lines from the .env file into the environment.
    Values already set in the terminal win. (No extra package needed.)"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #", 1)[0].split("\t#", 1)[0]   # drop "  # comment" after a value
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# Put your secret API key in  medivoice/.env  (see .env.example). Never commit it.
_load_env_file(BASE_DIR / ".env")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"                      # Piper voice files go here
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "clinic.db"                       # SQLite database file

# ---------- The "brain" (LLM through Ollama) ----------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# qwen3:8b  -> good tool calling + many languages (needs ~8 GB RAM/VRAM)
# qwen3:4b  -> lighter, use this on a normal laptop
# qwen3:4b-instruct-2507 -> no "thinking" step, so much faster on a CPU
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))   # low = more reliable
MAX_TOOL_ROUNDS = 5           # safety limit: how many tool calls in one turn

# ---------- Cloud mode: Google Gemini (fast) ----------
# "gemini" -> brain + ears run on Gemini in the cloud (a few seconds per reply)
# "local"  -> brain on Ollama + ears on Whisper (100% offline, slow on a CPU)
# Default: gemini if an API key is set, otherwise local.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini" if GEMINI_API_KEY else "local").lower()
STT_PROVIDER = os.getenv("STT_PROVIDER", LLM_PROVIDER).lower()
# Even in Gemini mode, these languages are HEARD by the local fine-tuned Whisper models,
# because Gemini Flash Lite mishears spoken Sinhala/Tamil and rewrites it into formal text.
# Gemini still detects the language (in Auto-detect mode). Set to "" to use Gemini for all.
STT_LOCAL_LANGUAGES = [x.strip() for x in os.getenv("STT_LOCAL_LANGUAGES", "si,ta").split(",") if x.strip()]
# Keep a copy of every voice message in outputs/clips (to compare speech models later).
SAVE_VOICE_CLIPS = os.getenv("SAVE_VOICE_CLIPS", "true").lower() == "true"
# If Gemini fails (no internet, free quota used up), use the local models instead.
FALLBACK_TO_LOCAL = os.getenv("FALLBACK_TO_LOCAL", "true").lower() == "true"

# ---------- The "ears" (Speech-to-Text) ----------
# English + language detection: faster-whisper (fast Whisper on CPU/GPU)
WHISPER_EN_MODEL = os.getenv("WHISPER_EN_MODEL", "small")
# Sinhala: fine-tuned Whisper from the SinhaSpeech project (University of Moratuwa)
STT_SINHALA_MODEL = os.getenv("STT_SINHALA_MODEL", "SinhaSpeech/whisper-small-sinhala-run12-best")
# Tamil: fine-tuned Whisper small for Tamil
STT_TAMIL_MODEL = os.getenv("STT_TAMIL_MODEL", "vasista22/whisper-tamil-small")

# ---------- The "mouth" (Text-to-Speech) ----------
# English: Kokoro-82M (falls back to Meta MMS English if Kokoro is not installed)
KOKORO_VOICE = os.getenv("KOKORO_VOICE", "af_heart")
TTS_ENGLISH_FALLBACK = "facebook/mms-tts-eng"
# Sinhala: "Dilu" Piper voice (ONNX, runs fast on CPU)
PIPER_SINHALA_REPO = "chaturadilan/dilu-tts"
PIPER_SINHALA_FILE = "si_LK-dilu-medium.onnx"
# Tamil: Meta MMS Tamil (VITS)
TTS_TAMIL_MODEL = os.getenv("TTS_TAMIL_MODEL", "facebook/mms-tts-tam")

# Load all speech models when the server starts (slower start, faster first reply)
PRELOAD_MODELS = os.getenv("PRELOAD_MODELS", "false").lower() == "true"

# ---------- Languages ----------
LANGUAGES = {
    "en": "English",
    "si": "Sinhala",
    "ta": "Tamil",
}

# ---------- Clinic details (fictional) ----------
CLINIC_NAME = "MediVoice Demo Clinic"
EMERGENCY_NUMBER = "1990"     # Suwa Seriya ambulance service, Sri Lanka
