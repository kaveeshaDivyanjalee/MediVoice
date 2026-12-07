# MediVoice — Trilingual AI Voice Receptionist for Clinics

**English · සිංහල (Sinhala) · தமிழ் (Tamil)**: a voice agent that finds doctors, checks
their sessions, and books or cancels channelling appointments, answering patients
**by voice in their own language**. Clinic staff follow every booking live on a
detailed dashboard.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-3.5_Flash--Lite-4285F4?logo=googlegemini&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen3_4B-000000?logo=ollama&logoColor=white)
![Whisper](https://img.shields.io/badge/Whisper-faster--whisper_·_CTranslate2-412991)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

> All doctors, patients and the clinic address are **fictional demo data**.
> The agent does **not** give medical advice; emergencies are directed to **1990** (Suwa Seriya).

<!--
  Screenshots: save them in a docs/ folder and remove this comment, e.g.
  ![Voice agent](docs/voice-agent.png)
  ![Staff dashboard](docs/dashboard.png)
-->

---

## ✨ Highlights

- 🗣️ **Speaks three languages**: English, Sinhala and Tamil. It detects the language automatically, and the language can change mid-call.
- 🧠 **A real AI agent with tool calling**: the LLM decides *what* to do; Python tools read and write the database.
- 🏥 **Sri Lankan channelling-centre workflow**: 2-hour doctor sessions with a patient limit, **queue numbers** and **estimated times**.
- ✅ **Confirmation enforced in code**: nothing is booked until the patient says "yes" to a read-back of the details.
- ⚡ **Hybrid cloud + local**: Gemini for speed, local fine-tuned models where they are more accurate, and an **automatic offline fallback** (Ollama) if the cloud fails.
- 🙂 **Animated receptionist avatar ("Medi")**: she blinks, looks around, nods, smiles, and moves her mouth in 6 shapes that follow her voice, all in the browser.
- 📊 **Detailed staff dashboard**: KPIs, session queues, bookings, patient histories, doctor schedules and a live call log, with CSV export and cancellation.
- 🧪 **Tested and measured**: tool tests, a script-guard test suite and an agent evaluation in 3 languages (**13/13 passing, ~1.8 s per brain turn**).

---

## 🏗️ Architecture

A **cascaded voice pipeline**: each stage is a separate model passing text to the
next, so any stage can be swapped. The best model is used for each language.

```mermaid
flowchart LR
    MIC["🎤 Browser mic<br/>hold-to-talk<br/>16 kHz WAV"] --> EARS
    subgraph EARS["👂 Ears · speech-to-text"]
        G1["Gemini: language ID<br/>+ English transcript"]
        SI["Sinhala Whisper<br/>(CTranslate2 int8)"]
        TA["Tamil Whisper<br/>(CTranslate2 int8)"]
    end
    EARS -->|text + language| BRAIN
    subgraph BRAIN["🧠 Brain · LLM agent"]
        G2["Gemini 3.5 Flash-Lite<br/>function calling"]
        OL["Ollama · Qwen3 4B<br/>(offline fallback)"]
    end
    BRAIN <-->|tool calls| TOOLS["🛠️ Tools + rules<br/>find_doctors · check_availability<br/>book · cancel · clinic_info"]
    TOOLS <--> DB[("SQLite<br/>doctors · sessions · bookings")]
    BRAIN -->|reply text| GUARD["🔤 Script guard"]
    GUARD --> MOUTH
    subgraph MOUTH["🔊 Mouth · text-to-speech"]
        EN["Kokoro-82M (EN)"]
        SIV["Piper 'Dilu' (SI)"]
        TAV["Meta MMS-TTS (TA)"]
    end
    MOUTH --> UI["🙂 Avatar lip-sync<br/>+ chat UI"]
    DB --> DASH["📊 Staff dashboard<br/>(live)"]
```

**One turn, step by step**
1. The browser records the voice, converts it to a 16 kHz mono WAV and sends it to FastAPI.
2. **Ears**: Gemini identifies the language. English is transcribed by Gemini; Sinhala and Tamil go to local fine-tuned Whisper models, which hear these languages more accurately.
3. **Brain**: the agent (Gemini, or Qwen3 via Ollama as a fallback) reads the conversation plus a *facts* memory of earlier tool results, and calls tools as needed.
4. **Tools** apply all business rules (valid date, session exists and isn't full, 10-digit phone, no duplicate booking…) against SQLite.
5. **Script guard**: if a Tamil or Sinhala reply contains letters from another script, it is rewritten once (or cleaned) before it is spoken.
6. **Mouth**: the reply is spoken by the voice for that language; the avatar's mouth follows the audio.

---

## 🧰 Technologies used

### Backend
| Area | Technology | Role in the project |
|---|---|---|
| Language | **Python 3.11** | Whole backend |
| Web framework | **FastAPI**, **Uvicorn**, **Pydantic**, python-multipart | REST API (`/api/voice`, `/api/text`, `/api/staff/data`, …), file uploads, static pages |
| Database | **SQLite** (`sqlite3`) | Doctors, 2-hour sessions, bookings with queue numbers |
| Config | `.env` file (custom loader, no extra package) | API key and provider settings, kept out of Git |

### AI: the brain (LLM agent)
| Technology | Role |
|---|---|
| **Google Gemini 3.5 Flash-Lite** via the **`google-genai` SDK** | Main brain: manual **function calling** (tools passed as Python functions), minimal thinking for low latency, retry on rate limits (429) |
| **Ollama** + **Qwen3 4B Instruct (2507, q4_K_M)** | Fully local, offline fallback brain with the same tools |
| **Tool calling / agent loop** | The LLM chooses tools; code executes them and returns JSON results; up to 5 tool rounds per turn |
| **Prompt engineering** | Per-language system prompt rebuilt every turn, booking steps, safety rules, spoken-style replies |

### AI: the ears (speech-to-text)
| Technology | Role |
|---|---|
| **Gemini** (audio input + JSON schema output) | Language identification (en/si/ta) and English transcription |
| **SinhaSpeech `whisper-small-sinhala`** (University of Moratuwa) | Sinhala speech recognition |
| **`vasista22/whisper-tamil-small`** | Tamil speech recognition |
| **faster-whisper** + **CTranslate2 (int8)** | Fine-tuned Hugging Face models converted to int8: **~35 s → ~8 s** (Sinhala) and **~99 s → ~7 s** (Tamil) on a laptop CPU |
| **Hugging Face Transformers** | Backup pipeline for the fine-tuned models |
| Whisper `small` (faster-whisper) | Fully local English ears in offline mode |

### AI: the mouth (text-to-speech)
| Language | Technology |
|---|---|
| English | **Kokoro-82M** (falls back to Meta MMS-TTS English) |
| Sinhala | **Piper** (ONNX) with the **"Dilu"** Sinhala voice |
| Tamil | **Meta MMS-TTS Tamil** (VITS, PyTorch) |

### Frontend
| Technology | Role |
|---|---|
| **HTML5, CSS3, vanilla JavaScript** | Patient page and staff dashboard, no build tools or frameworks |
| **Web Audio API** | Microphone capture, resampling to 16 kHz, WAV encoding in the browser, `AnalyserNode` for mic level and lip-sync |
| **SVG + requestAnimationFrame** | Animated avatar: random blinks, gaze, brows, nods, smiles, 6 mouth shapes chosen from loudness + spectral centroid |
| **Responsive CSS (Grid / Flexbox)** | Desktop and mobile layouts |
| **Google Fonts**: Plus Jakarta Sans, Noto Sans Sinhala, Noto Sans Tamil | Clear text in all three scripts |

### Supporting libraries and tools
`PyTorch` · `NumPy` · `soundfile` · `huggingface_hub` · `ctranslate2` · `Git` / `GitHub`

---

## 🧠 Engineering decisions (and why)

1. **Business rules live in code, not in the LLM.** The model can *ask* to book a full session; `book_appointment()` refuses. Every argument is validated.
2. **Two-step booking enforced in code.** The first `book_appointment` call only checks the details and returns them for read-back; the booking happens only when the *same* details come again in a later turn, after the patient says yes.
3. **"Facts" memory per call.** Tool results (doctor ids, available dates) are injected into the prompt, so the agent never guesses an id or reuses one doctor's times for another.
4. **Best model per language.** Gemini misheard spoken Sinhala, so Sinhala and Tamil use local fine-tuned Whisper models, made fast with int8 CTranslate2.
5. **Graceful degradation.** Gemini fails (offline, quota) → local Ollama model → a polite "busy" message in the caller's language. The app never crashes mid-call.
6. **Script guard.** Small models sometimes mix in letters from other Indian scripts (e.g. Hindi or Malayalam letters in a Tamil reply). The code detects them by Unicode range, asks Gemini to rewrite the reply once, and drops the bad words as a last resort.
7. **Sessions, not exact slots.** Like real Sri Lankan channelling centres: one 2-hour session per working day with a maximum number of patients. The estimated time = `start + (queue − 1) × (120 min ÷ max patients)`. A cancelled queue number is reused.
8. **Safety guardrails.** No diagnosis or medicine names; if a caller describes an emergency (chest pain, can't breathe…), the agent tells them to call 1990 immediately.
9. **Measured, not guessed.** Each reply shows the time for the ears, brain and voice; an evaluation script scores the agent in all three languages.
10. **Privacy-aware.** The API key lives in a git-ignored `.env`; tests use temporary databases so real bookings are never touched.

---

## 📊 Results

| Test | Result |
|---|---|
| Tool tests (`scripts/test_tools.py`), 15+ checks: booking, queue numbers, full sessions, duplicates, bad phone numbers, cancellation | ✅ all pass |
| Script guard tests (`scripts/test_script_guard.py`) | ✅ 10/10 |
| Agent evaluation (`scripts/eval_agent.py`): 13 conversations in EN/SI/TA, incl. full booking, doctor switch, time outside a session, medical advice refusal, emergency | ✅ **13/13**, average **~1.8 s** per brain turn |

**Typical timings on a laptop CPU (no GPU)**

| Stage | English | Sinhala | Tamil |
|---|---|---|---|
| Ears | ~3 s (Gemini) | ~7–13 s (local) | ~7–10 s (local) |
| Brain | ~1–3 s (Gemini) | ~1–3 s | ~1–3 s |
| Mouth | ~9–16 s (Kokoro) | **~1–3 s** (Piper) | ~9 s (MMS) |

---

## 📁 Project structure

```
medivoice/
├── app/
│   ├── config.py       ← all settings; loads .env
│   ├── database.py     ← SQLite tables, fictional doctors, 2-hour sessions
│   ├── tools.py        ← the 5 agent tools + all business rules
│   ├── agent.py        ← agent loop, facts memory, booking guard, script guard
│   ├── gemini.py       ← Gemini client, rate-limit retry, error messages
│   ├── stt.py          ← speech-to-text (Gemini + local fine-tuned Whisper)
│   ├── tts.py          ← text-to-speech for 3 languages
│   └── main.py         ← FastAPI server and API endpoints
├── static/
│   ├── index.html      ← patient voice page with the animated avatar
│   └── dashboard.html  ← staff dashboard
├── scripts/
│   ├── test_tools.py         ← database + tools tests (no AI)
│   ├── test_script_guard.py  ← mixed-script guard tests
│   ├── eval_agent.py         ← agent evaluation in 3 languages (--audio for ears)
│   ├── compare_ears.py       ← compare local vs Gemini ears on saved clips
│   ├── chat_cli.py           ← text chat with the agent in the terminal
│   ├── download_models.py    ← download the speech models once
│   └── test_speech.py        ← test the voices and speech recognition
├── .env.example        ← settings template (copy to .env)
├── requirements.txt
└── README.md
```

---

## 🚀 Getting started

### Requirements
- **Python 3.11**, **Git**, Chrome or Edge (for the microphone)
- **16 GB RAM** recommended; ~10 GB free disk for the models
- A free **Google Gemini API key** for the fast mode ([Google AI Studio](https://aistudio.google.com)); optional
- **Ollama** for the offline brain/fallback ([ollama.com](https://ollama.com/download)); optional if you use Gemini
- An NVIDIA GPU is optional; everything runs on CPU

### 1. Clone and install
```powershell
git clone https://github.com/kaveeshaDivyanjalee/MediVoice.git
cd MediVoice
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
(macOS/Linux: `python3.11 -m venv .venv && source .venv/bin/activate`)

### 2. Add your settings
Copy `.env.example` to `.env` and set your key:
```
GEMINI_API_KEY=your-key-here
LLM_PROVIDER=gemini
STT_PROVIDER=gemini
FALLBACK_TO_LOCAL=true
PRELOAD_MODELS=true
```
`.env` is git-ignored, so your key is never uploaded.

### 3. (Optional) Local fallback brain
```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama serve
```

### 4. Download the speech models (one time, ~2–3 GB)
```powershell
python -m scripts.download_models
```

### 5. Run
```powershell
python -m uvicorn app.main:app --port 8000
```
- **http://localhost:8000**: voice agent (hold the button or the **Space** bar and speak)
- **http://localhost:8000/dashboard**: staff dashboard

### 6. Test
```powershell
python -m scripts.test_tools
python -m scripts.test_script_guard
python -m scripts.eval_agent
```

### Settings (`.env`)
| Setting | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | Enables cloud mode |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model |
| `LLM_PROVIDER` | `gemini` if a key is set, else `local` | Brain: `gemini` or `local` (Ollama) |
| `STT_PROVIDER` | same as `LLM_PROVIDER` | Ears: `gemini` or `local` |
| `STT_LOCAL_LANGUAGES` | `si,ta` | Languages always heard by the local fine-tuned models |
| `FALLBACK_TO_LOCAL` | `true` | Use the local models automatically if Gemini fails |
| `OLLAMA_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` | Local LLM |
| `PRELOAD_MODELS` | `false` | Load the speech models at startup (slower start, faster first reply) |
| `SAVE_VOICE_CLIPS` | `true` | Save voice messages to `outputs/clips/` for testing |

To run **100% offline**, set `LLM_PROVIDER=local` and `STT_PROVIDER=local`.

---

## 🖥️ Features in detail

### Patient voice page
- Hold-to-talk (mouse, touch or Space bar), or type
- Language selector: Auto / English / සිංහල / தமிழ்
- **Doctor cards** with the next available dates (click a date to ask for it)
- **Booking ticket**: queue number, estimated time, doctor, date, session and fee
- Animated avatar with listening / thinking / speaking states; talking over her stops her voice
- Optional "Technical details": timings per stage, tools used, models, fallback notes

### Staff dashboard
- **Overview**: today's appointments, upcoming bookings, patients, % of places filled, expected fees, cancellations, reply time; today's sessions; bookings-per-day chart; load per doctor
- **Sessions & queue**: pick a day → each session's booked/free places → click for **every queue place with its estimated time and patient**
- **Bookings**: search and filters (doctor, status, language, date), **CSV export**, cancel
- **Patients**: grouped by phone number, with languages, next/last visit and full history
- **Doctors**: specialty in 3 languages, weekly schedule, session time, capacity, fee, 14-day load
- **Live calls**: what callers said, the agent's replies, tools used and timings
- Updates automatically every 3 seconds

---

## ⚠️ Honest limitations

- **Push-to-talk**, not continuous streaming.
- **Voice speed**: the English (Kokoro) and Tamil (MMS) voices take ~9–16 s on a CPU; Sinhala (Piper) takes 1–3 s.
- **Long Sinhala speech** can make Whisper repeat words; short sentences work best.
- **Code-mixed speech (Singlish/Tanglish)** is only partly supported.
- **Free Gemini tier**: per-minute and per-day limits; audio and text are sent to Google and may be used to improve its products, which is fine for fictional demo data but not for real patients.
- **No staff login** on the dashboard; this is a local demo.
- **Model licences**: MMS-TTS is **CC-BY-NC 4.0** (non-commercial). Check every model licence before commercial use.

## 🛣️ Roadmap

- [ ] Faster voices: Piper English voice; faster Tamil TTS
- [ ] Anti-repetition settings for Sinhala speech recognition
- [ ] Sentence-by-sentence audio streaming
- [ ] Real-time streaming with VAD and barge-in (e.g. Pipecat)
- [ ] Phone calls (SIP / Twilio) and SMS confirmations
- [ ] Staff login and roles for the dashboard

---

## 🙏 Credits

- **SinhaSpeech** project (University of Moratuwa): Sinhala Whisper model
- **Vasista Sai Lodagala**: Tamil Whisper model
- **Chathura Dilan**: "Dilu" Sinhala Piper voice
- **Meta AI**: MMS-TTS · **OpenAI**: Whisper · **SYSTRAN**: faster-whisper · **OpenNMT**: CTranslate2
- **hexgrad**: Kokoro-82M · **Rhasspy**: Piper · **Alibaba Qwen team**: Qwen3 · **Ollama**
- **Google**: Gemini API
