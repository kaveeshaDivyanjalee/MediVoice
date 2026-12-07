# MediVoice – Trilingual AI Voice Receptionist for Clinics

**English · සිංහල · தமிழ்** — a voice agent that books doctor appointments.
It runs **100% locally and for free**: no cloud API, no API key, no cost per call.

> All doctors, patients and the clinic address are **fictional demo data**.
> The agent does **not** give medical advice.

---

## Part 1 – What you are building (simple explanation)

A patient holds a button and speaks. The agent listens, understands, checks
the database, books the appointment, and **answers back in the same language**.
Clinic staff watch new bookings appear **live** on a dashboard.

```
🎤 Patient speaks (English / Sinhala / Tamil)
   │
   ▼
[1] EARS  – Speech-to-Text (STT)
      • Language detector (Whisper) decides: en / si / ta
      • Sends the audio to the best model for that language
   │  text
   ▼
[2] BRAIN – Local LLM in Ollama (Qwen3)
      • Understands the request
      • Calls TOOLS (Python functions) when it needs real data
   │        │
   │        ▼
   │   [3] HANDS – Tools + SQLite database
   │        find_doctors · check_availability · book_appointment
   │        cancel_appointment · get_clinic_info
   │  reply text
   ▼
[4] MOUTH – Text-to-Speech (TTS), one voice per language
   │
   ▼
🔊 Patient hears the answer      📊 Staff dashboard updates live
```

### Why separate parts? ("cascaded pipeline")
Each part is a separate model, and they pass **text** to each other.
So you can **swap one part** without touching the others.
Big global models are weak in Sinhala and Tamil, so we plug in
**Sri Lankan / Tamil fine-tuned models** exactly where they are needed.

---

## Part 2 – Technologies used (and why)

| Part | Technology | Why this one |
|---|---|---|
| Web server | **FastAPI** + Uvicorn | Modern, fast Python API framework. Industry standard. |
| Web UI | Plain **HTML + JavaScript** | Records the mic, converts it to 16 kHz WAV in the browser. No build tools needed. |
| Brain (LLM) | **Ollama** + **Qwen3** (`qwen3:8b` or `qwen3:4b`) | Runs open LLMs on your own laptop. Qwen3 has strong **tool calling** and supports 100+ languages. |
| Agent pattern | **Tool calling** (function calling) | The LLM decides *what* to do; Python code *does* it safely. This is how real AI agents work. |
| Database | **SQLite** | A full database in one file. Built into Python. |
| Ears – English + language detection | **faster-whisper** (Whisper `small`) | 4× faster than normal Whisper, runs on CPU. Detects ~99 languages. |
| Ears – Sinhala | `SinhaSpeech/whisper-small-sinhala-run12-best` | Whisper fine-tuned for Sinhala (University of Moratuwa project). Much better than plain Whisper. |
| Ears – Tamil | `vasista22/whisper-tamil-small` | Whisper fine-tuned for Tamil. |
| Mouth – English | **Kokoro-82M** | Tiny (82M), fast and natural. One of the most popular open TTS models. Falls back to MMS English. |
| Mouth – Sinhala | **Piper** + "Dilu" Sinhala voice | ONNX model, very fast on CPU. |
| Mouth – Tamil | **Meta MMS-TTS Tamil** (VITS) | Open Tamil voice from Meta's Massively Multilingual Speech project. |

**Industry-style design choices you can talk about in interviews:**
1. **Business rules live in code, not in the LLM.** The LLM can *ask* to book a full session, but `book_appointment()` refuses. This makes the agent reliable.
2. **Confirm before acting.** The agent repeats the details and asks "Shall I confirm?" before booking.
3. **Safety guardrails.** No medical advice. Emergencies → "Call 1990".
4. **Latency is measured** for each part (ears / brain / mouth) and shown on screen.
5. **Language can change mid-call**: the system prompt is rebuilt every turn.

---

## Part 3 – Project structure

```
medivoice/
├── app/
│   ├── config.py       ← all settings in one place (model names etc.)
│   ├── database.py     ← SQLite tables + fictional doctors and 2-hour sessions
│   ├── tools.py        ← the 5 tools (the agent's "hands") + business rules
│   ├── agent.py        ← the agent loop with Ollama (the "brain")
│   ├── stt.py          ← speech-to-text + language detection (the "ears")
│   ├── tts.py          ← text-to-speech for 3 languages (the "mouth")
│   └── main.py         ← FastAPI server that connects everything
├── static/
│   ├── index.html      ← voice agent page (hold-to-talk)
│   └── dashboard.html  ← live staff dashboard
├── scripts/
│   ├── test_tools.py      ← test database + tools (no AI)
│   ├── chat_cli.py        ← text chat with the agent in the terminal
│   ├── download_models.py ← download all speech models once
│   └── test_speech.py     ← test voices + speech recognition
├── requirements.txt
└── README.md
```

---

## Part 4 – Step-by-step build (1–2 days)

### What you need
- **Python 3.11** (some speech libraries are slow to support the newest Python, so 3.11 is the safest choice)
- **16 GB RAM** recommended (8 GB works with `qwen3:4b`)
- About **10 GB free disk** (LLM ~5 GB + speech models ~3 GB)
- An NVIDIA GPU is **optional**. Everything also runs on CPU, just slower.
- Chrome or Edge browser (for the microphone)

---

### STEP 1 – Install Ollama and download the LLM (Day 1, ~20 min)

1. Download and install Ollama from **https://ollama.com/download**.
2. Open a terminal (in VS Code: *Terminal → New Terminal*) and run:

```bash
ollama pull qwen3:8b
```

> Laptop with 8 GB RAM? Use the smaller model: `ollama pull qwen3:4b`
> and set it in `app/config.py` → `OLLAMA_MODEL = "qwen3:4b"`.

3. Quick test:

```bash
ollama run qwen3:8b "Say hello in Sinhala and Tamil"
```

Type `/bye` to exit. Ollama keeps running in the background.

---

### STEP 2 – Set up the Python project (~20 min)

1. Unzip the project and open the `medivoice` folder in VS Code (*File → Open Folder*).
2. Create a virtual environment (a private box for this project's packages):

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```
**Mac / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

You should now see `(.venv)` at the start of the terminal line.

3. **Only if you have an NVIDIA GPU**, install the GPU version of PyTorch first.
   Go to **https://pytorch.org/get-started/locally/**, choose your system + CUDA,
   and run the `pip install torch ...` command it shows you.

4. Install everything:
```bash
pip install -r requirements.txt
```

> If PowerShell says "running scripts is disabled", run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

---

### STEP 3 – Test the database and tools (~5 min)

```bash
python -m scripts.test_tools
```

✅ Expected: `ALL TOOL TESTS PASSED`

**What this proves:** the "hands" work. You can find doctors, check a session,
book (queue number + estimated time), block a full session, reject a bad phone
number and cancel — all without any AI. Good engineers always test the tools first.
The test uses a temporary database, so your real bookings are not touched.

**How appointments work:** each doctor has one 2-hour session on each working day
with a maximum number of patients (set per doctor in `app/database.py`). The patient
chooses the date and gets a queue number and an estimated time:
`session start + (queue number − 1) × (120 min ÷ max patients)`.

---

### STEP 4 – Talk to the agent by typing (~30 min)

```bash
python -m scripts.chat_cli
```

Try these conversations:
```
You: I want to see a skin doctor tomorrow
You: 5 PM please
You: My name is Kamal, phone 0771234567
You: yes
```
```
You: හෙට ළමා වෛද්‍යවරයෙක් හමුවෙන්න ඕනේ
```
```
You: நாளைக்கு இதய மருத்துவரைப் பார்க்க வேண்டும்
```

You will see the tools it uses, like `🔧 find_doctors({'specialty': 'skin'})`.

**What this proves:** the "brain" + "hands" work together (the agent loop).

---

### STEP 5 – Download the speech models (~30–60 min, one time)

```bash
python -m scripts.download_models
```

This downloads about 2–3 GB. After this, the app works **offline**.

---

### STEP 6 – Test the voices and speech recognition (~10 min)

```bash
python -m scripts.test_speech
```

It creates `outputs/sample_en.wav`, `sample_si.wav`, `sample_ta.wav`.
**Play them** to hear each voice. It also feeds each file back into the
speech recogniser and prints what it heard.

---

### STEP 7 – Run the full voice agent 🎉 (Day 2)

```bash
uvicorn app.main:app --reload
```

Open in Chrome or Edge:
- **http://localhost:8000** → the voice agent
- **http://localhost:8000/dashboard** → the live staff dashboard (open in a second window)

How to use:
1. Allow microphone access.
2. **Hold** the button (or hold the **Space bar**), speak, then **release**.
3. The agent replies in text **and** voice.
4. Each reply shows the time taken by the ears, brain and mouth, plus the tools used.
5. Use the **Language** box if auto-detection picks the wrong language.
6. You can also **type** messages (great for testing).

> The **first** voice message in each language is slow, because that model
> loads into memory. After that it is faster.
> To load everything at startup instead:
> Windows: `$env:PRELOAD_MODELS="true"; uvicorn app.main:app`
> Mac/Linux: `PRELOAD_MODELS=true uvicorn app.main:app`

---

### STEP 8 – Record the demo + publish (~2 hours)

**Demo video idea (60–90 seconds):** put the voice page and the dashboard side by side.
1. Book an appointment **in English** → booking appears on the dashboard.
2. Book one **in Sinhala** → new row appears, language tag "සිංහල".
3. Book one **in Tamil**.
4. **Cancel** one booking by its ID.
5. Ask for medical advice → show the agent politely refusing (safety).

**GitHub:**
```bash
git init
git add .
git commit -m "MediVoice: trilingual local AI voice receptionist"
```
Create a new repo on GitHub and push. The `.gitignore` already skips
the database, models and the virtual environment.

---

## Part 4b – Fast cloud mode with Google Gemini (optional)

On a normal laptop without a GPU, the local models are slow (a reply can take
minutes). Cloud mode moves the **ears** and the **brain** to Google Gemini, so a
reply takes a few seconds. The **mouth** (the Sinhala, Tamil and English voices)
and the **tools + database** still run on your computer.

```
🎤 → [Ears: Gemini – transcript + language] → [Brain: Gemini + your tools] → [Mouth: local voices] → 🔊
```

1. Get a free API key at **https://aistudio.google.com** → *Get API key* (no card needed).
   Tip: create a separate project for MediVoice, because free limits are per project.
2. Copy `.env.example` to `.env` (same folder) and paste your key:
   ```
   GEMINI_API_KEY=your-key
   ```
   `.env` is in `.gitignore`, so the key is never uploaded to GitHub.
3. Start the app as usual. The status line shows *Brain + ears: gemini-… (cloud)*.
4. Measure speed and accuracy:
   ```bash
   python -m scripts.eval_agent          # brain tests in 3 languages
   python -m scripts.eval_agent --audio  # + ears tests
   ```

**Best ears per language:** Gemini Flash Lite hears English well, but it mishears
spoken Sinhala and rewrites it into formal written Sinhala. So in cloud mode,
Sinhala and Tamil are still heard by the local fine-tuned models (SinhaSpeech,
Tamil Whisper), converted once to a fast int8 format (~8 s instead of ~35 s on a
laptop CPU). Gemini only detects the language. Change this with `STT_LOCAL_LANGUAGES`.
Every voice message is saved in `outputs/clips/`; compare both ears on your own
voice with `python -m scripts.compare_ears`.

**Memory + confirmation:** tool results (doctor ids, free times) are kept for the
whole call, so the agent never guesses an id. Booking needs two steps in code:
the first `book_appointment` call only checks the details; it books only when the
same details come again after the patient says yes.

**Safety net:** if Gemini fails (no internet, or the free daily limit is used
up), the app automatically uses the local models instead, and the reply shows a ⚠ chip.
Set `LLM_PROVIDER=local` and `STT_PROVIDER=local` in `.env` to run 100% offline.

**Good to know:** the free tier has per-minute and per-day limits that Google
can change; each voice turn uses about 3–4 requests. In cloud mode the patient's
audio and text are sent to Google, and on the free tier Google may use them to
improve its products – fine for this fictional demo data, not for real patients.

---

## Part 5 – Troubleshooting

| Problem | Fix |
|---|---|
| Page says "Ollama is not running" | Open the Ollama app, or run `ollama serve` |
| "Model not found" | `ollama pull qwen3:8b` (or the model in `config.py`) |
| Replies are very slow | Use `qwen3:4b`; close other apps; first message per language is always slower |
| Wrong language detected | Choose the language in the drop-down instead of "Auto-detect" |
| Agent replies in English to Sinhala | Small models are weaker in Sinhala. Try `qwen3:8b` or larger, or a newer model, and test in `chat_cli` |
| Kokoro error on install | It is optional. Remove it from `requirements.txt`; English falls back to MMS automatically |
| Microphone does not work | Use `http://localhost:8000` (not your IP). Browsers only allow mics on localhost or HTTPS |
| Want a fresh database | `python -m app.database` |

---

## Part 6 – Honest limitations (good to mention on LinkedIn)

- **Push-to-talk**, not continuous streaming. This keeps it simple and reliable.
- **Sinhala/Tamil speech accuracy** depends on the open fine-tuned models.
  Mixed speech ("මට appointment එකක් book කරන්න ඕනේ") is still hard for all open models.
- **Small local LLMs** sometimes make mistakes in Sinhala and Tamil, so the code validates every action.
- Model licences: MMS-TTS models are **CC-BY-NC 4.0** (non-commercial). Check each model's licence before any commercial use. This project is a portfolio demo.

## Part 7 – Next upgrades (after the first version works)

1. **Real-time streaming with Pipecat** – replace push-to-talk with continuous
   listening, Silero VAD and Smart Turn (semantic turn detection), and allow the
   user to interrupt the bot. The STT, brain, tools and TTS parts stay the same.
2. **Phone calls** – connect through LiveKit SIP or Twilio.
3. **SMS confirmation** after booking.
4. **Evaluation** – record 20 test sentences per language and measure word error rate and response time.

## Credits

- SinhaSpeech project (University of Moratuwa) – Sinhala Whisper model
- Vasista Sai Lodagala – Tamil Whisper model
- Chathura Dilan – Dilu Sinhala Piper voice
- Meta AI – MMS-TTS · OpenAI – Whisper · SYSTRAN – faster-whisper
- hexgrad – Kokoro-82M · Alibaba Qwen team – Qwen3 · Ollama
