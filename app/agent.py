"""
agent.py - The "brain" of MediVoice.

How one turn works (the "agent loop"):
  1. We send the conversation + the list of tools to the LLM.
  2. The LLM either:
       a) answers in text            -> we are done, or
       b) asks to call a tool        -> we run the Python function,
                                        add the result to the conversation,
                                        and go back to step 1.
  3. We stop after MAX_TOOL_ROUNDS to avoid endless loops.

Two interchangeable brains (same prompt, same tools, same loop):
  * "gemini" -> Google Gemini in the cloud: ~1-3 s per step, strong in Sinhala/Tamil
  * "local"  -> Ollama on this computer: free and offline, but slow on a CPU
If Gemini fails (no internet / free quota used up) we fall back to local.
"""
import json
import re
import time
from datetime import date

import ollama

from app.config import (CLINIC_NAME, EMERGENCY_NUMBER, FALLBACK_TO_LOCAL, GEMINI_API_KEY,
                        GEMINI_MODEL, LANGUAGES, LLM_PROVIDER, LLM_TEMPERATURE,
                        MAX_TOOL_ROUNDS, OLLAMA_HOST, OLLAMA_MODEL)
from app.tools import CURRENT_LANGUAGE, TOOL_MAP, TOOLS

client = ollama.Client(host=OLLAMA_HOST)


def build_system_prompt(lang_code: str) -> str:
    """The instructions the LLM follows. Short and clear works best for small models."""
    today = date.today()
    lang_name = LANGUAGES.get(lang_code, "English")
    return f"""You are the friendly phone receptionist of {CLINIC_NAME}, a clinic in Sri Lanka.
Today is {today.strftime('%A')}, {today.isoformat()}.

LANGUAGE RULE:
- The patient is speaking {lang_name}. Reply ONLY in {lang_name}{' (Sinhala script)' if lang_code == 'si' else ''}{' (Tamil script)' if lang_code == 'ta' else ''}.
- Tool arguments must always be in English (for example specialty "skin", dates as YYYY-MM-DD).

YOUR JOB:
- Help patients find a doctor, check availability, book, or cancel appointments, and answer clinic questions.
- Always use the tools to get real data. Never invent doctors, dates, session times, fees or booking ids.
- Convert words like "tomorrow" or "next Monday" into a YYYY-MM-DD date yourself.

HOW APPOINTMENTS WORK:
- Each doctor has ONE 2-hour session on each working day, with a limited number of places.
- The patient chooses the DATE only. They get a queue number and an estimated time when booked.
- If a patient asks for a specific time, explain the doctor's session hours for that day.

WHEN THE PATIENT ASKS ABOUT A DOCTOR (by name, specialty or health problem):
- Call find_doctors, then ALWAYS tell them, for each matching doctor: the doctor's name,
  the next available dates (weekday and date) from "next_available", and the session time.
  Example: "Dr. Sunil Fernando, our heart doctor, is available on Tuesday 8 December,
  Thursday 10 December and Saturday 12 December, from 5:00 PM to 7:00 PM. Which date suits you?"
- If one doctor has different times on different dates, say the time with each date.
- If more than 2 doctors match, give only their names and specialties and ask which one.
- If the patient ALREADY said a date (or "tomorrow", "Thursday"...), pass it to find_doctors as
  date (YYYY-MM-DD) and answer about that date from "requested_date": the session time and that
  places are free, or that there is no free session that day plus the next available dates.
- If the doctor was already found earlier in this call, use check_availability for a new date.

BOOKING STEPS:
1. Find the doctor (find_doctors) and tell the patient the name, next available dates and session time.
2. When the patient gives a date, call check_availability for THAT doctor and THAT date.
   Tell them the session time and that places are available. If there is no session or it is
   full, tell them the doctor's session days and offer the next available dates from the tool.
3. Ask for the patient's name and phone number.
4. Call book_appointment. The first call does NOT book: it checks the details and returns them.
   Read them back and ask "Shall I confirm?". Do not ask for confirmation before this call.
5. When the patient says yes, call book_appointment again with exactly the same details.
6. Tell them the booking id, queue number and estimated time, and to come 15 minutes early.

RULES:
- Never say a doctor is available on a date unless find_doctors ("next_available" or
  "requested_date") or check_availability returned that date for that same doctor in this call.
- Always use the doctor_id from the facts below. Never guess an id.
- Never choose a date for the patient. If their answer is unclear, ask again.

SAFETY:
- Never give medical advice, diagnosis or medicine names. Say you can only help with appointments.
- If someone describes an emergency (chest pain, can't breathe, heavy bleeding, unconscious),
  tell them to call {EMERGENCY_NUMBER} immediately.

STYLE (your reply will be spoken aloud):
- Maximum 2 or 3 short sentences (a doctor's dates and times may take one longer sentence).
- No lists, no bullet points, no markdown, no emojis.
- Say times like "4:30 PM", not "16:30".
"""


def clean_for_speech(text: str) -> str:
    """Remove things that sound bad when spoken (markdown, emojis, <think> blocks)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[*_#`>|]", "", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_args(args: dict) -> dict:
    """Cloud models send numbers as 4.0 - turn whole numbers back into ints."""
    return {k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in args.items()}


def facts_block(state: dict) -> str:
    """MEMORY: the results of tools used earlier in this call (ids, availability...).
    The chat history keeps only the spoken text, so without this the model would
    forget, for example, that Dr. Amali Wijesinghe is doctor_id 4 - and guess.
    Every availability fact names its doctor AND date, so facts about one doctor
    cannot be mistaken for another doctor's."""
    if not state["facts"]:
        return ""
    lines = "\n".join(f"- {f}" for f in state["facts"][-10:])
    return ("\nFACTS FROM THIS CALL (tool results). Use these ids. Each availability fact is only "
            f"for the doctor and date it names:\n{lines}\n")


def _book_with_confirmation(state: dict, **args) -> str:
    """CONFIRMATION RULE, enforced in code (not just asked of the LLM):
    the first book_appointment call only checks the details and asks the agent to
    read them back. It books only when the SAME details come again in a LATER turn,
    i.e. after the patient answered "yes"."""
    from app.tools import book_appointment, validate_booking
    error, d = validate_booking(**args)
    if error:
        return error
    key = (d["doctor_id"], d["day"].isoformat(), d["phone"], d["patient_name"].lower())
    pending = state.get("pending")
    if pending and pending["key"] == key and pending["turn"] < state["turn"]:
        state["pending"] = None
        return book_appointment(**args)
    state["pending"] = {"key": key, "turn": state["turn"]}
    return json.dumps({
        "status": "NOT BOOKED YET - waiting for the patient's confirmation",
        "details": {"doctor": d["doctor"], "date": d["day"].isoformat(),
                    "weekday": d["day"].strftime("%A"), "session": d["session"],
                    "patient_name": d["patient_name"], "phone": d["phone"]},
        "instruction": "Read these details to the patient and ask 'Shall I confirm?'. "
                       "If they say yes, call book_appointment again with exactly the same details.",
    }, ensure_ascii=False)


def run_tool(name: str, args: dict, tool_log: list, state: dict) -> str:
    """Run one tool safely, record it, and remember its result for later turns.
    Business rules live in the tools (and in _book_with_confirmation)."""
    args = _clean_args(dict(args or {}))
    fn = TOOL_MAP.get(name)
    try:
        if name == "book_appointment":
            result = _book_with_confirmation(state, **args)
        else:
            result = fn(**args) if fn else json.dumps({"error": f"Unknown tool {name}"})
    except TypeError as err:          # wrong / missing arguments from the LLM
        result = json.dumps({"error": f"Bad arguments: {err}"})
    tool_log.append({"tool": name, "args": args, "result": json.loads(result)})
    state["facts"].append(f"{name}({json.dumps(args, ensure_ascii=False)}) -> {result[:400]}")
    return result


# ====================================================================== local brain
def _chat(messages: list, use_tools: bool = True):
    """Call Ollama. Thinking is turned off for speed (voice needs fast replies)."""
    kwargs = dict(
        model=OLLAMA_MODEL,
        messages=messages,
        tools=TOOLS if use_tools else None,
        # num_predict caps the reply length: on CPU every token costs ~0.2 s.
        options={"temperature": LLM_TEMPERATURE, "num_predict": 300},
        keep_alive="60m",   # keep the model in memory between calls (reloading is slow)
    )
    try:
        return client.chat(think=False, **kwargs)
    except ollama.ResponseError as err:
        # Some models do not know the "think" setting - retry without it.
        if "think" in str(err).lower():
            return client.chat(**kwargs)
        raise


def _respond_local(system_prompt: str, state: dict, tool_log: list) -> str:
    messages = [{"role": "system", "content": system_prompt + "\n/no_think"}] + state["history"][-20:]
    response = _chat(messages)
    rounds = 0
    while response.message.tool_calls and rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        messages.append(response.message)
        for call in response.message.tool_calls:
            result = run_tool(call.function.name, call.function.arguments, tool_log, state)
            messages.append({"role": "tool", "tool_name": call.function.name, "content": result})
        response = _chat(messages)
    return response.message.content or ""


BUSY_REPLY = {
    "en": "Sorry, our system is busy right now. Please try again in a minute.",
    "si": "සමාවෙන්න, අපේ පද්ධතිය දැන් කාර්යබහුලයි. කරුණාකර විනාඩියකින් නැවත උත්සාහ කරන්න.",
    "ta": "மன்னிக்கவும், எங்கள் அமைப்பு இப்போது பிஸியாக உள்ளது. ஒரு நிமிடத்தில் மீண்டும் முயற்சிக்கவும்.",
}


def _respond_local_or_sorry(system_prompt: str, state: dict, tool_log: list, lang_code: str) -> str:
    """The local model - or, if it cannot run either (Ollama not started), a polite
    'please try again' instead of crashing the call."""
    try:
        return _respond_local(system_prompt, state, tool_log)
    except Exception as err:  # noqa: BLE001
        print(f"[Brain] Local model failed too: {str(err)[:120]}")
        return BUSY_REPLY.get(lang_code, BUSY_REPLY["en"])


# ====================================================================== Gemini brain
def _respond_gemini(system_prompt: str, state: dict, tool_log: list) -> str:
    from google.genai import types

    from app.gemini import generate

    contents = [
        types.Content(role="user" if m["role"] == "user" else "model",
                      parts=[types.Part.from_text(text=m["content"])])
        for m in state["history"][-20:]
    ]
    config = dict(
        system_instruction=system_prompt,
        tools=TOOLS,                       # Python functions -> tool descriptions
        temperature=LLM_TEMPERATURE,
        max_output_tokens=500,
        # We run the tools ourselves, so we can log them and enforce our rules.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    response = generate(contents, config)
    rounds = 0
    while response.function_calls and rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        contents.append(response.candidates[0].content)   # keeps Gemini's own call record
        parts = []
        for call in response.function_calls:
            result = run_tool(call.name, call.args, tool_log, state)
            parts.append(types.Part.from_function_response(
                name=call.name, response={"result": json.loads(result)}))
        contents.append(types.Content(role="user", parts=parts))
        response = generate(contents, config)
    return response.text or ""


# ============================================================ script guard
# Small models sometimes mix letters of other Indian scripts into a Tamil or
# Sinhala reply (for example Hindi or Malayalam letters). The voice cannot read
# them, so we check every reply in code.
INDIC_RANGE = (0x0900, 0x0DFF)                        # Devanagari ... Sinhala
OWN_SCRIPT = {"si": (0x0D80, 0x0DFF), "ta": (0x0B80, 0x0BFF)}
SCRIPT_NAME = {"si": "Sinhala", "ta": "Tamil", "en": "English (Latin letters)"}


def foreign_letters(text: str, lang_code: str) -> str:
    """Letters from an Indian script that does not belong to this language ('' if none)."""
    own = OWN_SCRIPT.get(lang_code)
    bad = []
    for ch in text:
        cp = ord(ch)
        if INDIC_RANGE[0] <= cp <= INDIC_RANGE[1] and not (own and own[0] <= cp <= own[1]):
            bad.append(ch)
    return "".join(bad)


def strip_foreign_words(text: str, lang_code: str) -> str:
    """Last resort: drop every word that contains a foreign letter."""
    words = [w for w in text.split() if not foreign_letters(w, lang_code)]
    return re.sub(r"\s+([.,?!])", r"\1", " ".join(words)).strip()


def _rewrite_in_script(reply: str, lang_code: str) -> str:
    """Ask Gemini (no tools) to rewrite a finished reply in one script only."""
    from app.gemini import generate

    name = SCRIPT_NAME.get(lang_code, "the same language")
    instruction = (
        f"Rewrite the text below in {name} only, written entirely in {name} script. "
        "Some words were wrongly written with letters of other Indian scripts "
        "(Hindi, Malayalam, Kannada, Gujarati, Punjabi, Telugu...): write those words in "
        f"{name} script. Keep the meaning, names, dates, numbers and times exactly the same. "
        "Keep numbers as digits. Return only the rewritten text."
    )
    response = generate(reply, dict(system_instruction=instruction, temperature=0,
                                    max_output_tokens=500))
    return clean_for_speech(response.text or "")


def fix_mixed_script(reply: str, lang_code: str, allow_cloud: bool) -> tuple[str, str]:
    """Returns (clean reply, note). note is '' when the reply was already clean."""
    bad = foreign_letters(reply, lang_code)
    if not bad:
        return reply, ""
    print(f"[Brain] Reply had letters of another script: {bad[:20]!r}")
    if allow_cloud:
        try:
            fixed = _rewrite_in_script(reply, lang_code)
            if fixed and not foreign_letters(fixed, lang_code):
                return fixed, "mixed script -> rewritten"
        except Exception as err:  # noqa: BLE001
            print(f"[Brain] Rewrite failed: {err}")
    return strip_foreign_words(reply, lang_code), "mixed script -> foreign words removed"


# ====================================================================== agent
class ClinicAgent:
    """Keeps a separate conversation history for each session (each caller)."""

    def __init__(self):
        # Per call: spoken history, tool facts (memory), turn number, booking waiting for "yes"
        self.sessions: dict[str, dict] = {}

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def respond(self, session_id: str, user_text: str, lang_code: str) -> dict:
        """Run one full turn. Returns the reply text and the tools that were used."""
        CURRENT_LANGUAGE["code"] = lang_code
        state = self.sessions.setdefault(
            session_id, {"history": [], "facts": [], "turn": 0, "pending": None})
        state["turn"] += 1
        history = state["history"]
        history.append({"role": "user", "content": user_text})

        # The system prompt is rebuilt every turn, so the language can change mid-call.
        system_prompt = build_system_prompt(lang_code) + facts_block(state)
        tool_log = []
        provider, fallback_reason = LLM_PROVIDER, None
        start = time.perf_counter()

        if provider == "gemini":
            try:
                raw = _respond_gemini(system_prompt, state, tool_log)
            except Exception as err:  # noqa: BLE001
                from app.gemini import short_error
                fallback_reason = short_error(err)
                print(f"[Brain] {fallback_reason}")
                if not FALLBACK_TO_LOCAL:
                    raise
                print("[Brain] Falling back to the local model (Ollama).")
                provider, tool_log = "local", []
                raw = _respond_local_or_sorry(system_prompt, state, tool_log, lang_code)
        else:
            raw = _respond_local_or_sorry(system_prompt, state, tool_log, lang_code)

        reply = clean_for_speech(raw)
        reply, script_fix = fix_mixed_script(
            reply, lang_code, allow_cloud=(LLM_PROVIDER == "gemini" and GEMINI_API_KEY != ""))
        if not reply:
            reply = {
                "si": "සමාවෙන්න, කරුණාකර නැවත කියන්න.",
                "ta": "மன்னிக்கவும், மீண்டும் சொல்லுங்கள்.",
            }.get(lang_code, "Sorry, could you please say that again?")

        # Save only the user text and final reply in history (keeps it short and clean).
        history.append({"role": "assistant", "content": reply})
        return {
            "reply": reply,
            "tools": tool_log,
            "llm_ms": int((time.perf_counter() - start) * 1000),
            "brain": GEMINI_MODEL if provider == "gemini" else OLLAMA_MODEL,
            "fallback_reason": fallback_reason,
            "script_fix": script_fix,
        }


def check_ollama() -> dict:
    """Is Ollama running, and is the local model downloaded?"""
    try:
        models = [m.model for m in client.list().models]
        ok = any(m == OLLAMA_MODEL or m.startswith(OLLAMA_MODEL + ":") or m.split(":")[0] == OLLAMA_MODEL
                 for m in models)
        return {"ollama_running": True, "model": OLLAMA_MODEL, "model_downloaded": ok}
    except Exception as err:  # noqa: BLE001
        return {"ollama_running": False, "model": OLLAMA_MODEL, "error": str(err)}


def check_brain() -> dict:
    """Used by /api/health. Does NOT call Gemini, so it costs no free quota."""
    local = check_ollama()
    if LLM_PROVIDER != "gemini":
        return {"provider": "local", **local}
    try:
        import google.genai  # noqa: F401
        package_ok = True
    except ImportError:
        package_ok = False
    return {
        "provider": "gemini",
        "model": GEMINI_MODEL,
        "gemini_key_set": bool(GEMINI_API_KEY),
        "gemini_package": package_ok,
        "fallback": FALLBACK_TO_LOCAL,
        "local": local,
    }
