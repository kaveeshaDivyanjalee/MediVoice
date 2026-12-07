"""
tools.py - The "hands" of the agent.

The LLM cannot touch the database by itself. Instead, it ASKS to run one of
these Python functions ("tool calling"). Our code runs the function and gives
the result back to the LLM.

IMPORTANT DESIGN RULE:
    All business rules live HERE, in code - not in the LLM.
    Example: the LLM can ASK to book a session that is already full,
    but book_appointment() will refuse it. This makes the agent reliable.

Appointments: each doctor has one 2-hour SESSION per working day with a
maximum number of patients. A booking gets a QUEUE NUMBER and an ESTIMATED
time (see database.py). The patient never picks an exact time.

Each function:
  * has type hints + a Google-style docstring  -> turned into the tool
    description the LLM reads
  * returns a JSON string                       -> easy for the LLM to read
"""
import json
import re
from datetime import date, datetime

from app.config import CLINIC_NAME, EMERGENCY_NUMBER
from app.database import WEEKDAYS, get_conn

# Words people may use -> the specialty name stored in the database.
# The LLM is told to send English words, but we also accept Sinhala/Tamil.
SPECIALTY_KEYWORDS = {
    "General Physician": ["general", "physician", "gp", "fever", "cold", "normal doctor",
                          "සාමාන්‍ය", "பொது"],
    "Pediatrician": ["child", "children", "kid", "baby", "pediatric", "paediatric",
                     "ළමා", "குழந்தை"],
    "Cardiologist": ["heart", "cardio", "chest", "blood pressure",
                     "හෘද", "හදවත", "இதய"],
    "Dermatologist": ["skin", "derma", "rash", "acne", "hair",
                      "සම", "தோல்"],
    "ENT Surgeon": ["ent", "ear", "nose", "throat",
                    "කන්", "நாசා", "காது", "மூக்கு", "தொண்டை"],
    "Gynecologist": ["gyn", "pregnan", "women", "obstetric",
                     "ප්‍රසව", "නාරි", "மகப்பேறு"],
}


EMPTY_WORDS = {"any", "all", "none", "null", "*", "n/a", "-"}



def _keyword_match(keyword: str, query: str) -> bool:
    """English keywords must start a word ("ear" matches "ear pain" but not "heart").
    Sinhala/Tamil keywords are matched anywhere."""
    if keyword.isascii():
        return bool(re.search(r"\b" + re.escape(keyword), query)
                    or re.search(r"\b" + re.escape(query), keyword))
    return keyword in query or query in keyword


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False)


def _parse_date(value: str):
    """Accept YYYY-MM-DD only. Returns a date or None."""
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except (ValueError, AttributeError):
        return None


def _friendly_time(hhmm: str) -> str:
    """'16:30' -> '4:30 PM' (easier for TTS to read aloud)."""
    return datetime.strptime(hhmm, "%H:%M").strftime("%I:%M %p").lstrip("0")


def _schedule_text(doc) -> str:
    """A doctor's weekly schedule in words, e.g. 'Tuesday, Thursday, Saturday, 5:00 PM - 7:00 PM'."""
    days = ", ".join(WEEKDAYS[int(d)] for d in doc["work_days"].split(","))
    start = doc["session_start"]
    end = f"{int(start[:2]) + 2:02d}:{start[3:]}"
    return f"{days}, {_friendly_time(start)} - {_friendly_time(end)}"


def _estimated_time(session, queue_number: int) -> str:
    """Session start + (queue number - 1) x (minutes per patient). Returns 'HH:MM'."""
    start = datetime.strptime(session["start_time"], "%H:%M")
    end = datetime.strptime(session["end_time"], "%H:%M")
    per_patient = (end - start) / session["max_patients"]
    return (start + per_patient * (queue_number - 1)).strftime("%H:%M")


def _confirmed_count(conn, session_id: int) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM bookings WHERE session_id=? AND status='confirmed'", (session_id,)
    ).fetchone()[0]


def _next_free_queue_number(conn, session) -> int:
    """The smallest queue number not taken (a cancelled number can be given again)."""
    taken = {r[0] for r in conn.execute(
        "SELECT queue_number FROM bookings WHERE session_id=? AND status='confirmed'",
        (session["id"],))}
    return next(n for n in range(1, session["max_patients"] + 1) if n not in taken)


def _session_has_started(session) -> bool:
    return (session["date"] == _today().isoformat()
            and session["start_time"] <= datetime.now().strftime("%H:%M"))


def _open_sessions(conn, doctor_id: int, after: str = "", limit: int = 3) -> list:
    """The doctor's next sessions that still have places (not started, not full).
    after: only dates later than this YYYY-MM-DD ("" = from today)."""
    rows = conn.execute(
        "SELECT * FROM sessions WHERE doctor_id=? AND date>=? AND date>? ORDER BY date",
        (doctor_id, _today().isoformat(), after),
    ).fetchall()
    result = []
    for s in rows:
        if _session_has_started(s):
            continue
        left = s["max_patients"] - _confirmed_count(conn, s["id"])
        if left <= 0:
            continue
        result.append({
            "date": s["date"],
            "weekday": datetime.strptime(s["date"], "%Y-%m-%d").strftime("%A"),
            "time": f"{_friendly_time(s['start_time'])} - {_friendly_time(s['end_time'])}",
            "places_left": left,
        })
        if len(result) == limit:
            break
    return result


# ===========================================================================
# TOOL 1
# ===========================================================================
def find_doctors(specialty: str = "", doctor_name: str = "", date: str = "") -> str:
    """Find clinic doctors by specialty or by name. Call with no arguments to list all doctors.

    Args:
        specialty: Type of doctor or health problem area in English, e.g. "skin", "heart", "child", "ENT". Empty for all.
        doctor_name: Part of the doctor's name, e.g. "Perera". Empty for all.
        date: The date the patient asked for, in YYYY-MM-DD format. Empty if they did not say a date.

    Returns:
        JSON list of doctors with id, name, specialty, fee in LKR, their weekly session days and hours,
        their next available dates with the session time and places left, and (if a date was given)
        whether they have a free session on that date.
    """
    conn = get_conn()
    rows = conn.execute("SELECT * FROM doctors ORDER BY id").fetchall()

    spec_q = (specialty or "").strip().lower()
    name_q = (doctor_name or "").strip().lower().replace("dr.", "").replace("dr ", "").strip()
    # Small models sometimes send "any" or "all" instead of an empty value
    if spec_q in EMPTY_WORDS:
        spec_q = ""
    if name_q in EMPTY_WORDS:
        name_q = ""

    results = []
    for r in rows:
        if name_q and name_q not in r["name"].lower():
            continue
        if spec_q:
            keywords = SPECIALTY_KEYWORDS.get(r["specialty"], [])
            matched = spec_q in r["specialty"].lower() or any(
                _keyword_match(k, spec_q) for k in keywords
            )
            if not matched:
                continue
        results.append({
            "doctor_id": r["id"],
            "name": r["name"],
            "specialty": r["specialty"],
            "fee_lkr": r["fee_lkr"],
            "sessions": _schedule_text(r),
            "next_available": _open_sessions(conn, r["id"]),
        })
    conn.close()

    # The patient already named a date: check it now, so one tool call is enough
    if (date or "").strip() and results:
        for d in results:
            check = json.loads(check_availability(d["doctor_id"], date))
            for k in ("doctor_id", "doctor", "weekly_sessions"):
                check.pop(k, None)
            d["requested_date"] = check

    if not results:
        return _json({"found": 0, "message": "No matching doctor. Offer the full doctor list."})
    return _json({"found": len(results), "doctors": results})


# ===========================================================================
# TOOL 2
# ===========================================================================
def check_availability(doctor_id: int, date: str) -> str:
    """Check if a doctor has a session with free places on a date.

    Args:
        doctor_id: The doctor's id from find_doctors.
        date: The date in YYYY-MM-DD format.

    Returns:
        JSON with the session time and places left, or the doctor's next available dates if there is no session or it is full.
    """
    day = _parse_date(date)
    if day is None:
        return _json({"error": "Date must be in YYYY-MM-DD format."})
    if day < _today():
        return _json({"error": "That date is in the past."})

    conn = get_conn()
    doc = conn.execute("SELECT * FROM doctors WHERE id = ?", (int(doctor_id),)).fetchone()
    if doc is None:
        conn.close()
        return _json({"error": f"No doctor with id {doctor_id}. Use find_doctors."})

    base = {"doctor_id": doc["id"], "doctor": doc["name"], "date": day.isoformat(),
            "weekday": day.strftime("%A"), "weekly_sessions": _schedule_text(doc)}

    session = conn.execute("SELECT * FROM sessions WHERE doctor_id=? AND date=?",
                           (doc["id"], day.isoformat())).fetchone()
    if session is not None and not _session_has_started(session):
        left = session["max_patients"] - _confirmed_count(conn, session["id"])
        if left > 0:
            conn.close()
            return _json({**base, "available": True,
                          "session": f"{_friendly_time(session['start_time'])} - "
                                     f"{_friendly_time(session['end_time'])}",
                          "places_left": left})
        reason = "The session on this date is full."
    elif session is not None:
        reason = "Today's session has already started."
    else:
        reason = "The doctor has no session on this date."

    # Offer the next dates that still have places
    next_dates = _open_sessions(conn, doc["id"], after=day.isoformat())
    conn.close()
    return _json({**base, "available": False, "message": reason,
                  "next_available_dates": next_dates})


# ===========================================================================
# TOOL 3
# ===========================================================================
def validate_booking(doctor_id, date, patient_name, phone):
    """All booking checks, WITHOUT booking. Returns (error_json, None) or (None, details).
    Used by book_appointment, and by the agent to build the "Shall I confirm?" summary."""
    day = _parse_date(date)
    if day is None:
        return _json({"error": "Date must be in YYYY-MM-DD format."}), None
    if day < _today():
        return _json({"error": "That date is in the past."}), None
    if not patient_name or len(patient_name.strip()) < 2:
        return _json({"error": "Patient name is missing. Ask for the name."}), None

    digits = re.sub(r"\D", "", phone or "")
    if digits.startswith("94"):
        digits = "0" + digits[2:]
    if not re.fullmatch(r"0\d{9}", digits):
        return _json({"error": "Phone number must have 10 digits, like 0771234567. Ask again."}), None

    conn = get_conn()
    doc = conn.execute("SELECT * FROM doctors WHERE id=?", (int(doctor_id),)).fetchone()
    session = conn.execute("SELECT * FROM sessions WHERE doctor_id=? AND date=?",
                           (int(doctor_id), day.isoformat())).fetchone()
    if doc is None:
        conn.close()
        return _json({"error": f"No doctor with id {doctor_id}. Use find_doctors."}), None
    if session is None:
        conn.close()
        return _json({"error": f"{doc['name']} has no session on {day.isoformat()}. "
                               f"Sessions: {_schedule_text(doc)}. Use check_availability."}), None
    if _session_has_started(session):
        conn.close()
        return _json({"error": "Today's session has already started. Offer another date."}), None
    if _confirmed_count(conn, session["id"]) >= session["max_patients"]:
        conn.close()
        return _json({"error": "Sorry, that session is full. Use check_availability for other dates."}), None
    duplicate = conn.execute(
        "SELECT id FROM bookings WHERE session_id=? AND phone=? AND status='confirmed'",
        (session["id"], digits)).fetchone()
    conn.close()
    if duplicate:
        return _json({"error": f"This phone number already has booking {duplicate['id']} "
                               f"in that session."}), None

    return None, {
        "doctor_id": doc["id"], "doctor": doc["name"], "day": day,
        "session": f"{_friendly_time(session['start_time'])} - {_friendly_time(session['end_time'])}",
        "patient_name": patient_name.strip(), "phone": digits,
    }


def book_appointment(doctor_id: int, date: str, patient_name: str, phone: str) -> str:
    """Book a place in a doctor's session. The patient gets a queue number and an estimated time.

    Args:
        doctor_id: The doctor's id from find_doctors.
        date: The date in YYYY-MM-DD format.
        patient_name: The patient's name.
        phone: The patient's Sri Lankan phone number, e.g. "0771234567".

    Returns:
        JSON with the booking id, queue number and estimated time, or an error.
    """
    error, details = validate_booking(doctor_id, date, patient_name, phone)
    if error:
        return error

    conn = get_conn()
    cur = conn.cursor()
    session = cur.execute("SELECT * FROM sessions WHERE doctor_id=? AND date=?",
                          (details["doctor_id"], details["day"].isoformat())).fetchone()
    if _confirmed_count(conn, session["id"]) >= session["max_patients"]:   # re-check inside the write
        conn.close()
        return _json({"error": "Sorry, that session just became full. Offer another date."})

    queue_no = _next_free_queue_number(conn, session)
    est_time = _estimated_time(session, queue_no)
    count = cur.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    booking_id = f"B{1001 + count}"
    cur.execute(
        """INSERT INTO bookings (id, session_id, doctor_id, date, time, patient_name, phone,
                                 language, queue_number, status, created_at)
           VALUES (?,?,?,?,?,?,?,?,?, 'confirmed', ?)""",
        (booking_id, session["id"], details["doctor_id"], details["day"].isoformat(), est_time,
         details["patient_name"], details["phone"], CURRENT_LANGUAGE["code"], queue_no,
         datetime.now().isoformat(timespec="seconds")),
    )
    fee = cur.execute("SELECT fee_lkr FROM doctors WHERE id=?", (details["doctor_id"],)).fetchone()[0]
    conn.commit()
    conn.close()

    return _json({
        "success": True,
        "booking_id": booking_id,
        "queue_number": queue_no,
        "doctor": details["doctor"],
        "date": details["day"].isoformat(),
        "session": details["session"],
        "estimated_time": _friendly_time(est_time),
        "fee_lkr": fee,
        "note": "Tell the patient the booking id, queue number and estimated time. "
                "Ask them to come 15 minutes before the estimated time.",
    })


# ===========================================================================
# TOOL 4
# ===========================================================================
def cancel_appointment(booking_id: str) -> str:
    """Cancel an existing appointment using its booking id.

    Args:
        booking_id: The booking id, e.g. "B1001".

    Returns:
        JSON confirming the cancellation, or an error.
    """
    bid = (booking_id or "").strip().upper().replace(" ", "")
    if bid and not bid.startswith("B"):
        bid = "B" + bid

    conn = get_conn()
    cur = conn.cursor()
    b = cur.execute("SELECT * FROM bookings WHERE id=?", (bid,)).fetchone()
    if b is None:
        conn.close()
        return _json({"error": f"No booking found with id {bid}."})
    if b["status"] == "cancelled":
        conn.close()
        return _json({"error": f"Booking {bid} is already cancelled."})

    # Cancelling frees the place (and its queue number) in the session
    cur.execute("UPDATE bookings SET status='cancelled' WHERE id=?", (bid,))
    conn.commit()
    conn.close()
    return _json({"success": True, "booking_id": bid, "message": "Appointment cancelled."})


# ===========================================================================
# TOOL 5
# ===========================================================================
CLINIC_INFO = {
    "hours": "Open every day from 8:00 AM to 9:00 PM. Doctor session times differ by doctor.",
    "location": "No. 25, Demo Road, Colombo 05 (fictional address for this demo).",
    "parking": "Free parking for 20 vehicles behind the building.",
    "payment": "Pay the doctor fee at the counter, by cash or card.",
    "arrival": "Please come 15 minutes before your time and bring your booking id.",
    "emergency": f"This clinic does not handle emergencies. Call {EMERGENCY_NUMBER} (Suwa Seriya ambulance).",
}


def get_clinic_info(topic: str) -> str:
    """Get general clinic information.

    Args:
        topic: One of "hours", "location", "parking", "payment", "arrival", "emergency".

    Returns:
        JSON with the information text.
    """
    key = (topic or "").strip().lower()
    for k, text in CLINIC_INFO.items():
        if k in key or key in k:
            return _json({"clinic": CLINIC_NAME, "topic": k, "info": text})
    return _json({"clinic": CLINIC_NAME, "all_topics": CLINIC_INFO})


# ---------------------------------------------------------------------------
# Helpers used by the agent
# ---------------------------------------------------------------------------
# The agent sets this before each turn, so a booking remembers its language.
CURRENT_LANGUAGE = {"code": "en"}


def _today() -> date:
    return date.today()


# The list the LLM sees, and a name -> function map our code uses.
TOOLS = [find_doctors, check_availability, book_appointment, cancel_appointment, get_clinic_info]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}
