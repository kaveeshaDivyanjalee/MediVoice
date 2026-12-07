"""
database.py - The clinic's "memory": doctors, sessions and bookings.

We use SQLite. It is a whole database inside ONE file (data/clinic.db).
No server, no password, no cost. Python has it built in.

How appointments work (like most channelling centres in Sri Lanka):
    * Each doctor has ONE 2-hour SESSION on each working day (e.g. 5:00-7:00 PM).
    * A session takes a MAXIMUM number of patients (different per doctor).
    * A booking gets a QUEUE NUMBER (1, 2, 3...) and an ESTIMATED time:
          session start + (queue number - 1) x (120 minutes / max patients)
      e.g. Dr. Sunil, 5:00 PM, 10 patients -> 12 min each -> No. 4 = about 5:36 PM.

ALL doctors and patients here are FICTIONAL demo data.
"""
import sqlite3
from datetime import date, timedelta

from app.config import DB_PATH

# ---------------------------------------------------------------------------
# Fictional doctors.
# days:          0=Monday ... 6=Sunday
# session start: hour in 24-hour time (the session lasts SESSION_HOURS)
# max patients:  how many patients the doctor sees in one session
# ---------------------------------------------------------------------------
DOCTORS = [
    # name,                    specialty,            Sinhala word,           Tamil word,                      fee,  days,            start, max
    ("Dr. Nimal Perera",       "General Physician",  "සාමාන්‍ය වෛද්‍ය",          "பொது மருத்துவர்",                 2000, [0, 1, 2, 3, 4], 16,    20),
    ("Dr. Kavitha Rajan",      "Pediatrician",       "ළමා රෝග විශේෂඥ",       "குழந்தை மருத்துவர்",               2500, [0, 2, 4, 5],    15,    12),
    ("Dr. Sunil Fernando",     "Cardiologist",       "හෘද රෝග විශේෂඥ",        "இதய நோய் நிபுணர்",               3500, [1, 3, 5],       17,    10),
    ("Dr. Amali Wijesinghe",   "Dermatologist",      "සම රෝග විශේෂඥ",        "தோல் மருத்துவர்",                 3000, [0, 3, 6],       9,     12),
    ("Dr. Mohamed Rizwan",     "ENT Surgeon",        "කන් නාසා උගුර විශේෂඥ", "காது மூக்கு தொண்டை நிபுணர்",       3000, [1, 2, 4],       16,    12),
    ("Dr. Shanthi Selvaraj",   "Gynecologist",       "නාරි හා ප්‍රසව විශේෂඥ",  "மகப்பேறு மருத்துவர்",               3500, [2, 5],          10,    10),
]

SESSION_HOURS = 2      # every session is 2 hours long
DAYS_AHEAD = 14        # create sessions for the next 14 days
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def get_conn() -> sqlite3.Connection:
    """Open a connection. Rows behave like dictionaries (row["name"])."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _uses_old_design() -> bool:
    """True if the file was made by the old version (30-minute slots)."""
    if not DB_PATH.exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    return "slots" in tables and "sessions" not in tables


def init_db(reset: bool = False) -> None:
    """Create the tables, and fill them with demo data the first time."""
    if not reset and _uses_old_design():
        print("[DB] Old database design (30-minute slots) found - creating a fresh database.")
        reset = True
    if reset and DB_PATH.exists():
        DB_PATH.unlink()

    conn = get_conn()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS doctors (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            name           TEXT NOT NULL,
            specialty      TEXT NOT NULL,
            specialty_si   TEXT,
            specialty_ta   TEXT,
            fee_lkr        INTEGER NOT NULL,
            work_days      TEXT NOT NULL,        -- like "0,2,4,5"  (0 = Monday)
            session_start  TEXT NOT NULL,        -- like "15:00"
            max_patients   INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS sessions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_id     INTEGER NOT NULL REFERENCES doctors(id),
            date          TEXT NOT NULL,          -- YYYY-MM-DD
            start_time    TEXT NOT NULL,          -- HH:MM (24h)
            end_time      TEXT NOT NULL,          -- HH:MM (24h)
            max_patients  INTEGER NOT NULL,
            UNIQUE (doctor_id, date)              -- one session per doctor per day
        );

        CREATE TABLE IF NOT EXISTS bookings (
            id            TEXT PRIMARY KEY,       -- like B1001
            session_id    INTEGER NOT NULL REFERENCES sessions(id),
            doctor_id     INTEGER NOT NULL REFERENCES doctors(id),
            date          TEXT NOT NULL,
            time          TEXT NOT NULL,          -- ESTIMATED time for this queue number
            patient_name  TEXT NOT NULL,
            phone         TEXT NOT NULL,
            language      TEXT,
            queue_number  INTEGER NOT NULL,
            status        TEXT NOT NULL DEFAULT 'confirmed',   -- confirmed / cancelled
            created_at    TEXT NOT NULL
        );
        """
    )

    # Fill doctors only if the table is empty
    if cur.execute("SELECT COUNT(*) FROM doctors").fetchone()[0] == 0:
        for name, spec, spec_si, spec_ta, fee, days, start_h, max_p in DOCTORS:
            cur.execute(
                """INSERT INTO doctors (name, specialty, specialty_si, specialty_ta, fee_lkr,
                                        work_days, session_start, max_patients)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (name, spec, spec_si, spec_ta, fee,
                 ",".join(map(str, days)), f"{start_h:02d}:00", max_p),
            )
    conn.commit()

    _create_future_sessions(conn)
    conn.close()


def _create_future_sessions(conn: sqlite3.Connection) -> None:
    """Make sure every doctor has a session on each working day of the next DAYS_AHEAD days.
    Safe to run many times: existing sessions are not duplicated."""
    cur = conn.cursor()
    doctors = cur.execute("SELECT * FROM doctors ORDER BY id").fetchall()
    today = date.today()
    for doc in doctors:
        days = {int(d) for d in doc["work_days"].split(",")}
        start = doc["session_start"]
        end = f"{int(start[:2]) + SESSION_HOURS:02d}:{start[3:]}"
        for offset in range(DAYS_AHEAD):
            day = today + timedelta(days=offset)
            if day.weekday() not in days:
                continue
            cur.execute(
                """INSERT OR IGNORE INTO sessions (doctor_id, date, start_time, end_time, max_patients)
                   VALUES (?,?,?,?,?)""",
                (doc["id"], day.isoformat(), start, end, doc["max_patients"]),
            )
    conn.commit()


if __name__ == "__main__":
    # Run:  python -m app.database   -> creates a fresh database (ALL bookings are deleted)
    init_db(reset=True)
    c = get_conn()
    print("Doctors: ", c.execute("SELECT COUNT(*) FROM doctors").fetchone()[0])
    print("Sessions:", c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
    print("Database ready at", DB_PATH)
