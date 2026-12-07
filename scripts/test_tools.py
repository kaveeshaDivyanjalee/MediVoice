"""
STEP 3 test - check the database and tools WITHOUT any AI.
Run from the project folder:   python -m scripts.test_tools

It uses a TEMPORARY database, so your real bookings in data/clinic.db are not touched.
If every line shows OK, your "hands" (tools) work correctly.
"""
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path

import app.database as database

# Point the database at a temporary file BEFORE anything uses it
database.DB_PATH = Path(tempfile.mkdtemp()) / "test_clinic.db"

from app.database import get_conn, init_db  # noqa: E402
from app.tools import (book_appointment, cancel_appointment, check_availability,  # noqa: E402
                       find_doctors, get_clinic_info)


def show(title, result):
    print(f"\n--- {title} ---")
    print(json.dumps(json.loads(result), indent=2, ensure_ascii=False))
    return json.loads(result)


def main():
    init_db(reset=True)                       # fresh demo data every test run

    r = show("All doctors", find_doctors())
    assert r["found"] == 6, "Expected 6 doctors"
    assert "PM" in r["doctors"][0]["sessions"], "Doctors should show their session hours"

    r = show("Skin doctor", find_doctors(specialty="skin"))
    assert r["doctors"][0]["specialty"] == "Dermatologist"

    r = show("Tamil word for child doctor", find_doctors(specialty="குழந்தை"))
    assert r["doctors"][0]["specialty"] == "Pediatrician"

    # The first future session of Dr. Sunil Fernando (id 3, max 10 patients)
    conn = get_conn()
    session = conn.execute(
        "SELECT * FROM sessions WHERE doctor_id=3 AND date>? ORDER BY date LIMIT 1",
        (date.today().isoformat(),),
    ).fetchone()
    no_session_day = conn.execute(
        "SELECT date FROM sessions WHERE doctor_id=4 AND date>? AND date NOT IN "
        "(SELECT date FROM sessions WHERE doctor_id=3) ORDER BY date LIMIT 1",
        (date.today().isoformat(),),
    ).fetchone()["date"]
    conn.close()
    day = session["date"]

    r = show(f"Availability: doctor 3 on {day}", check_availability(3, day))
    assert r["available"] and r["places_left"] == 10

    r = show(f"No session: doctor 3 on {no_session_day} (must offer other dates)",
             check_availability(3, no_session_day))
    assert not r["available"] and r["next_available_dates"]

    r = show("Book it", book_appointment(3, day, "Test Patient", "077 123 4567"))
    assert r["success"] and r["booking_id"] == "B1001" and r["queue_number"] == 1
    assert r["estimated_time"] == "5:00 PM"

    r = show("Second patient gets No. 2, 12 minutes later",
             book_appointment(3, day, "Second Patient", "0711234567"))
    assert r["queue_number"] == 2 and r["estimated_time"] == "5:12 PM"

    r = show("Same phone, same session again (must fail)",
             book_appointment(3, day, "Test Patient", "0771234567"))
    assert "error" in r

    r = show("Bad phone number (must fail)", book_appointment(3, day, "X Y", "123"))
    assert "error" in r

    r = show("Date without a session (must fail)",
             book_appointment(3, no_session_day, "X Y", "0751234567"))
    assert "error" in r

    for i in range(8):                        # fill the remaining 8 places
        book_appointment(3, day, f"Patient {i}", f"07000000{i:02d}")
    r = show("Session is now full", check_availability(3, day))
    assert not r["available"] and r["next_available_dates"]
    r = show("Book a full session (must fail)", book_appointment(3, day, "Late Person", "0761234567"))
    assert "error" in r

    r = show("Cancel B1001", cancel_appointment("B1001"))
    assert r["success"]

    r = show("A place is free again", check_availability(3, day))
    assert r["available"] and r["places_left"] == 1
    r = show("The freed queue No. 1 is given again",
             book_appointment(3, day, "New Person", "0761234567"))
    assert r["queue_number"] == 1

    show("Clinic info - parking", get_clinic_info("parking"))

    past = (date.today() - timedelta(days=3)).isoformat()
    r = show("Past date (must fail)", check_availability(3, past))
    assert "error" in r

    print("\n✅ ALL TOOL TESTS PASSED  (temporary database; your real bookings were not touched)")


if __name__ == "__main__":
    main()
