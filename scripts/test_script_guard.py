"""
test_script_guard.py - Tests the "mixed script" guard in app/agent.py.

Small models sometimes write a Tamil or Sinhala reply with letters of other
Indian scripts mixed in (Hindi, Punjabi, Gujarati, Malayalam...). The guard
finds them, asks Gemini to rewrite the reply once, and as a last resort removes
the bad words.

Run:  .venv\\Scripts\\python -m scripts.test_script_guard
      (the last test calls Gemini once; it is skipped without an API key)
"""
from app.agent import fix_mixed_script, foreign_letters, strip_foreign_words
from app.config import GEMINI_API_KEY, LLM_PROVIDER

# The real reply from a Tamil test chat: Punjabi, Sinhala, Hindi and Gujarati letters mixed in
MIXED_TA = "இதய ਵਿਸ਼ੇਸ਼ඥ डाक्टर સુਨੀલ பெர்னாண்டோ நாளை மாலை 5:00 மணிக்கு இருக்கிறார்."
CLEAN_TA = "டாக்டர் சுனில் பெர்னாண்டோ நாளை மாலை 5:00 மணிக்கு இருக்கிறார்."
CLEAN_SI = "වෛද්‍ය සුනිල් ප්‍රනාන්දු හෙට සවස 5:00 ට සිටියි."
CLEAN_EN = "Dr. Sunil Fernando is available tomorrow at 5:00 PM."

passed = 0


def check(name, ok):
    global passed
    print(("✅ " if ok else "❌ ") + name)
    assert ok, name
    passed += 1


check("clean Tamil has no foreign letters", foreign_letters(CLEAN_TA, "ta") == "")
check("clean Sinhala has no foreign letters", foreign_letters(CLEAN_SI, "si") == "")
check("clean English has no foreign letters", foreign_letters(CLEAN_EN, "en") == "")
check("mixed Tamil reply is caught", foreign_letters(MIXED_TA, "ta") != "")
check("Tamil letters inside a Sinhala reply are caught", foreign_letters("හෙට டாக்டர්", "si") != "")
check("Sinhala letters inside an English reply are caught", foreign_letters("Dr. සුනිල්", "en") != "")

stripped = strip_foreign_words(MIXED_TA, "ta")
print("   stripped:", stripped)
check("last resort keeps only Tamil words", foreign_letters(stripped, "ta") == "" and "5:00" in stripped)

reply, note = fix_mixed_script(CLEAN_TA, "ta", allow_cloud=False)
check("a clean reply is not changed", reply == CLEAN_TA and note == "")

reply, note = fix_mixed_script(MIXED_TA, "ta", allow_cloud=False)
check("without Gemini the bad words are removed", foreign_letters(reply, "ta") == "" and note)

if LLM_PROVIDER == "gemini" and GEMINI_API_KEY:
    reply, note = fix_mixed_script(MIXED_TA, "ta", allow_cloud=True)
    print("   rewritten:", reply, f"({note})")
    check("Gemini rewrites it in pure Tamil, keeping the time",
          foreign_letters(reply, "ta") == "" and "5" in reply)
else:
    print("(skipped the Gemini rewrite test: no API key)")

print(f"\n✅ ALL {passed} SCRIPT GUARD TESTS PASSED")
