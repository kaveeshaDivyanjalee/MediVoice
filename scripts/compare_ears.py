"""
Compare the "ears" on YOUR OWN recordings: Gemini vs the local fine-tuned models.
Run:   python -m scripts.compare_ears            (all saved clips)
       python -m scripts.compare_ears 5          (only the 5 newest clips)

Every voice message you send in the app is saved in outputs/clips/ (a .wav file
plus a .json with what was heard). This script runs each clip through BOTH:
    * Gemini   (cloud)  - uses 1 free-tier request per clip
    * local    (faster-whisper for English, SinhaSpeech / Tamil Whisper models)
and prints them side by side, with the time each took. You know what you said,
so you can judge which model heard it correctly.
"""
import json
import sys
import time

from app.config import GEMINI_API_KEY
from app.stt import CLIPS_DIR, SpeechToText


def main():
    clips = sorted(CLIPS_DIR.glob("*.wav"), reverse=True)
    if len(sys.argv) > 1:
        clips = clips[: int(sys.argv[1])]
    if not clips:
        print(f"No clips yet. Send some voice messages in the app first ({CLIPS_DIR}).")
        return

    stt = SpeechToText()
    for wav_path in clips:
        info = json.loads(wav_path.with_suffix(".json").read_text(encoding="utf-8"))
        lang = info["language"]
        wav = wav_path.read_bytes()
        print(f"\n=== {wav_path.name}  (language: {lang}) ===")

        t0 = time.perf_counter()
        local = stt._transcribe_local(stt.load_audio(wav), lang)
        print(f"  local  {time.perf_counter() - t0:5.1f}s  {local['text']}")
        print(f"         [{local['ears']}]")

        if GEMINI_API_KEY:
            t0 = time.perf_counter()
            try:
                text, _ = stt._transcribe_gemini(wav, lang)
                print(f"  gemini {time.perf_counter() - t0:5.1f}s  {text}")
            except Exception as err:  # noqa: BLE001
                from app.gemini import short_error
                print(f"  gemini  failed: {short_error(err)}")
            time.sleep(4)          # stay under the free per-minute limit


if __name__ == "__main__":
    main()
