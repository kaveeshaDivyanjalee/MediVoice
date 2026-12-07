"""
STEP 6 test - check the "mouth" (TTS) and "ears" (STT) for all 3 languages.
Run:   python -m scripts.test_speech

It creates 3 WAV files in the outputs/ folder (play them to hear each voice),
then feeds each file back into the speech recogniser to see if it understands.
This is a quick "round-trip" check, not an accuracy benchmark.
"""
from pathlib import Path

from app.stt import SpeechToText
from app.tts import TextToSpeech

SAMPLES = {
    "en": "Hello, welcome to the clinic. How can I help you today?",
    "si": "ආයුබෝවන්. ඔබට කුමන වෛද්‍යවරයාව හමුවීමට අවශ්‍යද?",
    "ta": "வணக்கம். நீங்கள் எந்த மருத்துவரைப் பார்க்க விரும்புகிறீர்கள்?",
}


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    tts, stt = TextToSpeech(), SpeechToText()

    for lang, text in SAMPLES.items():
        print(f"\n=== {lang} ===")
        speech = tts.synthesize(text, lang)
        path = out_dir / f"sample_{lang}.wav"
        path.write_bytes(speech["wav"])
        print(f"TTS  {speech['tts_ms']} ms -> {path}")

        heard = stt.transcribe(speech["wav"], "auto")
        print(f"STT  {heard['stt_ms']} ms, detected={heard['language']} ({heard['confidence']})")
        print(f"     original: {text}")
        print(f"     heard   : {heard['text']}")

    print("\n✅ Done. Open the outputs/ folder and play the WAV files.")


if __name__ == "__main__":
    main()
