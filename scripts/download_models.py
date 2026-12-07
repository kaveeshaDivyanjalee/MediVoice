"""
STEP 5 - download all speech models ONCE (needs internet only this one time).
Run:   python -m scripts.download_models

It simply loads every model the same way the app does, so only the files
the app really needs are downloaded (into your Hugging Face cache folder).
After this, everything works offline.
Total download is roughly 2-3 GB, so use a good connection.
"""
from app.stt import SpeechToText
from app.tts import TextToSpeech


def main():
    print("Downloading + loading the EARS (speech-to-text) ...")
    SpeechToText().preload()
    print("Downloading + loading the MOUTH (text-to-speech) ...")
    TextToSpeech().preload()
    print("\n✅ All models downloaded. You can now work offline.")


if __name__ == "__main__":
    main()
