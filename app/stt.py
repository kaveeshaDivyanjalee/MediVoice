"""
stt.py - The "ears": Speech-to-Text with automatic language detection.

Why three different models?
    Normal Whisper is good at English but weak at Sinhala and Tamil.
    So we use the best local model for EACH language:
        English -> faster-whisper "small"      (also used to DETECT the language)
        Sinhala -> SinhaSpeech fine-tuned Whisper (University of Moratuwa)
        Tamil   -> vasista22 fine-tuned Whisper Tamil
    This is the "swap each part separately" idea in practice.

Models are loaded LAZILY: the first time a language is used, it downloads
(only once) and loads. Later calls are fast.

Cloud mode (STT_PROVIDER = "gemini"):
    One Gemini call hears the audio and returns the transcript AND the language
    together - no second pass, no big local models on a slow CPU. If Gemini
    fails, the local Whisper models above are used as the fallback.
"""
import io
import json
import time

import numpy as np
import soundfile as sf

from app.config import (BASE_DIR, FALLBACK_TO_LOCAL, GEMINI_MODEL, MODELS_DIR, SAVE_VOICE_CLIPS,
                        STT_LOCAL_LANGUAGES, STT_PROVIDER, STT_SINHALA_MODEL, STT_TAMIL_MODEL,
                        WHISPER_EN_MODEL)

CLIPS_DIR = BASE_DIR / "outputs" / "clips"

GEMINI_STT_PROMPT = """Transcribe this audio exactly as spoken. It is a patient calling a clinic in Sri Lanka.
The speaker uses English, Sinhala or Tamil (sometimes mixed with English words).
Rules:
- Write Sinhala in Sinhala script and Tamil in Tamil script. Keep English words in English.
- Write only what was said. Do not translate, answer, or add anything.
- "language" is the main language spoken: "en", "si" or "ta".
- If nothing clear was said, return an empty text."""

GEMINI_STT_SCHEMA = {
    "type": "object",
    "properties": {
        "language": {"type": "string", "enum": ["en", "si", "ta"]},
        "text": {"type": "string"},
    },
    "required": ["language", "text"],
}

SAMPLE_RATE = 16000                     # Whisper expects 16 kHz mono audio
HF_LANGUAGE_NAME = {"si": "sinhala", "ta": "tamil"}


def _device():
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class SpeechToText:
    def __init__(self):
        self._fw = None            # faster-whisper model (English + language ID)
        self._hf = {}              # Hugging Face pipelines for "si" and "ta"
        self._no_language_arg = set()   # models that reject the "language" setting
        self._ct2 = {}             # fast int8 versions of the Sinhala/Tamil models

    # ----------------------------------------------------------- loading
    def _faster_whisper(self):
        if self._fw is None:
            from faster_whisper import WhisperModel
            device = "cuda" if _device().startswith("cuda") else "cpu"
            compute = "float16" if device == "cuda" else "int8"
            print(f"[STT] Loading faster-whisper '{WHISPER_EN_MODEL}' on {device} ...")
            self._fw = WhisperModel(WHISPER_EN_MODEL, device=device, compute_type=compute)
        return self._fw

    def _hf_pipeline(self, lang: str):
        if lang not in self._hf:
            import torch
            from transformers import pipeline
            model_id = STT_SINHALA_MODEL if lang == "si" else STT_TAMIL_MODEL
            print(f"[STT] Loading {model_id} ...")
            self._hf[lang] = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=_device(),
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
        return self._hf[lang]

    def _fast_model(self, lang: str):
        """The Sinhala/Tamil model converted to CTranslate2 int8 - the same fast engine
        faster-whisper uses. About 4x faster on a CPU than the normal Hugging Face
        version (measured: 35 s -> 8 s for a short Sinhala sentence on an i7 laptop).
        The conversion runs once and is saved in models/ct2-whisper-<lang>."""
        if lang not in self._ct2:
            from faster_whisper import WhisperModel
            model_id = STT_SINHALA_MODEL if lang == "si" else STT_TAMIL_MODEL
            out = MODELS_DIR / f"ct2-whisper-{lang}"
            if not (out / "model.bin").exists():
                from ctranslate2.converters import TransformersConverter
                print(f"[STT] Converting {model_id} to fast int8 format (one time) ...")
                try:
                    TransformersConverter(model_id, copy_files=[
                        "tokenizer_config.json", "preprocessor_config.json"]).convert(
                        str(out), quantization="int8", force=True)
                except Exception:  # noqa: BLE001  (some repos lack those files)
                    TransformersConverter(model_id).convert(str(out), quantization="int8", force=True)
            device = "cuda" if _device().startswith("cuda") else "cpu"
            print(f"[STT] Loading fast {model_id} ...")
            self._ct2[lang] = WhisperModel(str(out), device=device,
                                           compute_type="float16" if device == "cuda" else "int8")
        return self._ct2[lang]

    def preload(self):
        if STT_PROVIDER == "gemini":
            for lang in STT_LOCAL_LANGUAGES:     # only the models cloud mode really uses
                if lang in ("si", "ta"):
                    self._fast_model(lang)
            return
        self._faster_whisper()
        self._fast_model("si")
        self._fast_model("ta")

    # ----------------------------------------------------------- audio
    @staticmethod
    def load_audio(wav_bytes: bytes) -> np.ndarray:
        """WAV bytes -> float32 numpy array, mono, 16 kHz."""
        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if audio.ndim > 1:                       # stereo -> mono
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:                    # simple resample
            n = int(len(audio) * SAMPLE_RATE / sr)
            audio = np.interp(np.linspace(0, len(audio), n, endpoint=False),
                              np.arange(len(audio)), audio).astype("float32")
        return audio

    # ----------------------------------------------------------- language ID
    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        """Whisper can recognise ~99 languages. We keep only en / si / ta
        and pick the most likely one of those three."""
        _, _, all_probs = self._faster_whisper().detect_language(audio)
        probs = {code: p for code, p in all_probs if code in ("en", "si", "ta")}
        if not probs:
            return "en", 0.0
        best = max(probs, key=probs.get)
        total = sum(probs.values()) or 1.0
        return best, round(probs[best] / total, 2)

    # ----------------------------------------------------------- cloud ears
    @staticmethod
    def _transcribe_gemini(wav_bytes: bytes, language: str) -> tuple[str, str]:
        from google.genai import types

        from app.gemini import generate

        prompt = GEMINI_STT_PROMPT
        if language != "auto":
            prompt += f'\nThe language is "{language}".'
        response = generate(
            [types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"), prompt],
            dict(temperature=0.0, max_output_tokens=400,
                 response_mime_type="application/json", response_schema=GEMINI_STT_SCHEMA),
        )
        data = json.loads(response.text or "{}")
        lang = data.get("language", "en")
        if language != "auto":
            lang = language                     # the user's choice in the drop-down wins
        return (data.get("text") or "").strip(), lang if lang in ("en", "si", "ta") else "en"

    # ----------------------------------------------------------- transcribe
    def transcribe(self, wav_bytes: bytes, language: str = "auto") -> dict:
        """Main entry point. language = 'auto', 'en', 'si' or 'ta'."""
        start = time.perf_counter()
        audio = self.load_audio(wav_bytes)
        if len(audio) < SAMPLE_RATE * 0.3:
            return {"text": "", "language": language if language != "auto" else "en",
                    "confidence": 0.0, "stt_ms": 0}

        fallback_reason = None
        if STT_PROVIDER == "gemini":
            # Sinhala/Tamil chosen in the drop-down -> straight to the fine-tuned local model.
            if language in STT_LOCAL_LANGUAGES:
                result = self._transcribe_local(audio, language)
                result["stt_ms"] = int((time.perf_counter() - start) * 1000)
                return self._save_clip(wav_bytes, language, result)
            try:
                text, lang = self._transcribe_gemini(wav_bytes, language)
            except Exception as err:  # noqa: BLE001
                from app.gemini import short_error
                fallback_reason = short_error(err)
                print(f"[STT] {fallback_reason}")
                if not FALLBACK_TO_LOCAL:
                    raise
                print("[STT] Falling back to local Whisper.")
                start = time.perf_counter()
            else:
                result = {"text": text, "language": lang, "confidence": 1.0, "ears": GEMINI_MODEL}
                if lang in STT_LOCAL_LANGUAGES:
                    # Gemini found the language; the fine-tuned model writes the words.
                    local = self._transcribe_local(audio, lang)
                    result = {**local, "cloud_text": text,
                              "ears": f"{GEMINI_MODEL} (language) + {local['ears']}"}
                result["stt_ms"] = int((time.perf_counter() - start) * 1000)
                return self._save_clip(wav_bytes, language, result)

        result = self._transcribe_local(audio, language)
        result["stt_ms"] = int((time.perf_counter() - start) * 1000)
        result["fallback_reason"] = fallback_reason
        return self._save_clip(wav_bytes, language, result)

    @staticmethod
    def _save_clip(wav_bytes: bytes, selected: str, result: dict) -> dict:
        """Keep the recording + what was heard, so speech models can be compared later
        (python -m scripts.compare_ears). Stays on this computer; outputs/ is git-ignored."""
        if SAVE_VOICE_CLIPS and result.get("text"):
            CLIPS_DIR.mkdir(parents=True, exist_ok=True)
            stem = CLIPS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{result['language']}"
            stem.with_suffix(".wav").write_bytes(wav_bytes)
            info = {"selected_language": selected, **result}
            stem.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
        return result

    def _transcribe_local(self, audio: np.ndarray, language: str) -> dict:
        """The offline ears: faster-whisper + fine-tuned Sinhala/Tamil Whisper."""
        confidence = 1.0
        if language == "auto":
            language, confidence = self.detect_language(audio)

        if language == "en":
            segments, _ = self._faster_whisper().transcribe(
                audio, language="en", beam_size=1, vad_filter=True)
            text = " ".join(s.text.strip() for s in segments)
        else:
            try:
                segments, _ = self._fast_model(language).transcribe(
                    audio, language=language, beam_size=1, vad_filter=True)
                text = " ".join(s.text.strip() for s in segments)
            except Exception as err:  # noqa: BLE001
                print(f"[STT] Fast model failed ({err}); using the normal (slower) version.")
                text = self._transcribe_hf(audio, language)

        return {
            "text": text.strip(),
            "language": language,
            "confidence": confidence,
            "ears": (f"faster-whisper {WHISPER_EN_MODEL} (local)" if language == "en" else
                     f"{STT_SINHALA_MODEL if language == 'si' else STT_TAMIL_MODEL} (local)"),
        }

    def _transcribe_hf(self, audio: np.ndarray, language: str) -> str:
        """Slower backup: the original Hugging Face version of the Sinhala/Tamil model."""
        asr = self._hf_pipeline(language)
        out = None
        if language not in self._no_language_arg:
            try:
                # (the pipeline empties the dict it gets, so each call needs a new one)
                out = asr({"raw": audio, "sampling_rate": SAMPLE_RATE},
                          generate_kwargs={"language": HF_LANGUAGE_NAME[language],
                                           "task": "transcribe"})
            except (ValueError, TypeError):
                # Older model configs (e.g. the Tamil one) do not accept a language.
                # The model is fine-tuned on one language anyway. Remember, so the
                # failing call is not repeated on every message.
                self._no_language_arg.add(language)
        if out is None:
            out = asr({"raw": audio, "sampling_rate": SAMPLE_RATE})
        return out["text"]
