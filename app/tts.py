"""
tts.py - The "mouth": Text-to-Speech in three languages.

    English -> Kokoro-82M  (small, fast, natural; 2025-26 favourite open TTS)
               falls back to Meta MMS English if Kokoro is not installed
    Sinhala -> "Dilu" Piper voice (ONNX - very fast, works on any CPU)
    Tamil   -> Meta MMS Tamil (VITS model)

Every engine returns WAV bytes, so the rest of the app does not care
which engine made the sound. (Again: swappable parts!)
"""
import io
import time
import wave

import numpy as np
import soundfile as sf

from app.config import (KOKORO_VOICE, MODELS_DIR, PIPER_SINHALA_FILE, PIPER_SINHALA_REPO,
                        TTS_ENGLISH_FALLBACK, TTS_TAMIL_MODEL)


def _to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype="float32"), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def download_piper_sinhala() -> str:
    """Download the Dilu Sinhala Piper voice (.onnx + .onnx.json) into models/.
    Returns the local .onnx path. Only downloads the first time."""
    from huggingface_hub import hf_hub_download, list_repo_files

    local = MODELS_DIR / PIPER_SINHALA_FILE
    if local.exists() and local.with_suffix(".onnx.json").exists():
        return str(local)

    files = list_repo_files(PIPER_SINHALA_REPO)
    onnx_path = next(f for f in files if f.endswith(PIPER_SINHALA_FILE))
    json_path = next(f for f in files if f.endswith(PIPER_SINHALA_FILE + ".json"))
    for f in (onnx_path, json_path):
        downloaded = hf_hub_download(PIPER_SINHALA_REPO, f)
        target = MODELS_DIR / f.split("/")[-1]
        target.write_bytes(open(downloaded, "rb").read())
    return str(local)


class TextToSpeech:
    def __init__(self):
        self._kokoro = None
        self._kokoro_failed = False
        self._piper = None
        self._mms = {}            # model_id -> (model, tokenizer)

    # ----------------------------------------------------------- engines
    def _english(self, text: str) -> bytes:
        if not self._kokoro_failed:
            try:
                if self._kokoro is None:
                    from kokoro import KPipeline
                    print("[TTS] Loading Kokoro-82M ...")
                    self._kokoro = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
                chunks = [np.asarray(audio) for _, _, audio in self._kokoro(text, voice=KOKORO_VOICE)]
                if chunks:
                    return _to_wav_bytes(np.concatenate(chunks), 24000)
            except Exception as err:   # noqa: BLE001
                print(f"[TTS] Kokoro not available ({err}). Using MMS English instead.")
                self._kokoro_failed = True
        return self._mms_tts(TTS_ENGLISH_FALLBACK, text)

    def _sinhala(self, text: str) -> bytes:
        if self._piper is None:
            from piper import PiperVoice
            print("[TTS] Loading Dilu Sinhala Piper voice ...")
            self._piper = PiperVoice.load(download_piper_sinhala())
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            self._piper.synthesize_wav(text, wav_file)
        return buf.getvalue()

    def _mms_tts(self, model_id: str, text: str) -> bytes:
        import torch
        from transformers import AutoTokenizer, VitsModel
        if model_id not in self._mms:
            print(f"[TTS] Loading {model_id} ...")
            self._mms[model_id] = (VitsModel.from_pretrained(model_id),
                                   AutoTokenizer.from_pretrained(model_id))
        model, tokenizer = self._mms[model_id]
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**inputs).waveform[0].cpu().numpy()
        return _to_wav_bytes(waveform, model.config.sampling_rate)

    # ----------------------------------------------------------- public
    def preload(self):
        self.synthesize("Hello", "en")
        self.synthesize("ආයුබෝවන්", "si")
        self.synthesize("வணக்கம்", "ta")

    def synthesize(self, text: str, language: str) -> dict:
        start = time.perf_counter()
        if language == "si":
            wav = self._sinhala(text)
        elif language == "ta":
            wav = self._mms_tts(TTS_TAMIL_MODEL, text)
        else:
            wav = self._english(text)
        return {"wav": wav, "tts_ms": int((time.perf_counter() - start) * 1000)}
