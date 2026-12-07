"""
gemini.py - Shared connection to Google Gemini (cloud mode).

Used by agent.py (the brain) and stt.py (the ears). The API key is read from
the GEMINI_API_KEY environment variable or from the medivoice/.env file.

Free tier note: Google limits requests per minute and per day. When a limit is
reached, Gemini returns an error and the app falls back to the local models
(if FALLBACK_TO_LOCAL is true).
"""
import re
import time

from app.config import GEMINI_API_KEY, GEMINI_MODEL

MAX_RETRY_WAIT_S = 15           # never make the patient wait longer than this for a retry
_client = None
_thinking_supported = True      # turned off if the model rejects the setting


def get_client():
    """Create the Gemini client once and reuse it."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to medivoice/.env")
        from google import genai
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def generate(contents, config_kwargs: dict):
    """Call Gemini. If the PER-MINUTE free limit is hit (error 429), wait the few
    seconds Google asks for and try once more - much faster than falling back to
    the slow local model. A daily limit or other errors are raised at once."""
    try:
        return _generate_once(contents, config_kwargs)
    except Exception as err:  # noqa: BLE001
        text = str(err)
        if not ("429" in text or "RESOURCE_EXHAUSTED" in text) or "PerDay" in text:
            raise
        match = re.search(r"retryDelay['\": ]+(\d+(?:\.\d+)?)s", text)
        wait = min(float(match.group(1)) if match else 5.0, MAX_RETRY_WAIT_S)
        print(f"[Gemini] Per-minute limit reached - waiting {wait:.0f}s and trying again.")
        time.sleep(wait)
        return _generate_once(contents, config_kwargs)


def _generate_once(contents, config_kwargs: dict):
    """Call Gemini with the lowest thinking level (fastest replies).
    Some models do not accept a thinking setting - then we retry without it,
    and remember that, so the quota is not wasted twice."""
    global _thinking_supported
    from google.genai import types

    client = get_client()
    if _thinking_supported:
        try:
            return client.models.generate_content(
                model=GEMINI_MODEL, contents=contents,
                config=types.GenerateContentConfig(
                    **config_kwargs,
                    thinking_config=types.ThinkingConfig(thinking_level="minimal")))
        except Exception as err:  # noqa: BLE001
            if "think" not in str(err).lower():
                raise
            _thinking_supported = False
            print(f"[Gemini] Model does not accept thinking_level; continuing without it.")
    return client.models.generate_content(
        model=GEMINI_MODEL, contents=contents,
        config=types.GenerateContentConfig(**config_kwargs))


def short_error(err: Exception) -> str:
    """A one-line reason for logs and the UI (quota, key, network...)."""
    text = str(err)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "Gemini free quota reached (rate limit)"
    if "API key" in text or "401" in text or "403" in text or "PERMISSION_DENIED" in text:
        return "Gemini API key is invalid or not allowed"
    if "404" in text or "NOT_FOUND" in text:
        return f"Gemini model '{GEMINI_MODEL}' not found - check GEMINI_MODEL"
    return f"Gemini error: {text[:160]}"
