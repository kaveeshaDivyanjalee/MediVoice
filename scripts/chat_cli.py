"""
STEP 4 test - talk to the agent by TYPING in the terminal (no voice yet).
Run:   python -m scripts.chat_cli

This checks the "brain" (Ollama LLM) + "hands" (tools) together.
Type in English, Sinhala or Tamil. Type 'quit' to stop.
"""
import re

from app.agent import ClinicAgent, check_brain
from app.database import init_db


def detect_script(text: str) -> str:
    if re.search(r"[඀-෿]", text):
        return "si"
    if re.search(r"[஀-௿]", text):
        return "ta"
    return "en"


def main():
    init_db()
    status = check_brain()
    print(status)
    if status["provider"] == "gemini":
        if not status["gemini_key_set"]:
            print("\n❌ Add GEMINI_API_KEY to medivoice/.env (see .env.example)")
            return
    elif not status.get("ollama_running") or not status.get("model_downloaded"):
        print("\n❌ Start Ollama and run:  ollama pull", status["model"])
        return

    agent = ClinicAgent()
    print("\nMediVoice text chat. Type 'quit' to exit.\n")
    while True:
        text = input("You: ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        lang = detect_script(text)
        out = agent.respond("cli", text, lang)
        for t in out["tools"]:
            print(f"   🔧 {t['tool']}({t['args']})")
        print(f"Bot [{lang}, {out['llm_ms']} ms]: {out['reply']}\n")


if __name__ == "__main__":
    main()
