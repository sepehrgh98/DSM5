import requests
import sys

# Config
OLLAMA_HOST = "http://127.0.0.1:11434"
MODEL = "qwen2.5:3b"  # same model from your test script

def summarize_text(text: str) -> str:
    """Send text to Ollama and return the model's summary."""
    payload = {
        "model": MODEL,
        "prompt": f"Summarize the following text in 3 concise bullet points:\n\n{text}",
        "stream": False
    }
    resp = requests.post(f"{OLLAMA_HOST}/api/generate", json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "").strip()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_text = " ".join(sys.argv[1:])
    else:
        input_text = sys.stdin.read()

    summary = summarize_text(input_text)
    print("\n=== SUMMARY ===\n")
    print(summary)
