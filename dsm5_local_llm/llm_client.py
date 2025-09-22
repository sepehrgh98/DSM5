import os, time, orjson, requests
from typing import Any, Dict
from dotenv import load_dotenv
load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER","openai_compatible").lower()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL","http://127.0.0.1:8000").rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME","Qwen/Qwen2.5-7B-Instruct-AWQ")
TEMPERATURE = float(os.getenv("TEMPERATURE","0.1"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS","1200"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY","")

def wait_for_server(timeout=180, interval=3) -> None:
    """Poll the OpenAI-compatible /v1/models endpoint until ready."""
    url = f"{OPENAI_BASE_URL}/v1/models"
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(interval)
    raise RuntimeError("LLM server did not become ready in time.")

def call_llm_json(prompt: str) -> Dict[str, Any]:
    """OpenAI-compatible Chat Completions with JSON response_format."""
    url = f"{OPENAI_BASE_URL}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if LLM_PROVIDER == "openai":
        headers["Authorization"] = f"Bearer {OPENAI_API_KEY}"
    payload = {
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "response_format": {"type":"json_object"},
        "messages": [
            {"role":"system","content":"Return ONLY valid JSON. No prose."},
            {"role":"user","content": prompt}
        ]
    }
    r = requests.post(url, headers=headers, json=payload, timeout=300)
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    # Ensure valid JSON
    return orjson.loads(content)
