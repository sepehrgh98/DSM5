# run_pipeline.py — Ollama (GPU) + Qdrant pipeline (robust JSON, warm-up, watchdog)

from __future__ import annotations

import os
import re
import json
import time
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import orjson
from dotenv import load_dotenv
from tqdm import tqdm
import requests
from requests.adapters import HTTPAdapter, Retry
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from sentence_transformers import SentenceTransformer
import torch

from prompts import SUMMARIZE_PROMPT
from utils import SummOutput, robust_validate, chunk_summary, sha1

# -------------------- env & dirs --------------------
load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "/speed-scratch/se_gham/DSM5/DSM5/dsm5_local_llm/data/classes"))
OUT_DIR  = Path(os.getenv("OUT_DIR",  "/speed-scratch/se_gham/DSM5/DSM5/dsm5_local_llm/outputs"))
SUM_OUT  = OUT_DIR / "summaries_jsonl"
LOG_DIR  = OUT_DIR / "logs"
OUT_DIR.mkdir(exist_ok=True); SUM_OUT.mkdir(parents=True, exist_ok=True); LOG_DIR.mkdir(parents=True, exist_ok=True)

# Embeddings
EMBED_MODEL  = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_BATCH  = int(os.getenv("EMBED_BATCH_SIZE", "64"))
DEVICE_PREF  = os.getenv("DEVICE", "auto")  # "auto" | "cuda" | "cpu"

# Qdrant
QDRANT_URL     = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
Q_COLLECTION   = os.getenv("QDRANT_COLLECTION", "dsm5_summaries_v1")

# Ollama / API endpoints + performance knobs
# Normalize to full URL form once; tolerate host:port input.
OLLAMA_HOST = (os.getenv("OPENAI_BASE_URL") or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
if not re.match(r"^https?://", OLLAMA_HOST):
    OLLAMA_HOST = "http://" + OLLAMA_HOST
OLLAMA_HOST = OLLAMA_HOST.rstrip("/")

MODEL_NAME  = os.getenv("MODEL_NAME", "llama3.1:8b")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
MAX_TOKENS  = int(os.getenv("MAX_TOKENS", "500"))            # tighter default for JSON tasks
NUM_CTX     = int(os.getenv("NUM_CTX", "4096"))
NUM_THREAD  = min(int(os.getenv("NUM_THREAD", str(os.cpu_count() or 32))), 32)
NUM_BATCH   = int(os.getenv("NUM_BATCH", "128"))
# NUM_GPU_LAYERS = int(os.getenv("NUM_GPU_LAYERS", "20"))    # optional; usually auto
EXTRA_OLLAMA_OPTIONS = os.getenv("OLLAMA_OPTIONS_JSON")

# Robustness knobs
REQUEST_TIMEOUT   = float(os.getenv("LLM_TIMEOUT", "180"))
MAX_PROMPT_CHARS  = int(os.getenv("MAX_PROMPT_CHARS", "3000"))
PREVIEW           = os.getenv("PREVIEW", "0") == "1"
PREVIEW_N         = int(os.getenv("PREVIEW_N", "3"))
DRY_RUN           = os.getenv("DRY_RUN", "0") == "1"
PULL_IF_MISSING   = os.getenv("OLLAMA_PULL_IF_MISSING", "1") == "1"

# -------------------- util log --------------------
def _log(msg: str) -> None:
    print(msg, flush=True)

def _s(x) -> str:
    if x is None:
        return ""
    s = x if isinstance(x, str) else str(x)
    return s.replace("{", "{{").replace("}", "}}").strip()

def _clip(x, n: int) -> str:
    return _s(x)[:n]

# -------------------- device pick --------------------
def pick_device() -> str:
    if DEVICE_PREF == "cpu":  return "cpu"
    if DEVICE_PREF == "cuda": return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"

def embedder() -> Tuple[SentenceTransformer, int]:
    dev = pick_device()
    _log(f"[embedder] Using device: {dev}")
    model = SentenceTransformer(EMBED_MODEL, device=dev)
    return model, model.get_sentence_embedding_dimension()

# -------------------- HTTP session --------------------
def _session() -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=5, backoff_factor=0.5,
        status_forcelist=(408, 409, 429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST", "HEAD"])
    )
    s.mount("http://", HTTPAdapter(max_retries=retries))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers.update({"User-Agent": "dsm5-pipeline/1.0"})
    return s

HTTP = _session()

# -------------------- Ollama helpers --------------------
def _ollama_options() -> Dict[str, Any]:
    base = {
        "temperature": TEMPERATURE if TEMPERATURE is not None else 0.0,
        "num_predict": MAX_TOKENS,
        "num_thread": NUM_THREAD,
        "num_batch": min(NUM_BATCH, 128),   # avoid 512 on cold start (your log showed 512)
        "num_ctx": min(NUM_CTX, 4096),
        # "num_gpu_layers": NUM_GPU_LAYERS,
    }
    if EXTRA_OLLAMA_OPTIONS:
        try:
            base.update(orjson.loads(EXTRA_OLLAMA_OPTIONS))
        except Exception as e:
            _log(f"[warn] Could not parse OLLAMA_OPTIONS_JSON: {e}")
    _log(f"[ollama options] {base}")
    return base

def _ollama_healthcheck() -> None:
    r = HTTP.get(f"{OLLAMA_HOST}/api/tags", timeout=15)
    r.raise_for_status()

def _ollama_pull_if_needed() -> None:
    if not PULL_IF_MISSING:
        return
    _log(f"[ollama] Ensuring model present: {MODEL_NAME}")
    r = HTTP.post(
        f"{OLLAMA_HOST}/api/pull",
        json={"name": MODEL_NAME, "stream": False},
        timeout=REQUEST_TIMEOUT
    )
    if r.status_code not in (200, 201):
        _log(f"[warn] pull returned status {r.status_code}: {r.text[:300]}")

def _ollama_warmup() -> None:
    try:
        warm_opts = {
            "num_predict": 1,                 # tiniest possible work
            "temperature": 0,
            "num_batch": min(NUM_BATCH, 32),  # small to cut init cost
            "num_ctx": min(NUM_CTX, 1024),
            "num_thread": NUM_THREAD,
        }
        r = HTTP.post(f"{OLLAMA_HOST}/api/generate",
                      json={"model": MODEL_NAME, "prompt": "OK", "stream": False, "options": warm_opts},
                      timeout=300)            # <<< was 30–120; give MIG plenty of time
        r.raise_for_status()
        _log("[ollama] warm-up complete")
        # try to pin the runner in RAM for a bit
        try:
            HTTP.post(f"{OLLAMA_HOST}/api/keepalive", json={"model": MODEL_NAME, "ttl": "10m"}, timeout=5)
        except Exception:
            pass
    except Exception as e:
        _log(f"[ollama] warm-up skipped: {e}")


def check_ollama_gpu(model_name: str):
    # Query model info
    try:
        r = HTTP.post(f"{OLLAMA_HOST}/api/show", json={"name": model_name}, timeout=10)
        r.raise_for_status()
        info = r.json()
        print("[Ollama] /api/show:", json.dumps(info, indent=2)[:2000])
        text = json.dumps(info).lower()
        if "cuda" in text or '"library":"cuda"' in text:
            print("✅ Ollama reports CUDA/CUDA-related metadata.")
        else:
            print("⚠️ No explicit CUDA hint in /api/show response.")
    except Exception as e:
        print(f"⚠️ Could not query Ollama /api/show at {OLLAMA_HOST}: {e}")

    # See if an Ollama process is currently on the GPU
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        out = res.stdout.strip()
        if any("ollama" in line.lower() for line in out.splitlines()):
            print("✅ GPU process found for Ollama:\n", out)
        else:
            print("⚠️ No Ollama process shown by nvidia-smi (maybe idle or not yet generating).")
    except FileNotFoundError:
        print("⚠️ nvidia-smi not found in PATH.")

# -------------------- LLM (Ollama) --------------------
class LLMError(RuntimeError): ...
class LLMBadJSON(RuntimeError): ...

def _native_chat_json(prompt: str, system: Optional[str]) -> Dict[str, Any]:
    """Streaming JSON mode with hard watchdog."""
    url = f"{OLLAMA_HOST}/api/chat"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "system", "content": "Respond with ONLY a single valid JSON object. No prose."})
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": True,
        "format": "json",
        "options": _ollama_options(),
    }

    t0 = time.time()
    hard_cap_s = min(max(int(REQUEST_TIMEOUT) - 5, 40), 360)

    buf: List[str] = []
    with HTTP.post(url, json=body, stream=True, timeout=(15, max(REQUEST_TIMEOUT, 60))) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            # Streamed lines are JSON objects
            try:
                obj = orjson.loads(line)
            except Exception:
                continue

            msg = obj.get("message", {})
            chunk = msg.get("content")
            if chunk:
                buf.append(chunk)

            if obj.get("done"):
                break

            if (time.time() - t0) > hard_cap_s:
                raise LLMError(f"stream timeout after {hard_cap_s}s")

    content = "".join(buf).strip()
    if content.startswith("{") and content.endswith("}"):
        try:
            return orjson.loads(content)
        except Exception:
            pass
    try:
        return orjson.loads(content.rstrip(", \n\r\t"))
    except Exception as e:
        raise LLMBadJSON(f"Model did not return JSON: {content[:500]}") from e

def _native_chat_json_blocking(prompt: str, system: Optional[str]) -> Dict[str, Any]:
    """Non-streaming JSON mode (often more stable)."""
    url = f"{OLLAMA_HOST}/api/chat"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "system", "content": "Respond with ONLY a single valid JSON object. No prose."})
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,            # blocking
        "format": "json",
        "options": _ollama_options() | {"num_predict": min(MAX_TOKENS, 600)},
    }
    r = HTTP.post(url, json=body, timeout=max(REQUEST_TIMEOUT, 180))
    if r.status_code != 200:
        raise LLMError(f"/api/chat blocking bad status {r.status_code}: {r.text[:400]}")
    data = r.json()
    content = data.get("message", {}).get("content", "")
    try:
        return orjson.loads(content)
    except Exception as e:
        raise LLMBadJSON(f"Blocking chat returned non-JSON: {content[:400]}") from e

def _openai_compat_chat(prompt: str, system: Optional[str]) -> Dict[str, Any]:
    """Final fallback: OpenAI-compatible endpoint."""
    url = f"{OLLAMA_HOST}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "system", "content": "Respond with ONLY a single valid JSON object. No prose."})
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "response_format": {"type": "json_object"},
        "stream": False,
        "options": _ollama_options(),
    }
    resp = HTTP.post(url, headers=headers, data=orjson.dumps(body), timeout=REQUEST_TIMEOUT)
    if resp.status_code != 200:
        raise LLMError(f"OpenAI-compat bad status {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    try:
        return orjson.loads(content)
    except Exception as e:
        raise LLMBadJSON(f"Model did not return JSON: {content[:300]}") from e

@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=12),
    retry=retry_if_exception_type((LLMError, requests.exceptions.RequestException)),
)
def call_llm_json_ollama(prompt: str, system: Optional[str] = None) -> Dict[str, Any]:
    try:
        return _native_chat_json(prompt, system)
    except Exception as e1:
        _log(f"[warn] stream JSON failed ({type(e1).__name__}): {e1}; trying blocking JSON")
        try:
            return _native_chat_json_blocking(prompt, system)
        except Exception as e2:
            _log(f"[warn] blocking JSON failed ({type(e2).__name__}): {e2}; trying OpenAI-compat")
            return _openai_compat_chat(prompt, system)

# -------------------- pipeline steps --------------------
def summarize_item(item: Dict[str, Any]) -> SummOutput:
    _log(f"Processing {item.get('Disorder')}")
    content = _clip(item.get("Content"), MAX_PROMPT_CHARS)
    prompt = SUMMARIZE_PROMPT.format(
        subcategory=_s(item.get("Subcategory")),
        code=_s(item.get("Code")) or "N/A",
        disorder=_s(item.get("Disorder")),
        content=_s(content),
    )

    # quick probe to ensure active generation & warmed kernels
    try:
        probe_opts = {"num_predict": 1, "temperature": 0, "num_batch": min(NUM_BATCH, 32), "num_ctx": min(NUM_CTX, 1024)}
        HTTP.post(f"{OLLAMA_HOST}/api/generate",
                json={"model": MODEL_NAME, "prompt": "OK", "stream": False, "options": probe_opts},
                timeout=240).raise_for_status()

        probe.raise_for_status()
    except Exception as e:
        _log(f"[probe] generate failed: {e}")


    # Optional diagnostic once per item (can be commented if too noisy)
    check_ollama_gpu(os.getenv("MODEL_NAME", MODEL_NAME))

    data = call_llm_json_ollama(prompt)
    return robust_validate(data)

def upsert_chunks(client: QdrantClient, embed: SentenceTransformer, base_payload: Dict[str, Any], chunks):
    if DRY_RUN:
        _log("[DRY_RUN] Skipping embedding + Qdrant upsert")
        return
    texts = [c["text"] for c in chunks]
    vecs = embed.encode(
        texts,
        batch_size=EMBED_BATCH,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    points = []
    for c, v in zip(chunks, vecs):
        pid = sha1(base_payload["uid"] + "|" + c["role"] + "|" + c["text"][:128])
        payload = dict(base_payload)
        payload.update({"role": c["role"], "text": c["text"]})
        points.append(PointStruct(id=pid, vector=v, payload=payload))
    client.upsert(collection_name=Q_COLLECTION, points=points)

def log_error(uid: str, err: Exception, extra: Dict[str, Any] = None):
    rec = {"uid": uid, "error": str(err)}
    if extra:
        rec.update(extra)
    with (LOG_DIR / "summ_errors.log").open("ab") as ef:
        ef.write(orjson.dumps(rec) + b"\n")

def process_file(path: Path, embed: Optional[SentenceTransformer], client: Optional[QdrantClient]):
    _log(f"\n=== Processing file: {path.name} ===")
    out_path = SUM_OUT / path.name
    with path.open("rb") as f_in, out_path.open("ab") as f_out:
        for idx, raw in enumerate(tqdm(f_in, desc=f"Summarizing {path.name}"), start=1):
            obj = orjson.loads(raw)
            subcat = _s(obj.get("Subcategory"))
            code   = _s(obj.get("Code"))
            dis    = _s(obj.get("Disorder"))
            base_id = f"{subcat}|{dis}".strip() or _clip(obj.get("Content"), 160)
            uid = sha1(base_id)
            if not (subcat or dis):
                log_error("SKIPPED_EMPTY_KEYS", ValueError("Missing Subcategory & Disorder"), {"raw": obj})
                continue
            try:
                _log(f"[{path.name} #{idx}] summarizing uid={uid} | dis={dis or 'N/A'} | code={code or 'N/A'}")
                s = summarize_item(obj)
            except LLMBadJSON as e:
                log_error(uid, e, {"type": "bad_json"})
                _log(f"[{path.name} #{idx}] BAD_JSON: {e}")
                continue
            except Exception as e:
                log_error(uid, e, {"type": "llm_or_other"})
                _log(f"[{path.name} #{idx}] ERROR: {e}")
                continue
            out_obj = s.model_dump()
            out_obj["uid"] = uid
            out_obj["code"] = _s(out_obj.get("code"))
            out_obj["has_code"] = bool(out_obj["code"])
            f_out.write(orjson.dumps(out_obj) + b"\n")

            if PREVIEW and idx <= PREVIEW_N:
                _log("\n----- SUMMARY PREVIEW -----")
                _log(orjson.dumps(out_obj, option=orjson.OPT_INDENT_2).decode())

            chunks = chunk_summary(s)
            if PREVIEW and idx <= PREVIEW_N:
                _log("----- CHUNKS PREVIEW -----")
                for i, c in enumerate(chunks, 1):
                    head = c["text"][:500]
                    _log(f"[chunk {i}] role={c['role']}\n{head}{'...' if len(c['text'])>500 else ''}")

            base_payload = {
                "uid": uid,
                "disorder": s.disorder,
                "subcategory": s.subcategory,
                "source_file": path.name,
                "embedding_model": EMBED_MODEL,
                "llm_model": MODEL_NAME,
                "has_code": bool(_s(s.code)),
            }
            if _s(s.code):
                base_payload["code"] = _s(s.code)

            # Enable when ready to upsert:
            # upsert_chunks(client, embed, base_payload, chunks)

def main():
    os.environ["PYTHONUNBUFFERED"] = "1"
    _log("start ...")
    _log(str(DATA_DIR.resolve()))
    try:
        _ollama_healthcheck()
        _ollama_pull_if_needed()
        _ollama_warmup()
    except Exception as e:
        _log(f"[ollama] health/pull/warmup failed: {e}")
        raise

    files = sorted(DATA_DIR.glob("*.jsonl"))
    if not files:
        _log("No input JSONL files found. Exiting.")
        return

    if DRY_RUN:
        _log("[DRY_RUN] Not initializing embeddings/Qdrant")
        embed, client = None, None
    else:
        embed, dim = embedder()
        client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=60,
            prefer_grpc=False,
        )
        ensure_collection(client, dim)

    for jf in files:
        process_file(jf, embed, client)

# -------------------- Qdrant collection ensure --------------------
def ensure_collection(client: QdrantClient, dim: int):
    existing = [c.name for c in client.get_collections().collections]
    if Q_COLLECTION not in existing:
        _log(f"[qdrant] Creating collection {Q_COLLECTION} (dim={dim}, COSINE)")
        client.recreate_collection(
            collection_name=Q_COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
    else:
        _log(f"[qdrant] Collection {Q_COLLECTION} exists")

if __name__ == "__main__":
    main()
