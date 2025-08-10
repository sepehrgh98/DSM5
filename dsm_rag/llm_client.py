# dsm_rag/llm_client.py
from __future__ import annotations
import os, time, json, math
from typing import List, Dict, Any, Optional, Tuple
import google.generativeai as genai

# If using OpenAI (Responses API)
try:
    from openai import OpenAI as _OpenAI
    _HAS_OPENAI = True
except Exception:
    _HAS_OPENAI = False

# If using Azure OpenAI (same SDK, different client/env)
try:
    from openai import AzureOpenAI as _AzureOpenAI
    _HAS_AZURE = True
except Exception:
    _HAS_AZURE = False


# ---------- Provider-agnostic Interface ----------
class LLMClient:
    """
    Minimal interface used by the pipeline.
    Implement one of the concrete classes below and pass it to pipeline.process_file.
    """
    def complete_text(self, system: str, user: str,
                      max_tokens: int = 1600, temperature: float = 0.1) -> str:
        raise NotImplementedError

    def complete_json(self, system: str, user: str,
                      max_tokens: int = 1500, temperature: float = 0.2) -> str:
        raise NotImplementedError


# ---------- Shared retry/backoff helper ----------
def _with_retries(func, *, tries: int = 4, base_delay: float = 1.0, max_delay: float = 10.0):
    last_err = None
    for attempt in range(1, tries + 1):
        try:
            return func()
        except Exception as e:
            last_err = e
            if attempt == tries:
                break
            sleep_s = min(max_delay, base_delay * (2 ** (attempt - 1)))
            time.sleep(sleep_s)
    raise last_err


# dsm_rag/llm_client.py
import os
import google.generativeai as genai

class GeminiClient:
    def __init__(self, model=None):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY")
        genai.configure(api_key=api_key, transport="rest")
        self.model_name = model or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        self.model = genai.GenerativeModel(self.model_name)

    def summarize_text(self, text: str, max_words: int = 150) -> str:
        prompt = (
            f"Summarize the following DSM-5 disorder content in about {max_words} words. "
            f"Retain clinical richness; avoid bullet lists.\n\n{text}"
        )
        resp = self.model.generate_content(
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 256},
        )
        return (resp.text or "").strip()

    def complete_text(self, prompt: str, max_output_tokens: int = 32, temperature: float = 0.1) -> str:
        """Free-form generation (no summarization wrapper)."""
        resp = self.model.generate_content(
            prompt,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            },
        )
        return (resp.text or "").strip()

# ---------- OpenAI (Responses API) ----------
class OpenAIClient(LLMClient):
    """
    Uses the OpenAI Responses API with JSON mode for complete_json.
    Env:
      OPENAI_API_KEY
      OPENAI_MODEL_TEXT  (free-form; e.g., 'gpt-4.1-mini' or similar)
      OPENAI_MODEL_JSON  (JSON-mode capable; can be same as text)
      OPENAI_REQ_TIMEOUT (seconds; optional)
    """
    def __init__(self,
                 model_text: Optional[str] = None,
                 model_json: Optional[str] = None,
                 timeout: Optional[float] = None):
        if not _HAS_OPENAI:
            raise RuntimeError("openai SDK not installed. pip install openai")

        self.client = _OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", None),
            timeout=timeout or float(os.getenv("OPENAI_REQ_TIMEOUT", "60"))
        )
        self.model_text = model_text or os.getenv("OPENAI_MODEL_TEXT", "gpt-4o-mini")
        self.model_json = model_json or os.getenv("OPENAI_MODEL_JSON", self.model_text)

    def _messages(self, system: str, user: str) -> List[Dict[str, str]]:
        return [{"role": "system", "content": system},
                {"role": "user", "content": user}]

    def complete_text(self, system: str, user: str,
                      max_tokens: int = 1600, temperature: float = 0.1) -> str:
        def _call():
            resp = self.client.chat.completions.create(
                model=self.model_text,
                messages=self._messages(system, user),
                temperature=temperature,
                max_tokens=max_tokens
            )
            return resp.choices[0].message.content or ""
        return _with_retries(_call)

    def complete_json(self, system: str, user: str,
                      max_tokens: int = 1500, temperature: float = 0.2) -> str:
        """
        Force JSON output via response_format if supported.
        Fallback: prepend/append strict reminder.
        """
        def _call():
            # Try JSON mode first
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_json,
                    messages=self._messages(system, user),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                text = resp.choices[0].message.content or ""
                # quick sanity check:
                json.loads(text)  # raises if invalid
                return text
            except Exception:
                # Fallback without response_format, but insist on JSON
                strict_user = user + "\n\nReturn ONLY a single valid JSON object. No prose."
                resp = self.client.chat.completions.create(
                    model=self.model_json,
                    messages=self._messages(system, strict_user),
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return resp.choices[0].message.content or ""
        return _with_retries(_call)


# ---------- Azure OpenAI ----------
class AzureOpenAIClient(LLMClient):
    """
    Uses Azure OpenAI (Chat Completions).
    Env:
      AZURE_OPENAI_API_KEY
      AZURE_OPENAI_ENDPOINT
      AZURE_OPENAI_API_VERSION (e.g., '2024-06-01')
      AZURE_OPENAI_DEPLOYMENT_TEXT  (chat deployment for free-form)
      AZURE_OPENAI_DEPLOYMENT_JSON  (chat deployment with JSON mode; can be same)
      AZURE_OPENAI_REQ_TIMEOUT (seconds; optional)
    """
    def __init__(self,
                 dep_text: Optional[str] = None,
                 dep_json: Optional[str] = None,
                 timeout: Optional[float] = None):
        if not _HAS_AZURE:
            raise RuntimeError("openai SDK not installed or missing AzureOpenAI. pip install openai")

        self.client = _AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
            timeout=timeout or float(os.getenv("AZURE_OPENAI_REQ_TIMEOUT", "60"))
        )
        self.dep_text = dep_text or os.getenv("AZURE_OPENAI_DEPLOYMENT_TEXT")
        self.dep_json = dep_json or os.getenv("AZURE_OPENAI_DEPLOYMENT_JSON", self.dep_text)
        if not self.dep_text:
            raise ValueError("Set AZURE_OPENAI_DEPLOYMENT_TEXT in env.")
        if not self.dep_json:
            raise ValueError("Set AZURE_OPENAI_DEPLOYMENT_JSON in env (can match TEXT).")

    def _messages(self, system: str, user: str) -> List[Dict[str, str]]:
        return [{"role": "system", "content": system},
                {"role": "user", "content": user}]

    def complete_text(self, system: str, user: str,
                      max_tokens: int = 1600, temperature: float = 0.1) -> str:
        def _call():
            resp = self.client.chat.completions.create(
                model=self.dep_text,
                messages=self._messages(system, user),
                temperature=temperature,
                max_tokens=max_tokens
            )
            return resp.choices[0].message.content or ""
        return _with_retries(_call)

    def complete_json(self, system: str, user: str,
                      max_tokens: int = 1500, temperature: float = 0.2) -> str:
        def _call():
            # Prefer JSON mode when available in your deployment/model
            try:
                resp = self.client.chat.completions.create(
                    model=self.dep_json,
                    messages=self._messages(system, user),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                text = resp.choices[0].message.content or ""
                json.loads(text)
                return text
            except Exception:
                strict_user = user + "\n\nReturn ONLY a single valid JSON object. No prose."
                resp = self.client.chat.completions.create(
                    model=self.dep_json,
                    messages=self._messages(system, strict_user),
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return resp.choices[0].message.content or ""
        return _with_retries(_call)


if __name__ == "__main__":
    cli = GeminiClient()
    sample_text = "Generalized Anxiety Disorder is characterized by excessive anxiety and worry occurring more days than not for at least 6 months..."
    print(cli.summarize_text(sample_text))
