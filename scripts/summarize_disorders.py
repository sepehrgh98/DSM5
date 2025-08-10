# scripts/summarize_jsonl.py
# -*- coding: utf-8 -*-

"""
Diagnostic-first DSM-5 summarizer (RAG-ready, robust to empty/template outputs).

Input JSONL: one JSON object per line with DSM text in one of:
- "Content", "content", "text", "raw_text", or "body"

Optional metadata used for naming/filters/citations:
- "Disorder", "name", "title", "Subcategory", "section", "page_number", "source", "pdf", "file"

Output JSONL (original fields preserved) +:
- summary_md   : clinician-first markdown summary (diagnostic signal prioritized)
- embed_text   : criteria-centric plain text (prefixed "passage: " for E5)
- lexical_text : plain text for BM25/keyword search (numbers/codes intact)
- rag_id       : stable id (hash of title + content)
- title, section, page_hint, source_ref : convenience metadata

Notes:
- No input normalization (per your request).
- Requires dsm_rag.llm_client.GeminiClient with .generate(prompt, ...)
  If only .summarize_text exists, we fall back, but we NEVER return the prompt tail.
"""

import os
import sys
import re
import json
import time
import argparse
import hashlib
from pathlib import Path
from typing import Dict, Any, Iterator, List, Tuple

# --- ensure project root on sys.path BEFORE imports ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --- load .env if present ---
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

# Your project LLM client
from dsm_rag.llm_client import GeminiClient


# ----------------------------
# Headings
# ----------------------------
DX_HEADINGS = [
    "Name & Codes",
    "Must-Haves (Inclusion thresholds)",
    "Typical Presentation (Pattern)",
    "Distinguish From Look-Alikes",
    "Rule-Outs / Exclusions",
    "Red Flags & Safety",
    "Functional Impairment",
    "Contextual Clues",
    "Common Comorbidities",
    "Evidence Tokens (verbatim)",
]

GENERAL_HEADINGS = [
    "Name & Codes",
    "Core Concept",
    "Key Diagnostic Features",
    "Duration/Onset",
    "Functional Impact",
    "Associated Features",
    "Prevalence",
    "Course",
    "Risk Factors",
    "Culture/Gender Notes",
    "Safety Risks",
    "Differential Diagnosis",
    "Common Comorbidities",
]

# Scoring hints for best-of-two in clinician mode
MUST_PATS = [
    r"\*\*Must-Haves \(Inclusion thresholds\)\*\*",
    r"\*\*Distinguish From Look-Alikes\*\*",
    r"\*\*Functional Impairment\*\*",
    r"\*\*Evidence Tokens \(verbatim\)\*\*",
]

# ----------------------------
# Tiny raw-text section extractors (hints)
# ----------------------------
SECTION_START = re.compile(r"^\s*([A-Z][A-Za-z /-]{2,80})\s*$")

def _slice_section(raw: str, header: str) -> str:
    """
    Grab the paragraph(s) under a DSM header, stopping at the next title-like header.
    Example headers: 'Suicide Risk', 'Differential Diagnosis'
    """
    if not raw:
        return ""
    lines = raw.splitlines()
    out, capture = [], False
    for ln in lines:
        if not capture and ln.strip().lower() == header.lower():
            capture = True
            continue
        if capture:
            # stop when we hit another likely header (Title Case line)
            if SECTION_START.match(ln) and ln.strip().lower() not in (header.lower(),):
                break
            out.append(ln)
    text = " ".join(x.strip() for x in out).strip()
    return re.sub(r"\s{2,}", " ", text)

def extract_safety_hint(raw: str) -> str:
    return _slice_section(raw, "Suicide Risk")

def extract_diff_hint(raw: str) -> str:
    return _slice_section(raw, "Differential Diagnosis")

# ----------------------------
# Prompt builders
# ----------------------------
def build_dx_prompt(disorder_name: str, raw_text: str, max_words: int,
                    safety_hint: str = "", diff_hint: str = "") -> str:
    sections = "\n".join(f"- **{h}**" for h in DX_HEADINGS)
    hints = []
    if safety_hint:
        hints.append(f"<SAFETY_HINT>{safety_hint}</SAFETY_HINT>")
    if diff_hint:
        hints.append(f"<DIFF_HINT>{diff_hint}</DIFF_HINT>")
    hints_block = "\n".join(hints)

    return f"""You are a precise clinical summarizer for diagnostic decision support.
Use ONLY the provided DSM excerpt. Do not invent content.

Write a clinician-first summary that maximizes DIAGNOSTIC SIGNAL.
Always include the sections below (omit a section ONLY if the excerpt truly lacks it).
Preserve all numbers and thresholds verbatim in **Must-Haves (Inclusion thresholds)** and **Evidence Tokens (verbatim)**.

Target length ≤ {max_words} words. Return ONLY the <SUMMARY> block.

<SECTIONS>
{sections}
</SECTIONS>

<DSM_NAME>{disorder_name or "[Unknown Disorder]"}</DSM_NAME>

<HINTS>
{hints_block}
</HINTS>

<DSM_EXCERPT>
{raw_text}
</DSM_EXCERPT>

<OUTPUT>
<SUMMARY>
{sections}
</SUMMARY>
</OUTPUT>
"""

def build_general_prompt(disorder_name: str, raw_text: str, max_words: int) -> str:
    sections = "\n".join(f"- **{h}**" for h in GENERAL_HEADINGS)
    return f"""You are a precise clinical summarizer. Use ONLY the DSM excerpt provided.
Write a rich clinical summary using the EXACT headings and order below. Keep bullets terse and factual.
Preserve numeric thresholds/codes verbatim. If a heading isn't supported by the excerpt, OMIT it.

Target length ≤ {max_words} words. Return ONLY the <SUMMARY> block.

<SECTIONS>
{sections}
</SECTIONS>

<DSM_NAME>{disorder_name or "[Unknown Disorder]"}</DSM_NAME>

<DSM_EXCERPT>
{raw_text}
</DSM_EXCERPT>

<OUTPUT>
<SUMMARY>
{sections}
</SUMMARY>
</OUTPUT>
"""

def strip_to_summary_block(text: str) -> str:
    """Extract everything after <SUMMARY>; tolerate no closing tag."""
    if not text:
        return ""
    m = re.search(r"<SUMMARY>\s*(.*)\s*\Z", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()

def score_summary(text: str) -> int:
    """Heuristic scorer for best-of-two (clinician mode)."""
    score = 0
    for pat in MUST_PATS:
        if re.search(pat, text, flags=re.I):
            score += 1
    return score

# ----------------------------
# Build embedding & lexical texts
# ----------------------------
def md_to_plain_lines(md: str) -> str:
    """Flatten markdown bullets to plain text (keep line breaks, strip '**' and bullet glyphs)."""
    s = (md or "").replace("**", "")
    s = s.replace("- ", "").replace("• ", "")
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines)

def pick_section(md: str, heading: str) -> str:
    """
    Extract text under a heading rendered as either:
      "**Heading:**"        (no leading dash, with colon)
      "- **Heading**"       (leading dash, no colon)
    Stops when the next bold heading starts.
    """
    if not md:
        return ""
    lines = md.splitlines()
    hdr_re = re.compile(rf"^\s*(?:-\s*)?\*\*{re.escape(heading)}\*\*:?\s*$", re.I)
    next_hdr_re = re.compile(r"^\s*(?:-\s*)?\*\*[^*]+\*\*:?$")
    capture = False
    buf = []
    for ln in lines:
        st = ln.strip()
        if not capture and hdr_re.match(st):
            capture = True
            continue
        if capture and next_hdr_re.match(st):
            break
        if capture:
            buf.append(st)
    out = " ".join(buf).strip()
    return re.sub(r"\s{2,}", " ", out)

def build_embed_and_lexical(summary_md: str, title: str, mode: str) -> Tuple[str, str]:
    """
    embed_text: compact criteria-centric text (best for dense retrieval).
    lexical_text: same content for BM25 (keeps numbers/codes).
    For 'clinician' mode, prioritize Must-Haves / Typical Presentation / Distinguish / Red Flags / Functional Impairment.
    Fallback to full flatten if those sections aren't found to avoid title-only embeddings.
    """
    if mode == "clinician":
        must   = pick_section(summary_md, "Must-Haves (Inclusion thresholds)")
        patt   = pick_section(summary_md, "Typical Presentation (Pattern)")
        diff   = pick_section(summary_md, "Distinguish From Look-Alikes")
        red    = pick_section(summary_md, "Red Flags & Safety")
        impair = pick_section(summary_md, "Functional Impairment")

        if any([must, patt, diff, red, impair]):
            parts = [title.strip() if title else "", must, patt, diff, red, impair]
            plain = "\n".join([p for p in parts if p])
        else:
            # robust fallback: flatten full summary
            plain = md_to_plain_lines(summary_md)
            plain = (f"{title}\n" + plain) if title else plain
    else:
        plain = md_to_plain_lines(summary_md)
        plain = (f"{title}\n" + plain) if title else plain

    embed_text = f"passage: {plain}" if plain else ""
    lexical_text = plain
    return embed_text, lexical_text

# ----------------------------
# Utility: IDs, caching, retries
# ----------------------------
def make_rag_id(name: str, content: str) -> str:
    h = hashlib.sha256(f"{name}|{content[:2048]}".encode("utf-8")).hexdigest()[:16]
    return f"rag-{h}"

def cache_key(disorder, content, model, max_words, mode):
    h = hashlib.sha256(f"{disorder}|{model}|{max_words}|{mode}|{content}".encode("utf-8")).hexdigest()
    return Path(".cache") / f"{h}.json"

def cache_get(path: Path):
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None

def cache_put(path: Path, payload: dict):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception:
        pass

def with_retries(fn, max_retries=3, base_delay=0.7):
    for i in range(max_retries):
        try:
            return fn()
        except Exception as e:
            if i == max_retries - 1:
                raise
            time.sleep(base_delay * (2 ** i))

# ----------------------------
# LLM call wrappers (NO prompt-tail fallback)
# ----------------------------
def llm_generate(cli: GeminiClient, prompt: str, temperature: float, max_tokens: int, stop=None) -> str:
    """Call Gemini; never return prompt tail on failure."""
    try:
        kwargs = {}
        kwargs["temperature"] = temperature
        kwargs["max_output_tokens"] = max_tokens
        if stop:
            kwargs["stop"] = stop
        return cli.generate(prompt, **kwargs)
    except AttributeError:
        # Older client API
        try:
            return cli.summarize_text(prompt, max_words=int(max_tokens / 2))
        except Exception as e:
            raise RuntimeError(f"LLM call failed (summarize_text): {e}")
    except Exception as e:
        raise RuntimeError(f"LLM call failed (generate): {e}")

def generate_best_of_two(cli: GeminiClient, prompt: str, temperature: float, max_tokens: int) -> str:
    outs = []
    for _ in range(2):
        # No stop sequence to avoid premature truncation
        raw = llm_generate(cli, prompt, temperature=temperature, max_tokens=max_tokens, stop=None)
        summ = strip_to_summary_block(raw)
        outs.append(summ)
    # Prefer the one that includes key clinician sections
    outs.sort(key=score_summary, reverse=True)
    return outs[0]

def has_section(md: str, title: str) -> bool:
    pat = re.compile(rf"^\s*- \*\*{re.escape(title)}\*\*", re.I | re.M)
    return bool(pat.search(md))

def looks_like_template_only(md: str) -> bool:
    """Detect outputs that are just headings (prompt echo) with almost no content."""
    if not md:
        return True
    bullets = [ln for ln in md.splitlines() if ln.strip().startswith("- **")]
    # many headings but very few words overall -> template echo
    return (len(bullets) >= 5) and (len(md_to_plain_lines(md).split()) < 30)

def summarize_with_backup(cli, name, content, max_words, temperature, mode: str) -> str:
    """Try clinician prompt first; if it looks like a template echo, use general prompt as backup."""
    if mode == "clinician":
        p1 = build_dx_prompt(name, content, max_words,
                             safety_hint=extract_safety_hint(content),
                             diff_hint=extract_diff_hint(content))
        out1 = generate_best_of_two(cli, p1, temperature=temperature, max_tokens=1600)
        if not looks_like_template_only(out1):
            return out1
        # fall back to general
        p2 = build_general_prompt(name, content, max_words)
        out2 = generate_best_of_two(cli, p2, temperature=temperature, max_tokens=1600)
        return out2
    else:
        p = build_general_prompt(name, content, max_words)
        return generate_best_of_two(cli, p, temperature=temperature, max_tokens=1600)

def generate_with_guards(cli, name, content, max_words, temperature, mode: str) -> str:
    """
    Up to 3 attempts ensuring key sections appear in clinician mode.
    """
    required = []
    if mode == "clinician":
        required = [
            "Must-Haves (Inclusion thresholds)",
            "Distinguish From Look-Alikes",
            "Functional Impairment",
        ]
    for _ in range(3):
        cand = summarize_with_backup(cli, name, content, max_words, temperature, mode)
        if not required or all(has_section(cand, t) for t in required):
            return cand
    return cand  # last best effort

# ----------------------------
# Summarization plumbing
# ----------------------------
def extract_content(rec: Dict[str, Any]) -> str:
    """Return the DSM excerpt (no normalization)."""
    for k in ("Content", "content", "text", "raw_text", "body"):
        v = rec.get(k)
        if v and str(v).strip():
            return str(v)
    return ""

def summarize_record(
    cli: GeminiClient,
    rec: Dict[str, Any],
    max_words: int = 200,
    temperature: float = 0.15,
    mode: str = "clinician",   # 'clinician' or 'general'
) -> str:
    content = extract_content(rec)
    if not content or not content.strip():
        raise RuntimeError("No DSM content found in record; cannot summarize.")
    name = rec.get("Disorder") or rec.get("name") or rec.get("title") or ""

    # cache
    model_name = getattr(cli, "model", os.getenv("GEMINI_MODEL", "gemini-1.5-flash"))
    ck = cache_key(name, content, model_name, max_words, mode)
    hit = cache_get(ck)
    if hit and "summary" in hit:
        return hit["summary"]

    def _do():
        out = generate_with_guards(cli, name, content, max_words, temperature, mode)
        cache_put(ck, {"summary": out})
        return out

    return with_retries(_do, max_retries=3, base_delay=0.7)

# ----------------------------
# I/O
# ----------------------------
def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"Bad JSON at line {i}: {e}")

def write_jsonl(path: str, records: List[Dict[str, Any]]):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")

# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Diagnostic-first DSM-5 summarizer (RAG-ready, robust).")
    ap.add_argument("--input",  "-i", required=True, help="Input .jsonl (one JSON object per line)")
    ap.add_argument("--output", "-o", required=True, help="Output .jsonl with summary fields")
    ap.add_argument("--max_words", type=int, default=200, help="Soft word cap for summaries")
    ap.add_argument("--temperature", type=float, default=0.15, help="Low temperature for factual fidelity")
    ap.add_argument("--mode", choices=["clinician", "general"], default="clinician",
                    help="clinician (diagnostic signal) or general (taxonomy-style)")
    ap.add_argument("--sleep", type=float, default=0.0, help="Optional sleep seconds between calls")
    args = ap.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    model   = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    assert api_key, "Missing GEMINI_API_KEY in environment or .env"
    cli = GeminiClient(model=model)

    print(f"Reading: {args.input}")
    print(f"Writing: {args.output}")
    print(f"Model:   {model} | Mode: {args.mode} | Words: {args.max_words} | Temp: {args.temperature}")

    out: List[Dict[str, Any]] = []
    total = ok = err = 0

    for lineno, rec in enumerate(read_jsonl(args.input), 1):
        total += 1
        name = rec.get("Disorder") or rec.get("name") or rec.get("title") or f"line {lineno}"
        try:
            summary_md = summarize_record(
                cli,
                rec,
                max_words=args.max_words,
                temperature=args.temperature,
                mode=args.mode,
            ).strip()

            # RAG-friendly fields
            title = rec.get("Disorder") or rec.get("name") or rec.get("title") or ""
            embed_text, lexical_text = build_embed_and_lexical(summary_md, title, mode=args.mode)
            content_for_id = rec.get("Content") or rec.get("content") or rec.get("text") or rec.get("raw_text") or ""

            rec["summary_md"]   = summary_md
            rec["embed_text"]   = embed_text
            rec["lexical_text"] = lexical_text
            rec["rag_id"]       = make_rag_id(title, content_for_id)
            rec["title"]        = title
            rec["section"]      = rec.get("Subcategory") or rec.get("section") or rec.get("Section") or ""
            rec["page_hint"]    = rec.get("page") or rec.get("Page") or rec.get("page_number")
            rec["source_ref"]   = rec.get("source") or rec.get("pdf") or rec.get("file")

            ok += 1
            print(f"✅ {ok}/{total}  {name}")
        except Exception as e:
            rec["summary_md"] = f"[ERROR] {e}"
            err += 1
            print(f"❌ {ok}/{total}  {name}  -> {e}")
        out.append(rec)
        if args.sleep > 0:
            time.sleep(args.sleep)

    write_jsonl(args.output, out)
    print(f"\nDone. Wrote {len(out)} lines to {args.output} (ok={ok}, err={err}).")

if __name__ == "__main__":
    main()
