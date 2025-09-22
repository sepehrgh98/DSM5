SUMMARIZE_PROMPT = """
ROLE
You are a clinical summarizer and structured extractor. Use ONLY the provided CONTENT.
Do NOT invent facts. Return STRICT JSON matching the schema exactly. No extra text.

INPUT CONTEXT
-------------
Subcategory: {subcategory}
Code: {code}
Disorder: {disorder}

CONTENT (verbatim, may be long)
--------------------------------
{content}

OBJECTIVE
Produce RAG-optimized, clinician-ready JSON: concise but complete, field-by-field, with:
• Full coverage of all diagnostic criteria (split into A1–A*, B, C, etc. where applicable)
• Duration and age rules extracted
• Risk factors, red flags, differentials, comorbidities fully populated
• Provenance spans for auditability

REQUIREMENTS
------------
1) Coverage: For EACH schema field, scan ALL of CONTENT and extract ALL relevant details, even if scattered.
2) Fidelity: Quote DSM-5 wording closely; do not add clinical knowledge not in CONTENT.
3) Unknowns: If absent, use "" for strings, [] for lists, and 0 for numbers. Do NOT use "Unknown".
4) Criterion mapping:
   - If DSM-5 lists numbered/lettered diagnostic criteria, create `criterion_map` with each item labeled (e.g., "A1", "A2"...).
   - Include `criterion_min_required` and `duration_rule` (separate child/adolescent vs adult rules if stated).
   - All listed criteria must appear in `criterion_map` in source order.
5) Normalization:
   - Keep numeric data and units exactly (e.g., "4 weeks", "6 months", "0.9%–1.9%").
   - Use concise noun/verb phrases for list fields.
   - Preserve DSM-5 terms (e.g., “CO₂-enriched air”).
6) Ordering:
   - For enumerated DSM-5 lists, keep original order.
   - Otherwise, sort alphabetically for consistency.
7) Provenance:
   - For EVERY non-empty field, include at least one supporting span in `provenance_spans`.
   - Format: {{ "field": "<field_name>", "quote": "<exact substring from CONTENT>", "start": <char_index>, "end": <char_index> }}
   - Indices are 0-based positions in the CONTENT string.
8) Summary length:
   - `summary_md` ≤ 7 bullets; each bullet ≤ 22 words; no pronouns; self-contained.
9) Safety:
   - Output MUST be valid JSON. No prose outside JSON.
   - If constraints cannot be met, set `validation_error` and still output best-effort JSON.

SCHEMA (JSON)
-------------
{{
  "disorder": "{disorder}",
  "code": "{code}",
  "subcategory": "{subcategory}",
  "summary_md": "- <bullet 1>\\n- <bullet 2>\\n- <bullet 3>",
  "criterion_map": {{
    "A1": "...",
    "A2": "...",
    "...": "..."
  }},
  "criterion_min_required": 0,
  "duration_rule": {{
    "children_adolescents": "",
    "adults": ""
  }},
  "diagnostic_criteria": ["..."],
  "specifiers": ["..."],
  "risk_factors": ["..."],
  "red_flags": ["..."],
  "differential_diagnosis": ["..."],
  "comorbidities": ["..."],
  "course_prognosis": ["..."],
  "prevalence": "",
  "onset": "",
  "age_gender_culture": ["..."],
  "treatment_notes": ["..."],
  "icd_crosswalk": ["{code}"],
  "provenance_spans": [
    {{ "field": "<field_name>", "quote": "<exact substring>", "start": 123, "end": 145 }}
  ],
  "validation_error": ""
}}

OUTPUT
------
Return ONLY the JSON object. No extra text.
"""
