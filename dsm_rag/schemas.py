# dsm_rag/schemas.py
from typing import List, Dict, Optional
from pydantic import BaseModel, Field

# ----- INPUT: one line from your NDJSON -----
class InputRecord(BaseModel):
    """
    One disorder as you provided it (NDJSON line):
    {"Subcategory": "...", "Code": "...", "Disorder": "...", "Content": "..."}
    """
    Subcategory: str
    Code: Optional[str] = ""
    Disorder: str
    Content: str

# ----- STRUCTURED SUMMARY: metadata we won't embed -----
class StructuredSummary(BaseModel):
    name: str = ""
    code: str = ""
    one_sentence_summary: str = ""
    diagnostic_essentials: List[str] = Field(default_factory=list)
    typical_presentation: List[str] = Field(default_factory=list)
    specifiers_key_points: List[str] = Field(default_factory=list)
    differential_diagnosis: List[str] = Field(default_factory=list)
    risk_and_prognosis: List[str] = Field(default_factory=list)
    development_and_course: List[str] = Field(default_factory=list)
    prevalence: str = ""
    culture_gender_issues: List[str] = Field(default_factory=list)
    comorbidity: List[str] = Field(default_factory=list)
    coding_notes: str = ""
    clinician_pearls: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)
    citations_or_sections_seen: List[str] = Field(default_factory=list)

# ----- OUTPUT: what we will write to out/*.ndjson -----
class OutputRecord(BaseModel):
    """
    Final artifact per disorder:
    - summary_text: dense paragraph(s) optimized for embeddings
    - structured: rich JSON for filters/rendering
    - _provenance: hash, mode, timestamp (strings only for easy NDJSON)
    """
    subcategory: str
    name: str
    code: str
    summary_text: str
    structured: StructuredSummary
    _provenance: Dict[str, str]



if __name__ == "__main__":
    raw = InputRecord(
        Subcategory="Paraphilic Disorders",
        Code="302.82 (F65.3)",
        Disorder="Voyeuristic Disorder",
        Content="...full text..."
    )

    out = OutputRecord(
        subcategory=raw.Subcategory,
        name=raw.Disorder,
        code=raw.Code,
        summary_text="Voyeuristic Disorder (302.82; F65.3): ...",
        structured=StructuredSummary(name=raw.Disorder, code=raw.Code),
        _provenance={"source_hash":"abc123","mode":"direct","ts":"1690000000"}
    )
    print(out.model_dump())