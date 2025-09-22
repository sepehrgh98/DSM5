import hashlib, json, orjson, time, random, re
from typing import Dict, Any, List
from pydantic import BaseModel, Field, ValidationError

class SummOutput(BaseModel):
    disorder: str
    code: str = ""
    subcategory: str = ""
    summary_md: str
    diagnostic_criteria: List[str] = Field(default_factory=list)
    specifiers: List[str] = Field(default_factory=list)
    risk_factors: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)
    differential_diagnosis: List[str] = Field(default_factory=list)
    comorbidities: List[str] = Field(default_factory=list)
    course_prognosis: List[str] = Field(default_factory=list)
    prevalence: str = ""
    onset: str = ""
    age_gender_culture: List[str] = Field(default_factory=list)
    treatment_notes: List[str] = Field(default_factory=list)
    icd_crosswalk: List[str] = Field(default_factory=list)

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def robust_validate(data: Dict[str, Any], retries=1) -> SummOutput:
    """Validate JSON with Pydantic; optionally repair simple slips."""
    try:
        return SummOutput(**data)
    except ValidationError as e:
        if retries <= 0: raise
        # Simple repair: coerce scalar to list, remove nulls
        fixed = {}
        for k,v in data.items():
            if v is None: continue
            if k in {"diagnostic_criteria","specifiers","risk_factors","red_flags",
                     "differential_diagnosis","comorbidities","course_prognosis",
                     "age_gender_culture","treatment_notes","icd_crosswalk"}:
                if isinstance(v, str):
                    # split bullets or lines
                    arr = [x.strip("-• \t") for x in re.split(r"[\n;]+", v) if x.strip()]
                    fixed[k] = arr
                elif isinstance(v, list):
                    fixed[k] = [str(x) for x in v if str(x).strip()]
                else:
                    fixed[k] = []
            else:
                fixed[k] = "" if not isinstance(v, (str,)) else v
        return robust_validate(fixed, retries-1)

def chunk_summary(s: SummOutput) -> List[Dict[str, str]]:
    chunks = []
    def add(role, text):
        if text and text.strip():
            chunks.append({"role": role, "text": text.strip()})
    def join(lst): return ("\n• " + "\n• ".join(lst)) if lst else ""
    add("summary", s.summary_md)
    add("diagnostic_criteria", join(s.diagnostic_criteria))
    add("specifiers", join(s.specifiers))
    add("risk_factors", join(s.risk_factors))
    add("red_flags", join(s.red_flags))
    add("differential", join(s.differential_diagnosis))
    add("comorbidities", join(s.comorbidities))
    add("course_prognosis", join(s.course_prognosis))
    add("prevalence", s.prevalence)
    add("onset", s.onset)
    add("age_gender_culture", join(s.age_gender_culture))
    add("treatment_notes", join(s.treatment_notes))
    return chunks
