import re
import pandas as pd
from typing import Optional
from pathlib import Path


MAIN_CLASSES = [
    "Neurodevelopmental Disorders",
    "Schizophrenia Spectrum and Other Psychotic Disorders",
    "Bipolar and Related Disorders",
    "Depressive Disorders",
    "Anxiety Disorders",
    "Obsessive-Compulsive and Related Disorders",
    "Trauma- and Stressor-Related Disorders",
    "Dissociative Disorders",
    "Somatic Symptom and Related Disorders",
    "Feeding and Eating Disorders",
    "Elimination Disorders",
    "Sleep-Wake Disorders",
    "Sexual Dysfunctions",
    "Gender Dysphoria",
    "Disruptive, Impulse-Control, and Conduct Disorders",
    "Substance-Related and Addictive Disorders",
    "Neurocognitive Disorders",
    "Personality Disorders",
    "Paraphilic Disorders",
    "Other Mental Disorders",
    "Medication-Induced Movement Disorders and Other Adverse Effects of Medication",
    "Other Conditions That May Be a Focus of Clinical Attention",
]



def prepare_pattern(disorder: str) -> str:
    """
    Converts disorder name into a regex pattern that:
    - Matches case-insensitively
    - Handles disorder names split across lines (e.g., 'Separation Anxiety\\nDisorder')
    - Supports flexible spacing, tabs, and line breaks
    - Handles slashes and hyphens gracefully
    """
    disorder = disorder.strip()

    # Escape special regex characters
    pattern = re.escape(disorder)

    # Replace slashes and hyphens with flexible match (including spaces/newlines)
    pattern = pattern.replace(r'\/', r'[\/]\s*')         # e.g. "Obsessive/Compulsive"
    pattern = pattern.replace(r'\-', r'[-–—]?\s*')        # e.g. "Schizo-affective"

    # Allow multiple spaces OR line breaks between words
    pattern = pattern.replace(r'\ ', r'(?:\s+|\n)+')

    # Match with some flexibility (word boundary or space at end)
    return rf"(?i){pattern}(?=\s|$)"

def generate_flexible_title_pattern(title: str) -> str:
    """
    Builds a regex pattern allowing \n or multiple spaces between any words.
    Also allows optional whitespace after slashes and hyphens.
    """
    words = title.strip().split()

    # Join with pattern that allows linebreaks and multiple spaces
    pattern = r'[\s\n]+'.join(map(re.escape, words))

    # Allow optional space/newline after slashes and hyphens
    pattern = pattern.replace(r'\/', r'[\/]\s*').replace(r'\-', r'[-–—]?\s*')

    return pattern

def build_title_pattern(disorder: str) -> str:
    words = re.escape(disorder.strip()).split(r'\ ')
    flexible = r'[\s\n]+'.join(words)
    return rf"(?i){flexible}"



def extract_disorder_block(
    raw_text: str,
    current_disorder: str,
    subcategory: str,
    code: str,
    next_code: str,
    next_disorder: Optional[str] = None
) -> Optional[str]:
    """
    Extract the block of text for the current disorder using a prioritized matching strategy.
    
    Supported patterns:
        1. Title + Diagnostic Criteria + Code
        2. Title + Code
        3. Title + Diagnostic Criteria
    Ignores cases with only the title.
    """
    title_pat = build_title_pattern(current_disorder)

    if pd.isna(code) or str(code).lower() == "nan":
        code = ""
    else:
        code = str(code)

    escaped_code = re.escape(code)

    # --- Prioritized regex patterns using the provided code ---
    pat1 = rf"{title_pat}[\s\n]*Diagnostic Criteria[\s\n]+{escaped_code}"
    pat2 = rf"{title_pat}[\s\n]+{escaped_code}"
    pat3 = rf"{title_pat}[\s\n]*Diagnostic Criteria"

    # --- Step 1: Match pattern in order ---
    for pat in [pat1, pat2, pat3]:
        match = re.search(pat, raw_text)
        if match:
            start_idx = match.start()
            break
    else:
        print(f"❌ No valid start match found for: {current_disorder}")
        return None

    # --- Step 2: Determine the end index ---
    if next_disorder:
        next_pat = build_title_pattern(next_disorder)


        if pd.isna(next_code) or str(next_code).lower() == "nan":
            next_code = ""
        else:
            next_code = str(next_code)

        next_escaped_code = re.escape(next_code)

        # --- Prioritized regex patterns using the provided code ---
        pat1 = rf"{next_pat}[\s\n]*Diagnostic Criteria[\s\n]+{next_escaped_code}"
        pat2 = rf"{next_pat}[\s\n]+{next_escaped_code}"
        pat3 = rf"{next_pat}[\s\n]*Diagnostic Criteria"

        # --- Step 1: Match pattern in order ---
        for pat in [pat1, pat2, pat3]:
            next_match = re.search(pat, raw_text)
            # print("pat: ", pat)
            if next_match:
                end_idx = next_match.start()
                break
        else:
            print(f"❌ No valid end match found for: {next_disorder}")
            return None


        # if next_match:
        #     end_idx = start_idx + 1 + next_match.start()
        # else:
        #     print(f"⚠️ Found start but not next: {next_disorder}")
        #     return None
    else:
        print(f"📌 Last disorder block: {current_disorder}")
        try:
            index = MAIN_CLASSES.index(subcategory)
            next_class = MAIN_CLASSES[index + 1]
        except IndexError:
            print("⚠️ Reached the last class. No next class exists.")
            return raw_text[start_idx:].strip()

        next_class_pat = build_title_pattern(next_class)
        next_class_match = re.search(next_class_pat, raw_text[start_idx:])
        if next_class_match:
            end_idx = start_idx + next_class_match.start()
        else:
            print(f"❌ Could not find: {next_class}")
            return None

    # print("🧾 Extracting from:", subcategory)
    # print("🔍 Current:", current_disorder)
    # print("🔢 Index range:", start_idx, end_idx)
    return raw_text[start_idx:end_idx].strip()



def process_csv_file(raw_text: str, csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="cp1252")
    records = []

    for i, row in df.iterrows():
        current_disorder = row["Disorder"]
        next_disorder = df.iloc[i + 1]["Disorder"] if i + 1 < len(df) else None
        next_code = df.iloc[i + 1]["Code"] if i + 1 < len(df) else None
        print(f"current dis: {current_disorder}, next dis: {next_disorder}")
        block = extract_disorder_block(raw_text, current_disorder, row["Subcategory"], row["Code"], next_code, next_disorder)
        records.append({
            "Subcategory": row["Subcategory"],
            "Code": row["Code"],
            "Disorder": current_disorder,
            "Content": block if block else ""
        })

    return pd.DataFrame(records)

from pathlib import Path
import pandas as pd

def extract_all_csvs(raw_txt_path: str, csv_folder: str, output_folder: str):
    raw_text = Path(raw_txt_path).read_text(encoding="utf-8")

    csv_folder = Path(csv_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    for csv_file in csv_folder.glob("*.csv"):
        print(f"📄 Processing: {csv_file.name}")
        df = process_csv_file(raw_text, csv_file)

        # Change extension to .jsonl
        output_file = output_folder / f"{csv_file.stem}_output.jsonl"

        # Save as JSONL (1 line = 1 JSON object)
        df.to_json(output_file, orient="records", lines=True, force_ascii=False)

        print(f"✅ Saved: {output_file}")



# Example usage:
extract_all_csvs(
    raw_txt_path="./dsm5_raw.txt",
    csv_folder="./test",
    output_folder="./extracted"
)