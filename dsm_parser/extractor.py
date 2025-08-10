import fitz  # PyMuPDF
import re

def extract_dsm_text(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ''
    for page in doc:
        full_text += page.get_text()
    return full_text

def merge_split_titles(raw_text: str) -> str:
    """
    Merge disorder titles split across lines like:
    'Substance/Medication-Induced\n Anxiety Disorder'
    into:
    'Substance/Medication-Induced Anxiety Disorder'
    """
    lines = raw_text.splitlines()
    merged_lines = []

    i = 0
    while i < len(lines):
        current = lines[i].rstrip()
        if i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            # If line ends without punctuation and next line starts with a capital
            if (not current.endswith(('.', ':'))) and next_line and next_line[0].isupper():
                current += ' ' + next_line
                i += 1  # skip next line
        merged_lines.append(current)
        i += 1

    return '\n'.join(merged_lines)

# Usage
pdf_path = "./DSM-5-76-773.pdf"  # Replace with your file path
text = extract_dsm_text(pdf_path)
cleaned_text = merge_split_titles(text)

# Save the cleaned version
with open("dsm5_raw.txt", "w", encoding="utf-8") as f:
    f.write(cleaned_text)
