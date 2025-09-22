def generate_prompt(content):
    return f""" You are a clinical summarizer. Your job is to summarize each DSM-5 section clearly,
    focusing on diagnostic criteria, duration, risk factors, differentials, and comorbidities.
    Respond concisely in a formal, structured clinical style.

Content:
\"\"\"
{content}
\"\"\"

"""
