from dsm_rag.llm_client import OpenAIClient, AzureOpenAIClient, GeminiClient
import os
import pytest
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="No Gemini API key set")
def test_gemini_text_smoke():
    cli = GeminiClient()

    # Summarization should return some non-empty text
    txt = cli.summarize_text(
        "Generalized Anxiety Disorder is characterized by excessive anxiety and worry occurring more days than not for at least 6 months.",
        max_words=30,
    )
    assert isinstance(txt, str) and len(txt) > 0

    # Plain generation should respect the literal prompt
    short_out = cli.complete_text("Say OK.", max_output_tokens=8)
    assert "OK" in short_out.upper()


# @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="No OpenAI API key set")
# def test_openai_text_json_smoke():
#     if not os.getenv("OPENAI_API_KEY"):
#         return
#     cli = OpenAIClient()
#     txt = cli.complete_text("You are terse.", "Say OK.", max_tokens=5)
#     assert isinstance(txt, str) and len(txt) > 0

#     js = cli.complete_json("You output JSON only.", 'Return {"ok": true}', max_tokens=16)
#     assert js.strip().startswith("{") and js.strip().endswith("}")

# @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="No OpenAI API key set")
# def test_azure_text_json_smoke():
#     if not (os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_DEPLOYMENT_TEXT")):
#         return
#     cli = AzureOpenAIClient()
#     txt = cli.complete_text("You are terse.", "Say OK.", max_tokens=5)
#     assert isinstance(txt, str) and len(txt) > 0

#     js = cli.complete_json("You output JSON only.", 'Return {"ok": true}', max_tokens=16)
#     assert js.strip().startswith("{") and js.strip().endswith("}")
