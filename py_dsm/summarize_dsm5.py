import os, json, uuid, contextlib
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from qdrant_client.http import models as rest


# === Config from ENV ===
QDRANT_URL = "https://7128187c-d293-435e-b7ea-c72d8b193bb4.us-west-1-0.aws.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.U69jySa5l-Dxtkaxn2tXlBF2iUP3BWU9dfe-tVhV8rw"
QDRANT_COLLECTION = "DSM5"

CWD = Path(__file__).resolve().parent
DATA_DIR = CWD / "jsonl_classes"
MODEL_NAME = "Falconsai/medical_summarization"
EMBED_MODEL = "intfloat/multilingual-e5-base"
MAX_NEW_TOKENS = 192
OVERLAP = 64
SAFETY_BUFFER = 32

# === Load Summarizer ===
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
summarizer = pipeline("summarization", model=model, tokenizer=tokenizer, device=0)

# === Embedder ===
embedder = SentenceTransformer(EMBED_MODEL)

# === Qdrant Client ===
qdrant = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

# === Optional: Create Collection if not exists ===
vector_size = embedder.get_sentence_embedding_dimension()

try:
    qdrant.get_collection(QDRANT_COLLECTION)
except Exception:
    qdrant.recreate_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=rest.VectorParams(
            size=vector_size,
            distance=rest.Distance.COSINE,
        ),
    )

# === Chunking ===
def chunk_text(text, tokenizer, model=None, *, max_new_tokens=192, overlap=64, reserve=32, add_special_tokens=False):
    ctx = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if not ctx:
        ctx = getattr(tokenizer, "model_max_length", 1024)
        if ctx is None or ctx > 10**6:
            ctx = 1024
    max_input = max(8, ctx - max_new_tokens - reserve)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_input,
        stride=overlap,
        return_overflowing_tokens=True,
        add_special_tokens=add_special_tokens,
    )
    return [tokenizer.decode(ids, skip_special_tokens=True) for ids in enc["input_ids"]]

# === Main Loop ===
for file_path in sorted(DATA_DIR.glob("*.jsonl")):
    tqdm.write(f"\n📄 [FILE] Processing: {file_path.name}")
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    tqdm.write(f"[INFO] {len(lines)} disorders found!")

    for idx, entry in enumerate(tqdm(lines, desc=f"Entries in {file_path.name}")):
        text = entry["Content"]
        chunks = chunk_text(
            text,
            tokenizer,
            model=model,
            max_new_tokens=MAX_NEW_TOKENS,
            overlap=OVERLAP,
            reserve=SAFETY_BUFFER,
        )

        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            try:
                with contextlib.redirect_stdout(None), contextlib.redirect_stderr(None):
                    summary = summarizer(chunk, max_length=256, min_length=64, do_sample=False)[0]["summary_text"]
                    chunk_summaries.append(summary.strip())
            except Exception as e:
                tqdm.write(f"[ERROR] Chunk {i} failed: {e}")
                continue

        full_summary = " ".join(chunk_summaries).strip()
        vector = embedder.encode(full_summary).tolist()

        # === Store in Qdrant ===
        payload = {
            "text": full_summary,
            "metadata": {
                "Subcategory": entry.get("Subcategory", ""),
                "Code": entry.get("Code", ""),
                "Disorder": entry.get("Disorder", ""),
                "Summary": full_summary
            }

        }

        qdrant.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload=payload
                )
            ]
        )

tqdm.write("✅ All summaries embedded and stored in Qdrant cloud!")