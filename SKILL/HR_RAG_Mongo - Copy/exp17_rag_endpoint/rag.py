
"""
Exp 17 - HR RAG pipeline using Gemini and in-memory Chroma.
MongoDB is not required.
"""

import re
import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))

import chromadb
from google import genai
from sentence_transformers import SentenceTransformer

from config import (
    DOCS_DIR,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_SCORE,
    TOP_K
)
from text_utils import load_pages, clean, chunk_text

NOT_FOUND = "I'm not sure based on current HR policies."
MAX_CONTEXT_CHARS = 4000

# Gemini configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not GEMINI_API_KEY:
    raise SystemExit("GEMINI_API_KEY is missing in common/.env")

client = genai.Client(api_key=GEMINI_API_KEY)

# Load local embedding model
print("Loading embedding model...")
model = SentenceTransformer(EMBED_MODEL)

# Create an in-memory Chroma database
print("Creating HR document index...")
chroma_client = chromadb.EphemeralClient()

collection = chroma_client.create_collection(
    name="hr_chunks_exp17",
    metadata={"hnsw:space": "cosine"}
)

# Read PDFs and create chunks
pages = load_pages(DOCS_DIR)
documents = []
metadatas = []
ids = []

for page in pages:
    text = clean(page["raw_text"])

    if not text:
        continue

    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    for index, chunk in enumerate(chunks):
        documents.append(chunk)
        metadatas.append({
            "title": page["title"],
            "page": page["page"],
            "doc_id": page["doc_id"]
        })
        ids.append(
            f'{page["doc_id"]}_p{page["page"]}_c{index}'
        )

if not documents:
    raise SystemExit("No text could be extracted from the HR PDFs.")

# Embed and store chunks
embeddings = model.encode(
    documents,
    normalize_embeddings=True,
    show_progress_bar=True
)

collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas,
    embeddings=embeddings.tolist()
)

print(
    f"Indexed {len(documents)} HR chunks "
    f"from {len(pages)} PDF pages."
)

SYSTEM_PROMPT = f"""You are an HR Support Assistant for ABC Inc.

Rules:
1. Answer ONLY using the numbered SOURCES provided.
2. Cite facts using source numbers such as [1] or [2].
3. If the sources do not contain the answer, reply exactly:
   "{NOT_FOUND}"
4. Be clear and short, at most 5 sentences.
"""


def retrieve(question, k=TOP_K):
    q_vec = model.encode(
        question,
        normalize_embeddings=True
    )

    count = min(max(1, k), len(documents))

    result = collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=count
    )

    retrieved = []

    for doc_id, text, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):
        retrieved.append({
            "chunk_id": doc_id,
            "score": round(1 - distance, 3),
            "title": metadata["title"],
            "page": metadata["page"],
            "doc_id": metadata["doc_id"],
            "text": text
        })

    return retrieved


def build_context(retrieved):
    sources = []
    seen = set()
    used_chars = 0

    for item in retrieved:
        if item["text"] in seen:
            continue

        if used_chars + len(item["text"]) > MAX_CONTEXT_CHARS:
            break

        seen.add(item["text"])
        used_chars += len(item["text"])
        sources.append(item)

    context = "\n\n".join(
        f'[{n}] ({s["title"]}, page {s["page"]})\n{s["text"]}'
        for n, s in enumerate(sources, start=1)
    )

    return context, sources


def answer(question, k=TOP_K, session_id="default"):
    retrieved = retrieve(question, k)

    if not retrieved or retrieved[0]["score"] < MIN_SCORE:
        reply = NOT_FOUND
        sources = []
        citations = []
        refused = True

    else:
        context, sources = build_context(retrieved)

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"SOURCES:\n{context}\n\n"
            f"QUESTION: {question}"
        )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": 0}
        )

        reply = (response.text or NOT_FOUND).strip()

        used = sorted({
            int(n)
            for n in re.findall(r"\[(\d+)\]", reply)
            if 0 < int(n) <= len(sources)
        })

        citations = [
            {
                "n": n,
                "title": sources[n - 1]["title"],
                "page": sources[n - 1]["page"],
                "chunk_id": sources[n - 1]["chunk_id"]
            }
            for n in used
        ]

        refused = NOT_FOUND in reply

    return {
        "question": question,
        "answer": reply,
        "refused": refused,
        "citations": citations,
        "retrieved": retrieved
    }
