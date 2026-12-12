
"""
Exp 17 - HR RAG FastAPI endpoint using Gemini.
MongoDB is not required.
"""

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

import rag

app = FastAPI(title="HR RAG endpoint")


class AskRequest(BaseModel):
    question: str
    k: int = rag.TOP_K
    session_id: str = "web"


@app.get("/")
def home():
    return FileResponse(
        Path(__file__).parent / "static" / "index.html"
    )


@app.post("/ask")
def ask(req: AskRequest):
    return rag.answer(req.question, req.k, req.session_id)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
