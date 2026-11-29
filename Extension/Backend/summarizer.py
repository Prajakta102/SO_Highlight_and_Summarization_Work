"""
backend/summarizer.py
=====================
WHO AM I:
    FastAPI server running on port 8000.
    I am the SUMMARIZATION service.

WHAT I DO:
    POST /summarize
        Receives: question title + list of sentences from one SO answer
        Calls:    model/predictor.py → Predictor.predict()
        Returns:  selected summary sentences

CALLED BY:
    extension/background.js  →  fetch("http://localhost:8000/summarize")

HOW TO RUN:
    uvicorn summarizer:app --host 0.0.0.0 --port 8000 --reload
"""

import time
import logging
from threading import Lock
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

from model.predictor import Predictor

# ── Config — set your actual weight file paths here ───────────────────────────
CODA_WEIGHTS     = r"D:\SO_Highlight_and_Summarization_Work-main\SO_Highlight_and_Summarization_Work-main\Extension\weights\Summary\saved_coda_weights2.pt"
MATCHSUM_WEIGHTS = r"D:\SO_Highlight_and_Summarization_Work-main\SO_Highlight_and_Summarization_Work-main\Extension\weights\Summary\saved_matchsum_weights2.pt"

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ── Global model instance ─────────────────────────────────────────────────────
predictor: Predictor = None
inference_lock = Lock()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    log.info("=" * 50)
    log.info("Starting Summarizer (port 8000)...")
    predictor = Predictor(coda_path=CODA_WEIGHTS, matchsum_path=MATCHSUM_WEIGHTS)
    if predictor.is_ready():
        log.info("Summarizer ready")
    else:
        log.error("Summarizer FAILED to load — check weight paths above")
    log.info("=" * 50)
    yield
    log.info("Summarizer shutting down.")

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="SO Summarizer", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Request / Response models ─────────────────────────────────────────────────
class SummarizeRequest(BaseModel):
    answer_id:      str
    answer_no:      int
    question_title: str
    sentences:      List[str]
    is_accepted:    bool         = False
    vote_score:     int          = 0

class SummarizeResponse(BaseModel):
    answer_id:          str
    answer_no:          int
    is_accepted:        bool
    vote_score:         int
    summary_sentences:  List[str]   # ← these go to the highlight server next
    processing_time_ms: int

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": predictor is not None and predictor.is_ready()
    }

@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest):
    """
    Main endpoint.
    background.js calls this first, then calls /highlight for each result.
    """
    if predictor is None or not predictor.is_ready():
        raise HTTPException(503, "Summarizer not loaded")

    log.info(f"[SUMMARIZE] answer_id={req.answer_id}  sentences={len(req.sentences)}")

    if not req.sentences:
        return SummarizeResponse(
            answer_id=req.answer_id, answer_no=req.answer_no,
            is_accepted=req.is_accepted, vote_score=req.vote_score,
            summary_sentences=[], processing_time_ms=0
        )

    t0 = time.perf_counter()

    with inference_lock:
        summary_sentences = predictor.predict(
            question_title=req.question_title,
            sentences=req.sentences
        )

    ms = int((time.perf_counter() - t0) * 1000)
    log.info(f"[SUMMARIZE] selected={len(summary_sentences)}  time={ms}ms")
    for i, s in enumerate(summary_sentences):
        log.info(f"  [{i}] {s[:100]}")

    return SummarizeResponse(
        answer_id=req.answer_id,
        answer_no=req.answer_no,
        is_accepted=req.is_accepted,
        vote_score=req.vote_score,
        summary_sentences=summary_sentences,
        processing_time_ms=ms
    )