"""
backend/highlighter.py
======================
WHO AM I:
    FastAPI server running on port 9001.
    I am the HIGHLIGHT service — runs Code, Bold, Italic models.

WHAT I DO:
    POST /highlight
        Receives: text string (one sentence or full answer)
        Runs:     Code model  (codebert)
                  Bold model  (roberta-large)
                  Italic model(codebert)
        Returns:  spans with type + confidence + reconstructed markdown/html

CALLED BY:
    extension/background.js → fetch("http://localhost:9001/highlight")
    (after summarizer returns sentences, background.js highlights each one)

HOW TO RUN:
    uvicorn highlighter:app --host 0.0.0.0 --port 9001 --reload
"""

import os
import glob
import time
import logging
from threading import Lock
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForTokenClassification

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ── Config — update these paths ───────────────────────────────────────────────
MODELS_CONFIG = {
    "code": {
        "checkpoint": r"D:\SO_Highlight_and_Summarization_Work-main\SO_Highlight_and_Summarization_Work-main\Extension\weights\Code\checkpoint-30000",
        "base_model": "microsoft/codebert-base",
        "labels"    : ["O", "B-code",   "I-code"],
        "markup"    : ("`",  "`"),
        "html_tags" : ("<code>",   "</code>"),
        "threshold" : 0.50,
        "priority"  : 3,
    },
    "bold": {
        "checkpoint": r"D:\SO_Highlight_and_Summarization_Work-main\SO_Highlight_and_Summarization_Work-main\Extension\weights\Bold\final_model",
        "base_model": "roberta-large",
        "labels"    : ["O", "B-bold",   "I-bold"],
        "markup"    : ("**", "**"),
        "html_tags" : ("<strong>", "</strong>"),
        "threshold" : 0.55,
        "priority"  : 2,
    },
    "italic": {
        "checkpoint": r"D:\SO_Highlight_and_Summarization_Work-main\SO_Highlight_and_Summarization_Work-main\Extension\weights\italic\final_model",
        "base_model": "microsoft/codebert-base",
        "labels"    : ["O", "B-italic", "I-italic"],
        "markup"    : ("*",  "*"),
        "html_tags" : ("<em>",     "</em>"),
        "threshold" : 0.45,
        "priority"  : 1,
    },
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Global model store ────────────────────────────────────────────────────────
loaded_models = {}
inference_lock = Lock()

# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

def get_latest_checkpoint(base_dir: str) -> str | None:
    """Find latest checkpoint or final_model in directory."""
    final = os.path.join(base_dir, "final_model")
    if os.path.exists(final):
        return final

    ckpts = glob.glob(os.path.join(base_dir, "checkpoint-*"))
    if not ckpts:
        return None

    def get_step(p):
        try:    return int(os.path.basename(p).split("-")[-1])
        except: return -1

    return sorted(ckpts, key=get_step)[-1]


def load_models():
    """Load all 3 highlight models into memory."""
    log.info(f"Loading models on {DEVICE}...")

    for name, cfg in MODELS_CONFIG.items():
        ckpt = cfg["checkpoint"]

        if not os.path.exists(ckpt):
            parent = os.path.dirname(ckpt)
            ckpt   = get_latest_checkpoint(parent)
            if not ckpt:
                log.warning(f"[{name}] No checkpoint found — skipping")
                continue
            log.info(f"[{name}] Auto-found: {os.path.basename(ckpt)}")

        try:
            # CRITICAL: tokenizer from BASE MODEL, weights from checkpoint
            tok = AutoTokenizer.from_pretrained(cfg["base_model"], use_fast=True)
            mdl = AutoModelForTokenClassification.from_pretrained(
                ckpt, ignore_mismatched_sizes=True
            ).to(DEVICE)
            mdl.eval()

            loaded_models[name] = {
                "tokenizer" : tok,
                "model"     : mdl,
                "labels"    : cfg["labels"],
                "markup"    : cfg["markup"],
                "html_tags" : cfg["html_tags"],
                "threshold" : cfg["threshold"],
                "priority"  : cfg["priority"],
            }
            step = os.path.basename(ckpt).replace("checkpoint-", "")
            log.info(f"  ✅ [{name}] loaded (step {step})")

        except Exception as e:
            log.error(f"  ❌ [{name}] failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def predict_spans(text: str, model_name: str) -> list[dict]:
    """
    Predict highlighted spans for one model.
    Returns: [{start, end, text, confidence, type}, ...]
    Uses correct character offset tracking (no concatenation bug).
    """
    if model_name not in loaded_models:
        return []

    cfg       = loaded_models[model_name]
    tok       = cfg["tokenizer"]
    mdl       = cfg["model"]
    labels    = cfg["labels"]
    threshold = cfg["threshold"]

    enc     = tok(
        text,
        truncation=True,
        max_length=512,
        padding=False,
        return_offsets_mapping=True,
        return_tensors="pt"
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    inputs  = {k: v.to(DEVICE) for k, v in enc.items()}

    with torch.no_grad():
        out = mdl(**inputs)

    probs = torch.softmax(out.logits[0], dim=-1).cpu().numpy()
    preds = np.argmax(probs, axis=-1)

    spans       = []
    span_start  = None
    span_end    = None
    span_confs  = []

    for i, (s, e) in enumerate(offsets):
        if s == e:
            if span_start is not None:
                _close_span(spans, text, span_start, span_end, span_confs, model_name)
                span_start, span_end, span_confs = None, None, []
            continue

        lbl  = labels[preds[i]]
        conf = float(probs[i][preds[i]])

        if lbl != "O" and conf >= threshold:
            if span_start is None:
                span_start = s
            span_end = e
            span_confs.append(conf)
        else:
            if span_start is not None:
                _close_span(spans, text, span_start, span_end, span_confs, model_name)
                span_start, span_end, span_confs = None, None, []

    if span_start is not None:
        _close_span(spans, text, span_start, span_end, span_confs, model_name)

    return spans


def _close_span(spans, original_text, char_start, char_end, confs, model_name):
    """Save span using ORIGINAL TEXT SLICE — preserves spaces correctly."""
    raw     = original_text[char_start:char_end]
    stripped = raw.strip()
    if not stripped:
        return

    leading  = len(raw) - len(raw.lstrip())
    trailing = len(raw) - len(raw.rstrip())

    actual_start = char_start + leading
    actual_end   = char_end   - trailing

    if actual_start >= actual_end:
        return

    # Validate
    if original_text[actual_start:actual_end] != stripped:
        actual_start, actual_end = char_start, char_end
        stripped = raw

    spans.append({
        "start"     : actual_start,
        "end"       : actual_end,
        "text"      : stripped,
        "confidence": round(float(np.mean(confs)), 4),
        "type"      : model_name,
    })


def merge_adjacent_spans(spans: list[dict], original_text: str, max_gap: int = 3) -> list[dict]:
    """
    Merge spans of same type that are adjacent or separated by only punctuation.
    Fixes: async/ + aw + ait → async/await
    """
    if len(spans) <= 1:
        return spans

    spans  = sorted(spans, key=lambda x: x["start"])
    merged = [spans[0]]

    for current in spans[1:]:
        previous = merged[-1]

        same_type = previous["type"] == current["type"]
        gap       = current["start"] - previous["end"]

        if same_type and gap <= max_gap:
            between  = original_text[previous["end"]:current["start"]]
            can_merge = all(c in '/-_.' for c in between) or between == ""

            if can_merge:
                new_end  = current["end"]
                new_text = original_text[previous["start"]:new_end].strip()
                new_conf = round((previous["confidence"] + current["confidence"]) / 2, 4)
                merged[-1] = {
                    "start"     : previous["start"],
                    "end"       : new_end,
                    "text"      : new_text,
                    "confidence": new_conf,
                    "type"      : previous["type"],
                }
                continue

        merged.append(current)

    return merged


def resolve_overlaps(all_spans: list[dict]) -> list[dict]:
    """Remove overlapping spans — higher priority type wins. code > bold > italic."""
    if not all_spans:
        return []

    priority = {cfg["type"] if "type" in cfg else name: cfg["priority"]
                for name, cfg in MODELS_CONFIG.items()}
    # Fix: priority uses model name as key
    pmap = {name: cfg["priority"] for name, cfg in MODELS_CONFIG.items()}

    all_spans.sort(key=lambda x: (x["start"], -pmap.get(x["type"], 0)))

    resolved = []
    last_end = 0

    for span in all_spans:
        if span["start"] >= last_end:
            resolved.append(span)
            last_end = span["end"]
        else:
            if resolved:
                curr_p = pmap.get(resolved[-1]["type"], 0)
                new_p  = pmap.get(span["type"],         0)
                if new_p > curr_p:
                    resolved[-1] = span
                    last_end     = span["end"]

    return resolved


def reconstruct_markdown(text: str, spans: list[dict]) -> str:
    """Rebuild text with markdown markup. Preserves all original words."""
    if not spans:
        return text

    result   = ""
    prev_end = 0

    for span in sorted(spans, key=lambda x: x["start"]):
        s   = span["start"]
        e   = span["end"]
        typ = span["type"]
        o, c = MODELS_CONFIG[typ]["markup"]

        result  += text[prev_end:s]
        result  += f"{o}{text[s:e]}{c}"
        prev_end = e

    result += text[prev_end:]
    return result


def reconstruct_html(text: str, spans: list[dict]) -> str:
    """Rebuild text with SO-style HTML tags."""
    if not spans:
        return f"<p>{text}</p>"

    result   = ""
    prev_end = 0

    for span in sorted(spans, key=lambda x: x["start"]):
        s   = span["start"]
        e   = span["end"]
        typ = span["type"]
        o, c = MODELS_CONFIG[typ]["html_tags"]

        result  += text[prev_end:s]
        result  += f"{o}{text[s:e]}{c}"
        prev_end = e

    result += text[prev_end:]
    return f"<p>{result}</p>"


def run_all_models(text: str) -> dict:
    """
    Full pipeline: predict → merge adjacent → resolve overlaps → reconstruct.
    Returns everything the extension needs.
    """
    all_spans = []
    per_model = {}

    for name in loaded_models:
        spans = predict_spans(text, name)
        spans = merge_adjacent_spans(spans, text, max_gap=3)
        per_model[name] = spans
        all_spans.extend(spans)

    resolved = resolve_overlaps(all_spans)
    markdown = reconstruct_markdown(text, resolved)
    html     = reconstruct_html(text, resolved)

    return {
        "spans"    : resolved,
        "per_model": per_model,
        "markdown" : markdown,
        "html"     : html,
    }


# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI
# ══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("=" * 50)
    log.info("Starting Highlighter (port 9001)...")
    load_models()
    log.info(f"Loaded models: {list(loaded_models.keys())}")
    log.info("=" * 50)
    yield
    log.info("Highlighter shutting down.")


app = FastAPI(title="SO Highlighter", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class HighlightRequest(BaseModel):
    text: str


class SpanOut(BaseModel):
    start:      int
    end:        int
    text:       str
    confidence: float
    type:       str


class HighlightResponse(BaseModel):
    spans:          list[SpanOut]
    markdown:       str
    html:           str
    models_used:    list[str]
    processing_ms:  int


@app.get("/health")
def health():
    return {
        "status"       : "ok",
        "models_loaded": list(loaded_models.keys()),
        "device"       : str(DEVICE),
    }


@app.post("/highlight", response_model=HighlightResponse)
def highlight(req: HighlightRequest):
    if not loaded_models:
        raise HTTPException(503, "No highlight models loaded")

    if not req.text or not req.text.strip():
        raise HTTPException(400, "Text cannot be empty")

    text = req.text.strip()
    log.info(f"[HIGHLIGHT] len={len(text)}  text={text[:80]}...")

    t0     = time.perf_counter()
    with inference_lock, torch.inference_mode():
        result = run_all_models(text)
    ms     = int((time.perf_counter() - t0) * 1000)

    log.info(f"[HIGHLIGHT] spans={len(result['spans'])}  time={ms}ms")
    for sp in result["spans"]:
        log.info(f"  [{sp['type']:6s}] '{sp['text']}'  conf={sp['confidence']:.3f}")

    return HighlightResponse(
        spans         = result["spans"],
        markdown      = result["markdown"],
        html          = result["html"],
        models_used   = list(loaded_models.keys()),
        processing_ms = ms,
    )
