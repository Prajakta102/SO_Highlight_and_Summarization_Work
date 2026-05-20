"""
backend/model/predictor.py
==========================
WHO AM I:
    Summarization inference engine.
    Loads CODA + MatchSumReranker weights once at startup.

WHAT I DO:
    predict(question_title, sentences)
        Step 1 — CODA scores each sentence (prob of being summative)
        Step 2 — MatchSum picks the best combination of sentences
    Returns: list of selected summary sentences

CALLED BY:
    backend/summarizer.py  →  Predictor.predict(...)
"""

import logging
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from transformers import AutoModel, AutoTokenizer

log    = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BERT_MODEL     = "bert-base-uncased"
CODEBERT_MODEL = "microsoft/codebert-base"
MAX_LENGTH     = 128

HTML_TAGS = [
    "<sub>","</sub>","<b>","</b>","<code>","</code>","<li>","</li>",
    "<ul>","</ul>","<em>","</em>","<a>","</a>","<br>","</br>","<hr>",
    "<strong>","</strong>","&lt;","&gt;"
]
CODE_SIGNALS = [
    "def ","return ","import ","class ","for ","while ","if ",
    "else:","elif ","try:","except ","lambda ","{","}","->","=>",
    "==","!=","++","--","#include","System.out","printf","cout",
    "NULL","nullptr","public ","private ","void ","int ","String ","bool "
]

def preprocess(text: str) -> str:
    for tag in HTML_TAGS:
        text = text.replace(tag, " ")
    text = text.replace("\ufffd", "")
    return re.sub(r'\s+', ' ', text).strip()

def is_code_sentence(s: str) -> bool:
    return (
        s.startswith("    ") or s.startswith("\t")
        or any(sig in s for sig in CODE_SIGNALS)
        or sum(1 for c in s if not c.isalpha()) / max(len(s), 1) > 0.4
    )

# ── CODA model (exact architecture from lasso_improved2.py) ──────────────────
class CODA(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert     = AutoModel.from_pretrained(BERT_MODEL)
        self.codebert = AutoModel.from_pretrained(CODEBERT_MODEL)
        for p in list(self.bert.parameters()) + list(self.codebert.parameters()):
            p.requires_grad = False
        self.gate = nn.Sequential(
            nn.Linear(1536, 256), nn.ReLU(), nn.Linear(256, 1), nn.Sigmoid()
        )
        self.lstm = nn.LSTM(768, 128, 1, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.Dropout(0.1), nn.ReLU(),
            nn.Linear(256, 128), nn.Dropout(0.1), nn.ReLU(),
            nn.Linear(128, 2)
        )
        self.softmax = nn.LogSoftmax(dim=1)

    def _cls(self, model, seq, mask):
        return model(seq.unsqueeze(0),
                     attention_mask=mask.unsqueeze(0)).last_hidden_state[0][0]

    def encode(self, seq, mask, text: str):
        hb = self._cls(self.bert, seq, mask)
        if is_code_sentence(text):
            hc    = self._cls(self.codebert, seq, mask)
            alpha = self.gate(torch.cat([hb, hc], 0).unsqueeze(0)).squeeze()
            return (alpha * hb + (1 - alpha) * hc).unsqueeze(0)
        return hb.unsqueeze(0)

    def forward(self, anchor_seq, anchor_mask, sample_seq, sample_mask, sentence_texts):
        output = []
        for i in range(len(anchor_seq)):
            ea = self._cls(self.bert, anchor_seq[i], anchor_mask[i]).unsqueeze(0)
            ss, sm, st = sample_seq[i], sample_mask[i], sentence_texts[i]
            n  = min(ss.shape[0], len(st))
            es = [self.encode(ss[j], sm[j], st[j]) for j in range(n)]
            embed    = torch.cat([ea] + es, 0)
            lstm_out = self.lstm(embed)[0]
            tile     = torch.mm(torch.ones(n, 1).to(DEVICE), lstm_out[0].unsqueeze(0))
            output.append(self.classifier(torch.cat((tile, lstm_out[1:]), 1)))
        return self.softmax(torch.cat(output, 0))


# ── MatchSum reranker (exact architecture from lasso_improved2.py) ────────────
class MatchSumReranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(BERT_MODEL)
        self.tok     = AutoTokenizer.from_pretrained(BERT_MODEL)

    def encode_text(self, text: str) -> torch.Tensor:
        t = self.tok(text, max_length=512, padding='max_length',
                     truncation=True, return_tensors="pt")
        return self.encoder(
            t['input_ids'].to(DEVICE),
            attention_mask=t['attention_mask'].to(DEVICE)
        ).last_hidden_state[0][0]

    def forward(self, sentences, scores, top_n=7, select_k=3, beam_size=4):
        self.encoder.eval()
        if not sentences: return []
        select_k = min(select_k, len(sentences))
        ranked   = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_n    = min(top_n, len(ranked))
        cands    = [[i] for i in ranked[:top_n]]
        if not cands: return []
        dv = self.encode_text(" ".join(sentences))
        for _ in range(select_k - 1):
            nc = [list(set(c + [i])) for c in cands
                  for i in ranked[:top_n] if i not in c]
            if not nc: break
            scored = sorted(
                [(c, F.cosine_similarity(
                    dv.unsqueeze(0),
                    self.encode_text(" ".join(sentences[i] for i in c)).unsqueeze(0)
                  ).item()) for c in nc],
                key=lambda x: x[1], reverse=True
            )[:beam_size]
            cands = [c for c, _ in scored]
            if not cands: break
        return sorted(cands[0] if cands else ranked[:select_k])


# ── Public Predictor class ────────────────────────────────────────────────────
class Predictor:
    """
    Load once. Call predict() many times.
    """
    def __init__(self, coda_path: str, matchsum_path: str):
        self._ready = False
        try:
            log.info("Loading BERT tokenizer...")
            self.tok = AutoTokenizer.from_pretrained(BERT_MODEL)

            log.info(f"Loading CODA weights from: {coda_path}")
            self.coda = CODA().to(DEVICE)
            self.coda.load_state_dict(torch.load(coda_path, map_location=DEVICE))
            self.coda.eval()

            log.info(f"Loading MatchSum weights from: {matchsum_path}")
            self.reranker = MatchSumReranker().to(DEVICE)
            self.reranker.load_state_dict(torch.load(matchsum_path, map_location=DEVICE))
            self.reranker.eval()

            self._ready = True
            log.info(f"Summarizer ready on {DEVICE}")
        except Exception as e:
            log.error(f"Summarizer load failed: {e}", exc_info=True)

    def is_ready(self) -> bool:
        return self._ready

    def predict(self, question_title: str, sentences: List[str]) -> List[str]:
        """
        Returns selected summary sentences from the input list.
        """
        if not sentences:
            return []

        title = preprocess(question_title)
        sents = [preprocess(s) for s in sentences]

        # Tokenize question
        tq = self.tok(title, max_length=MAX_LENGTH, padding='max_length',
                      truncation=True, return_tensors="pt")
        qi = tq['input_ids'].to(DEVICE).squeeze(0)
        qm = tq['attention_mask'].to(DEVICE).squeeze(0)

        # Tokenize sentences
        ts = self.tok(sents, max_length=MAX_LENGTH, padding='max_length', truncation=True)
        si = torch.tensor(ts['input_ids']).to(DEVICE)
        sm = torch.tensor(ts['attention_mask']).to(DEVICE)

        # STEP 1 — score sentences with CODA
        with torch.no_grad():
            logits = self.coda([qi], [qm], [si], [sm], [sents])
        scores = torch.exp(logits)[:, 1].cpu().float().numpy().tolist()

        # STEP 2 — pick best combination with MatchSum
        idx = self.reranker(
            sentences=sents, scores=scores,
            top_n=min(7, len(sents)), select_k=min(3, len(sents))
        )
        return [sentences[i] for i in idx]