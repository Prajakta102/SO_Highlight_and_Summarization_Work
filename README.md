# DevLens: A Framework for Generating Effective Summary and Information Highlighting of Programming Answers

DevLens helps developers read long Stack Overflow (SO) answers faster. It combines:

1. **Summarization:** selects the three most representative sentences of an answer using a code-aware dual encoder (BERT + CodeBERT with a learned gate) followed by a MatchSum-style semantic reranker.
2. **Information highlighting:** three transformer token classifiers that recommend **Code**, **Bold**, and **Italic** formatting.
3. **Chrome extension:** shows both results directly on Stack Overflow pages. It talks to two local FastAPI servers (listed in Chrome as "SO Highlight & Summarize").

| Component | Details |
|---|---|
| Summarization server | FastAPI, port `8000`, `POST /summarize`, `GET /health` |
| Highlighting server | FastAPI, port `9001`, `POST /highlight`, `GET /health` |
| Frontend | Chrome extension (Manifest V3) in `Extension/Frontend` |

> **Trained model weights will be added soon.** Until then, you can train your own models by following [Replicating the Work](#replicating-the-work).

---

## Table of Contents

1. [Results](#results)
2. [Repository Structure](#repository-structure)
3. [System Architecture](#system-architecture)
4. [Environment Setup](#environment-setup)
5. [Data](#data)
6. [Replicating the Work](#replicating-the-work)
7. [Running the Application Locally](#running-the-application-locally)
8. [Troubleshooting](#troubleshooting)

---

## Results

### Summarization (SOSum+ benchmark)

| Metric | ASSORT | BERTSum | LASSO | **DevLens (Ours)** |
|---|:---:|:---:|:---:|:---:|
| Precision | 0.670 | 0.580 | 0.700 | **0.724** |
| Recall | 0.510 | 0.650 | 0.670 | **0.709** |
| F1 | 0.580 | 0.610 | 0.690 | **0.717** |
| ROUGE-1 | 0.397 | 0.645 | 0.717 | **0.778** |
| ROUGE-2 | 0.341 | 0.588 | 0.646 | **0.686** |
| ROUGE-L | 0.392 | 0.590 | 0.709 | **0.764** |

### Information Highlighting

| Type | Model | Precision | Recall | F1 |
|---|---|:---:|:---:|:---:|
| Code | CNN (Ahmed et al.) | 0.720 | 0.660 | 0.690 |
| Code | CodeBERT (Ahmed et al.) | 0.650 | 0.093 | 0.162 |
| Code | **Ours (CodeBERT)** | **0.916** | **0.924** | **0.919** |
| Bold | CNN (Ahmed et al.) | 0.570 | 0.050 | 0.090 |
| Bold | BERT (Ahmed et al.) | 0.630 | 0.006 | 0.011 |
| Bold | **Ours (RoBERTa-large)** | **0.630** | **0.557** | **0.591** |
| Italic | CNN (Ahmed et al.) | 0.640 | 0.010 | 0.020 |
| Italic | BERT (Ahmed et al.) | 0.530 | 0.003 | 0.005 |
| Italic | **Ours (CodeBERT)** | 0.404 | **0.483** | **0.440** |

---

## Repository Structure

```
SO_Highlight_and_Summarization_Work/
├── Extension/
│   ├── Backend/
│   │   ├── summarizer.py        # FastAPI server, port 8000
│   │   ├── highlighter.py       # FastAPI server, port 9001
│   │   └── model/predictor.py   # summarization inference (scorer + reranker)
│   └── Frontend/                # the Chrome extension (load this folder in Chrome)
│       ├── manifest.json
│       ├── background.js
│       ├── content.js
│       ├── popup.html
│       ├── popup.js
│       └── sidebar.css
├── Highlight_Work/
│   ├── code.py                  # trains the Code classifier (CodeBERT)
│   ├── bold.py                  # trains the Bold classifier (RoBERTa-large)
│   └── italic.py                # trains the Italic classifier (CodeBERT)
└── Summary_Work/
    ├── lasso_improved2.py       # trains and evaluates the summarization model
    └── Data/
        ├── train.csv            # SOSum+ training split
        └── test.csv             # SOSum+ test split
```

| Folder | Purpose |
|---|---|
| `Extension/Backend` | Two FastAPI inference servers |
| `Extension/Frontend` | Chrome extension: content script, background service worker, popup, sidebar styles |
| `Highlight_Work` | Training scripts for the three highlighting models |
| `Summary_Work` | Training and evaluation script and data for the summarization model |

---

## System Architecture

```
Stack Overflow page
        |
content.js ---- reads answers, shows the sidebar, marks highlights
        |
background.js ---- sends requests to the servers (answers processed in parallel)
        |
   +----+----------------------+
   |                           |
   v                           v
summarizer.py              highlighter.py
port 8000                  port 9001
POST /summarize            POST /highlight
```

**How a page is processed**

1. `content.js` extracts the question title and every answer's sentences.
2. `background.js` sends each answer to `POST /summarize` and receives the selected sentences.
3. Each selected sentence is sent to `POST /highlight`, which returns Code, Bold, and Italic spans with confidence scores.
4. `content.js` renders the summary cards and marks the spans in the page.

**Summarization model (`Extension/Backend/model/predictor.py`)**

1. A sentence is treated as code-intensive using heuristics (indentation, programming keywords, code punctuation, non-alphabetic ratio above 0.4).
2. Code-intensive sentences are encoded by BERT and CodeBERT and fused by a learned gate: `h = α·h_BERT + (1 − α)·h_CodeBERT`. Other sentences use BERT only.
3. A BiLSTM and a classifier, which also uses the question title, score every sentence.
4. A MatchSum-style reranker runs beam search over combinations of the top-scored sentences and returns the combination most similar (cosine) to the full answer.

**Highlighting models (`Extension/Backend/highlighter.py`)**

1. The Code, Bold, and Italic models run on the same text.
2. Adjacent spans of the same type are merged.
3. Overlapping spans are resolved by priority: Code, then Bold, then Italic.

**Highlighting model configurations**

| Setting | Code | Bold | Italic |
|---|---|---|---|
| Encoder | CodeBERT | RoBERTa-large | CodeBERT |
| Loss | Standard CE | Weighted CE | Weighted CE |
| Class weights | none | [1, 3, 3] (O : B : I) | √(inverse frequency) |
| Learning rate | 3e-5 | 1e-5 | 3e-5 |
| Effective batch size | 32 | 32 (16 × 2) | 32 |
| Max epochs | 5 | 3 | 10 |

---

## Environment Setup

**Requirements**

- Python 3.10 or newer, Git, and Google Chrome.
- The servers use a GPU if one is available, otherwise they run on CPU (slower).
- Training the highlighting models needs an NVIDIA GPU with BF16 support, because the training scripts enable BF16 and TF32.
- On first use, `bert-base-uncased`, `microsoft/codebert-base`, and `roberta-large` are downloaded from Hugging Face, so an internet connection is needed.

```bash
git clone https://github.com/Prajakta102/SO_Highlight_and_Summarization_Work.git
cd SO_Highlight_and_Summarization_Work

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install torch transformers datasets accelerate fastapi uvicorn pydantic numpy pandas scikit-learn rouge-score
```

For GPU use, install the PyTorch build that matches your CUDA version from https://pytorch.org before installing the other packages.

---

## Data

**Summarization (included in this repo).** `Summary_Work/Data/train.csv` (3,286 rows) and `Summary_Work/Data/test.csv` (361 rows) are the SOSum+ split used by LASSO.

| Column | Meaning |
|---|---|
| `answer` | The answer's sentences, joined by `[NEXT]` |
| `answer_id`, `question_id` | Identifiers |
| `question_title` | Used as the query |
| `truth` | 0/1 label per sentence (1 = summative) |
| `tags`, `question_type` | Metadata |

**Highlighting (not included in this repo).** The highlighting scripts use the dataset from Ahmed et al., *Studying and recommending information highlighting in Stack Overflow answers* (Information and Software Technology, 2024). Their replication package is at https://github.com/shaoweiwang2010/REP_2022_Information_highlight_SO. 

---

## Replicating the Work

Trained weights are not in this repository yet, so generate them with the steps below.

### 1. Summarization model

Open `Summary_Work/lasso_improved2.py` and set these paths near the top of the file:

| Variable | Set to |
|---|---|
| `train_path` | Path to `Summary_Work/Data/train.csv` |
| `test_path` | Path to `Summary_Work/Data/test.csv` |
| `SAVE_PATH_CODA` | Where to save the sentence scorer weights (`.pt`) |
| `SAVE_PATH_MATCH` | Where to save the reranker weights (`.pt`) |

The two training loops (under "PHASE 1" and "PHASE 2") are commented out in the file. For a first run, uncomment both loops. Otherwise the script tries to load existing weights from the save paths and fails. Then run:

```bash
cd Summary_Work
python lasso_improved2.py
```

The script trains the sentence scorer, then the reranker, saves both weight files, and prints sentence-level classification reports and ROUGE-1/2/L scores.

### 2. Highlighting models

In each of `Highlight_Work/code.py`, `bold.py`, and `italic.py`, set:

| Variable | Set to |
|---|---|
| `TRAIN_PKL`, `TEST_PKL` | The train and test pickle files for that type |
| `SAVE_DIR` | A folder for the cached tokenized dataset |
| `OUT_DIR` | A folder for checkpoints |

In `code.py` and `bold.py`, the training call is `trainer.train(resume_from_checkpoint=True)`, which fails when no checkpoint exists yet. For a first run, switch to the commented-out `trainer.train()` line just above it. (`italic.py` already uses `trainer.train()`.) Then run:

```bash
cd Highlight_Work
python code.py
python bold.py
python italic.py
```

Each script tokenizes the data, trains, evaluates on the test set, and saves the final model to `OUT_DIR/final_model`.

---

## Running the Application Locally

Everything runs on one computer. The servers and Chrome use `localhost`, so no SSH or port forwarding is needed.

### Step 1: Point the servers to your trained models

- In `Extension/Backend/summarizer.py`, set `CODA_WEIGHTS` and `MATCHSUM_WEIGHTS` to the two `.pt` files from [Replicating the Work](#1-summarization-model).
- In `Extension/Backend/highlighter.py`, set the `checkpoint` entry of the `code`, `bold`, and `italic` blocks in `MODELS_CONFIG` to the matching folders (for example each `OUT_DIR/final_model`). If a configured folder does not exist, the highlighter looks in its parent folder for `final_model` or the highest-numbered `checkpoint-*`.

### Step 2: Start both servers

Use two terminals, with the virtual environment activated in each.

Terminal 1:

```bash
cd Extension/Backend
uvicorn summarizer:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
cd Extension/Backend
uvicorn highlighter:app --host 127.0.0.1 --port 9001
```

Wait for `Summarizer ready` in the first terminal and `Loaded models: ['code', 'bold', 'italic']` in the second. You can also confirm in a browser:

| Check | URL |
|---|---|
| Summarizer | http://localhost:8000/health |
| Highlighter | http://localhost:9001/health |

### Step 3: Load the Chrome extension

1. Open `chrome://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select the `Extension/Frontend` folder.
4. Pin the extension. Its popup shows whether both servers are reachable and which highlight models are loaded.

### Step 4: Use it on Stack Overflow

Open any question at `https://stackoverflow.com/questions/...`.

| Feature | How to use it |
|---|---|
| Summaries | Click the **∑ Summarize** tab on the right edge of the page (or **∑ Summarize This Page** in the popup). A side panel shows one card per answer with its three selected sentences. |
| Highlight colors | Red = Code, Amber = Bold, Green = Italic. Clicking a summary sentence scrolls to it in the answer and marks the same terms there. |
| Writing assistance | Type at least 30 characters in the "Your Answer" editor and click **✨ Suggest Highlights**. Accept or reject each suggestion (or all at once), then click **Apply Accepted to Editor** or **Copy Markdown**. |

### Quick start summary

| Order | Where | Action |
|---|---|---|
| 1 | Code | Set the weight paths in `summarizer.py` and `highlighter.py` |
| 2 | Terminal 1 | Start `summarizer:app` on port 8000 |
| 3 | Terminal 2 | Start `highlighter:app` on port 9001 |
| 4 | Chrome | Load unpacked `Extension/Frontend` |
| 5 | Chrome | Open a Stack Overflow question page |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Answer card shows "Summarizer HTTP 503" | The summarization weights did not load. Check `CODA_WEIGHTS` and `MATCHSUM_WEIGHTS`, and look for `Summarizer FAILED to load` in the terminal |
| Red dot in the extension popup | That server is not running or not reachable. Start it and reopen the popup |
| No highlights appear | Open http://localhost:9001/health and check that `models_loaded` lists `code`, `bold` and `italic` |
| `Address already in use` | Another program is using the port. Stop it, or change the port in the `uvicorn` command, `background.js`, `popup.js`, and `host_permissions` in `manifest.json` |
| Changes to extension files have no effect | Click the reload button for the extension on `chrome://extensions`, then refresh the Stack Overflow tab |
| `CUDA out of memory` | Close other GPU programs, or run on CPU |
| Slow first request | The models load when the servers start, and the first requests can still be slower |
