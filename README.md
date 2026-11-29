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

> The complete trained weights are included in `Extension/weights`. No model training is required to run the application locally.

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
│   └── weights/
│       ├── Summary/
│       ├── checkpoint-30000/
│       ├── Bold/final_model/
│       └── italic/final_model/
├── Highlight_Work/
│   ├── code.py
│   ├── bold.py
│   └── italic.py
└── Summary_Work/
    ├── lasso_improved2.py
    └── Data/
        ├── train.csv
        └── test.csv
```

| Folder | Purpose |
|---|---|
| `Extension/Backend` | Two FastAPI inference servers |
| `Extension/Frontend` | Chrome extension: content script, background service worker, popup, sidebar styles |
| `Extension/weights` | All trained summarization and highlighting weights |
| `Highlight_Work` | Training scripts for the three highlighting models |
| `Summary_Work` | Training and evaluation script and data for the summarization model |

---

## System Architecture

```
Stack Overflow page
        |
content.js ---- reads answers, shows the sidebar, marks highlights
        |
background.js ---- sends requests to the servers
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

| Requirement | Minimum | Recommended |
|---|---|---|
| Operating system | Windows 10 or 11 | Windows 11 |
| Python | 3.10 | 3.11 |
| Browser | Chrome or Chromium | Google Chrome |
| RAM | 16 GB | 32 GB |
| Free disk space | 10 GB | 15 GB |
| GPU | Not required; CPU inference is supported | NVIDIA GPU with 8 GB VRAM |
| Internet | Required for the first Hugging Face model download | Broadband connection |

Training the highlighting models additionally needs an NVIDIA GPU with CUDA, BF16/TF32 support, and enough VRAM for the configured batch size.

### Windows setup

Clone or download the repository, open PowerShell in the repository root, and create a virtual environment:

```powershell
git clone https://github.com/Prajakta102/SO_Highlight_and_Summarization_Work.git
cd SO_Highlight_and_Summarization_Work
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If Python 3.11 is unavailable, use `py -3.10 -m venv .venv`.

If PowerShell blocks virtual-environment activation, allow it only for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

Install the application packages:

```powershell
python -m pip install torch transformers datasets accelerate fastapi "uvicorn[standard]" pydantic numpy pandas scikit-learn rouge-score safetensors
```

For GPU inference, install a PyTorch build that matches your NVIDIA driver and CUDA toolkit:

<https://pytorch.org/get-started/locally/>

Confirm whether PyTorch detected the GPU:

```powershell
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

---

## Data

**Summarization (included in this repo).** `Summary_Work/Data/train.csv` and `Summary_Work/Data/test.csv` are the SOSum+ split used by LASSO.

| Column | Meaning |
|---|---|
| `answer` | The answer's sentences, joined by `[NEXT]` |
| `answer_id`, `question_id` | Identifiers |
| `question_title` | Used as the query |
| `truth` | 0/1 label per sentence |
| `tags`, `question_type` | Metadata |

**Highlighting (not included).** The highlighting scripts use the dataset from Ahmed et al., *Studying and recommending information highlighting in Stack Overflow answers*:
https://github.com/shaoweiwang2010/REP_2022_Information_highlight_SO

---

## Replicating the Work

The trained weights are already in `Extension/weights`, so retraining is optional.

### 1. Summarization model

Open `Summary_Work/lasso_improved2.py` and set the training paths near the top of the file.

| Variable | Set to |
|---|---|
| `train_path` | Path to `Summary_Work/Data/train.csv` |
| `test_path` | Path to `Summary_Work/Data/test.csv` |
| `SAVE_PATH_CODA` | Output `.pt` path for the sentence scorer |
| `SAVE_PATH_MATCH` | Output `.pt` path for the reranker |

Uncomment the training loops under `PHASE 1` and `PHASE 2`, then run:

```bash
cd Summary_Work
python lasso_improved2.py
```

### 2. Highlighting models

In `Highlight_Work/code.py`, `bold.py`, and `italic.py`, set:

| Variable | Set to |
|---|---|
| `TRAIN_PKL`, `TEST_PKL` | The train and test pickle files |
| `SAVE_DIR` | Cached tokenized dataset folder |
| `OUT_DIR` | Checkpoint output folder |

Then run:

```bash
cd Highlight_Work
python code.py
python bold.py
python italic.py
```

---

## Running the Application Locally

Everything in this section is run from the repository on one Windows computer. The backend now uses repository-relative weight paths, so no hard-coded machine paths need to be changed.

### Step 1: Confirm the trained weights

The following files and folders must exist:

| Model | Required location |
|---|---|
| CODA summarizer | `Extension/weights/Summary/saved_coda_weights.pt` |
| MatchSum reranker | `Extension/weights/Summary/saved_matchsum_weights.pt` |
| Code | `Extension/weights/checkpoint-30000/model.safetensors` |
| Bold | `Extension/weights/Bold/final_model/model.safetensors` |
| Italic | `Extension/weights/italic/final_model/model.safetensors` |

Do not use `saved_coda_weights2.pt` or `saved_matchsum_weights2.pt` unless you intentionally retrain and replace them.

### Step 2: Start the summarizer

Open the first PowerShell terminal from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
cd Extension\Backend
python -m uvicorn summarizer:app --host 127.0.0.1 --port 8000
```

Wait until it prints `Summarizer ready`.

Check: <http://127.0.0.1:8000/health>

### Step 3: Start the highlighter

Open a second PowerShell terminal from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
cd Extension\Backend
python -m uvicorn highlighter:app --host 127.0.0.1 --port 9001
```

Wait until it prints `Loaded models: ['code', 'bold', 'italic']`.

Check: <http://127.0.0.1:9001/health>

| Check | URL |
|---|---|
| Summarizer | <http://127.0.0.1:8000/health> |
| Highlighter | <http://127.0.0.1:9001/health> |

### Step 4: Load the Chrome extension

1. Open `chrome://extensions`.
2. Turn on **Developer mode**.
3. Click **Load unpacked**.
4. Select `Extension/Frontend`.
5. Pin **SO Highlight & Summarize** from the Chrome extension menu.

The popup should show both servers as ready.

### Step 5: Open Stack Overflow

Open a Stack Overflow question such as `https://stackoverflow.com/questions/...`, then use the DevLens button or sidebar to summarize the answers.

Keep both PowerShell terminals running while using the extension.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Summarizer FAILED to load` | Confirm both `.pt` files exist in `Extension/weights/Summary` |
| `No highlight models loaded` | Confirm the Code, Bold, and Italic folders exist under `Extension/weights` |
| Summarizer HTTP 503 | Check `CODA_WEIGHTS` and `MATCHSUM_WEIGHTS` |
| Red dot in popup | Start the corresponding server |
| No highlights | Check the highlighter `/health` response |
| Address already in use | Stop the process using the port |
| Extension changes do not appear | Reload the extension, then refresh Stack Overflow |
| CUDA out of memory | Close GPU programs or run on CPU |
