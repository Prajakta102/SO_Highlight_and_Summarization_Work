# DevLens

DevLens is a Chrome extension for Stack Overflow. It summarizes answers and highlights code, bold, and italic text using two local Python services.

## Contents

1. [Demo video](#demo-video)
2. [Run the Chrome extension locally](#run-the-chrome-extension-locally)
3. [Replicate the work and train models](#replicate-the-work-and-train-models)
4. [Results](#results)
5. [Troubleshooting](#troubleshooting)

## Demo video

[Watch the DevLens demo on YouTube](https://www.youtube.com/watch?v=GviuC1iZegc)

## Run the Chrome extension locally

### Requirements

| Requirement | Recommended |
|---|---|
| Operating system | Windows 10 or 11 |
| Python | 3.10 or 3.11 |
| Browser | Google Chrome |
| Memory | 16 GB RAM; 32 GB is more comfortable |
| GPU | Optional; CPU inference works but is slower |
| Internet | Needed on first run to download Hugging Face base models |

### 1. Clone the repository

Open PowerShell where you want the project, then run:

```powershell
git clone https://github.com/Prajakta102/SO_Highlight_and_Summarization_Work.git
cd SO_Highlight_and_Summarization_Work
```

### 2. Download and extract the trained weights

The large weights are shared as assets in this repository's [GitHub Releases](https://github.com/Prajakta102/SO_Highlight_and_Summarization_Work/releases). Download the weight archive(s) there and extract them into `Extension/weights`, preserving this folder structure:

```text
Extension/weights/
├── Summary/
│   ├── saved_coda_weights2.pt
│   └── saved_matchsum_weights2.pt
├── Code/
│   └── checkpoint-30000/
├── Bold/
│   └── final_model/
└── italic/
    └── final_model/
```

Release assets are part of this GitHub repository, but are downloaded separately from the source-code clone. GitHub does not allow files this large in normal repository history.

### 3. Create a Python environment and install dependencies

Run these commands from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch transformers datasets accelerate fastapi "uvicorn[standard]" pydantic numpy pandas scikit-learn rouge-score safetensors
```

If Python 3.11 is unavailable, create the environment with `py -3.10 -m venv .venv`. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` and activate again.

For NVIDIA GPU inference, install the PyTorch build that matches your CUDA setup from <https://pytorch.org/get-started/locally/>. On the first server start, Hugging Face downloads the BERT, CodeBERT, and RoBERTa base models.

### 4. Update the weight paths in the backend

The backend files contain absolute paths. Change them to the paths on your computer before starting the services.

In `Extension/Backend/summarizer.py`, set:

```python
CODA_WEIGHTS = r"C:\path\to\SO_Highlight_and_Summarization_Work\Extension\weights\Summary\saved_coda_weights2.pt"
MATCHSUM_WEIGHTS = r"C:\path\to\SO_Highlight_and_Summarization_Work\Extension\weights\Summary\saved_matchsum_weights2.pt"
```

In `Extension/Backend/highlighter.py`, set each model's `checkpoint` path:

| Model | Folder to use |
|---|---|
| Code | `Extension\weights\Code\checkpoint-30000` |
| Bold | `Extension\weights\Bold\final_model` |
| Italic | `Extension\weights\italic\final_model` |

For example, if you cloned the repository into `C:\DevLens`, the Code path is `C:\DevLens\Extension\weights\Code\checkpoint-30000`. Keep the model names, labels, thresholds, and priorities unchanged.

### 5. Start both backend services

Open two PowerShell windows at the repository root. Activate `.venv` in each.

**Window 1 — summarizer**

```powershell
cd Extension\Backend
python -m uvicorn summarizer:app --host 127.0.0.1 --port 8000
```

**Window 2 — highlighter**

```powershell
cd Extension\Backend
python -m uvicorn highlighter:app --host 127.0.0.1 --port 9001
```

Keep both windows open. Check that the services are ready:

| Service | Health check |
|---|---|
| Summarizer | <http://127.0.0.1:8000/health> |
| Highlighter | <http://127.0.0.1:9001/health> |

### 6. Load the Chrome extension

1. Open `chrome://extensions`.
2. Turn on **Developer mode**.
3. Click **Load unpacked** and select the repository's `Extension/Frontend` folder.
4. Open a Stack Overflow question page and use the DevLens sidebar or extension popup.

The extension popup should show both backend services as ready.

## Replicate the work and train models

Training is optional. The summarization training data is included; the highlighting training pickle files must be obtained separately.

### Summarization

The SOSum+ data is in `Summary_Work/Data` (`train.csv` has 3,286 rows; `test.csv` has 361 rows). In `Summary_Work/lasso_improved2.py`, update `train_path`, `test_path`, `SAVE_PATH_CODA`, and `SAVE_PATH_MATCH` to paths on your computer.

The training loops under `PHASE 1` and `PHASE 2` are commented out. Uncomment them for a fresh training run, then:

```powershell
cd Summary_Work
python lasso_improved2.py
```

### Highlighting

The highlighting dataset is not included. Get the data from the [Ahmed et al. replication package](https://github.com/shaoweiwang2010/REP_2022_Information_highlight_SO). In `Highlight_Work/code.py`, `bold.py`, and `italic.py`, update `TRAIN_PKL`, `TEST_PKL`, `SAVE_DIR`, and `OUT_DIR`. For a fresh run, use `trainer.train()` rather than resuming from a checkpoint.

#### Highlighting model configuration

| Setting | Code | Bold | Italic |
|---|---|---|---|
| Encoder | CodeBERT | RoBERTa-large | CodeBERT |
| Loss | Standard CE | Weighted CE | Weighted CE |
| Class weights | none | `[1, 3, 3]` | `√(inverse frequency)` |
| Learning rate | `3e-5` | `1e-5` | `3e-5` |
| Effective batch size | 32 | 32 (16 × 2) | 32 |
| Max epochs | 5 | 3 | 10 |

```powershell
cd Highlight_Work
python code.py
python bold.py
python italic.py
```

Each script evaluates the trained model and saves its final checkpoint under `OUT_DIR/final_model`.

## Results

### Summarization (SOSum+)

| Metric | ASSORT | BERTSum | LASSO | DevLens |
|---|---:|---:|---:|---:|
| Precision | 0.670 | 0.580 | 0.700 | **0.724** |
| Recall | 0.510 | 0.650 | 0.670 | **0.709** |
| F1 | 0.580 | 0.610 | 0.690 | **0.717** |
| ROUGE-1 | 0.397 | 0.645 | 0.717 | **0.778** |
| ROUGE-2 | 0.341 | 0.588 | 0.646 | **0.686** |
| ROUGE-L | 0.392 | 0.590 | 0.709 | **0.764** |

### Information highlighting

| Type | Model | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Code | DevLens (CodeBERT) | **0.916** | **0.924** | **0.919** |
| Bold | DevLens (RoBERTa-large) | 0.630 | 0.557 | **0.591** |
| Italic | DevLens (CodeBERT) | 0.404 | **0.483** | **0.440** |

## Troubleshooting

| Problem | Check |
|---|---|
| Summarizer reports that weights did not load | Verify both `.pt` paths in `summarizer.py` and restart the service |
| Highlighter reports no models loaded | Verify all three checkpoint paths in `highlighter.py` and restart the service |
| Extension says a service is offline | Keep both backend windows running and check their health URLs |
| Extension changes do not appear | Reload it at `chrome://extensions`, then refresh the Stack Overflow tab |
| CUDA out of memory | Close other GPU applications or run on CPU |
