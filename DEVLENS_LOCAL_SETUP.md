# DevLens Local Setup

This guide explains how to run DevLens locally on Windows. It assumes a new user wants to run the included Chrome extension and model weights.

## Quick overview

| Task | Location |
|---|---|
| Chrome extension | `Extension/Frontend` |
| Summarizer server | `Extension/Backend/summarizer.py` |
| Highlighter server | `Extension/Backend/highlighter.py` |
| Summarization weights | `Extension/weights/Summary` |
| Highlighting weights | `Extension/weights/Code`, `Extension/weights/Bold`, `Extension/weights/italic` |
| Training data | `Summary_Work/Data` |

## System requirements

| Component | Recommended requirement |
|---|---|
| Operating system | Windows 10 or 11 |
| Python | Python 3.10 or 3.11 |
| Browser | Google Chrome or another Chromium browser |
| RAM | 16 GB for normal use; 32 GB for better processing |
| Free disk space | At least 10 GB |
| GPU | Optional for normal use |
| GPU VRAM | 8 GB minimum; 16 GB or more is safer |
| Internet | Required for the first Hugging Face model download |

The application runs on CPU without a GPU, but inference is slower.

Training needs an NVIDIA GPU with CUDA, sufficient VRAM, and substantial free disk space.

## Included files

| Item | Location |
|---|---|
| CODA summarization weight | `Extension/weights/Summary/saved_coda_weights2.pt` |
| MatchSum summarization weight | `Extension/weights/Summary/saved_matchsum_weights2.pt` |
| Code highlighting model | `Extension/weights/Code/checkpoint-30000` |
| Bold highlighting model | `Extension/weights/Bold/final_model` |
| Italic highlighting model | `Extension/weights/italic/final_model` |
| Training CSV | `Summary_Work/Data/train.csv` |
| Test CSV | `Summary_Work/Data/test.csv` |

Download both archives from the [DevLens model weights release](https://github.com/Prajakta102/SO_Highlight_and_Summarization_Work/releases/tag/v1.0.0-model-weights):

| Release asset | Contents |
|---|---|
| `devlens_summarization_weights.zip` | CODA and MatchSum `.pt` files |
| `devlens_highlighting_code_italic.zip` | Code and Italic model folders |
| `devlens_highlighting_bold.zip` | Bold model folder |

Extract all three archives into `Extension/weights`. Keep the folders from the archives so the paths in the table above remain intact.

| Data file | Rows |
|---|---:|
| `train.csv` | 3,286 |
| `test.csv` | 361 |

The `Highlight_Work` data is not included. The highlighting training scripts require separate pickle files.

## 1. Open the project

Open PowerShell in the repository root, the folder containing `Extension`, `Summary_Work`, and `Highlight_Work`.

```powershell
cd C:\path\to\SO_Highlight_and_Summarization_Work-main
```

## 2. Create the Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Install packages

```powershell
python -m pip install torch transformers datasets accelerate fastapi "uvicorn[standard]" pydantic numpy pandas scikit-learn rouge-score safetensors
```

Check the active device:

```powershell
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

For a GPU, install the matching PyTorch CUDA build from:

<https://pytorch.org/get-started/locally/>

## 4. Configure the summarizer

The backend currently uses absolute Windows paths. Before starting it on your computer, Open `Extension/Backend/summarizer.py` and set the two absolute paths to the files in your extracted project:

```python
CODA_WEIGHTS = r"C:\path\to\this-repository\Extension\weights\Summary\saved_coda_weights2.pt"
MATCHSUM_WEIGHTS = r"C:\path\to\this-repository\Extension\weights\Summary\saved_matchsum_weights2.pt"
```

## 5. Configure the highlighter

In `Extension/Backend/highlighter.py`, set each `checkpoint` value to the corresponding absolute folder path on your computer:

| Model | Configuration folder |
|---|---|
| Code | `Extension/weights/Code/checkpoint-30000` |
| Bold | `Extension/weights/Bold/final_model` |
| Italic | `Extension/weights/italic/final_model` |

For example, if you extracted the repository to `C:\DevLens`, the Code checkpoint path is `C:\DevLens\Extension\weights\Code\checkpoint-30000`. Keep the base model, labels, thresholds, and priority settings unchanged.

## 6. Start the summarizer

Use one PowerShell terminal:

```powershell
cd C:\path\to\this-repository
.\.venv\Scripts\Activate.ps1
cd Extension\Backend
python -m uvicorn summarizer:app --host 127.0.0.1 --port 8000
```

Keep this terminal open.

| Check | Expected result |
|---|---|
| URL | http://127.0.0.1:8000/health |
| Response | `"model_loaded": true` |

## 7. Start the highlighter

Use a second PowerShell terminal:

```powershell
cd C:\path\to\this-repository
.\.venv\Scripts\Activate.ps1
cd Extension\Backend
python -m uvicorn highlighter:app --host 127.0.0.1 --port 9001
```

Keep this terminal open.

| Check | Expected result |
|---|---|
| URL | http://127.0.0.1:9001/health |
| Response | `code`, `bold`, and `italic` in `models_loaded` |

## 8. Load the Chrome extension

| Step | Action |
|---|---|
| 1 | Open Chrome |
| 2 | Enter `chrome://extensions` |
| 3 | Turn on Developer mode |
| 4 | Click Load unpacked |
| 5 | Select `Extension/Frontend` |
| 6 | Pin DevLens in Chrome |

The extension popup should show both servers as ready.

## 9. Use DevLens

Open a Stack Overflow question at:

<https://stackoverflow.com/questions/...>

| Feature | How to use |
|---|---|
| Summarize answers | Click the summary tab on the page or use the popup button |
| Code highlight | Red |
| Bold highlight | Amber |
| Italic highlight | Green |
| Writing help | Enter at least 30 characters in the answer editor, then choose Suggest Highlights |

## Troubleshooting

| Problem | Fix |
|---|---|
| Summarizer is offline | Check port 8000 and restart `summarizer:app` |
| Highlighter is offline | Check port 9001 and restart `highlighter:app` |
| Model is not loaded | Confirm weight paths in the backend files |
| Address already in use | Stop the existing process or change ports in the backend and frontend |
| Extension changes do not appear | Reload the extension, then refresh the Stack Overflow page |
| Hugging Face download fails | Check internet access, disk space, and proxy settings |
| CUDA out of memory | Close GPU programs or run on CPU |
| Processing is slow | Wait for startup to finish or use a CUDA GPU |

To stop either server, press `Ctrl+C` in its terminal.
