

import os
import pickle
import numpy as np
import torch
from torch import nn
from datasets import Dataset, Features, Value, Sequence, load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)

# ============================================================
# CONFIG
# ============================================================
TRAIN_PKL = '/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/TRAINING_FILES_RAW/Output_file_bold_train'
TEST_PKL  = '/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/TEST_FILES_RAW/Output_file_bold_test'
SAVE_DIR  = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/ARROW_DATASET_BOLD"
OUT_DIR   = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/CHECKPOINTS/BOLD"
LOG_DIR   = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/LOGS/BOLD"

MODEL_ID  = "roberta-large"

MAX_LEN   = 512
SEED      = 42
set_seed(SEED)

label_list  = ["O", "B-bold", "I-bold"]
label_to_id = {l: i for i, l in enumerate(label_list)}
id_to_label = {i: l for l, i in label_to_id.items()}

# ============================================================
# STEP 0 — VERIFY FILES & CREATE DIRECTORIES
# ============================================================
print("🔍 Checking environment...")

# Check GPU
if torch.cuda.is_available():
    print(f"  ✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"  ✅ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("  ⚠️  No GPU found — training will be slow")

# Check pickle files
for path in [TRAIN_PKL, TEST_PKL]:
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / (1024**2)
        print(f"  ✅ Found: {os.path.basename(path)} ({size_mb:.1f} MB)")
    else:
        print(f"  ❌ NOT FOUND: {path}")
        raise FileNotFoundError(f"File not found: {path}")

for d in [SAVE_DIR, OUT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)
print(f"  ✅ All directories ready")

# ============================================================
# STEP 1 — PEEK AT DATA
# ============================================================
print("\n🔬 Analyzing Bold data structure...")
with open(TRAIN_PKL, "rb") as f:
    sample_data = pickle.load(f)

print(f"  Total training examples : {len(sample_data):,}")

# Deep analysis on first 2000 examples
label_types   = set()
empty_count   = 0
entity_lens   = []
text_lens     = []

for item in sample_data[:2000]:
    text     = item[0]
    entities = item[1].get("entities", [])
    text_lens.append(len(text))

    if not entities:
        empty_count += 1
    for ent in entities:
        label_types.add(ent[2])
        entity_lens.append(int(ent[1]) - int(ent[0]))

print(f"  Label types found       : {label_types}")
print(f"  Empty entity examples   : {empty_count}/2000 ({100*empty_count/2000:.1f}%)")
print(f"  Avg text length (chars) : {np.mean(text_lens):.0f}")
print(f"  Avg entity length(chars): {np.mean(entity_lens):.1f}" if entity_lens else "  No entities found in sample")
print(f"\n  Sample examples:")
for i in range(min(3, len(sample_data))):
    item = sample_data[i]
    print(f"\n  [{i+1}] Text: {item[0][:100]}...")
    print(f"       Entities: {item[1].get('entities', [])[:3]}")

del sample_data

# ============================================================
# STEP 2 — TOKENIZER
# RoBERTa uses standard BPE — no special deps needed
# ============================================================
print(f"\n⏳ Loading tokenizer: {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    use_fast=True,    # Fast tokenizer works fine for RoBERTa
    add_prefix_space=True  # Important for RoBERTa token alignment
)
print(f"  ✅ Tokenizer loaded: {tokenizer.__class__.__name__}")

# ============================================================
# STEP 3 — DATA GENERATOR
# Bold-specific: filters code misuse cases
# ============================================================
def gen_from_pickle_bold(file_path):
    """
    Load Bold pickle with validation and cleaning.
    
    Bold-specific filtering:
    - Remove entities that look like pure code identifiers
      (paper showed Bold is sometimes misused for code)
    - Keep legitimate bold: caveats, updates, references,
      terminology, headings
    """
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    total          = len(data)
    skipped_empty  = 0
    skipped_bad    = 0
    yielded        = 0

    for item in data:
        text     = item[0]
        entities = item[1].get("entities", [])

        # Skip empty text
        if not text or not text.strip():
            skipped_empty += 1
            continue

        # Validate each entity
        valid_entities = []
        for ent in entities:
            try:
                e_start = int(ent[0])
                e_end   = int(ent[1])

                # Basic boundary checks
                if e_start < 0:             continue
                if e_end > len(text):       continue
                if e_start >= e_end:        continue

                # Get actual entity text for content filtering
                entity_text = text[e_start:e_end].strip()

                if not entity_text:         continue

                # Bold-specific: skip pure code patterns
                # These are misuse cases per the paper's findings
                # Only skip if it strongly looks like code
                # (long + has code-specific patterns)
                is_likely_code = (
                    len(entity_text) > 20 and
                    any(p in entity_text for p in [
                        '()', '.method', '->', '::', 
                        '[]', '.append', '.get', '.set'
                    ])
                )
                if is_likely_code:
                    continue

                valid_entities.append((e_start, e_end))

            except (ValueError, IndexError, TypeError):
                skipped_bad += 1
                continue

        yielded += 1
        yield {
            "text":     text,
            "entities": [
                [str(e[0]), str(e[1]), "bold"]
                for e in valid_entities
            ]
        }

    print(f"\n  Generator stats:")
    print(f"    Total    : {total:,}")
    print(f"    Yielded  : {yielded:,}")
    print(f"    Skipped  : {skipped_empty + skipped_bad:,}")

# ============================================================
# STEP 4 — CORRECTED LABEL ALIGNMENT FOR ROBERTA
# RoBERTa adds prefix space to tokens — handled via
# add_prefix_space=True in tokenizer
# ============================================================
def preprocess_function_bold(example):
    """
    Tokenize and align BIO labels for RoBERTa.
    
    RoBERTa specific notes:
    - Uses BPE tokenization
    - add_prefix_space=True ensures proper word boundaries
    - offset_mapping correctly reflects character positions
    """
    text     = example["text"]
    entities = example["entities"]

    # Parse and sort entities by start char
    parsed_entities = []
    for ent in entities:
        try:
            e_start = int(ent[0])
            e_end   = int(ent[1])
            if e_start < e_end <= len(text):
                parsed_entities.append((e_start, e_end))
        except (ValueError, IndexError):
            continue
    parsed_entities.sort(key=lambda x: x[0])

    # Tokenize with offset mapping
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
        return_offsets_mapping=True
    )

    offset_mapping = tokenized["offset_mapping"]

    # Build token → entity index map
    token_entity_map = []
    for tok_start, tok_end in offset_mapping:
        if tok_start == tok_end:
            token_entity_map.append(-1)
            continue

        assigned = -1
        for ent_idx, (e_start, e_end) in enumerate(parsed_entities):
            if tok_end > e_start and tok_start < e_end:
                assigned = ent_idx
                break
        token_entity_map.append(assigned)

    # Assign BIO labels
    labels = []
    for tok_idx, (tok_start, tok_end) in enumerate(offset_mapping):

        # Special / padding token → ignore
        if tok_start == tok_end:
            labels.append(-100)
            continue

        current_entity = token_entity_map[tok_idx]

        if current_entity == -1:
            labels.append(label_to_id["O"])
        else:
            # Find previous real token
            prev_entity = -1
            for prev_idx in range(tok_idx - 1, -1, -1):
                ps, pe = offset_mapping[prev_idx]
                if ps != pe:
                    prev_entity = token_entity_map[prev_idx]
                    break

            # B if first token of entity, I otherwise
            if prev_entity == current_entity:
                labels.append(label_to_id["I-bold"])
            else:
                labels.append(label_to_id["B-bold"])

    tokenized.pop("offset_mapping")
    tokenized["labels"] = labels
    return tokenized

# ============================================================
# STEP 5 — BUILD DATASETS
# ============================================================
features_schema = Features({
    "text":     Value("string"),
    "entities": Sequence(Sequence(Value("string")))
})

def build_dataset(pkl_path, split_name):
    save_path = os.path.join(SAVE_DIR, split_name)

    if os.path.exists(save_path):
        print(f"  ⚡ {split_name} already exists — loading from disk")
        return load_from_disk(save_path)

    print(f"\n⏳ Building {split_name} dataset...")
    ds = Dataset.from_generator(
        lambda: gen_from_pickle_bold(pkl_path),
        features=features_schema
    )
    print(f"  Raw examples loaded: {len(ds):,}")

    ds = ds.map(
        preprocess_function_bold,
        num_proc=8,
        batched=False,
        desc=f"Tokenizing {split_name}"
    )

    ds.save_to_disk(save_path)
    print(f"  ✅ Saved: {len(ds):,} examples → {save_path}")
    return ds

print("\n" + "="*50)
print("BUILDING DATASETS")
print("="*50)
train_ds = build_dataset(TRAIN_PKL, "train")
test_ds  = build_dataset(TEST_PKL,  "test")

# ============================================================
# STEP 6 — LABEL DISTRIBUTION ANALYSIS
# Bold will have severe imbalance — mostly O tokens
# ============================================================
print("\n📊 Analyzing label distribution...")

def analyze_distribution(dataset, name, sample_size=10000):
    all_labels = []
    for ex in dataset.select(range(min(sample_size, len(dataset)))):
        all_labels.extend([l for l in ex['labels'] if l != -100])

    arr   = np.array(all_labels)
    total = len(arr)

    print(f"\n  {name} ({min(sample_size, len(dataset)):,} examples sampled):")
    counts = {}
    for i, lbl in enumerate(label_list):
        c        = int(np.sum(arr == i))
        counts[i] = c
        print(f"    {lbl:10s}: {c:8,} ({100*c/total:.3f}%)")

    return arr, counts

train_arr, train_counts = analyze_distribution(train_ds, "TRAIN")
_,         test_counts  = analyze_distribution(test_ds,  "TEST")

# ============================================================
# STEP 7 — MANUAL MODERATE CLASS WEIGHTS
# ============================================================
class_weights = torch.tensor(
    [1.0, 3.0, 3.0],
    dtype=torch.float32
)

print("\n⚖️ Using manual class weights:")
for lbl, w in zip(label_list, class_weights.tolist()):
    print(f"   {lbl:10s}: {w}")

# ============================================================
# STEP 8 — CUSTOM TRAINER WITH WEIGHTED LOSS
# ============================================================
class WeightedLossTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits

        loss_fn = nn.CrossEntropyLoss(
            weight=self.class_weights,
            ignore_index=-100
        )
        loss = loss_fn(
            logits.view(-1, len(label_list)),
            labels.view(-1)
        )
        return (loss, outputs) if return_outputs else loss
# ============================================================
# STEP 9 — VALIDATION SPLIT
# ============================================================
val_size = min(30000, int(0.05 * len(train_ds)))
split    = train_ds.train_test_split(
    test_size=val_size,
    seed=SEED,
    shuffle=True
)
train_dataset = split["train"]
val_dataset   = split["test"]

print(f"\n📈 Dataset Sizes:")
print(f"  Train : {len(train_dataset):,}")
print(f"  Val   : {len(val_dataset):,}")
print(f"  Test  : {len(test_ds):,}")

# ============================================================
# STEP 10 — MODEL
# ============================================================
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True

print(f"\n⏳ Loading model: {MODEL_ID}")
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_ID,
    num_labels=len(label_list),
    id2label=id_to_label,
    label2id=label_to_id,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1
)
print(f"  ✅ Model loaded")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# STEP 11 — METRICS
# ============================================================
def compute_metrics(p):
    logits, labels = p
    preds = np.argmax(logits, axis=2)

    preds_flat  = preds.flatten()
    labels_flat = labels.flatten()

    mask         = labels_flat != -100
    valid_preds  = preds_flat[mask]
    valid_labels = labels_flat[mask]

    O_ID = label_to_id["O"]

    pred_is_bold = valid_preds  != O_ID
    gold_is_bold = valid_labels != O_ID

    tp = np.sum( pred_is_bold &  gold_is_bold)
    fp = np.sum( pred_is_bold & ~gold_is_bold)
    fn = np.sum(~pred_is_bold &  gold_is_bold)

    precision = float(tp / (tp + fp + 1e-10))
    recall    = float(tp / (tp + fn + 1e-10))
    f1        = float(2 * precision * recall / (precision + recall + 1e-10))
    accuracy  = float(np.mean(valid_preds == valid_labels))

    b_mask   = valid_labels == label_to_id["B-bold"]
    i_mask   = valid_labels == label_to_id["I-bold"]
    b_recall = float(np.mean(valid_preds[b_mask] != O_ID)) if b_mask.sum() > 0 else 0.0
    i_recall = float(np.mean(valid_preds[i_mask] != O_ID)) if i_mask.sum() > 0 else 0.0

    return {
        "precision"     : round(precision, 4),
        "recall"        : round(recall,    4),
        "f1"            : round(f1,        4),
        "accuracy"      : round(accuracy,  4),
        "B_bold_recall" : round(b_recall,  4),
        "I_bold_recall" : round(i_recall,  4),
    }

# ============================================================
# STEP 12 — TRAINING ARGUMENTS
# Tuned for RoBERTa-large + Bold dataset
# ============================================================
training_args = TrainingArguments(
    output_dir  = OUT_DIR,
    logging_dir = LOG_DIR,

    num_train_epochs            = 3,
    per_device_train_batch_size = 16,   # RoBERTa-large needs more memory
    per_device_eval_batch_size  = 32,
    gradient_accumulation_steps = 2,    # Effective batch = 32

    learning_rate = 1e-5,      # Lower LR for large model
    weight_decay  = 0.01,
    warmup_ratio  = 0.1,
    max_grad_norm = 1.0,

    bf16                   = True,
    tf32                   = True,
    dataloader_num_workers = 4,
    dataloader_pin_memory  = True,
   

    logging_steps          = 200,
    save_steps             = 1000,
    eval_strategy          = "steps",
    eval_steps             = 1000,
    save_total_limit       = 3,
    load_best_model_at_end = True,
    metric_for_best_model  = "f1",
    greater_is_better      = True,
    report_to              = "none"
)

# ============================================================
# STEP 13 — TRAIN
# ============================================================
trainer = WeightedLossTrainer(
    class_weights   = class_weights,
    model           = model,
    args            = training_args,
    train_dataset   = train_dataset,
    eval_dataset    = val_dataset,
    compute_metrics = compute_metrics,
    callbacks       = [EarlyStoppingCallback(early_stopping_patience=3)]
)


print("\n" + "="*50)
print("🚀 STARTING BOLD MODEL TRAINING")
print("="*50)
print(f"  Model      : {MODEL_ID}")
print(f"  Labels     : {label_list}")
print(f"  Batch size : 16 × 2 = 32 effective")
print(f"  Epochs     : 10 (early stop patience=3)")
print(f"  LR         : 1e-5 with 10% warmup")
print(f"  Loss       : Weighted CrossEntropy")
print("="*50)

# trainer.train()
trainer.train(resume_from_checkpoint=True)
# ============================================================
# STEP 14 — FINAL EVALUATION
# ============================================================
print("\n📊 Evaluating on Test Set...")
results = trainer.evaluate(test_ds)

print("\n" + "="*50)
print("✅ BOLD MODEL — FINAL RESULTS")
print("="*50)
for k, v in results.items():
    print(f"  {k:30s}: {v}")

print("\n📈 vs Paper's CNN Baseline:")
print(f"  {'Metric':<12} {'Paper CNN':>12} {'Ours':>12}")
print(f"  {'-'*36}")
print(f"  {'Precision':<12} {'0.57':>12} {results.get('eval_precision','N/A'):>12}")
print(f"  {'Recall':<12} {'0.05':>12} {results.get('eval_recall','N/A'):>12}")
print(f"  {'F1':<12} {'0.09':>12} {results.get('eval_f1','N/A'):>12}")

# Save
final_path = os.path.join(OUT_DIR, "final_model")
trainer.save_model(final_path)
tokenizer.save_pretrained(final_path)
print(f"\n💾 Saved to: {final_path}")