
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
TRAIN_PKL = '/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/TRAINING_FILES_RAW/Output_file_italic_train'
TEST_PKL  = '/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/TEST_FILES_RAW/Output_file_italic_test'
SAVE_DIR  = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/ARROW_DATASET_ITALIC"
OUT_DIR   = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/CHECKPOINTS/ITALIC"
LOG_DIR   = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/LOGS/ITALIC"

MODEL_ID = "microsoft/codebert-base"

MAX_LEN  = 512
SEED     = 42
set_seed(SEED)

label_list  = ["O", "B-italic", "I-italic"]
label_to_id = {l: i for i, l in enumerate(label_list)}
id_to_label = {i: l for l, i in label_to_id.items()}

# ============================================================
# STEP 0 — ENVIRONMENT CHECK
# ============================================================
print("🔍 Environment Check...")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  ✅ GPU  : {gpu_name}")
    print(f"  ✅ VRAM : {vram_gb:.1f} GB")
else:
    print("  ⚠️  No GPU detected")

for path in [TRAIN_PKL, TEST_PKL]:
    if os.path.exists(path):
        mb = os.path.getsize(path) / 1024**2
        print(f"  ✅ {os.path.basename(path)} ({mb:.1f} MB)")
    else:
        raise FileNotFoundError(f"❌ Not found: {path}")

for d in [SAVE_DIR, OUT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)
print("  ✅ Directories ready")

# ============================================================
# STEP 1 — DEEP DATA ANALYSIS
# Italic-specific analysis to understand content
# ============================================================
print("\n🔬 Deep Analysis of Italic Data...")

with open(TRAIN_PKL, "rb") as f:
    sample_data = pickle.load(f)

total_examples = len(sample_data)
print(f"  Total examples: {total_examples:,}")

# Analyze content patterns
label_types      = set()
empty_count      = 0
entity_char_lens = []
text_char_lens   = []
single_word_ents = 0
multi_word_ents  = 0

for item in sample_data[:5000]:
    text     = item[0]
    entities = item[1].get("entities", [])
    text_char_lens.append(len(text))

    if not entities:
        empty_count += 1
        continue

    for ent in entities:
        label_types.add(ent[2])
        e_len = int(ent[1]) - int(ent[0])
        entity_char_lens.append(e_len)
        entity_text = text[int(ent[0]):int(ent[1])]
        word_count  = len(entity_text.split())
        if word_count == 1:
            single_word_ents += 1
        else:
            multi_word_ents += 1

print(f"\n  Label types found       : {label_types}")
print(f"  Empty entity examples   : {empty_count}/5000 ({100*empty_count/5000:.1f}%)")
print(f"  Avg text length (chars) : {np.mean(text_char_lens):.0f}")

if entity_char_lens:
    print(f"  Avg entity len (chars)  : {np.mean(entity_char_lens):.1f}")
    print(f"  Median entity len       : {np.median(entity_char_lens):.1f}")
    print(f"  Single-word entities    : {single_word_ents} ({100*single_word_ents/(single_word_ents+multi_word_ents):.1f}%)")
    print(f"  Multi-word entities     : {multi_word_ents} ({100*multi_word_ents/(single_word_ents+multi_word_ents):.1f}%)")

print(f"\n  Sample examples:")
for i in range(min(5, len(sample_data))):
    item     = sample_data[i]
    text     = item[0]
    entities = item[1].get("entities", [])
    print(f"\n  [{i+1}] Text   : {text[:120]}...")
    for ent in entities[:3]:
        ent_text = text[int(ent[0]):int(ent[1])]
        print(f"        Entity : '{ent_text}' ({ent[2]})")

del sample_data

# ============================================================
# STEP 2 — TOKENIZER
# ============================================================
print(f"\n⏳ Loading tokenizer: {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    use_fast=True
)
print(f"  ✅ {tokenizer.__class__.__name__} loaded")

# ============================================================
# STEP 3 — DATA GENERATOR
# Italic-specific cleaning based on paper findings
# ============================================================
def gen_from_pickle_italic(file_path):
    """
    Load Italic pickle with content-aware cleaning.

    Italic-specific logic:
    - Keep code content (30.8%) — italic used for code identifiers
    - Keep caveat content (25.4%) — warnings and conditions  
    - Keep terminology (12.4%) — technical terms
    - Keep extent words (8.3%) — "at least", "only", "always"
    - Keep references (10.1%) — links and citations
    - Filter only clearly broken/malformed entities
    
    NOTE: Unlike Bold, we do NOT filter code-looking entities
    because 30.8% of italic IS legitimately used for code
    """
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    total         = len(data)
    skipped_empty = 0
    skipped_bad   = 0
    yielded       = 0

    for item in data:
        text     = item[0]
        entities = item[1].get("entities", [])

        # Skip empty text
        if not text or not text.strip():
            skipped_empty += 1
            continue

        # Validate entities
        valid_entities = []
        for ent in entities:
            try:
                e_start = int(ent[0])
                e_end   = int(ent[1])

                # Boundary checks
                if e_start < 0:           continue
                if e_end > len(text):     continue
                if e_start >= e_end:      continue

                entity_text = text[e_start:e_end].strip()
                if not entity_text:       continue

                # Only filter completely empty or
                # purely numeric entities (likely parsing errors)
                if entity_text.isdigit(): continue

                valid_entities.append((e_start, e_end))

            except (ValueError, IndexError, TypeError):
                skipped_bad += 1
                continue

        yielded += 1
        yield {
            "text":     text,
            "entities": [
                [str(e[0]), str(e[1]), "italic"]
                for e in valid_entities
            ]
        }

    print(f"\n  Generator stats:")
    print(f"    Total   : {total:,}")
    print(f"    Yielded : {yielded:,}")
    print(f"    Skipped : {skipped_empty + skipped_bad:,}")

# ============================================================
# STEP 4 — LABEL ALIGNMENT
# ============================================================
def preprocess_function_italic(example):
    """
    Tokenize and align BIO labels for Italic.
    
    Special consideration for Italic:
    - Single word entities are very common (median=1 word)
    - These become B-italic with no I-italic following
    - Multi-word entities (extent phrases like "at least")
      need correct B/I assignment across subwords
    """
    text     = example["text"]
    entities = example["entities"]

    # Parse and sort by start position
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

    # Tokenize
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
        return_offsets_mapping=True
    )
    offset_mapping = tokenized["offset_mapping"]

    # Map tokens to entities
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

        if tok_start == tok_end:
            labels.append(-100)
            continue

        current_entity = token_entity_map[tok_idx]

        if current_entity == -1:
            labels.append(label_to_id["O"])
        else:
            # Check previous real token
            prev_entity = -1
            for prev_idx in range(tok_idx - 1, -1, -1):
                ps, pe = offset_mapping[prev_idx]
                if ps != pe:
                    prev_entity = token_entity_map[prev_idx]
                    break

            if prev_entity == current_entity:
                labels.append(label_to_id["I-italic"])
            else:
                labels.append(label_to_id["B-italic"])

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
        print(f"  ⚡ {split_name} exists — loading from disk")
        return load_from_disk(save_path)

    print(f"\n⏳ Building {split_name}...")
    ds = Dataset.from_generator(
        lambda: gen_from_pickle_italic(pkl_path),
        features=features_schema
    )
    print(f"  Raw: {len(ds):,} examples")

    ds = ds.map(
        preprocess_function_italic,
        num_proc=8,
        batched=False,
        desc=f"Tokenizing {split_name}"
    )

    ds.save_to_disk(save_path)
    print(f"  ✅ Saved: {len(ds):,} examples")
    return ds

print("\n" + "="*50)
print("BUILDING DATASETS")
print("="*50)
train_ds = build_dataset(TRAIN_PKL, "train")
test_ds  = build_dataset(TEST_PKL,  "test")

# ============================================================
# STEP 6 — LABEL DISTRIBUTION
# Italic will have EXTREME imbalance
# Paper had only 477,690 training examples (smallest after Heading)
# ============================================================
print("\n📊 Label Distribution Analysis...")

def analyze_distribution(dataset, name, sample_size=10000):
    all_labels = []
    n_samples  = min(sample_size, len(dataset))
    for ex in dataset.select(range(n_samples)):
        all_labels.extend([l for l in ex['labels'] if l != -100])

    arr   = np.array(all_labels)
    total = len(arr)

    print(f"\n  {name} (from {n_samples:,} examples):")
    counts = {}
    for i, lbl in enumerate(label_list):
        c        = int(np.sum(arr == i))
        counts[i] = c
        bar      = "█" * int(50 * c / total)
        print(f"    {lbl:12s}: {c:8,} ({100*c/total:6.3f}%) {bar}")

    return arr, counts

train_arr, train_counts = analyze_distribution(train_ds, "TRAIN")
_,         test_counts  = analyze_distribution(test_ds,  "TEST")

# ============================================================
# STEP 7 — AGGRESSIVE CLASS WEIGHTS FOR ITALIC
# Italic has WORSE imbalance than Bold
# Paper recall was 0.01 — model learned to predict all O
# We need very aggressive weighting to fix this
# ============================================================
def compute_class_weights_italic(counts):
    """
    For Italic we use more aggressive weighting than Bold/Code
    because italic entities are rarer and more diverse.
    Standard inverse frequency isn't enough here.
    We use square-root inverse frequency for stability.
    """
    total   = sum(counts.values())
    n_cls   = len(label_list)
    weights = []

    print(f"\n⚖️  Italic Class Weights (Aggressive):")
    for i, lbl in enumerate(label_list):
        count = max(counts.get(i, 1), 1)

        # Square root of inverse frequency
        # Less extreme than pure inverse but still corrects imbalance
        w = np.sqrt(total / (n_cls * count))
        weights.append(w)
        print(f"    {lbl:12s}: raw_w={total/(n_cls*count):.2f}  sqrt_w={w:.4f}")

    wt = torch.tensor(weights, dtype=torch.float32)
    # Normalize
    wt = wt / wt.mean()
    print(f"\n  Final normalized weights: {[f'{w:.3f}' for w in wt.tolist()]}")
    return wt

class_weights = compute_class_weights_italic(train_counts)

# ============================================================
# STEP 8 — CUSTOM TRAINER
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

print(f"\n📈 Split Sizes:")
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
)
total_params = sum(p.numel() for p in model.parameters())
print(f"  ✅ Model loaded ({total_params:,} parameters)")

# ============================================================
# STEP 11 — METRICS
# Extra metrics for italic because of its mixed content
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

    pred_is_italic = valid_preds  != O_ID
    gold_is_italic = valid_labels != O_ID

    tp = np.sum( pred_is_italic &  gold_is_italic)
    fp = np.sum( pred_is_italic & ~gold_is_italic)
    fn = np.sum(~pred_is_italic &  gold_is_italic)

    precision = float(tp / (tp + fp + 1e-10))
    recall    = float(tp / (tp + fn + 1e-10))
    f1        = float(2 * precision * recall / (precision + recall + 1e-10))
    accuracy  = float(np.mean(valid_preds == valid_labels))

    # Per label recall — key diagnostic for italic
    b_mask   = valid_labels == label_to_id["B-italic"]
    i_mask   = valid_labels == label_to_id["I-italic"]
    b_recall = float(np.mean(valid_preds[b_mask] != O_ID)) if b_mask.sum() > 0 else 0.0
    i_recall = float(np.mean(valid_preds[i_mask] != O_ID)) if i_mask.sum() > 0 else 0.0

    # How often does model predict italic at all?
    # If this is near 0, model is collapsing to all-O prediction
    pred_italic_rate = float(np.mean(pred_is_italic))
    gold_italic_rate = float(np.mean(gold_is_italic))

    return {
        "precision"        : round(precision,        4),
        "recall"           : round(recall,            4),
        "f1"               : round(f1,                4),
        "accuracy"         : round(accuracy,          4),
        "B_italic_recall"  : round(b_recall,          4),
        "I_italic_recall"  : round(i_recall,          4),
        "pred_italic_rate" : round(pred_italic_rate,  6),
        "gold_italic_rate" : round(gold_italic_rate,  6),
    }

# ============================================================
# STEP 12 — TRAINING ARGUMENTS
# Italic needs more epochs than Code (less data, more diversity)
# Similar to Bold but with slightly different LR
# ============================================================
training_args = TrainingArguments(
    output_dir  = OUT_DIR,
    logging_dir = LOG_DIR,

    # Italic has ~477k training examples (paper stats)
    # More epochs needed to learn diverse patterns
    num_train_epochs            = 10,
    per_device_train_batch_size = 32,
    per_device_eval_batch_size  = 64,
    gradient_accumulation_steps = 1,

    # CodeBERT works well with 3e-5
    learning_rate = 3e-5,
    weight_decay  = 0.01,
    warmup_ratio  = 0.1,
    max_grad_norm = 1.0,

    # Hardware
    bf16                   = True,
    tf32                   = True,
    dataloader_num_workers = 4,
    dataloader_pin_memory  = True,
    
    # Logging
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
print("🚀 STARTING ITALIC MODEL TRAINING")
print("="*50)
print(f"  Model      : {MODEL_ID}")
print(f"  Labels     : {label_list}")
print(f"  Batch size : 32")
print(f"  Epochs     : 10 (early stop patience=3)")
print(f"  LR         : 3e-5 with 10% warmup")
print(f"  Loss       : Weighted CE (sqrt inverse freq)")
print("="*50)

trainer.train()
# trainer.train(resume_from_checkpoint=True)

# ============================================================
# STEP 14 — FINAL EVALUATION + COMPARISON
# ============================================================
print("\n📊 Final Test Evaluation...")
results = trainer.evaluate(test_ds)

print("\n" + "="*50)
print("✅ ITALIC MODEL — FINAL RESULTS")
print("="*50)
for k, v in results.items():
    print(f"  {k:30s}: {v}")

print("\n📈 Comparison with Paper:")
print(f"  {'Metric':<20} {'Paper CNN':>12} {'Ours':>12}")
print(f"  {'-'*44}")
print(f"  {'Precision':<20} {'0.64':>12} {str(results.get('eval_precision','N/A')):>12}")
print(f"  {'Recall':<20} {'0.01':>12} {str(results.get('eval_recall','N/A')):>12}")
print(f"  {'F1':<20} {'0.02':>12} {str(results.get('eval_f1','N/A')):>12}")

# Key diagnostic
pred_rate = results.get('eval_pred_italic_rate', 0)
gold_rate = results.get('eval_gold_italic_rate', 0)
print(f"\n  Diagnostic:")
print(f"  Gold italic token rate  : {gold_rate:.6f}")
print(f"  Pred italic token rate  : {pred_rate:.6f}")
if pred_rate < gold_rate * 0.1:
    print("  ⚠️  Model still collapsing to O — increase class weights")
else:
    print("  ✅ Model is predicting italic tokens")

# Save
final_path = os.path.join(OUT_DIR, "final_model")
trainer.save_model(final_path)
tokenizer.save_pretrained(final_path)
print(f"\n💾 Model saved: {final_path}")