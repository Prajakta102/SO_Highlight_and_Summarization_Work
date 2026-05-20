# ============================================================
# COMPLETE CORRECTED IMPLEMENTATION
# File: train_codebert_ner.py
# ============================================================

import os
import pickle
import numpy as np
import torch
from datasets import Dataset, Features, Value, Sequence, load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)
from torch import nn

# ============================================================
# CONFIG — CHANGED MODEL TO CODEBERT
# ============================================================
# TRAIN_PKL = '/home/info-sec-lab/Prajakta/TRAIN_DATA/Output_file_code_train.pkl'
# TEST_PKL  = '/home/info-sec-lab/Prajakta/TEST_DATA/Output_file_code_test.pkl'
# SAVE_DIR  = "/home/info-sec-lab/Prajakta/Arrow_CodeBERT"
# OUT_DIR   = "/home/info-sec-lab/Prajakta/CodeBERT_Checkpoints"
TRAIN_PKL  = '/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/TRAINING_FILES_RAW/Output_file_code_train.pkl'
TEST_PKL   = '/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/TEST_FILES_RAW/Output_file_code_test.pkl'
SAVE_DIR   = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/DATA/ARROW_DATASET_BIO"        # new save dir
OUT_DIR    = "/home/aman_swaraj/Desktop/PRAJAKTA/HIGHLIGHT_WORK/CHECKPOINTS_BIO"
# ============================================================
# COMPLETE CORRECTED IMPLEMENTATION
# File: train_codebert_ner.py
# ============================================================



# CRITICAL CHANGE: CodeBERT instead of CodeT5+
MODEL_ID  = "microsoft/codebert-base"
MAX_LEN   = 512
SEED      = 42
set_seed(SEED)

# SIMPLIFIED TO 3 LABELS — removes E-code inconsistency
label_list = ["O", "B-code", "I-code"]
label_to_id = {l: i for i, l in enumerate(label_list)}
id_to_label = {i: l for l, i in label_to_id.items()}

# ============================================================
# STEP 1: CORRECTED DATA LOADING
# ============================================================
def gen_from_pickle(file_path):
    """Load pickle, skip empty/invalid entries."""
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    
    skipped = 0
    for item in data:
        text = item[0]
        entities = item[1].get("entities", [])
        
        # Skip empty strings
        if not text or not text.strip():
            skipped += 1
            continue
            
        # Skip if entities are malformed
        valid_entities = []
        for ent in entities:
            try:
                e_start, e_end = int(ent[0]), int(ent[1])
                if e_start < e_end <= len(text):  # Valid boundary check
                    valid_entities.append(ent)
            except (ValueError, IndexError):
                continue
        
        yield {"text": text, "entities": valid_entities}
    
    print(f"  Skipped {skipped} invalid entries")

# ============================================================
# STEP 2: CORRECTED LABEL ALIGNMENT
# This is the most critical fix
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

def preprocess_function(example):
    """
    CORRECTED tokenization with proper B/I/O label alignment.
    Key fix: tracks 'first overlapping token' correctly for subwords.
    """
    text     = example["text"]
    entities = example["entities"]
    
    # Sort entities by start position
    sorted_entities = sorted(
        entities, 
        key=lambda e: int(e[0])
    )
    
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
        return_offsets_mapping=True
    )
    
    offset_mapping = tokenized["offset_mapping"]
    labels = []
    
    # Track which entity index each token belongs to
    # and whether it's the first token of that entity
    
    for tok_idx, (tok_start, tok_end) in enumerate(offset_mapping):
        
        # Special tokens and padding → ignore with -100
        if tok_start == tok_end:
            labels.append(-100)
            continue
        
        assigned_label = "O"
        
        for ent_idx, ent in enumerate(sorted_entities):
            e_start = int(ent[0])
            e_end   = int(ent[1])
            # e_lbl   = ent[2]  # Always B-code/I-code/E-code in your data
            
            # Check if token overlaps with this entity
            # Overlap condition: NOT (token ends before entity OR token starts after entity)
            if tok_end <= e_start or tok_start >= e_end:
                continue  # No overlap, check next entity
            
            # Token overlaps this entity
            # CORRECT B vs I determination:
            # B-code = this is the FIRST token overlapping this entity
            # I-code = subsequent tokens of same entity
            
            # Check if previous non-special token also belonged to same entity
            is_first_token = True
            for prev_idx in range(tok_idx - 1, -1, -1):
                prev_start, prev_end = offset_mapping[prev_idx]
                if prev_start == prev_end:
                    continue  # Skip special tokens
                # Check if previous token also overlapped this entity
                if not (prev_end <= e_start or prev_start >= e_end):
                    is_first_token = False
                break
            
            assigned_label = "B-code" if is_first_token else "I-code"
            break  # Token can only belong to one entity
        
        labels.append(label_to_id[assigned_label])
    
    tokenized.pop("offset_mapping")
    tokenized["labels"] = labels
    return tokenized

# ============================================================
# STEP 3: BUILD DATASETS
# ============================================================
features = Features({
    "text":     Value("string"),
    "entities": Sequence(Sequence(Value("string")))
})

def build_and_save_dataset(pkl_path, split_name):
    print(f"⏳ Processing {split_name} data...")
    ds = Dataset.from_generator(
        lambda: gen_from_pickle(pkl_path), 
        features=features
    )
    print(f"  Raw examples: {len(ds)}")
    
    ds = ds.map(
        preprocess_function,
        num_proc=16,
        batched=False,
        desc=f"Tokenizing {split_name}"
    )
    
    save_path = os.path.join(SAVE_DIR, split_name)
    ds.save_to_disk(save_path)
    print(f"✅ {split_name} saved to {save_path} ({len(ds)} examples)")
    return ds

# Uncomment to rebuild:
build_and_save_dataset(TRAIN_PKL, "train")
build_and_save_dataset(TEST_PKL, "test")

# ============================================================
# STEP 4: LOAD DATA & ANALYZE DISTRIBUTION
# ============================================================
print("📂 Loading preprocessed data...")
full_train_ds = load_from_disk(os.path.join(SAVE_DIR, "train"))
test_ds       = load_from_disk(os.path.join(SAVE_DIR, "test"))

# IMPORTANT: Check label distribution before training
def analyze_label_distribution(dataset, name):
    all_labels = []
    for ex in dataset.select(range(min(10000, len(dataset)))):
        all_labels.extend([l for l in ex['labels'] if l != -100])
    
    all_labels = np.array(all_labels)
    total = len(all_labels)
    print(f"\n📊 Label Distribution in {name} (sample of 10k):")
    for i, lbl in enumerate(label_list):
        count = np.sum(all_labels == i)
        print(f"  {lbl}: {count} ({100*count/total:.2f}%)")
    return all_labels

train_labels = analyze_label_distribution(full_train_ds, "Train")


# ============================================================
# STEP 7: VALIDATION SPLIT
# ============================================================
split = full_train_ds.train_test_split(
    test_size=min(100000, int(0.05 * len(full_train_ds))),
    seed=SEED,
    shuffle=True
)
train_dataset = split["train"]
val_dataset   = split["test"]

print(f"\n📈 Dataset Sizes:")
print(f"  Train: {len(train_dataset):,}")
print(f"  Val:   {len(val_dataset):,}")
print(f"  Test:  {len(test_ds):,}")

# ============================================================
# STEP 8: MODEL
# ============================================================
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_ID,
    num_labels=len(label_list),
    id2label=id_to_label,
    label2id=label_to_id,
    hidden_dropout_prob=0.1,        # Regularization
    attention_probs_dropout_prob=0.1
)

# ============================================================
# STEP 9: CORRECTED METRICS
# ============================================================
def compute_metrics(p):
    logits, labels = p
    preds = np.argmax(logits, axis=2)
    
    preds_flat  = preds.flatten()
    labels_flat = labels.flatten()
    
    # Remove padding
    mask        = labels_flat != -100
    valid_preds  = preds_flat[mask]
    valid_labels = labels_flat[mask]
    
    O_ID = label_to_id["O"]
    
    # Binary: code vs not-code (partial match, same as paper)
    pred_is_code = valid_preds  != O_ID
    gold_is_code = valid_labels != O_ID
    
    tp = np.sum( pred_is_code &  gold_is_code)
    fp = np.sum( pred_is_code & ~gold_is_code)
    fn = np.sum(~pred_is_code &  gold_is_code)
    
    precision = tp / (tp + fp + 1e-10)
    recall    = tp / (tp + fn + 1e-10)
    f1        = 2 * precision * recall / (precision + recall + 1e-10)
    accuracy  = np.mean(valid_preds == valid_labels)
    
    # Also report per-label accuracy for debugging
    b_mask = valid_labels == label_to_id["B-code"]
    i_mask = valid_labels == label_to_id["I-code"]
    
    b_acc = np.mean(valid_preds[b_mask] != O_ID) if b_mask.sum() > 0 else 0
    i_acc = np.mean(valid_preds[i_mask] != O_ID) if i_mask.sum() > 0 else 0
    
    return {
        "precision": round(float(precision), 4),
        "recall":    round(float(recall),    4),
        "f1":        round(float(f1),        4),
        "accuracy":  round(float(accuracy),  4),
        "b_code_recall": round(float(b_acc), 4),
        "i_code_recall": round(float(i_acc), 4),
    }

# ============================================================
# STEP 10: TRAINING ARGUMENTS
# ============================================================


training_args = TrainingArguments(
    output_dir    = OUT_DIR,

    # Training duration
    num_train_epochs            = 5,
    per_device_train_batch_size = 32,
    per_device_eval_batch_size  = 64,
    gradient_accumulation_steps = 1,

    # Learning rate
    learning_rate = 3e-5,
    weight_decay  = 0.01,
    warmup_ratio  = 0.06,
    max_grad_norm = 1.0,

    # Hardware
    bf16                   = True,
    tf32                   = True,
    dataloader_num_workers = 4,
    dataloader_pin_memory  = True,

    # Logging and saving
    logging_steps          = 500,
    save_steps             = 5000,
    eval_strategy          = "steps",
    eval_steps             = 5000,
    save_total_limit       = 3,
    load_best_model_at_end = True,
    metric_for_best_model  = "f1",
    greater_is_better      = True,
    report_to              = "none"
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

print("\n🚀 Starting Training...")
print(f"   Model:      {MODEL_ID}")
print(f"   Labels:     {label_list}")
print(f"   Batch size: 32")
print(f"   Epochs:     5 (with early stopping)")

# trainer.train()
trainer.train(resume_from_checkpoint=True)
# ============================================================
# STEP 12: FINAL EVALUATION
# ============================================================
print("\n📊 Final Evaluation on Test Set...")
results = trainer.evaluate(test_ds)
print("\n✅ Test Results:")
for k, v in results.items():
    print(f"   {k}: {v}")

# Save final model
final_model_path = os.path.join(OUT_DIR, "final_model")
trainer.save_model(final_model_path)
print(f"\n💾 Model saved to {final_model_path}")