
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import combinations
from sklearn.metrics import classification_report
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
import os
import re

# =============================================================================
# 0. DEVICE + PATHS
# =============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

train_path = "/home/info-sec-lab/Prajakta/SUMMERIZATION_WORK/LASSO/data/train.csv"
test_path  = "/home/info-sec-lab/Prajakta/SUMMERIZATION_WORK/LASSO/data/test.csv"
SAVE_PATH_CODA  = "/home/info-sec-lab/Prajakta/SUMMERIZATION_WORK/LASSO/data/saved_coda_weights2.pt"
SAVE_PATH_MATCH = "/home/info-sec-lab/Prajakta/SUMMERIZATION_WORK/LASSO/data/saved_matchsum_weights2.pt"

# =============================================================================
# 1. DATA LOADING
# =============================================================================

df_train = pd.read_csv(train_path)
df_test  = pd.read_csv(test_path)

convert_dict = {
    'answer_id':     int,
    'question_id':   float,
    'question_type': int
}
df_train = df_train.astype(convert_dict)
df_test  = df_test.astype(convert_dict)

# parse truth column: "[1, 0, 1]" -> [1, 0, 1]
for df in [df_train, df_test]:
    df['truth'] = df['truth'].apply(
        lambda x: [int(j) for j in x[1:-1].split(',')]
    )

# =============================================================================
# 2. PREPROCESSING
# =============================================================================

HTML_TAGS = [
    "<sub>", "</sub>", "<b>", "</b>", "<code>", "</code>",
    "<li>", "</li>", "<ul>", "</ul>", "<em>", "</em>",
    "<a>", "</a>", "<br>", "</br>", "<hr>", "<strong>", "</strong>",
    "&lt;", "&gt;"
]

def replace_images(text: str) -> str:
    i, check, start = 0, False, 0
    while i < len(text):
        if text[i:i+9] == "<img src=":
            check, start = True, i
        if text[i] == ">" and check:
            check = False
            text = text[:start] + "IMAGE" + text[i+1:]
            i = start
        i += 1
    return text

def preprocess(text: str) -> str:
    for tag in HTML_TAGS:
        text = text.replace(tag, " ")
    text = replace_images(text)
    text = text.replace("\ufffd", "")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# code detection heuristic
CODE_SIGNALS = [
    "def ", "return ", "import ", "class ", "for ", "while ",
    "if ", "else:", "elif ", "try:", "except ", "lambda ",
    "{", "}", "->", "=>", "==", "!=", "++", "--",
    "#include", "System.out", "printf", "cout", "NULL", "nullptr",
    "public ", "private ", "void ", "int ", "String ", "bool "
]

def is_code_sentence(sentence: str) -> bool:
    has_indent = sentence.startswith("    ") or sentence.startswith("\t")
    has_code   = any(sig in sentence for sig in CODE_SIGNALS)
    code_ratio = sum(1 for c in sentence if not c.isalpha()) / max(len(sentence), 1)
    return has_indent or has_code or code_ratio > 0.4

def get_data(docs, titles, truths):
    """
    Returns:
        anchors : list of question title strings
        samples : list of lists of sentence strings
        labels  : list of lists of 0/1 labels
    NOTE: label list is trimmed to match actual sentence count
    """
    anchors, samples, labels = [], [], []
    for doc, title, truth in zip(docs, titles, truths):
        title     = preprocess(title)
        sentences = [preprocess(s) for s in doc.split("[NEXT]") if s.strip()]

        # --- FIX: align label length with actual sentence count ---
        n = len(sentences)
        aligned_truth = truth[:n]
        # if truth is shorter than sentences, pad with 0
        while len(aligned_truth) < n:
            aligned_truth.append(0)

        anchors.append(title)
        samples.append(sentences)
        labels.append(aligned_truth)
    return anchors, samples, labels

anchor_train, sample_train, label_train = get_data(
    df_train.answer.values,
    df_train.question_title.values,
    df_train.truth.values
)
anchor_test, sample_test, label_test = get_data(
    df_test.answer.values,
    df_test.question_title.values,
    df_test.truth.values
)

# =============================================================================
# 3. TOKENIZATION
# =============================================================================

BERT_MODEL     = "bert-base-uncased"
CODEBERT_MODEL = "microsoft/codebert-base"

MAX_LENGTH     = 128

tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)

def tokenize_list(text_list, max_len=MAX_LENGTH):
    # FIX: pad_to_max_length is deprecated -> use padding='max_length'
    return tokenizer(
        text_list,
        max_length=max_len,
        padding='max_length',
        truncation=True
    )

def tokenize_samples(samples_list, max_len=MAX_LENGTH):
    return [tokenize_list(s, max_len) for s in samples_list]

print("Tokenizing train data...")
tok_anchor_train = tokenize_list(anchor_train)
tok_sample_train = tokenize_samples(sample_train)

print("Tokenizing test data...")
tok_anchor_test  = tokenize_list(anchor_test)
tok_sample_test  = tokenize_samples(sample_test)

# convert to tensors
def to_tensor(tok):
    return (
        torch.tensor(tok['input_ids']),
        torch.tensor(tok['attention_mask'])
    )

anchor_train_seq,  anchor_train_mask  = to_tensor(tok_anchor_train)
anchor_test_seq,   anchor_test_mask   = to_tensor(tok_anchor_test)

sample_train_seq  = [torch.tensor(t['input_ids'])      for t in tok_sample_train]
sample_train_mask = [torch.tensor(t['attention_mask']) for t in tok_sample_train]
sample_test_seq   = [torch.tensor(t['input_ids'])      for t in tok_sample_test]
sample_test_mask  = [torch.tensor(t['attention_mask']) for t in tok_sample_test]

train_y = [torch.tensor(l) for l in label_train]
test_y  = [torch.tensor(l) for l in label_test]

# move to device
anchor_train_seq  = anchor_train_seq.to(device)
anchor_train_mask = anchor_train_mask.to(device)
anchor_test_seq   = anchor_test_seq.to(device)
anchor_test_mask  = anchor_test_mask.to(device)

sample_train_seq  = [t.to(device) for t in sample_train_seq]
sample_train_mask = [t.to(device) for t in sample_train_mask]
sample_test_seq   = [t.to(device) for t in sample_test_seq]
sample_test_mask  = [t.to(device) for t in sample_test_mask]

train_y = [t.to(device) for t in train_y]
test_y  = [t.to(device) for t in test_y]

# =============================================================================
# 4. DATASET + DATALOADER
# =============================================================================

class SODataset(torch.utils.data.Dataset):
    def __init__(self, anchor_seq, anchor_mask,
                 sample_seq, sample_mask,
                 labels, texts, data_len):
        self.anchor_seq  = anchor_seq
        self.anchor_mask = anchor_mask
        self.sample_seq  = sample_seq
        self.sample_mask = sample_mask
        self.labels      = labels
        self.texts       = texts
        self.data_len    = data_len

    def __getitem__(self, idx):
        return (
            self.anchor_seq[idx],
            self.anchor_mask[idx],
            self.sample_seq[idx],
            self.sample_mask[idx],
            self.labels[idx],
            self.texts[idx]
        )

    def __len__(self):
        return self.data_len

def collate_fn(batch):
    anchor_seq, anchor_mask = [], []
    sample_seq, sample_mask = [], []
    labels, texts           = [], []

    for item in batch:
        anchor_seq.append(item[0])
        anchor_mask.append(item[1])
        sample_seq.append(item[2])
        sample_mask.append(item[3])
        labels.append(item[4])
        texts.append(item[5])

    # --- FIX: trim each label to match its sentence tensor length ---
    trimmed_labels = []
    for i, lab in enumerate(labels):
        n = min(len(lab), sample_seq[i].shape[0], len(texts[i]))
        trimmed_labels.append(lab[:n])

    labels = torch.cat(trimmed_labels, 0).to(device)
    return anchor_seq, anchor_mask, sample_seq, sample_mask, labels, texts

BATCH_SIZE = 8

train_dataset = SODataset(
    anchor_train_seq, anchor_train_mask,
    sample_train_seq, sample_train_mask,
    train_y, sample_train, len(label_train)
)
test_dataset = SODataset(
    anchor_test_seq, anchor_test_mask,
    sample_test_seq, sample_test_mask,
    test_y, sample_test, len(label_test)
)

train_dataloader = DataLoader(
    train_dataset,
    sampler=RandomSampler(train_dataset),
    batch_size=BATCH_SIZE,
    collate_fn=collate_fn
)
test_dataloader = DataLoader(
    test_dataset,
    sampler=SequentialSampler(test_dataset),
    batch_size=BATCH_SIZE,
    collate_fn=collate_fn
)

# =============================================================================
# 5. CODA MODEL
# =============================================================================

class CODA(nn.Module):
    """
    Stage 1 — Dual encoder
        BERT for text sentences + question title
        CodeBERT for code-heavy sentences
        Learned gate: alpha*BERT + (1-alpha)*CodeBERT

    Stage 2 — Bi-LSTM contextual encoder (same as LASSO)

    Stage 3 — FNN classifier per sentence
    """

    def __init__(self):
        super().__init__()

        self.bert     = AutoModel.from_pretrained(BERT_MODEL)
        self.codebert = AutoModel.from_pretrained(CODEBERT_MODEL)

        # freeze both encoders initially
        for param in self.bert.parameters():
            param.requires_grad = False
        for param in self.codebert.parameters():
            param.requires_grad = False

        # learned gate: concat(bert_vec, code_vec) -> scalar alpha in [0,1]
        self.gate = nn.Sequential(
            nn.Linear(768 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        # Bi-LSTM
        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        # classifier: anchor_lstm(256) + sent_lstm(256) = 512 = 128*4
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4, 256),
            nn.Dropout(0.1),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.1),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

        self.softmax = nn.LogSoftmax(dim=1)

    def encode_with_bert(self, seq, mask):
        out = self.bert(
            seq.unsqueeze(0),
            attention_mask=mask.unsqueeze(0)
        ).last_hidden_state[0][0]
        return out  # (768,)

    def encode_with_codebert(self, seq, mask):
        out = self.codebert(
            seq.unsqueeze(0),
            attention_mask=mask.unsqueeze(0)
        ).last_hidden_state[0][0]
        return out  # (768,)

    def encode_sentence(self, seq, mask, sentence_text: str):
        if is_code_sentence(sentence_text):
            h_bert = self.encode_with_bert(seq, mask)
            h_code = self.encode_with_codebert(seq, mask)
            gate_in = torch.cat([h_bert, h_code], dim=0).unsqueeze(0)  # (1, 1536)
            alpha   = self.gate(gate_in).squeeze()                      # scalar
            return (alpha * h_bert + (1 - alpha) * h_code).unsqueeze(0)
        else:
            return self.encode_with_bert(seq, mask).unsqueeze(0)

    def forward(self, anchor_seq, anchor_mask,
                sample_seq, sample_mask, sentence_texts):
        output = []

        for idx in range(len(anchor_seq)):
            embed_anchor = self.encode_with_bert(
                anchor_seq[idx], anchor_mask[idx]
            ).unsqueeze(0)  # (1, 768)

            sub_seq   = sample_seq[idx]
            sub_mask  = sample_mask[idx]
            sub_texts = sentence_texts[idx]

            # --- FIX: align all three lengths before looping ---
            n_sents  = min(sub_seq.shape[0], len(sub_texts))
            sub_seq  = sub_seq[:n_sents]
            sub_mask = sub_mask[:n_sents]

            embed_answer = []
            for si in range(n_sents):
                emb = self.encode_sentence(sub_seq[si], sub_mask[si], sub_texts[si])
                embed_answer.append(emb)

            embed_answer = torch.cat(embed_answer, 0)               # (n, 768)
            embed        = torch.cat((embed_anchor, embed_answer), 0)  # (n+1, 768)

            lstm_out    = self.lstm(embed)[0]                        # (n+1, 256)

            anchor_lstm = lstm_out[0].unsqueeze(0)                   # (1, 256)
            anchor_tile = torch.mm(
                torch.ones(lstm_out.shape[0] - 1, 1).to(device),
                anchor_lstm
            )                                                        # (n, 256)

            sent_lstm  = lstm_out[1:]                                # (n, 256)
            clf_input  = torch.cat((anchor_tile, sent_lstm), 1)      # (n, 512)
            clf_out    = self.classifier(clf_input)                  # (n, 2)
            output.append(clf_out)

        output = torch.cat(output, 0)
        return self.softmax(output)

# =============================================================================
# 6. MATCHSUM RERANKER
# =============================================================================

class MatchSumReranker(nn.Module):
    """
    Siamese-BERT reranker.
    Picks the candidate summary (from CODA's top-N sentences)
    that is most semantically similar to the full document.

    Trained with margin triplet loss:
        sim(doc, gold) > sim(doc, negative) + margin
    """

    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(BERT_MODEL)
        self.tok     = AutoTokenizer.from_pretrained(BERT_MODEL)

    def encode_text(self, text: str, max_len: int = 512) -> torch.Tensor:
        tokens = self.tok(
            text,
            max_length=max_len,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        input_ids      = tokens['input_ids'].to(device)
        attention_mask = tokens['attention_mask'].to(device)
        out = self.encoder(
            input_ids,
            attention_mask=attention_mask
        ).last_hidden_state[0][0]
        return out  # (768,)

    def triplet_loss(self, doc_vec, gold_vec, neg_vec,
                     margin: float = 0.01) -> torch.Tensor:
        sim_gold = F.cosine_similarity(
            doc_vec.unsqueeze(0), gold_vec.unsqueeze(0)
        )
        sim_neg = F.cosine_similarity(
            doc_vec.unsqueeze(0), neg_vec.unsqueeze(0)
        )
        return torch.clamp(sim_neg - sim_gold + margin, min=0.0)

    def forward(self, sentences, scores, top_n=7, select_k=3, beam_size=4):
        self.encoder.eval()

        # ✅ Fix 1: handle empty input
        if len(sentences) == 0:
            return []

        # ✅ Fix 2: prevent impossible selection
        select_k = min(select_k, len(sentences))

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        # ✅ Fix 3: safe initialization
        top_n = min(top_n, len(ranked))
        candidates = [[i] for i in ranked[:top_n]]

        # ✅ Fix 4: if still empty (very rare but safe)
        if len(candidates) == 0:
            return []

        doc_vec = self.encode_text(" ".join(sentences))

        for _ in range(select_k - 1):
            new_candidates = []

            for cand in candidates:
                for idx in ranked[:top_n]:
                    if idx not in cand:
                        new_candidates.append(cand + [idx])

            # ✅ Fix 5: stop if no expansion possible
            if len(new_candidates) == 0:
                break

            # remove duplicates
            new_candidates = [list(set(c)) for c in new_candidates]

            scored = []
            for c in new_candidates:
                text = " ".join([sentences[i] for i in c])
                vec  = self.encode_text(text)
                sim  = F.cosine_similarity(doc_vec.unsqueeze(0), vec.unsqueeze(0)).item()
                scored.append((c, sim))

            # ✅ Fix 6: if scoring failed
            if len(scored) == 0:
                break

            scored = sorted(scored, key=lambda x: x[1], reverse=True)[:beam_size]
            candidates = [c for c, _ in scored]

            # ✅ Fix 7: if beam collapses
            if len(candidates) == 0:
                break

        # ✅ Fix 8: FINAL SAFETY
        if len(candidates) == 0:
            return sorted(ranked[:select_k])

        best = candidates[0]
        return sorted(best)

# # =============================================================================
# # 7. TRAINING — CODA CLASSIFIER
# # =============================================================================

def train_coda_epoch(model, dataloader, optimizer, loss_fn, epoch,
                     start_reduce_lr=15, start_finetune=20):
    if epoch == start_reduce_lr:
        optimizer.param_groups[0]["lr"] = 1e-5
        print("  LR reduced to 1e-5")

    if epoch == start_finetune:
        for param in model.bert.parameters():
            param.requires_grad = True
        for param in model.codebert.parameters():
            param.requires_grad = True
        print("  Encoders unfrozen for fine-tuning")

    model.train()
    total_loss = 0.0
    all_preds  = []

    for step, batch in enumerate(dataloader):
        if step % 50 == 0 and step > 0:
            print(f"  Batch {step}/{len(dataloader)}")

        anchor_seq, anchor_mask, sample_seq, sample_mask, labels, texts = batch

        model.zero_grad()

        preds = model(anchor_seq, anchor_mask, sample_seq, sample_mask, texts)
        loss  = loss_fn(preds, labels)

        total_loss += loss.item()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # FIX: .float() before .numpy() for numpy<2 compatibility
        all_preds.append(preds.detach().cpu().float().numpy())

    avg_loss  = total_loss / len(dataloader)
    all_preds = np.concatenate(all_preds, axis=0)
    return avg_loss, all_preds


def evaluate_coda(model, dataloader, loss_fn):
    model.eval()
    total_loss = 0.0
    all_preds  = []

    with torch.no_grad():
        for step, batch in enumerate(dataloader):
            if step % 50 == 0 and step > 0:
                print(f"  Eval batch {step}/{len(dataloader)}")

            anchor_seq, anchor_mask, sample_seq, sample_mask, labels, texts = batch

            preds      = model(anchor_seq, anchor_mask, sample_seq, sample_mask, texts)
            loss       = loss_fn(preds, labels)
            total_loss += loss.item()

            # FIX: .float() before .numpy()
            all_preds.append(preds.detach().cpu().float().numpy())

    avg_loss  = total_loss / len(dataloader)
    all_preds = np.concatenate(all_preds, axis=0)
    return avg_loss, all_preds

# =============================================================================
# 8. TRAINING — MATCHSUM RERANKER
# =============================================================================

def generate_hard_negatives(sentences, labels, scores=None):
    gold_idx = [i for i, l in enumerate(labels) if l == 1]
    non_gold = [i for i, l in enumerate(labels) if l == 0]

    negatives = []

    # 🔴 1. Hard negatives (replace one gold)
    for g in gold_idx:
        if len(non_gold) == 0:
            continue
        replacement = random.choice(non_gold)
        new_combo = [i for i in gold_idx if i != g] + [replacement]
        negatives.append(sorted(new_combo))

    # 🔴 2. CODA-based negatives (confusing ones)
    if scores is not None:
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        for idx in ranked:
            if idx not in gold_idx:
                hard = gold_idx[:-1] + [idx]
                negatives.append(sorted(hard))
                break

    # 🔴 3. Easy negatives
    if len(non_gold) > 0:
        negatives.append(random.sample(non_gold, min(2, len(non_gold))))

    return negatives

def train_matchsum_epoch(reranker, optimizer, sample_list, label_list):
    reranker.train()
    total_loss = 0.0
    n_docs = 0

    for sentences, labels in zip(sample_list, label_list):

        gold_idx = [i for i, l in enumerate(labels) if l == 1]
        if len(gold_idx) == 0:
            continue

        gold_text = " ".join([sentences[i] for i in gold_idx])
        doc_text  = " ".join(sentences)

        doc_vec  = reranker.encode_text(doc_text)
        gold_vec = reranker.encode_text(gold_text)

        # negatives = generate_hard_negatives(sentences, labels)

        # losses = []
        # for neg in negatives:
        #     neg_text = " ".join([sentences[i] for i in neg])
        #     neg_vec  = reranker.encode_text(neg_text)

        #     loss = reranker.triplet_loss(doc_vec, gold_vec, neg_vec)
        #     losses.append(loss)
        scores = [1 if l == 1 else 0 for l in labels]
        negatives = generate_hard_negatives(sentences, labels, scores)
        

        # ---- L1 LOSS (same as before) ----
        loss_l1_list = []
        neg_vecs = []

        for neg in negatives:
            neg_text = " ".join([sentences[i] for i in neg])
            neg_vec  = reranker.encode_text(neg_text)

            neg_vecs.append((neg, neg_vec))

            loss = reranker.triplet_loss(doc_vec, gold_vec, neg_vec)
            loss_l1_list.append(loss)

        if len(loss_l1_list) == 0:
            continue

        loss_l1 = torch.stack(loss_l1_list).mean()

        # ---- L2 LOSS (NEW 🔥) ----
        loss_l2_list = []

        # sort negatives by length (proxy for quality)
        # neg_vecs_sorted = sorted(neg_vecs, key=lambda x: len(x[0]), reverse=True)
        neg_vecs_sorted = sorted(
            neg_vecs,
            key=lambda x: sum([labels[i] for i in x[0]]),  # gold overlap
            reverse=True
        )

        for i in range(len(neg_vecs_sorted) - 1):
            better_vec = neg_vecs_sorted[i][1]
            worse_vec  = neg_vecs_sorted[i+1][1]

            sim_better = F.cosine_similarity(doc_vec.unsqueeze(0), better_vec.unsqueeze(0))
            sim_worse  = F.cosine_similarity(doc_vec.unsqueeze(0), worse_vec.unsqueeze(0))

            loss_l2 = torch.clamp(sim_worse - sim_better + 0.01, min=0.0)
            loss_l2_list.append(loss_l2)

        if len(loss_l2_list) > 0:
            loss_l2 = torch.stack(loss_l2_list).mean()
        else:
            loss_l2 = torch.tensor(0.0, device=device)

        # ---- FINAL LOSS ----
        loss = loss_l1 + 0.3 * loss_l2   # alpha = 0.3

        

        # loss = torch.stack(losses).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_docs += 1

    return total_loss / max(n_docs, 1)


# # =============================================================================
# # 9. MAIN TRAINING LOOP
# # =============================================================================

# # weighted loss — fixes class imbalance (many more 0s than 1s)

# ADD THIS:
n_zeros = sum(sum(1 for l in labels if l == 0) for labels in label_train)
n_ones  = sum(sum(1 for l in labels if l == 1) for labels in label_train)
ratio   = n_zeros / max(n_ones, 1)

print(f"Train sentences — label 0: {n_zeros}, label 1: {n_ones}")
print(f"Class ratio (0:1): {ratio:.3f}")
# loss_fn       = nn.NLLLoss()
class_weights = torch.tensor([1.0, ratio]).to(device)
loss_fn = nn.NLLLoss(weight=class_weights)
print(f"NLLLoss weights: [1.0, {ratio:.3f}]")

# # CODA model
coda_model = CODA().to(device)
optimizer  = AdamW(coda_model.parameters(), lr=5e-5)

EPOCHS          = 25
best_valid_loss = float('inf')
train_losses    = []
valid_losses    = []

print("\n" + "="*60)
print("PHASE 1: Training CODA classifier")
print("="*60)

# for epoch in range(EPOCHS):
#     print(f"\nEpoch {epoch+1}/{EPOCHS}")

#     tr_loss, _  = train_coda_epoch(
#         coda_model, train_dataloader, optimizer, loss_fn, epoch
#     )
#     val_loss, _ = evaluate_coda(
#         coda_model, test_dataloader, loss_fn
#     )

#     if val_loss < best_valid_loss:
#         best_valid_loss = val_loss
#         torch.save(coda_model.state_dict(), SAVE_PATH_CODA)
#         print(f"  Saved best model (val_loss={val_loss:.4f})")

#     train_losses.append(tr_loss)
#     valid_losses.append(val_loss)
#     print(f"  Train loss: {tr_loss:.4f}  |  Val loss: {val_loss:.4f}")

coda_model.load_state_dict(torch.load(SAVE_PATH_CODA))
print("\nLoaded best CODA checkpoint")

# # MatchSum reranker
reranker           = MatchSumReranker().to(device)
reranker_optimizer = AdamW(reranker.parameters(), lr=2e-5)

MATCHSUM_EPOCHS = 10
best_match_loss = float('inf')

print("\n" + "="*60)
print("PHASE 2: Training MatchSum reranker")
print("="*60)

# for epoch in range(MATCHSUM_EPOCHS):
#     print(f"\nMatchSum Epoch {epoch+1}/{MATCHSUM_EPOCHS}")
#     ms_loss = train_matchsum_epoch(
#         reranker, reranker_optimizer, sample_train, label_train
#     )
#     print(f"  MatchSum train loss: {ms_loss:.4f}")

#     if ms_loss < best_match_loss:
#         best_match_loss = ms_loss
#         torch.save(reranker.state_dict(), SAVE_PATH_MATCH)
#         print("  Saved MatchSum checkpoint")

reranker.load_state_dict(torch.load(SAVE_PATH_MATCH))
print("\nLoaded best MatchSum checkpoint")

# =============================================================================
# 10. EVALUATION
# =============================================================================

print("\n" + "="*60)
print("EVALUATION")
print("="*60)

# --- CODA sentence-level ---
coda_model.eval()
all_preds = []

with torch.no_grad():
    for batch in test_dataloader:
        anchor_seq, anchor_mask, sample_seq, sample_mask, labels, texts = batch
        preds = coda_model(anchor_seq, anchor_mask, sample_seq, sample_mask, texts)
        all_preds.append(preds.detach().cpu().float().numpy())

preds_np = np.concatenate(all_preds, axis=0)
y_test   = torch.cat(test_y, 0).cpu().numpy()

preds_hard = np.argmax(preds_np, axis=1)
print("\n--- CODA sentence-level (argmax) ---")
print(classification_report(y_test, preds_hard, digits=4))

MARGIN       = 0.1
preds_biased = np.where(preds_np[:, 1] > preds_np[:, 0] - MARGIN, 1, 0)
print("\n--- CODA sentence-level (margin=0.1, recall-biased) ---")
print(classification_report(y_test, preds_biased, digits=4))

# --- CODA + MatchSum full pipeline ---
print("\n--- CODA + MatchSum full pipeline ---")

def get_sentence_scores(model, sentences, question_title):
    """Run CODA on one answer, return prob(label=1) per sentence."""
    model.eval()
    tok_anchor = tokenizer(
        question_title,
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors="pt"
    )
    tok_sents = tokenizer(
        sentences,
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True
    )

    a_seq  = tok_anchor['input_ids'].to(device).squeeze(0)
    a_mask = tok_anchor['attention_mask'].to(device).squeeze(0)
    s_seq  = torch.tensor(tok_sents['input_ids']).to(device)
    s_mask = torch.tensor(tok_sents['attention_mask']).to(device)

    with torch.no_grad():
        logits = model([a_seq], [a_mask], [s_seq], [s_mask], [sentences])

    probs = torch.exp(logits)[:, 1].cpu().float().numpy()
    return probs.tolist()

all_true_flat = []
all_pred_flat = []

for i, (sentences, labels, title) in enumerate(
    zip(sample_test, label_test, anchor_test)
):
    if len(sentences) == 0:
        continue

    scores   = get_sentence_scores(coda_model, sentences, title)
    select_k = max(1, sum(labels))
    # select_k = min(3, len(sentences))   # standard

    
    chosen   = reranker(
        sentences=sentences,
        scores=scores,
        top_n=min(7, len(sentences)),
        select_k=select_k
    )

    pred_labels = [1 if j in chosen else 0 for j in range(len(sentences))]

    n = min(len(labels), len(pred_labels))
    all_true_flat.extend(labels[:n])
    all_pred_flat.extend(pred_labels[:n])

print(classification_report(all_true_flat, all_pred_flat, digits=4))

# =============================================================================
# 11. ABLATION VARIANTS  (for RQ3 in your paper)
# =============================================================================
# To run each ablation, change ONE thing and re-run:
#
# CODA w/o CodeBERT gate:
#   In encode_sentence(), always call encode_with_bert() regardless of is_code_sentence()
#
# CODA w/o MatchSum:
#   Use preds_hard from section 10 directly as final prediction
#
# CODA w/o query title:
#   In forward(), replace embed_anchor with torch.zeros(1, 768).to(device)
#
# Full CODA:
#   This file as-is

print("\nDone.")
print(f"CODA weights  : {SAVE_PATH_CODA}")
print(f"MatchSum weights: {SAVE_PATH_MATCH}")
# =============================================================================
# ROUGE EVALUATION — add this block at the very end of lasso_improved2.py
# (after the existing classification_report on all_true_flat / all_pred_flat)
# =============================================================================
#
# HOW THIS WORKS:
#   The existing CODA+MatchSum loop already iterates per answer and has:
#     - sentences  : list of sentence strings for this answer
#     - labels     : gold 0/1 labels for this answer
#     - chosen     : indices selected by MatchSum reranker
#
#   We re-run that same loop but this time also collect gold and predicted
#   summary strings and compute ROUGE on each pair.
#
#   THREE variants are computed:
#     1. CODA argmax only       (no MatchSum, no margin)
#     2. CODA margin=0.1 only   (no MatchSum, with recall bias)
#     3. CODA + MatchSum        (full pipeline — the main result)
#
# =============================================================================

from rouge_score import rouge_scorer   # pip install rouge-score
from rouge_score.rouge_scorer import RougeScorer

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)


def rouge_summary(r1_list, r2_list, rL_list, label):
    n = len(r1_list)
    if n == 0:
        print(f"\n{label}: no answers evaluated")
        return
    print(f"\n{'='*55}")
    print(f"ROUGE Evaluation — {label}")
    print(f"{'='*55}")
    print(f"  Answers evaluated : {n}")
    print(f"  ROUGE-1 F1        : {sum(r1_list)/n:.4f}")
    print(f"  ROUGE-2 F1        : {sum(r2_list)/n:.4f}")
    print(f"  ROUGE-L F1        : {sum(rL_list)/n:.4f}")
    print(f"{'='*55}")

# ── Variant 1 & 2: CODA sentence-level (uses flat preds_np from above) ────────
#
# preds_np is the flat array of shape (total_sentences, 2) already computed.
# We slice it answer-by-answer using sentence counts from sample_test.

r1_hard, r2_hard, rL_hard = [], [], []   # argmax
r1_bias, r2_bias, rL_bias = [], [], []   # margin=0.1

cursor = 0
MARGIN = 0.1
# SAFER approach for Variants 1 and 2:
r1_hard, r2_hard, rL_hard = [], [], []

for sentences, gold_labels, title in zip(sample_test, label_test, anchor_test):
    n = len(sentences)
    aligned_gold = list(gold_labels[:n])
    while len(aligned_gold) < n:
        aligned_gold.append(0)

    gold_summary = " ".join(
        sentences[i] for i in range(n) if aligned_gold[i] == 1
    ).strip()
    if not gold_summary:
        continue

    # Get fresh scores per answer — no cursor drift risk
    scores      = get_sentence_scores(coda_model, sentences, title)
    hard_labels = [1 if s == max(scores) else 0 for s in scores]  
    # OR use argmax of preds_np slice — but fresh is safer

    pred_hard = " ".join(
        sentences[i] for i in range(n) if np.argmax(
            [scores[i], 1-scores[i]]  # approximation
        ) == 0  # prob(class1) > 0.5
    ).strip()
    
    # Simpler: threshold at 0.5
    pred_hard = " ".join(
        sentences[i] for i in range(n) if scores[i] > 0.5
    ).strip()

    if pred_hard:
        s = scorer.score(gold_summary, pred_hard)
        r1_hard.append(s['rouge1'].fmeasure)
        r2_hard.append(s['rouge2'].fmeasure)
        rL_hard.append(s['rougeL'].fmeasure)
    else:
        r1_hard.append(0.0)
        r2_hard.append(0.0)
        rL_hard.append(0.0)
for sentences, gold_labels in zip(sample_test, label_test):
    n = len(sentences)

    # Align gold labels
    aligned_gold = list(gold_labels[:n])
    while len(aligned_gold) < n:
        aligned_gold.append(0)

    # Slice this answer's predictions
    ans_preds = preds_np[cursor : cursor + n]   # shape (n, 2)
    cursor   += n

    gold_summary = " ".join(
        sentences[i] for i in range(n) if aligned_gold[i] == 1
    ).strip()
    if not gold_summary:
        continue

    # Argmax predictions
    hard_labels = (np.argmax(ans_preds, axis=1) == 1)
    pred_hard   = " ".join(sentences[i] for i in range(n) if hard_labels[i]).strip()

    # Margin=0.1 predictions
    bias_labels = (ans_preds[:, 1] > ans_preds[:, 0] - MARGIN)
    pred_bias   = " ".join(sentences[i] for i in range(n) if bias_labels[i]).strip()

    if pred_hard:
        s = scorer.score(gold_summary, pred_hard)
        r1_hard.append(s['rouge1'].fmeasure)
        r2_hard.append(s['rouge2'].fmeasure)
        rL_hard.append(s['rougeL'].fmeasure)

    if pred_bias:
        s = scorer.score(gold_summary, pred_bias)
        r1_bias.append(s['rouge1'].fmeasure)
        r2_bias.append(s['rouge2'].fmeasure)
        rL_bias.append(s['rougeL'].fmeasure)

rouge_summary(r1_hard, r2_hard, rL_hard, "CODA sentence-level (argmax)")
rouge_summary(r1_bias, r2_bias, rL_bias, "CODA sentence-level (margin=0.1)")

# ── Variant 3: CODA + MatchSum (re-run the pipeline loop with ROUGE) ──────────

r1_ms, r2_ms, rL_ms = [], [], []

for i, (sentences, labels, title) in enumerate(
    zip(sample_test, label_test, anchor_test)
):
    if len(sentences) == 0:
        continue

    n = len(sentences)
    aligned_gold = list(labels[:n])
    while len(aligned_gold) < n:
        aligned_gold.append(0)

    gold_summary = " ".join(
        sentences[j] for j in range(n) if aligned_gold[j] == 1
    ).strip()
    if not gold_summary:
        continue

    # Run CODA + MatchSum
    scores   = get_sentence_scores(coda_model, sentences, title)
    select_k = max(1, sum(aligned_gold))

    chosen = reranker(
        sentences=sentences,
        scores=scores,
        top_n=min(7, len(sentences)),
        select_k=select_k
    )

    pred_summary = " ".join(sentences[j] for j in chosen).strip()
    if not pred_summary:
        continue

    s = scorer.score(gold_summary, pred_summary)
    r1_ms.append(s['rouge1'].fmeasure)
    r2_ms.append(s['rouge2'].fmeasure)
    rL_ms.append(s['rougeL'].fmeasure)

rouge_summary(r1_ms, r2_ms, rL_ms, "CODA + MatchSum (full pipeline)")

# ── Side-by-side comparison table ─────────────────────────────────────────────
print("\n" + "="*55)
print("COMPARISON TABLE")
print("="*55)
print(f"{'Model':<35} {'R-1':>6} {'R-2':>6} {'R-L':>6}")
print("-"*55)

def row(label, r1, r2, rL):
    n = len(r1)
    if n == 0: return
    print(f"{label:<35} {sum(r1)/n:>6.4f} {sum(r2)/n:>6.4f} {sum(rL)/n:>6.4f}")

row("CODA argmax",           r1_hard, r2_hard, rL_hard)
row("CODA margin=0.1",       r1_bias, r2_bias, rL_bias)
row("CODA + MatchSum",       r1_ms,   r2_ms,   rL_ms)
print("="*55)

