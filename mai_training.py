
"""
===============================================================================
 DNA Embedding Model Training Pipeline (Triplet Fine-tuning Only)
===============================================================================
 **Training Environment**
    - GPU: NVIDIA H100 (80GB HBM / PCIe)
    - Framework: PyTorch 2.x
    - CUDA: 12.x
    - Python: 3.10+
    - Model: Nucleotide Transformer v2 500M (InstaDeepAI)
    - Mixed Precision: bfloat16 (H100 최적화)

**Required Libraries**
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    pip install transformers==4.41.0
    pip install numpy pandas tqdm scikit-learn
    pip install requests
    pip install accelerate  # H100에서 mixed precision 안정성 향상

**This Script Does**
    ✔ 외부 pathogen FASTA 데이터 자동 수집 (NCBI E-Utilities)
    ✔ FASTA → dataframe loader
    ✔ Balanced Triplet 생성
    ✔ Nucleotide Transformer backbone + Projection Head 학습
    ✔ 학습된 Head 가중치 저장(model.pth)

    H100은 bfloat16 연산이 매우 안정적이고 빠르므로 USE_BF16=True 로 설정됨.
===============================================================================
"""

import os
import time
import random
import requests
import numpy as np
import pandas as pd
from typing import List
from xml.etree import ElementTree as ET

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, AutoModelForMaskedLM


# =============================================================================
# 0. Config
# =============================================================================

class CFG:
    SEED = 512
    MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"

    FASTA_DIR = "./external_fasta"

    MAX_LENGTH = 512
    LAST_N_LAYERS = 24
    OUTPUT_DIM = 2048

    USE_BF16 = True               # H100 최적용
    TRAIN_EPOCHS = 4
    LR_HEAD = 5e-4
    WEIGHT_DECAY = 1e-4
    BATCH_SIZE_TR = 48

    TRIPLET_MARGIN_SCHED = [0.8, 1.0, 1.2]
    NUM_TRIPLETS = 40000

    SAVE_WEIGHT_PATH = "./model.pth"


# =============================================================================
# 1. External FASTA Downloader
# =============================================================================

ORGANISM_LIST = [
    "Severe acute respiratory syndrome coronavirus 2",
    "Influenza A virus",
    "Influenza B virus",
    "Human papillomavirus type 16",
    "Human papillomavirus type 18",
    "Enterovirus A71",
    "Coxsackievirus B3",
    "Norovirus GII",
    "Human adenovirus C",
    "Respiratory syncytial virus",
    "Escherichia coli O157:H7",
    "Escherichia coli K-12"
]


def esearch_ids(term, retmax=300):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {"db": "nucleotide", "term": term, "retmode": "xml", "retmax": retmax}

    res = requests.get(url, params=params, timeout=30)
    root = ET.fromstring(res.text)
    ids = [node.text for node in root.findall(".//Id")]
    return ids


def efetch_fasta(acc):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {
        "db": "nucleotide",
        "id": acc,
        "rettype": "fasta",
        "retmode": "text"
    }
    res = requests.get(url, params=params, timeout=30)
    res.raise_for_status()
    return res.text


def download_all_fasta():
    os.makedirs(CFG.FASTA_DIR, exist_ok=True)

    print("\n===============================================")
    print(" 🔬 NCBI Pathogen FASTA Bulk Downloader")
    print("===============================================\n")

    for org in ORGANISM_LIST:
        print(f"\n📌 ORGANISM: {org}")
        term = f"{org}[Organism]"
        acc_list = esearch_ids(term, retmax=200)
        print(f"   → Found {len(acc_list)} accessions")

        for acc in acc_list:
            try:
                fasta = efetch_fasta(acc)
                save_path = os.path.join(CFG.FASTA_DIR, f"{acc}.fasta")
                with open(save_path, "w") as f:
                    f.write(fasta)
            except Exception as e:
                print(f"❌ Failed: {acc}, {e}")

            time.sleep(0.4)

    print("\n🎉 FASTA 다운로드 완성!\n")


# =============================================================================
# 2. FASTA Loader
# =============================================================================

def read_fasta(filepath):
    header = ""
    seq = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                header = line[1:]
            else:
                seq.append(line)
    return header, "".join(seq)


def fasta_to_dataframe(folder):
    rows = []
    for fname in os.listdir(folder):
        if not fname.endswith(".fasta"):
            continue
        path = os.path.join(folder, fname)
        header, seq = read_fasta(path)
        rows.append({"file_name": fname, "sequence": seq})
    return pd.DataFrame(rows)


# =============================================================================
# 3. Triplet Sampling
# =============================================================================

_rc_map = str.maketrans("ACGT", "TGCA")

def reverse_complement(seq):
    return seq.translate(_rc_map)[::-1]

def apply_snv(seq, num_mut):
    bases = ['A', 'C', 'G', 'T']
    arr = list(seq)
    idxs = random.sample(range(len(arr)), min(num_mut, len(arr)))
    for i in idxs:
        orig = arr[i]
        arr[i] = random.choice([b for b in bases if b != orig])
    return "".join(arr)

def generate_triplets_balanced(df, num_pairs):
    rows = []
    groups = df.groupby("file_name")["sequence"].apply(list).to_dict()
    keys = list(groups.keys())

    for _ in range(num_pairs):
        file = random.choice(keys)
        pool = groups[file]

        anchor = random.choice(pool)
        if len(anchor) > CFG.MAX_LENGTH:
            st = random.randint(0, len(anchor) - CFG.MAX_LENGTH)
            anchor = anchor[st: st + CFG.MAX_LENGTH]

        positive = anchor if random.random() < 0.5 else reverse_complement(anchor)
        negative = apply_snv(anchor, random.randint(3, 15))
        rows.append([anchor, positive, negative])

    return rows


# =============================================================================
# 4. Embedding Head
# =============================================================================

def l2_normalize(x, eps=1e-12):
    return x / torch.clamp(x.norm(p=2, dim=-1, keepdim=True), min=eps)

class SequenceEmbeddingHead(nn.Module):
    def __init__(self, hidden, last_n, out_dim):
        super().__init__()
        self.last_n = last_n
        self.layer_weights = nn.Parameter(torch.ones(last_n) / last_n)

        self.proj = nn.Sequential(
            nn.Linear(hidden, hidden * 2, bias=False),
            nn.SiLU(),
            nn.LayerNorm(hidden * 2),
            nn.Dropout(0.15),
            nn.Linear(hidden * 2, out_dim, bias=False),
            nn.LayerNorm(out_dim),
        )

    def forward(self, hidden_states, mask):
        stack = torch.stack(hidden_states[-self.last_n:], dim=0)
        w = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        feat = (stack * w).sum(0)

        mask = mask.unsqueeze(-1).float()
        pooled = (feat * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)

        return l2_normalize(self.proj(pooled))


# =============================================================================
# 5. Training Loop
# =============================================================================

def train_embedding_head(model, backbone, tokenizer, triplets, device):

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR_HEAD, weight_decay=CFG.WEIGHT_DECAY)
    dtype = torch.bfloat16 if CFG.USE_BF16 else torch.float16

    for epoch in range(CFG.TRAIN_EPOCHS):
        margin = CFG.TRIPLET_MARGIN_SCHED[min(epoch, 2)]
        print(f"\n[Epoch {epoch+1}] Margin = {margin}")
        random.shuffle(triplets)

        losses = []
        for i in tqdm(range(0, len(triplets), CFG.BATCH_SIZE_TR)):
            batch = triplets[i:i + CFG.BATCH_SIZE_TR]
            a, p, n = zip(*batch)

            seqs = list(a) + list(p) + list(n)

            enc = tokenizer(
                seqs, padding=True, truncation=True, max_length=CFG.MAX_LENGTH,
                return_tensors="pt"
            ).to(device)

            with torch.cuda.amp.autocast(dtype=dtype):
                with torch.no_grad():
                    out = backbone(**enc, output_hidden_states=True)

                emb = model(out.hidden_states, enc["attention_mask"])

                B = len(batch)
                ea, ep, en = emb[:B], emb[B:2*B], emb[2*B:]

                d_pos = 1 - F.cosine_similarity(ea, ep)
                d_neg = 1 - F.cosine_similarity(ea, en)

                loss = F.relu(d_pos - d_neg + margin).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        print(f" Loss: {np.mean(losses):.4f}")


# =============================================================================
# 6. Main (Train Only)
# =============================================================================

def main():

    # ---------- Step 1: FASTA Download ----------
    download_all_fasta()

    # ---------- Step 2: Load external FASTA ----------
    df = fasta_to_dataframe(CFG.FASTA_DIR)
    print(f"\nLoaded FASTA files: {len(df)}")

    # ---------- Step 3: Triplet Data ---------
    triplets = generate_triplets_balanced(df, CFG.NUM_TRIPLETS)

    # ---------- Step 4: Model Setup ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CFG.MODEL_ID, trust_remote_code=True, use_fast=True)

    backbone = AutoModelForMaskedLM.from_pretrained(CFG.MODEL_ID, trust_remote_code=True).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    model = SequenceEmbeddingHead(
        hidden=backbone.config.hidden_size,
        last_n=CFG.LAST_N_LAYERS,
        out_dim=CFG.OUTPUT_DIM
    ).to(device)

    # ---------- Step 5: Train ----------
    train_embedding_head(model, backbone, tokenizer, triplets, device)

    # ---------- Step 6: Save Weight ----------
    torch.save(model.state_dict(), CFG.SAVE_WEIGHT_PATH)
    print(f"\n🎉 모델 가중치 저장 완료 → {CFG.SAVE_WEIGHT_PATH}")


if __name__ == "__main__":
    main()