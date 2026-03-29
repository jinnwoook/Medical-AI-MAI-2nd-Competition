

"""
===============================================================================
 DNA Embedding Inference
===============================================================================
 - model.pth 불러오기
 - test.csv → embedding 직접 계산
 - sample_submission.csv 기반으로 제출 파일 생성
===============================================================================
"""

import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM


# =============================================================================
# Config
# =============================================================================

class CFG:
    MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"

    WEIGHT_PATH = "./model.pth"   # <- 학습된 Projection Head 경로
    MAX_LENGTH = 512
    LAST_N_LAYERS = 24
    OUTPUT_DIM = 2048

    USE_BF16 = True

    DATA_DIR = "./data"
    TEST_PATH = os.path.join(DATA_DIR, "test.csv")
    SAMPLE_SUB = os.path.join(DATA_DIR, "sample_submission.csv")

    OUT_PATH = "./submission_final.csv"

    BATCH_SIZE_INFER = 128


# =============================================================================
# Model Definition (same as training)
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
            nn.Dropout(0.1),
            nn.Linear(hidden * 2, out_dim, bias=False),
            nn.LayerNorm(out_dim),
        )

    def forward(self, hidden_states, mask):
        # 마지막 N개 Layer weighted averaging
        stack = torch.stack(hidden_states[-self.last_n:], dim=0)
        w = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        feat = (stack * w).sum(0)

        # attention mask pooling
        mask = mask.unsqueeze(-1).float()
        pooled = (feat * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)
        return self.proj(pooled)     # Raw embedding output (no postprocessing)


# =============================================================================
# Inference
# =============================================================================

def inference(model, backbone, tokenizer, sequences, device):

    dtype = torch.bfloat16 if CFG.USE_BF16 else torch.float16
    outputs = []

    for i in tqdm(range(0, len(sequences), CFG.BATCH_SIZE_INFER)):
        batch = sequences[i:i + CFG.BATCH_SIZE_INFER]

        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=CFG.MAX_LENGTH,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
            out = backbone(**enc, output_hidden_states=True)
            emb = model(out.hidden_states, enc["attention_mask"])
            outputs.append(emb.cpu().numpy())

    return np.concatenate(outputs, axis=0)


# =============================================================================
# Main
# =============================================================================

def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # ----------------------------------------------
    # Load test sequences
    # ----------------------------------------------
    test_df = pd.read_csv(CFG.TEST_PATH)
    seqs = test_df["seq"].tolist()

    # ----------------------------------------------
    # Load tokenizer + backbone
    # ----------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(CFG.MODEL_ID, trust_remote_code=True)
    backbone = AutoModelForMaskedLM.from_pretrained(CFG.MODEL_ID, trust_remote_code=True).to(device)
    backbone.eval()

    # ----------------------------------------------
    # Load trained projection head
    # ----------------------------------------------
    model = SequenceEmbeddingHead(
        hidden=backbone.config.hidden_size,
        last_n=CFG.LAST_N_LAYERS,
        out_dim=CFG.OUTPUT_DIM
    ).to(device)

    print("\nLoading fine-tuned weights:", CFG.WEIGHT_PATH)
    model.load_state_dict(torch.load(CFG.WEIGHT_PATH, map_location=device))
    model.eval()

    # ----------------------------------------------
    # Inference (Raw Embedding)
    # ----------------------------------------------
    print("\nRunning inference...")
    embeddings = inference(model, backbone, tokenizer, seqs, device)

    print("Embedding shape:", embeddings.shape)

    # ----------------------------------------------
    # Save submission
    # ----------------------------------------------
    sample = pd.read_csv(CFG.SAMPLE_SUB)
    cols = [f"emb_{i:04d}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=cols)

    final_df = pd.concat([sample[["ID"]], emb_df], axis=1)
    final_df.to_csv(CFG.OUT_PATH, index=False)

    print("\n🎉 Submission file created!")
    print("Saved →", CFG.OUT_PATH)


if __name__ == "__main__":
    main()