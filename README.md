<div align="center">

# 🧬 제2회 Medical AI (MAI) 경진대회
## DNA Embedding with Genomic Language Model (gLM)

**7등 / 477팀 — 상위 1.5%**

[![MAI](https://img.shields.io/badge/MAI-제2회_Medical_AI_경진대회-0066CC?style=flat-square)](https://dacon.io)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Nucleotide_Transformer-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species)

**서울과학기술대학교 인공지능응용학과 김진욱 · 한양대학교 대학원 컴퓨터소프트웨어학과 이하준**

</div>

---

## 📌 대회 개요

> **유전체 언어모델(gLM)** 기반으로 DNA 서열의 임베딩을 생성하여,
> **SNV(Single Nucleotide Variant) 간의 거리(Cosine Distance)를 정밀하게 구분**하는 모델 개발

| 항목 | 내용 |
|:---:|:---|
| **과제** | 유전체 변이를 민감하게 구분하는 DNA Embedding 모델 개발 |
| **평가 지표** | Cosine Distance (CD) + Cluster Cosine Distance (CCD) + Pearson Correlation Coefficient (PCC) |
| **최종 순위** | **7등 / 477팀 (상위 1.5%)** |
| **최종 Score** | **Private 0.61069** |

---

## 📂 파일 구성

```
📁 Medical-AI-MAI-2nd-Competition
├── 🐍 mai_training.py                      # 학습 코드 (FASTA 수집 → Triplet 생성 → 모델 학습)
├── 🐍 mai_inference.py                     # 추론 코드 (DNA 서열 → Embedding → 제출 파일 생성)
├── 🤖 model.pth                            # 학습된 Projection Head 가중치 (24MB)
├── 📄 외부 데이터 수집 증빙 코드 관련.txt    # NCBI FASTA 수집 증빙
├── 📄 유전체 언어모델(gLM) 기반 생성 관련.txt # gLM Embedding 생성 증빙
└── 📁 slides/                              # 발표 슬라이드 이미지 (11장)
```

---

## 📊 발표 슬라이드 해설

---

### Slide 01 — 표지

![Slide 01](slides/slide-01.png)

**제2회 Medical AI (MAI) 경진대회** 발표 자료.
팀 구성: 서울과학기술대학교 인공지능응용학과 **김진욱** + 한양대학교 대학원 컴퓨터소프트웨어학과 **이하준**

---

### Slide 02 — 문제 정의 및 주요 전략

![Slide 02](slides/slide-02.png)

**대회 목적**
- 유전체 변이를 민감하게 구분할 수 있는 **유전체 언어모델(GLM) 개발**
- 평가 지표상 **SNV 간의 임베딩 거리를 정밀하게 구분**하는 것이 핵심

**주요 전략**
- 사전 학습된 GLM을 기반으로 미세한 차이를 구분할 수 있게 **Embedding Head Fine-tuning**
- 공개된 FASTA 서열을 수집하여 **다양한 DNA 데이터셋 구축**
- **Reverse Complement + SNV** 기반 Triplet 샘플링으로 생물학적 변이를 학습에 반영

---

### Slide 03 — 사용 모델

![Slide 03](slides/slide-03.png)

**nucleotide-transformer-v2-500m-multi-species** (InstaDeepAI)
- 약 **850개의 다양한 게놈**으로 Pre-trained된 Nucleotide Transformer 모델
- DNA 전용 **6-mer 토크나이징** + 대형 컨텍스트 모델링으로 변이 주변 문맥을 정교하게 학습
- 15개의 downstream task에서 검증된 Multi-species Fine-tuned 버전이 가장 높은 성능

---

### Slide 04 — 데이터셋 구축

![Slide 04](slides/slide-04.png)

**NCBI Nucleotide Database** 기반 외부 데이터 수집:
- 변이가 풍부하고 서열 길이가 적당한 **12가지 병원성 바이러스/박테리아** 선정
- NCBI E-Utilities API로 공개 FASTA 서열 자동 수집
- 미세한 SNV 변이에 민감한 embedding 학습 및 일반화 성능 확보

```python
ORGANISM_LIST = [
    "Severe acute respiratory syndrome coronavirus 2",
    "Influenza A virus", "Influenza B virus",
    "Human papillomavirus type 16", "Human papillomavirus type 18",
    "Enterovirus A71", "Coxsackievirus B3", "Norovirus GII",
    "Human adenovirus C", "Respiratory syncytial virus",
    "Escherichia coli O157:H7", "Escherichia coli K-12"
]
```

---

### Slide 05 — Training: 데이터 증강 & 평가 지표

![Slide 05](slides/slide-05.png)

**데이터 증강**
- 원본 데이터셋의 변이 간 편향을 최소화하기 위해 삽입·삭제 등 복합적 데이터 증강 시도

**평가 지표**

$$\text{Final Score} = \frac{\text{Normal(CD)} + \text{Normal(CCD)} + \text{Normal(PCC)}}{3}$$

- **CD** (Cosine Distance): 서열 간 임베딩 거리
- **CCD** (Cluster Cosine Distance): 클러스터 기반 거리 평가
- **PCC** (Pearson Correlation Coefficient): 변이 강도와 임베딩 거리 간 상관관계

→ 핵심은 **변이 강도 ↔ 임베딩 거리**의 관계를 학습하고, 다양한 Positive/Negative 조합을 의도적으로 생성해야 한다는 점

---

### Slide 06 — Training: Reverse Complement & SNV Pair 생성

![Slide 06](slides/slide-06.png)

**1. Reverse Complement 기반 Positive Pair**
- 염기서열은 A-T, C-G 상보적 구조를 가지므로 동일한 생물학적 의미를 갖는 representation 생성 가능
- 모델이 방향성에 민감하지 않게 하면서 Positive sample을 확보

```python
_rc_map = str.maketrans("ACGT", "TGCA")
def reverse_complement(seq: str) -> str:
    return seq.translate(_rc_map)[::-1]
```

**2. SNV 기반 Negative Pair (Hard Negative)**
- 원본 서열과 조금씩 다른 변이를 점진적으로 제공 → **거리 변화 패턴** 학습
- 랜덤으로 3~15개의 염기를 치환하여 원본과 흡사한 Hard Negative sample 생성

```python
def apply_snv(seq: str, num_mut: int) -> str:
    bases = ['A', 'C', 'G', 'T']
    arr = list(seq)
    idxs = random.sample(range(len(arr)), min(num_mut, len(arr)))
    for i in idxs:
        orig = arr[i]
        arr[i] = random.choice([b for b in bases if b != orig])
    return "".join(arr)
```

---

### Slide 07 — Training: Balanced Triplet Sampling

![Slide 07](slides/slide-07.png)

**Balanced Triplet Sampling**
- 모델이 특정 FASTA 파일 서열에 편향되지 않도록 **균형 잡힌 Triplet 구조** 생성
- 전처리한 Reverse Complement + SNV 변이를 활용해 `(Anchor, Positive, Negative)` 조합을 반환

```python
def generate_triplets_balanced(df, num_pairs):
    for _ in range(num_pairs):
        file_name = random.choice(file_list)       # 균등 파일 샘플링
        anchor    = random.choice(seq_pool)        # 랜덤 앵커 서열

        # 서열이 512 초과 시 랜덤 위치에서 슬라이딩
        if len(anchor) > CFG.MAX_LENGTH:
            st = random.randint(0, len(anchor) - CFG.MAX_LENGTH)
            anchor = anchor[st: st + CFG.MAX_LENGTH]

        positive = anchor if random.random() < 0.5 else reverse_complement(anchor)
        negative = apply_snv(anchor, random.randint(3, 15))
        rows.append([anchor, positive, negative])
    return rows
```

---

### Slide 08 — Training: Triplet Loss & Margin Scheduling

![Slide 08](slides/slide-08.png)

**Triplet Loss**

$$\mathcal{L} = \max(d(a, p) - d(a, n) + \text{margin},\ 0)$$

- 서열 유사도 기반 embedding space 형성에 가장 적합한 손실 함수
- **Anchor-Positive 거리는 가깝게, Anchor-Negative는 멀게** 학습하도록 유도

**Margin Scheduling**
- Triplet loss의 margin 파라미터를 초기에 너무 작거나 크게 설정하면 학습 불안정
- 작은 margin으로 시작해 embedding 공간을 안정화하고 점차 키워 어려운 Negative를 학습

```python
TRIPLET_MARGIN_SCHED = [0.8, 1.0, 1.2]  # Epoch마다 margin 증가
```

---

### Slide 09 — Training: SOTA 모델 Fine-tuning Config

![Slide 09](slides/slide-09.png)

| 설정 | 값 |
|:---:|:---|
| **모델** | nucleotide-transformer-v2-500m-multi-species |
| **입력 길이** | 512 |
| **임베딩 차원** | 2048 |
| **EPOCHS** | 4 |
| **Triplet 데이터 수** | 40,000 |
| **Margin Schedule** | [0.8, 1.0, 1.2] |
| **Batch Size** | 128 (추론) / 48 (학습) |
| **GPU** | NVIDIA H100 (80GB) |

**핵심 전략:**
- GLM 백본은 **Freeze** → Embedding Head의 마지막 24개 레이어만 학습
- 기존 모델의 표현력을 유지하면서 Task에 적합한 모델 학습
- Weight Decay로 빠른 수렴 + 과적합 방지
- Epoch가 늘어나면 Loss가 증가하는 현상 → Epoch를 작게 유지

---

### Slide 10 — Results

![Slide 10](slides/slide-10.png)

| 모델 | 실험 설정 | Public Score |
|:---:|:---|:---:|
| nucleotide-transformer-v2-500m | 기본, margin 미적용 | 0.4750 |
| nucleotide-transformer-v2-500m | Triplet Loss + margin 0.8→1.2 | 0.541 |
| nucleotide-transformer-v2-500m | Triplet Loss + margin + Balanced Sampling | 0.556 |
| nucleotide-transformer-v2-500m | Triplet + Balanced + SNV Negative + RC Positive + GPU(A100) | 0.582 |
| **nucleotide-transformer-v2-500m** | **Triplet + Balanced + SNV Negative + RC Positive + GPU(H100)** | **0.604** |

> **최종 Private SCORE: 0.61069 달성**

---

### Slide 11 — Conclusion

![Slide 11](slides/slide-11.png)

**결론**
- Backbone을 Freeze하고 Embedding Head만 Fine-tuning하여 제한된 환경에서도 안정적인 학습과 정확도 향상
- 공개 데이터셋 기반 데이터 증강을 통해 Triplet 구조를 구축, 임베딩 공간의 거리 구분 강화
- Margin Scheduling + Triplet Loss로 대회에 최적화된 임베딩 공간 구축 → Score **0.61** 달성

**Future Work**
- 더 다양한 종을 추가 학습하여 Embedding 일반화 성능 강화 및 변이 대응력 향상
- 서열 길이, Loss 교체 등 다양한 방법론 추가 적용으로 성능 향상 확인

---

## 💻 코드 상세 해설

### `mai_training.py` — 학습 파이프라인

#### 1. Configuration

```python
class CFG:
    MODEL_ID   = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
    MAX_LENGTH = 512          # 입력 서열 최대 길이
    LAST_N_LAYERS = 24        # 집계할 마지막 레이어 수
    OUTPUT_DIM = 2048         # 최종 임베딩 차원
    USE_BF16   = True         # H100 최적화 (bfloat16)
    TRAIN_EPOCHS = 4
    LR_HEAD    = 5e-4
    BATCH_SIZE_TR = 48
    TRIPLET_MARGIN_SCHED = [0.8, 1.0, 1.2]  # Epoch마다 margin 증가
    NUM_TRIPLETS = 40000
```

#### 2. NCBI FASTA 자동 수집

```python
def esearch_ids(term, retmax=300):
    """NCBI ESearch API로 유전체 accession ID 목록 조회"""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {"db": "nucleotide", "term": term, "retmode": "xml", "retmax": retmax}
    res = requests.get(url, params=params, timeout=30)
    root = ET.fromstring(res.text)
    return [node.text for node in root.findall(".//Id")]

def efetch_fasta(acc):
    """Accession ID로 FASTA 서열 다운로드"""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {"db": "nucleotide", "id": acc, "rettype": "fasta", "retmode": "text"}
    res = requests.get(url, params=params, timeout=30)
    return res.text
```

NCBI E-Utilities API를 통해 12종 병원체의 공개 유전체 서열을 자동으로 수집한다.

#### 3. SequenceEmbeddingHead — 핵심 모델

```python
class SequenceEmbeddingHead(nn.Module):
    """
    Nucleotide Transformer의 hidden states를 입력받아
    고정 차원 DNA 임베딩을 생성하는 Projection Head
    """
    def __init__(self, hidden, last_n, out_dim):
        super().__init__()
        self.last_n = last_n
        # 마지막 N개 레이어에 대한 학습 가능한 가중치
        self.layer_weights = nn.Parameter(torch.ones(last_n) / last_n)

        self.proj = nn.Sequential(
            nn.Linear(hidden, hidden * 2, bias=False),
            nn.SiLU(),                  # Swish activation
            nn.LayerNorm(hidden * 2),
            nn.Dropout(0.15),
            nn.Linear(hidden * 2, out_dim, bias=False),
            nn.LayerNorm(out_dim),
        )

    def forward(self, hidden_states, mask):
        # 1. 마지막 24개 레이어 weighted average
        stack = torch.stack(hidden_states[-self.last_n:], dim=0)
        w = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        feat = (stack * w).sum(0)

        # 2. Attention mask 기반 mean pooling (패딩 토큰 제외)
        mask = mask.unsqueeze(-1).float()
        pooled = (feat * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)

        # 3. L2 정규화 후 Projection
        return l2_normalize(self.proj(pooled))  # (B, 2048)
```

**포인트:** GLM의 단일 레이어 출력 대신 **마지막 24개 레이어를 학습 가능한 가중치로 가중합**하여 더 풍부한 표현 추출

#### 4. Triplet Loss 학습

```python
# Backbone은 완전 Freeze (가중치 업데이트 없음)
backbone.eval()
for p in backbone.parameters():
    p.requires_grad = False

# Projection Head만 학습
optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR_HEAD, weight_decay=CFG.WEIGHT_DECAY)

# bfloat16 mixed precision (H100 최적화)
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    emb = model(backbone(**enc, output_hidden_states=True).hidden_states, enc["attention_mask"])
    ea, ep, en = emb[:B], emb[B:2*B], emb[2*B:]

    d_pos = 1 - F.cosine_similarity(ea, ep)  # Anchor-Positive 코사인 거리
    d_neg = 1 - F.cosine_similarity(ea, en)  # Anchor-Negative 코사인 거리

    loss = F.relu(d_pos - d_neg + margin).mean()  # Triplet Loss
```

---

### `mai_inference.py` — 추론 파이프라인

```python
def main():
    # 1. test.csv에서 DNA 서열 로드
    test_df = pd.read_csv(CFG.TEST_PATH)
    seqs = test_df["seq"].tolist()

    # 2. Backbone + Projection Head 로드
    backbone = AutoModelForMaskedLM.from_pretrained(CFG.MODEL_ID).to(device)
    model = SequenceEmbeddingHead(hidden=backbone.config.hidden_size,
                                  last_n=CFG.LAST_N_LAYERS, out_dim=CFG.OUTPUT_DIM).to(device)
    model.load_state_dict(torch.load(CFG.WEIGHT_PATH, map_location=device))

    # 3. Batch 추론 (128개씩)
    embeddings = inference(model, backbone, tokenizer, seqs, device)
    # embeddings shape: (N, 2048)

    # 4. 제출 파일 생성 (emb_0000 ~ emb_2047 컬럼)
    cols = [f"emb_{i:04d}" for i in range(embeddings.shape[1])]
    final_df = pd.concat([sample[["ID"]], pd.DataFrame(embeddings, columns=cols)], axis=1)
    final_df.to_csv("submission_final.csv", index=False)
```

- 학습된 `model.pth`를 불러와 test DNA 서열을 **2048차원 임베딩 벡터**로 변환
- 배치 크기 128로 효율적 추론, bfloat16 mixed precision 적용

---

## 🛠️ 기술 스택

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black)

| 분류 | 기술 |
|:---:|:---|
| **기반 모델** | Nucleotide Transformer v2 500M (InstaDeepAI) |
| **학습 방식** | Triplet Loss + Margin Scheduling + Backbone Freeze |
| **데이터 증강** | Reverse Complement, SNV (Single Nucleotide Variant) |
| **외부 데이터** | NCBI Nucleotide Database (E-Utilities API) |
| **학습 환경** | NVIDIA H100 (80GB), bfloat16 Mixed Precision |
| **임베딩 차원** | 2048 (L2-normalized) |

---

<div align="center">

*제2회 Medical AI (MAI) 경진대회 — 7등 / 477팀 (상위 1.5%)*
*서울과학기술대학교 인공지능응용학과 김진욱 · 한양대학교 대학원 이하준*

</div>
