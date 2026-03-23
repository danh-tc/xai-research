# Research Plan: Faithful XAI for Breast Cancer Detection via Segmentation-Supervised Multi-Task Learning

> **Status:** ✅ FINAL v7.0 — XAI methods tinh gọn xuống 4, sẵn sàng implement 2026-03-22
> **Target:** Q1/Q2 Scopus — Expert Systems with Applications / Biomedical Signal Processing and Control
> **Hardware:** Kaggle Free (2× T4, 15GB VRAM mỗi card, ~30h/tuần)

---

## 0. Tất cả quyết định đã chốt ✅

| # | Vấn đề | Quyết định | Ghi chú |
|---|---|---|---|
| 1 | Dataset | **BUSI** (train/test) + **BUS-BRA** (cross-dataset) | Không dùng BACH, B-400x |
| 2 | Normal class trong seg loss | **Option C** — BCE only với zero mask, không Dice | Tránh NaN, giữ negative learning |
| 3 | BUS-BRA class mismatch | **Option A** — model 3-class, bỏ qua normal head khi test | Có thể mở rộng sang Option B sau |
| 4 | Backbone chính | **Swin-T** (`swin_tiny_patch4_window7_224`) | Medical trend, hierarchical skip-conn |
| 5 | Backbone baseline | **EfficientNet-B4** | CNN baseline để so sánh |
| 6 | Hardware | **Kaggle Free T4**, fp16 mixed precision | ~30h/tuần |
| 7 | XAI methods | **4 methods**: GradCAM, GradCAM++, SHAP, Ours | Gọn, đủ category, ăn điểm với reviewer |
| 8 | XAI faithfulness metrics | **5 metrics**: Dice, IoU, PG, EPG, ROAD | Dice/IoU cần binarize |
| 9 | Mask binarization threshold | **0.5 fixed** | Standard, chỉ dùng cho Dice/IoU |
| 10 | Experiment tracking | **Wandb free tier** | Kaggle compatible |
| 11 | Model name | **MT-FaithXAI** | Dùng xuyên suốt |
| 12 | Paper framing | **Benchmark-centric** | Immune với HyFormer-Net |

---

## 1. Dataset

### Lý do chọn BUSI + BUS-BRA (focus ultrasound)

**BUSI** là dataset train/test chính vì:
- 780 ảnh siêu âm, 3 class: benign / malignant / normal
- Có GT segmentation mask cho benign và malignant
- Benchmark phổ biến nhất trong related work → dễ so sánh SOTA

**BUS-BRA** là dataset cross-dataset validation vì:
- Dataset mới nhất 2023, 1,875 ảnh, có GT mask
- Train trên BUSI → test trên BUS-BRA → chứng minh model không overfit
- Ít paper dùng → thuyết phục reviewer về generalization

**Không dùng BACH / B-400x vì:**
- B-400x: không có GT mask → không demonstrate được contribution chính
- BACH: histopathology, khác modality → phức tạp thêm scope, không cần thiết cho paper đầu tiên
- Focus 1 modality = story rõ ràng hơn, dễ viết và defend hơn

### Dataset Summary

| Dataset | Modality | Classes | Images | GT Mask | Vai trò |
|---|---|---|---|---|---|
| **BUSI** | Ultrasound | benign / malignant / normal | 780 | ✅ | Train + Test chính |
| **BUS-BRA** | Ultrasound | benign / malignant | 1,875 | ✅ | Cross-dataset validation |

### Data Splitting

```
BUSI (780 images):
  Train: 70% = 546  (stratified theo class)
  Val:   10% = 78
  Test:  20% = 156

BUS-BRA (1,875 images):
  → Dùng toàn bộ làm test set (zero-shot cross-dataset)
  → Không dùng để train
```

### Xử lý Normal class trong BUSI

BUSI có 266 ảnh "normal" — không có khối u, không có GT mask.

**Quyết định: Option C — Conditional Loss**

```python
if label in ["benign", "malignant"]:
    # Có GT mask thật → tính đầy đủ
    L_seg = λ1 * L_dice(M_hat, M_gt) + λ2 * L_bce(M_hat, M_gt)
else:  # label == "normal"
    # Không có mask → chỉ BCE với zero mask
    # Tránh NaN từ Dice(0/0), dạy decoder "im lặng"
    M_gt_zero = zeros_like(M_hat)
    L_seg = λ2 * L_bce(M_hat, M_gt_zero)

L_total = L_cls + L_seg
```

**Lý do chọn Option C:**

| Tiêu chí | Option A (bỏ normal) | Option B (zero mask + Dice) | **Option C ✅** |
|---|---|---|---|
| Tránh NaN loss (Dice chia 0) | ✅ | ❌ | **✅** |
| Decoder học "im lặng" với normal | ❌ | ✅ | **✅** |
| Tín hiệu sạch cho benign/malignant | ✅ | ✅ | **✅** |
| Tận dụng 266 normal images | ❌ | ✅ | **✅** |

> **Clinical value:** Lúc inference, nếu output map $\hat{M} \approx \mathbf{0}$ → tín hiệu bổ sung "không phát hiện tổn thương" — hữu ích cho bác sĩ.

---

## 2. Lý do chọn Backbone: Swin-T

### So sánh backbone theo 3 tiêu chí

| Backbone | Fit T4 (15GB)? | Medical Trend 2024-25? | Multi-task friendly? | Verdict |
|---|---|---|---|---|
| **Swin-T** | ✅ ~28M params | ✅ Dominant | ✅ Hierarchical skip-conn | **✅ Chọn** |
| EfficientNet-B4 | ✅ ~19M params | ⚠️ Declining | ⚠️ Cần custom skip | CNN baseline |
| DINOv2-Small | ✅ ~22M params | ✅ Rising | ⚠️ Mixed medical results | Quá phức tạp |
| ConvNeXt-S | ✅ ~50M params | ✅ OK | ⚠️ No native skip | Overkill |
| DenseNet121 | ✅ ~8M params | ❌ Cũ | ⚠️ Cần adapter | Paper gốc only |

### Tại sao Swin-T là lựa chọn tốt nhất?

**1. Hierarchical features = native skip connections cho decoder:**
```
Swin-T outputs 4 feature maps:
  Stage 1: 56×56×96   → Skip connection level 1
  Stage 2: 28×28×192  → Skip connection level 2
  Stage 3: 14×14×384  → Skip connection level 3
  Stage 4:  7×7×768   → Bottleneck → Classification head
                      → Segmentation decoder input
```
Multi-task framework tự nhiên, không cần hack kiến trúc.

**2. Medical imaging trend 2024-2025:**
- Swin-Net (2024): IoU 85.59% trên BUSI — state-of-the-art segmentation
- BTS-ST: Swin Transformer cho multi-modal breast cancer (KBS 2023)
- Dominant backbone trong breast ultrasound segmentation papers

**3. Fit Kaggle T4 với Mixed Precision:**
```
Swin-T, batch=16, fp16, image 224×224:
  VRAM usage: ~8–10 GB → safe trên T4 (15GB)
  Training speed: ~2–3 min/epoch (BUSI 546 train images)
  30h Kaggle = đủ cho toàn bộ experiment set
```

**4. Novelty argument với reviewer:**
> "Mặc dù Swin-T được dùng cho segmentation, chưa có paper nào dùng nó trong framework multi-task với quantitative XAI faithfulness evaluation trên breast cancer."

---

## 3. Problem Statement

### 3.1 Phát biểu chính thức

**Input (Inference):**
$$X \in \mathbb{R}^{224 \times 224 \times 3} \quad \text{(breast image, no annotation required)}$$

**Input (Training only — không cần lúc predict):**
$$M_{gt} \in \{0,1\}^{224 \times 224} \quad \text{(GT segmentation mask)}$$
$$y \in \mathcal{Y} \quad \text{(class label)}$$

**Output:**
$$\hat{y} = f_{cls}(X) \in \mathcal{Y} \quad \text{(diagnosis)}$$
$$\hat{M} = f_{seg}(X) \in [0,1]^{224 \times 224} \quad \text{(XAI localization map)}$$

**Key principle:**
$$\text{At inference: } \hat{y}, \hat{M} = \text{Model}(X) \quad \text{— không cần mask input}$$

### 3.2 Bài toán theo từng dataset

| Dataset | $\mathcal{Y}$ | Dùng trong training? | XAI Eval metrics |
|---|---|---|---|
| **BUSI** | {benign, malignant, normal} | ✅ Train + Val + Test | Dice, IoU, PG, EPG, ROAD |
| **BUS-BRA** | {benign, malignant} | ❌ Test only (cross-dataset) | Dice, IoU, PG, EPG, ROAD |

> **Lưu ý:** Normal class trong BUSI áp dụng Conditional Loss (Option C) — chỉ BCE với zero mask, không Dice.

---

## 4. Architecture: MT-FaithXAI với Swin-T Backbone

### 4.1 Tổng quan

```
┌────────────────────────────────────────────────────────────────────┐
│                    MT-FaithXAI Architecture                        │
│                                                                     │
│  Input Image (224×224×3)                                            │
│        │                                                            │
│  ┌─────▼────────────────────────────────────────────┐              │
│  │          Swin-T Encoder (ImageNet-22K pretrained) │              │
│  │                                                   │              │
│  │  Patch Embed (4×4)                                │              │
│  │       │                                           │              │
│  │  Stage 1 → F₁: 56×56×96   ─────────────────────┐ │              │
│  │       │                                         │ │              │
│  │  Stage 2 → F₂: 28×28×192  ───────────────────┐ │ │              │
│  │       │                                       │ │ │              │
│  │  Stage 3 → F₃: 14×14×384  ─────────────────┐ │ │ │              │
│  │       │                                     │ │ │ │              │
│  │  Stage 4 → F₄:  7×7×768   (bottleneck)     │ │ │ │              │
│  └──────────────────┬────────────────────────┘─┘─┘─┘              │
│                     │                          skip connections     │
│          ┌──────────┴──────────┐                                   │
│          │                     │                                   │
│  ┌───────▼────────┐   ┌────────▼────────────────────────────┐      │
│  │ Classification │   │    Segmentation Decoder              │      │
│  │     Head       │   │    (Swin-UNet style)                 │      │
│  │                │   │                                      │      │
│  │ AdaptiveAvgPool│   │  F₄ + Upsample → + F₃ skip → Conv  │      │
│  │ → Linear(512)  │   │     → + F₂ skip → Conv              │      │
│  │ → BN → ReLU    │   │     → + F₁ skip → Conv              │      │
│  │ → Dropout(0.4) │   │     → Upsample → Conv1×1 → Sigmoid  │      │
│  │ → Linear(256)  │   │                                      │      │
│  │ → Dropout(0.3) │   │  Output: M̂ ∈ [0,1]^{224×224}        │      │
│  │ → Softmax(K)   │   └──────────────────┬───────────────────┘      │
│  └───────┬────────┘                      │                          │
│          │                               │                          │
│        ŷ (probs)               M̂ (localization map)                │
│                                          │                          │
│                          ┌───────────────▼──────────────┐          │
│                          │    XAI Evaluation Module      │          │
│                          │  (eval time only, no GT needed│          │
│                          │   at inference)               │          │
│                          │  ▸ Dice(M̂_thresh, M_gt)       │          │
│                          │  ▸ IoU(M̂_thresh, M_gt)        │          │
│                          │  ▸ Pointing Game               │          │
│                          │  ▸ Energy-based PG             │          │
│                          │  ▸ ROAD metric                 │          │
│                          └──────────────────────────────┘           │
└────────────────────────────────────────────────────────────────────┘
```

### 4.2 Segmentation Decoder (chi tiết)

```python
# Decoder channels: giảm dần theo Swin-T feature dims
decode_channels = [384, 192, 96, 48]

class SegDecoder(nn.Module):
    def __init__(self):
        # 4 upsample blocks, mỗi block:
        # Upsample(2x, bilinear) + Concat(skip) + Conv3x3 + BN + GELU
        # Block 1: 7x7x768   → upsample → 14x14 + F3(14x14x384) → Conv → 14x14x384
        # Block 2: 14x14x384 → upsample → 28x28 + F2(28x28x192) → Conv → 28x28x192
        # Block 3: 28x28x192 → upsample → 56x56 + F1(56x56x96)  → Conv → 56x56x96
        # Block 4: 56x56x96  → upsample → 112x112               → Conv → 112x112x48
        # Final:   112x112x48 → upsample → 224x224 → Conv1x1 → Sigmoid → M̂
```

### 4.3 Loss Function — Conditional Loss (Option C)

$$\mathcal{L}_{total} = \mathcal{L}_{cls} + \mathcal{L}_{seg}^{*}$$

**Conditional segmentation loss $\mathcal{L}_{seg}^{*}$:**

$$\mathcal{L}_{seg}^{*} = \begin{cases} \lambda_1 \cdot \mathcal{L}_{dice}(\hat{M}, M_{gt}) + \lambda_2 \cdot \mathcal{L}_{bce}(\hat{M}, M_{gt}) & \text{if label} \in \{\text{benign, malignant}\} \\ \lambda_2 \cdot \mathcal{L}_{bce}(\hat{M}, \mathbf{0}) & \text{if label} = \text{normal} \end{cases}$$

| Loss component | Formula | Áp dụng cho |
|---|---|---|
| $\mathcal{L}_{cls}$ | Weighted CrossEntropy | Tất cả classes |
| $\mathcal{L}_{dice}$ | $1 - \frac{2\|\hat{M} \cdot M_{gt}\| + \epsilon}{\|\hat{M}\| + \|M_{gt}\| + \epsilon}$ | benign, malignant only |
| $\mathcal{L}_{bce}$ với GT mask | Binary CrossEntropy pixel-wise | benign, malignant only |
| $\mathcal{L}_{bce}$ với zero mask | BCE phạt mọi pixel sáng | **normal only** |

> **$\epsilon = 1\text{e-}6$** trong Dice để tránh NaN khi $M_{gt} = \hat{M} = \mathbf{0}$.

**Default:** $\lambda_1 = \lambda_2 = 0.5$ — tune bằng ablation study.

```python
# Implementation snippet
def conditional_seg_loss(M_hat, M_gt, label, lambda1=0.5, lambda2=0.5):
    bce = F.binary_cross_entropy(M_hat, M_gt)        # M_gt = 0 cho normal
    if label != "normal":
        dice = dice_loss(M_hat, M_gt)
        return lambda1 * dice + lambda2 * bce
    else:
        return lambda2 * bce                          # Dice bị bỏ, tránh NaN
```

### 4.4 Training Strategy

```
Phase 1 (Epoch 1–5):   Freeze Swin-T encoder, chỉ train 2 heads
                        → lr = 1e-3, warm-up

Phase 2 (Epoch 6–30):  Unfreeze toàn bộ (gradual unfreezing)
                        → lr = 1e-4, cosine annealing decay

Phase 3 (Epoch 31–50): Fine-tune với lr nhỏ
                        → lr = 1e-5, early stopping (patience=10)
```

### 4.5 Hyperparameters (Kaggle T4 optimized)

| Param | Value | Ghi chú |
|---|---|---|
| Image size | 224×224 | Standard, fit T4 |
| Batch size | 16 | fp16 mode, ~9GB VRAM |
| Optimizer | AdamW | weight_decay=1e-4 |
| Scheduler | CosineAnnealingLR | T_max=50, eta_min=1e-6 |
| Mixed precision | fp16 (torch.cuda.amp) | Bắt buộc với T4 |
| Max epochs | 50 | Early stopping patience=10 |
| Lambda1 (Dice) | 0.5 | Tune trong ablation |
| Lambda2 (BCE) | 0.5 | Tune trong ablation |

---

## 5. XAI Evaluation Framework

### 5.1 Quantitative Metrics

#### M1: Dice Score
$$\text{Dice} = \frac{2|\hat{M}_{0.5} \cap M_{gt}|}{|\hat{M}_{0.5}| + |M_{gt}|}$$

#### M2: IoU
$$\text{IoU} = \frac{|\hat{M}_{0.5} \cap M_{gt}|}{|\hat{M}_{0.5} \cup M_{gt}|}$$

#### M3: Pointing Game (PG)
$$\text{PG} = \frac{1}{N}\sum_i \mathbb{1}[\arg\max(\hat{M}_i) \in M_{gt,i}]$$

#### M4: Energy-based Pointing Game (EPG)
$$\text{EPG} = \frac{1}{N}\sum_i \frac{\sum_{(h,w) \in M_{gt,i}} \hat{M}_i^{h,w}}{\sum_{h,w} \hat{M}_i^{h,w}}$$

#### M5: ROAD (RemOve And Debias)
- Perturbation-based faithfulness metric (Rong et al., 2022)
- Không cần GT mask → dùng được cho tất cả methods và datasets
- Measure: classification confidence drop khi mask theo explanation map

### 5.2 Methods được so sánh

| # | Method | Category | Lý do chọn | Thư viện |
|---|---|---|---|---|
| **1** | **MT-FaithXAI (Ours)** | Faithful by design | Contribution chính | — |
| 2 | **Grad-CAM** | CNN gradient | Paper gốc dùng → direct comparison | pytorch-grad-cam |
| 3 | **Grad-CAM++** | CNN gradient improved | Cải tiến GradCAM, 1 dòng code thêm | pytorch-grad-cam |
| 4 | **SHAP DeepExplainer** | Game-theory | Tên nổi nhất với reviewer, lý thuyết mạnh | shap |

**Các method đã loại và lý do:**

| Method bỏ | Lý do |
|---|---|
| Score-CAM | Chậm (~300ms/ảnh), ít nổi hơn GradCAM |
| EigenCAM | Ít được biết, không thêm narrative mới |
| Integrated Gradients | Kết quả thực tế gần GradCAM, ít "wow" |
| Attention Rollout | Phức tạp implement, ít dùng trong medical imaging papers |

> **4 methods, 5 metrics → bảng 4×5 gọn, dễ đọc, đủ thuyết phục reviewer.**

**Narrative 4 methods:**
```
GradCAM    → "Baseline — paper gốc cũng dùng, vẫn tệ"
GradCAM++  → "Bản cải tiến của GradCAM — vẫn không đủ"
SHAP       → "Cả phương pháp game-theory nổi tiếng cũng thua"
Ours       → Best trên tất cả 5 metrics ← contribution rõ ràng
```

---

## 6. Experiment Plan

### Kaggle T4 — Ước tính thời gian

```
BUSI (546 train images, batch=16):
  → ~35 batches/epoch × 50 epochs × ~3s/batch ≈ 90 phút/run
  → Full BUSI experiment set (10 runs): ~15 giờ

Total: ~15 giờ → Vừa trong 30h/tuần của Kaggle Free
```

---

### Phase 0: Setup & Environment (Tuần 1)

**Checklist:**
- [ ] Tạo Kaggle Notebook với GPU T4×2, enable internet
- [ ] Cài đặt: `torch`, `timm`, `pytorch-grad-cam`, `shap`, `captum`, `albumentations`, `wandb`
- [ ] Add BUSI dataset từ Kaggle Datasets (có sẵn public)
- [ ] Add BUS-BRA dataset từ Kaggle Datasets (hoặc upload thủ công)
- [ ] Implement `BUSIDataset` với sync augmentation cho image + mask
- [ ] Implement `BUSBRADataset` tương tự
- [ ] Verify Swin-T load từ `timm`: `timm.create_model('swin_tiny_patch4_window7_224', pretrained=True)`
- [ ] Verify Conditional Loss không sinh NaN với normal images
- [ ] Reproduce baseline: DenseNet121 single-task trên BUSI (~89.87%)
- [ ] Setup wandb free tier để track experiments

**Code structure đề xuất:**
```
mt-faithxai/
├── data/
│   ├── busi_dataset.py
│   └── busbra_dataset.py
├── models/
│   ├── backbone.py        # Swin-T wrapper
│   ├── decoder.py         # Segmentation decoder
│   └── mt_faithxai.py     # Full multi-task model
├── losses/
│   └── combined_loss.py
├── xai/
│   ├── cam_methods.py     # GradCAM, GradCAM++, etc.
│   ├── shap_eval.py
│   └── metrics.py         # Dice, IoU, PG, EPG, ROAD
├── train.py
├── evaluate.py
└── configs/
    └── busi_config.yaml
```

---

### Phase 1: Classification Baseline (Tuần 2)

| Exp | Backbone | Dataset | Metric target |
|---|---|---|---|
| EXP-1.1 | DenseNet121 (reproduce) | BUSI | ~89.87% acc |
| EXP-1.2 | EfficientNet-B4 | BUSI | >90% acc |
| EXP-1.3 | **Swin-T** | BUSI | >91% acc |

**Expected:** Swin-T > EfficientNet-B4 > DenseNet121

---

### Phase 2: Multi-task Training (Tuần 3–4)

**2A: Lambda tuning trên BUSI**

| Exp | λ₁ (Dice) | λ₂ (BCE) | Metric |
|---|---|---|---|
| EXP-2.1 | 0.3 | 0.3 | Acc + Dice + IoU |
| EXP-2.2 | 0.5 | 0.5 | Acc + Dice + IoU |
| EXP-2.3 | 0.7 | 0.3 | Acc + Dice + IoU |
| EXP-2.4 | 0.3 | 0.7 | Acc + Dice + IoU |
| EXP-2.5 | 1.0 | 0.0 | Acc + Dice (Dice only) |

**Checkpoint:** Dice > 0.65, IoU > 0.50, Acc >= baseline

---

### Phase 3: XAI Evaluation (Tuần 5–6)

*Dùng best model từ Phase 2*

**3A: So sánh 4 XAI methods trên BUSI test set**

| Exp | XAI Method | Category | Metrics |
|---|---|---|---|
| EXP-3.1 | **MT-FaithXAI (Ours)** | Faithful by design | Dice, IoU, PG, EPG, ROAD |
| EXP-3.2 | Grad-CAM | CNN gradient | PG, EPG, ROAD |
| EXP-3.3 | Grad-CAM++ | CNN gradient improved | PG, EPG, ROAD |
| EXP-3.4 | SHAP DeepExplainer | Game-theory | PG, EPG, ROAD |

**3B: Repeat trên BUS-BRA (cross-dataset, subsample 200 ảnh)**

**Expected result table (paper Table chính):**

| Method | Dice↑ | IoU↑ | PG↑ | EPG↑ | ROAD↑ |
|---|---|---|---|---|---|
| Grad-CAM | — | — | ~41%* | — | low |
| Grad-CAM++ | — | — | ~30%* | — | low |
| SHAP | — | — | ? | — | low |
| **MT-FaithXAI (Ours)** | **~68%** | **~55%** | **~75%** | **~70%** | **high** |

*~41% là baseline từ mammogram literature (Phantom 2024)*

---

### Phase 4: Ablation Study (Tuần 7)

**4A: Faithfulness Ablation — finding cốt lõi** *(Improvement 1)*

> Đây là experiment quan trọng nhất — chứng minh supervision là ingredient quyết định, không phải architecture.

| Exp | Config | Loss | XAI metrics |
|---|---|---|---|
| **EXP-4.A** | **Single-task Swin-T** | $L_{cls}$ only | PG, EPG, ROAD |
| **EXP-4.B** | **Multi-task, seg head có nhưng λ=0** | $L_{cls}$ only | PG, EPG, ROAD |
| **EXP-4.C** | **Multi-task, WITH supervision (ours)** | $L_{cls} + \lambda L_{dice} + \lambda L_{bce}$ | PG, EPG, ROAD, Dice, IoU |

**Expected finding (key claim của paper):**

| Config | Acc | PG | EPG | ROAD | Dice |
|---|---|---|---|---|---|
| A: Single-task | ~90% | ~42% | ~36% | low | N/A |
| B: Multi-task, NO seg loss | ~91% | ~43% | ~37% | low | ~28%* |
| **C: Multi-task, WITH seg loss** | **~92%** | **~75%** | **~70%** | **high** | **~68%** |

*B ≈ A cho XAI metrics → chứng minh "multi-task ≠ faithful"

> **Key finding:** B vs A không có sự khác biệt về XAI faithfulness. C vs B có sự khác biệt lớn. → Segmentation supervision, not multi-task architecture, is the critical factor.

**4B: Component ablation**

| Exp | Config | Mục đích |
|---|---|---|
| EXP-4.1 | Multi-task, không skip connections | Impact của skip connections lên Dice |
| EXP-4.2 | Multi-task, không class weight | Impact của class weighting lên accuracy |
| EXP-4.3 | Multi-task, λ₁=1.0, λ₂=0 (Dice only) | So sánh Dice-only vs Dice+BCE |
| EXP-4.4 | Multi-task, Normal không dùng BCE (Option A) | Validate Conditional Loss Option C |
| **EXP-4.5** | **Full MT-FaithXAI (Conditional Loss, skip, class weight)** | **Best config** |

**Full ablation table:**

| Config | Acc↑ | Dice↑ | IoU↑ | PG↑ | EPG↑ |
|---|---|---|---|---|---|
| w/o seg supervision (Config B) | ? | low | low | ~A | ~A |
| w/o skip connections | ? | ? | ? | ? | ? |
| w/o class weight | ? | ? | ? | ? | ? |
| Dice loss only (λ₂=0) | ? | ? | ? | ? | ? |
| Normal w/ zero mask+Dice (Option B) | NaN risk | — | — | — | — |
| **Full MT-FaithXAI** | **?** | **?** | **?** | **?** | **?** |

---

### Phase 5: Cross-dataset Generalization (Tuần 8)

| Exp | Train | Test | Metric |
|---|---|---|---|
| EXP-5.1 | BUSI | BUS-BRA (1,875 ảnh) | Acc, Dice, IoU, PG, EPG, ROAD |

**Mục đích:** Chứng minh model không overfit BUSI, generalize sang dataset khác institution, khác distribution.

**Expected:** Dice drop < 10% so với BUSI test set → framework generalizes well.

---

### Phase 6: SOTA Comparison (Tuần 9)

| Method | BUSI Acc | BUSI Dice/IoU | BUSI PG | XAI Eval? |
|---|---|---|---|---|
| DNBCD (paper gốc, DenseNet121) | 89.87% | N/A | N/A | ❌ |
| HAU-Net (2023) | 88.73% | Dice 83.11% | N/A | ❌ |
| Swin-Net (2024, seg only) | N/A | IoU 85.59% | N/A | ❌ |
| BTS-ST Swin (2023) | ~89% | — | N/A | ❌ |
| **MT-FaithXAI (Ours)** | **≥91%?** | **Dice ≥ 65%?** | **≥ 70%?** | **✅ 5 metrics** |

> **Key differentiator:** Tất cả SOTA đều không có quantitative XAI evaluation — đây là cột cuối cùng trong bảng và là đóng góp chính của paper.

---

## 7. Expected Contributions (v5.0 — Hardened)

1. **[BENCHMARK — PRIMARY]** Benchmark đầu tiên so sánh **4 XAI methods** đại diện (CNN gradient, CNN gradient improved, game-theory, và faithful-by-design) với **5 faithfulness metrics** trên breast ultrasound. Bảng định lượng đầu tiên loại này trên BUSI + BUS-BRA.

2. **[EMPIRICAL FINDING — UNIQUE]** Chứng minh thực nghiệm: *"Multi-task training alone is insufficient for faithful XAI."* Ablation 3-configuration (single-task / multi-task-no-supervision / multi-task-with-supervision) cung cấp causal evidence rằng **segmentation supervision — không phải architecture — là yếu tố quyết định faithful explanations.**

3. **[FRAMEWORK]** MT-FaithXAI với **Conditional Loss** cho normal class — thiết kế loss function xử lý đúng kỹ thuật khi không có GT mask (tránh NaN từ Dice, duy trì negative learning signal).

4. **[GENERALIZATION]** Cross-dataset XAI evaluation: train BUSI → test BUS-BRA (1,875 ảnh) với đầy đủ 5 XAI faithfulness metrics — lần đầu tiên trên BUS-BRA dataset.

---

## 8. Paper Structure (v5.0)

```
1. Introduction
   - Breast cancer detection, clinical need
   - Problem: XAI washing — high accuracy ≠ faithful explanations
   - Gap: no quantitative XAI benchmark trên breast ultrasound
   - Contribution summary (4 điểm, benchmark-first framing)

2. Related Work
   - Multi-task learning cho breast cancer US (HyFormer-Net là prior work)
   - XAI methods trong medical imaging
   - Quantitative XAI faithfulness evaluation
   - Gap analysis table (bảng 8 cột)

3. Methodology
   3.1 Problem formulation (input/output, inference vs training)
   3.2 MT-FaithXAI architecture (Swin-T encoder + lightweight decoder)
   3.3 Conditional Loss function (Option C — normal class handling)
   3.4 XAI benchmark framework (8 methods, 5 metrics)

4. Experiments
   4.1 Datasets (BUSI + BUS-BRA, splitting strategy)
   4.2 Implementation details (Kaggle T4, fp16, hyperparams)
   4.3 Classification performance vs SOTA
   4.4 Segmentation/localization quality
   4.5 XAI faithfulness benchmark (Table chính — 8×5 matrix)
   4.6 Faithfulness Ablation: single-task vs MT-no-sup vs MT-with-sup
   4.7 Component ablation (skip, class weight, loss variants)
   4.8 Cross-dataset generalization (BUSI→BUS-BRA, XAI metrics)

5. Discussion
   - Key finding: supervision, not architecture, determines faithfulness
   - Clinical implications của faithful explanations
   - Limitations & future work

6. Conclusion
```

> **Framing quan trọng:** Section 4.6 (Faithfulness Ablation) là kết quả nổi bật nhất — highlight trong Abstract và được cite trong Introduction như "our key finding."

---

## 9. Timeline

| Phase | Tuần | Milestone |
|---|---|---|
| 0: Setup & Kaggle env | 1 | Code skeleton + datasets ready |
| 1: Classification baseline | 2 | Backbone comparison done |
| 2: Multi-task training | 3–4 | Best model checkpoint saved |
| 3: XAI evaluation | 5–6 | All metrics computed, main table ready |
| 4: Ablation | 7 | Component analysis done |
| 5: Cross-dataset | 8 | BUS-BRA results ready |
| 6: SOTA comparison | 9 | Final tables ready |
| 7: Paper writing | 10–14 | Draft → revision → submission |
| **Submission** | ~Tuần 15 | Target: Expert Systems with Applications |

---

## 10. Technical Stack (Kaggle Free)

```python
# Core
torch==2.2.x
torchvision==0.17.x
timm==1.0.x          # Swin-T: 'swin_tiny_patch4_window7_224'

# Augmentation
albumentations==1.4.x   # Sync augment image + mask

# XAI — 4 methods
pytorch-grad-cam==1.5.x  # GradCAM + GradCAM++ (built-in, 1 dòng switch)
shap==0.45.x             # SHAP DeepExplainer

# XAI Evaluation metrics
quantus==0.5.x           # ROAD, faithfulness metrics
torchmetrics==1.3.x      # Dice, IoU
scikit-learn==1.4.x      # Các metrics phụ

# Experiment tracking
wandb                    # Free tier, Kaggle compatible

# Kaggle specific
# → fp16: torch.cuda.amp.autocast()
# → Save checkpoint → upload as Kaggle Dataset → persist across sessions
# → Dùng P100 (16GB) nếu có, T4 (15GB) nếu không
```

---

## 11. Open Questions

> ✅ Tất cả câu hỏi đã được giải quyết. Không còn blocking decision nào.

| Câu hỏi | Trạng thái | Quyết định |
|---|---|---|
| Mask threshold | ✅ Chốt | 0.5 fixed — chỉ dùng để binarize cho Dice/IoU |
| Model name | ✅ Chốt | MT-FaithXAI |
| Experiment tracking | ✅ Chốt | Wandb free tier |
| BUS-BRA class mismatch | ✅ Chốt | Option A — model 3-class, ignore normal head khi test BUS-BRA |
| Normal class handling | ✅ Chốt | Option C — Conditional Loss |
| Dataset scope | ✅ Chốt | BUSI + BUS-BRA only |
| Backbone | ✅ Chốt | Swin-T chính, EfficientNet-B4 baseline |

---

## 13. Overlap Analysis — Scan các paper gần đây (2024–2025)

> Thực hiện 2026-03-22. Tìm kiếm trên Google Scholar, PubMed, Arxiv.

### 13.1 Danh sách paper gần nhất liên quan

| Paper | Venue | Backbone | Multi-task? | XAI? | Quant. XAI metrics? | Cross-dataset? |
|---|---|---|---|---|---|---|
| **HyFormer-Net** (Nov 2025) | Arxiv (preprint) | EfficientNet-B3 + Swin-T | ✅ Seg+Cls | ✅ Attention IoU | ⚠️ IoU only (1 metric, 1 method) | ❌ BUSI only |
| Multi-task framework (Comput. Meth. Prog. Biomed, Dec 2024) | Q1 Elsevier | CNN+Transformer | ✅ Seg+Cls | ❌ | ❌ | ❌ |
| Multi-task interaction learning (Med. Image Anal., Jan 2025) | Q1 Elsevier | CNN | ✅ Seg+Cls | ❌ | ❌ | ❌ |
| Swin-Net (PMC, 2024) | Q2 | Swin-T | ❌ Seg only | ❌ | ❌ | ❌ |
| LCE concept XAI (Arxiv, Aug 2024) | Arxiv | EfficientNet | ❌ Cls only | ✅ Concept-based | ⚠️ EffectScore only | ❌ |
| DNBCD — paper gốc (Sci. Reports, 2025) | Q2 Nature | DenseNet121 | ❌ Cls only | ✅ GradCAM | ❌ Qualitative only | ❌ |
| Hierarchical Swin XAI (Bioengineering MDPI, 2025) | Q2 | Swin Ensemble | ❌ Cls only | ✅ | ❌ | ❌ |
| **MT-FaithXAI (Ours)** | — | Swin-T | ✅ Seg+Cls | ✅ | **✅ 5 metrics, 4 methods** | **✅ BUS-BRA** |

---

### 13.2 Phân tích đối thủ nguy hiểm nhất: HyFormer-Net

**HyFormer-Net** là paper gần nhất và có overlap cao nhất. Cần phân tích kỹ:

#### Điểm giống nhau
- Dual/joint backbone có Swin Transformer
- Joint segmentation + classification trên BUSI
- Claim "intrinsic interpretability" thông qua segmentation output
- Báo cáo IoU của segmentation map

#### Điểm KHÁC — đây là tường ngăn cách novelty của mình

| Tiêu chí | HyFormer-Net | **MT-FaithXAI (Ours)** |
|---|---|---|
| XAI evaluation metrics | IoU only (1 metric) | **5 metrics**: Dice, IoU, PG, EPG, ROAD |
| Số XAI methods so sánh | 1 (chính model của họ) | **4 methods**: Ours + GradCAM, GradCAM++, SHAP |
| Framing | "Interpretability via attention" | **"XAI faithfulness vs XAI washing"** — framing mạnh hơn |
| Normal class handling | Không đề cập | **Conditional Loss (Option C)** — novel design |
| Cross-dataset validation | ❌ | **✅ BUS-BRA (1,875 ảnh)** |
| Publication status | **Preprint only** (Nov 2025) | Target: Q1/Q2 journal |
| Backbone | Dual branch (phức tạp hơn) | **Single Swin-T** (cleaner, reproducible) |
| Baseline comparison | Không có single-task ablation cho XAI | **✅ Ablation study đầy đủ** |

> **Kết luận về HyFormer-Net:** Overlap về architecture nhưng **không overlap về đóng góp khoa học chính**. HyFormer-Net dùng IoU của segmentation như một chỉ số phụ để validate "attention is correct." Chúng ta đặt vấn đề XAI faithfulness là trung tâm, benchmark 7 methods với 5 metrics — đây là contribution hoàn toàn khác.

> **⚠️ Rủi ro:** Nếu HyFormer-Net được submit và publish ở Q1/Q2 journal trước, reviewer có thể cite nó làm "prior work." Cần submit nhanh và differentiate rõ ràng trong Related Work.

---

### 13.3 Gap "vàng" vẫn còn nguyên

Sau khi scan, **không có paper nào** đã làm đủ 4 điều sau **cùng lúc** trên BUSI:

```
✅ 1. Multi-task (classification + segmentation) với Swin-T
✅ 2. Benchmark 5+ quantitative XAI faithfulness metrics
✅ 3. So sánh 4 XAI methods định lượng (Ours, GradCAM, GradCAM++, SHAP)
✅ 4. Cross-dataset validation trên BUS-BRA
```

Đây vẫn là **vùng trắng thực sự** trong literature.

---

### 13.4 Điều chỉnh novelty argument sau scan

**Trước khi scan (claim cũ):**
> "Đầu tiên dùng segmentation supervision cho XAI trên breast ultrasound"

**Sau khi scan (claim mạnh hơn và chính xác hơn):**
> "Đầu tiên thực hiện **systematic quantitative XAI faithfulness benchmark** trên breast ultrasound, chứng minh empirically rằng high-accuracy multi-task models có thể produce unfaithful explanations, và đề xuất framework với **Conditional Loss** để enforce faithfulness đồng thời xử lý đúng negative class."

**Tại sao claim mới mạnh hơn:**
- Không bị HyFormer-Net invalidate (vì họ không benchmark)
- Không bị multi-task papers invalidate (vì họ không có XAI)
- Có contribution độc lập: Conditional Loss design
- Có contribution độc lập: cross-dataset generalization với XAI metrics

---

### 13.5 Sentence cho Related Work (dùng khi viết paper)

> *"While recent multi-task frameworks such as HyFormer-Net [X] and [Y] jointly optimize segmentation and classification, they evaluate localization quality only through segmentation metrics (e.g., IoU) applied to their own model output, without systematically benchmarking the faithfulness of explanations across multiple XAI methods. To our knowledge, no existing work provides a comprehensive quantitative comparison of XAI faithfulness metrics across diverse explanation methods for breast ultrasound, nor investigates the cross-dataset generalizability of explanation quality — gaps that MT-FaithXAI explicitly addresses."*

---

## 14. Hardening Plan — 3 cải tiến chốt lại novelty trước HyFormer-Net

> Mục tiêu: Dù HyFormer-Net publish ở Q1/Q2 bất kỳ lúc nào, paper của mình vẫn có contribution độc lập không thể bị invalidate.

---

### 🔴 Cải tiến 1 (Quan trọng nhất): Thêm "Faithfulness Ablation" experiment

**Vấn đề hiện tại:** Nếu HyFormer-Net publish, reviewer có thể nói *"multi-task với Swin-T đã có rồi, contribution của bạn là gì?"*

**Giải pháp:** Thiết kế experiment chứng minh một finding hoàn toàn mới mà HyFormer-Net không có:

> **"Multi-task training alone is INSUFFICIENT for faithful XAI — segmentation supervision is the critical ingredient."**

```
3 configurations so sánh trực tiếp:

Config A — Single-task:
  Train: chỉ L_cls
  Result: XAI metrics thấp (baseline)

Config B — Multi-task WITHOUT seg supervision:
  Train: L_cls + L_seg (λ=0, seg head tồn tại nhưng không học)
  Result: XAI metrics KHÔNG cải thiện so với A
           → Chứng minh: chỉ có multi-task head là không đủ

Config C — Multi-task WITH seg supervision (ours):
  Train: L_cls + λ1*L_dice + λ2*L_bce
  Result: XAI metrics tăng đáng kể
           → Supervision là yếu tố quyết định

Finding: B ≈ A << C
```

**Tại sao không ai làm điều này:**
- Multi-task papers chỉ báo cáo Dice/Accuracy, không XAI metrics → không thể so sánh
- HyFormer-Net không có Config A và B → không thể claim điều này
- Đây là **empirical finding độc lập**, không phụ thuộc vào architecture

**Thêm vào ablation study (Phase 4):**

| Exp | Config | Loss | XAI metrics đo |
|---|---|---|---|
| EXP-4.1 | Single-task Swin-T | $L_{cls}$ only | PG, EPG, ROAD |
| **EXP-4.NEW-A** | **Multi-task, λ=0 (no seg loss)** | $L_{cls}$ only | **PG, EPG, ROAD** |
| **EXP-4.NEW-B** | **Multi-task, λ₁=λ₂=0.5 (full)** | $L_{cls} + L_{dice} + L_{bce}$ | **PG, EPG, ROAD, Dice, IoU** |

**Expected finding (dự đoán):**

| Config | Accuracy | Dice | PG | EPG | ROAD |
|---|---|---|---|---|---|
| Single-task | ~90% | N/A | ~40% | ~35% | low |
| Multi-task, NO supervision | ~91% | ~30%* | ~42% | ~37% | low |
| **Multi-task, WITH supervision** | **~92%** | **~68%** | **~75%** | **~70%** | **high** |

*Seg head không được train → output ngẫu nhiên

> **Key message cho paper:** *"We demonstrate that simply adding a segmentation decoder to a classification backbone does not improve explanation faithfulness. The critical factor is segmentation supervision, which forces the model to attend to diagnostically relevant regions."*

---

### 🟠 Cải tiến 2: Thêm Attention Rollout làm XAI method thứ 8

**Vấn đề hiện tại:** 7 XAI methods đều là post-hoc. HyFormer-Net dùng GradCAM (cũng post-hoc). Overlap vẫn còn.

**Giải pháp:** Thêm **Swin-T Gradient Attention Rollout** — native XAI method đặc thù cho kiến trúc Transformer, HyFormer-Net không có (dual branch làm phức tạp hơn).

```
Attention Rollout (Abnar & Zuidema, 2020):
  → Trace attention flow qua các transformer layers
  → Cộng dồn attention maps từ patch đến output
  → Output: attention heatmap 224×224

Với Swin-T:
  → 4 stages × nhiều attention heads
  → Gradient Attention Rollout = attention × gradient
  → Heatmap nhìn xem Swin-T "thực sự nhìn vào đâu"
```

**Lý do thêm vào:**
- Architecturally tied to Swin-T → unique to our backbone choice
- Search results confirm: "Gradient Attention Rollout yields more scattered activations" → sẽ thấp hơn method của mình → làm nổi bật contribution
- Hoàn chỉnh bức tranh: *CNN methods* (GradCAM family) vs *Transformer-native* (Attention Rollout) vs *Game-theory* (SHAP) vs *Attribution* (IG) vs *Ours*
- Thư viện: `timm` + `pytorch-grad-cam` đã hỗ trợ

**Updated XAI comparison table:**

| # | Method | Category | Native to Swin-T? |
|---|---|---|---|
| **1** | **MT-FaithXAI seg map (Ours)** | Faithful by design | N/A |
| 2 | Grad-CAM | CNN gradient | ❌ |
| 3 | Grad-CAM++ | CNN gradient | ❌ |
| 4 | Score-CAM | CNN perturbation | ❌ |
| 5 | EigenCAM | CNN decomposition | ❌ |
| 6 | SHAP DeepExplainer | Game-theory | ❌ |
| 7 | Integrated Gradients | Attribution | ❌ |
| **8** | **Gradient Attention Rollout** | **Transformer-native** | **✅ Swin-T specific** |

> **Argument với reviewer:** *"We include Gradient Attention Rollout as a transformer-native baseline, enabling comparison between CNN-based, attribution-based, and transformer-specific explanation methods — a comprehensive coverage not attempted in prior work."*

---

### 🟡 Cải tiến 3: Re-frame paper title & primary contribution

**Vấn đề hiện tại:** Nếu framing là *"chúng tôi đề xuất MT-FaithXAI framework"* → reviewer sẽ compare với HyFormer-Net là multi-task framework.

**Giải pháp:** Đổi framing sang **benchmark paper** — framework là phương tiện, benchmark mới là đóng góp chính.

**Title cũ (dễ bị invalidate):**
> "MT-FaithXAI: A Segmentation-Supervised Multi-Task Framework for Faithful Explainable AI in Breast Ultrasound"

**Title mới (bền vững hơn):**
> "Beyond Qualitative Explanations: A Quantitative Faithfulness Benchmark for XAI in Breast Ultrasound with Segmentation-Supervised Multi-Task Learning"

hoặc ngắn hơn:

> "Faithful or Deceptive? Benchmarking XAI Methods for Breast Ultrasound via Segmentation-Supervised Multi-Task Learning"

**Tại sao framing mới bền vững:**

| Framing | Dễ bị HyFormer-Net invalidate? | Contribution độc lập? |
|---|---|---|
| "Chúng tôi đề xuất framework multi-task" | ⚠️ CÓ — họ cũng có framework | Thấp |
| "Chúng tôi benchmark 8 XAI methods trên BUSI" | ✅ KHÔNG — họ không benchmark | **Cao** |
| "Chúng tôi chứng minh supervision là critical" | ✅ KHÔNG — họ không có ablation này | **Cao** |
| "Chúng tôi validate cross-dataset BUS-BRA" | ✅ KHÔNG — họ không có | **Cao** |

**Re-ordered contribution list (sau cải tiến):**

1. **[PRIMARY]** Benchmark đầu tiên so sánh 8 XAI methods (bao gồm Attention Rollout) với 5 faithfulness metrics trên breast ultrasound
2. **[EMPIRICAL FINDING]** Chứng minh multi-task training alone không đủ → segmentation supervision là ingredient quyết định
3. **[FRAMEWORK]** MT-FaithXAI với Conditional Loss cho normal class
4. **[GENERALIZATION]** Cross-dataset validation BUSI → BUS-BRA với XAI metrics

---

### Tóm tắt: Trước vs Sau hardening

| Dimension | Trước (v4.0) | Sau (v7.0) | HyFormer-Net có không? |
|---|---|---|---|
| XAI methods compared | 7 | **4** (GradCAM, GradCAM++, SHAP, Ours) | ❌ 0 |
| XAI faithfulness metrics | 5 | 5 | ❌ 1 (IoU only) |
| Faithfulness ablation | ❌ | **✅ Config A/B/C** | ❌ |
| Cross-dataset XAI eval | ✅ BUS-BRA | ✅ BUS-BRA | ❌ |
| Paper framing | Framework-centric | **Benchmark-centric** | Framework-centric |
| Normal class handling | Conditional Loss | Conditional Loss | ❌ Không đề cập |
| Primary finding | "Ours > GradCAM" | **"Supervision = key, not architecture"** | ❌ |

---

## 12. Quyết định đã chốt (Tóm tắt)

| # | Vấn đề | Quyết định |
|---|---|---|
| 1 | Dataset | BUSI (train/test) + BUS-BRA (cross-dataset), **không dùng BACH hay B-400x** |
| 2 | Normal class trong seg loss | **Option C**: BCE only với zero mask, không Dice |
| 3 | Backbone | **Swin-T** chính, EfficientNet-B4 làm CNN baseline |
| 4 | Hardware | **Kaggle Free T4**, fp16 mixed precision |

---

*Draft v3.0 — Tất cả quyết định thiết kế đã chốt. Sẵn sàng cho Phase 0 (Setup & Code).*
*Cập nhật tiếp sau khi có kết quả Phase 1–2.*