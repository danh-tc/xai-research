# MT-FaithXAI — Research Plan (Unified)
## "Faithful or Deceptive? Benchmarking XAI Faithfulness for Breast Ultrasound via Segmentation-Supervised Multi-Task Learning"

> **Version:** Unified v1.5 — **FINAL. Sẵn sàng implement.**  
> **Cập nhật lần cuối:** 2026-03-24 (sau literature scan lần 2)  
> **Hardware:** RunPod 1× RTX 4000 Ada (20 GB VRAM)  
> **Target journal:** BSPC #1 → CIBM #2 → ESWA #3  
> **Submit path:** Fast Track ~10 tuần | Full Track ~14 tuần

---

## 0. TẤT CẢ QUYẾT ĐỊNH ĐÃ CHỐT ✅

| # | Vấn đề | Quyết định |
|---|---|---|
| 1 | Dataset | BUSI (train/test) + BUS-BRA + BUS-UCLM (cross-dataset) |
| 2 | Normal class trong seg loss | **Option C** — BCE only với zero mask, không Dice |
| 3 | BUS-BRA/UCLM class mismatch | **Option A** — bỏ normal head khi test |
| 4 | Backbone chính | **Swin-T** (`swin_tiny_patch4_window7_224`) |
| 5 | Backbone baseline | EfficientNet-B4 |
| 6 | Hardware | RunPod On-Demand, RTX 4000 Ada, **bf16** |
| 7 | XAI methods | **5 methods**: GradCAM, GradCAM++, SHAP (GradientExplainer), Attention Rollout, Ours |
| 8 | XAI faithfulness metrics | **5 metrics**: Dice, IoU, PG, EPG, Deletion AUC |
| 9 | Mask binarization | **0.5 fixed** |
| 10 | Experiment tracking | WandB free tier |
| 11 | Model name | **MT-FaithXAI** |
| 12 | Paper framing | **Benchmark-centric + Empirical Finding** |
| 13 | Journal priority | BSPC → CIBM → ESWA |
| 14 | SHAP library | `shap.GradientExplainer` (không phải DeepExplainer) |

---

## 1. BỐI CẢNH & GAP

### 1.1 Landscape (cập nhật tháng 3/2026)

| Paper | Venue | Multi-task? | XAI Quant? | Cross-dataset? |
|---|---|---|---|---|
| HyFormer-Net (Nov 2025) | arXiv preprint | ✅ | ⚠️ IoU only, 1 method | ❌ |
| Multi-task seg+cls (Dec 2024) | CMPB Q1 | ✅ | ❌ | ✅ no XAI |
| Multi-task interaction (Jan 2025) | MedIA Q1 | ✅ | ❌ | ❌ |
| **DSDNet** (Feb 2026) | Sensors Q2 | ⚠️ decoupled | ❌ | ✅ no XAI |
| Comparative XAI eval (2025) | Sci. Reports | ❌ | ✅ model-agnostic, natural images | ❌ |
| **GradCAM faithfulness in ViT** (Jan 2026) | arXiv | ❌ | ✅ perturbation + localization | ❌ |
| **MT-FaithXAI (Ours)** | — | ✅ | **✅ 5 metrics, 5 methods** | **✅ XAI cross-dataset** |

### 1.2 Gap "vàng" — 4 điều chưa ai làm cùng lúc

```
✅ 1. Multi-task Swin-T với segmentation supervision
✅ 2. Benchmark ≥4 XAI methods với GT-mask-based faithfulness metrics
✅ 3. Empirical proof: "supervision, not architecture = critical ingredient"
✅ 4. Cross-dataset XAI faithfulness (BUSI → BUS-BRA + BUS-UCLM)
```

### 1.3 Related Work sentences — dùng khi viết paper

**Về HyFormer-Net:**
> *"Concurrently, HyFormer-Net [Z] introduces a dual-branch CNN-Transformer for joint segmentation and classification, reporting attention IoU of 0.86 for their own model. Our work differs substantially: we benchmark five XAI methods across five faithfulness metrics (including perturbation-based Deletion AUC and annotation-based Dice/IoU/PG/EPG), conduct a three-configuration ablation to isolate the causal role of segmentation supervision, and evaluate cross-dataset generalization of explanation quality — none of which HyFormer-Net addresses."*

**Về Dec 2024 CMPB paper:**
> *"[X] proposed a multi-task framework evaluated on BUSI, BUS-BRA, and BrEAST, demonstrating strong segmentation and classification performance. However, their work does not address the faithfulness of model explanations — no XAI method is evaluated, and segmentation output is treated solely as a diagnostic artifact rather than an explanation of model reasoning."*

**Về Sci. Reports 2025 comparative XAI:**
> *"[Y] benchmarked six XAI methods using model-agnostic faithfulness metrics. Unlike our work, their evaluation does not utilize ground-truth tumor annotations as faithfulness reference, operates on natural images rather than medical ultrasound, and does not investigate whether multi-task training improves explanation quality — the central question of our study."*

**Về arXiv Jan 2026 (GradCAM faithfulness trên lung cancer CT):**
> *"A concurrent study [W] demonstrates that Grad-CAM's interpretive fidelity significantly degrades for Vision Transformer models due to non-local attention behavior, corroborating our hypothesis that post-hoc XAI methods are unreliable on Transformer-based architectures without explicit supervision. While their work focuses on single-task lung cancer classification without segmentation supervision, we extend this finding to a multi-task breast ultrasound setting and provide a systematic benchmark comparing five XAI methods with ground-truth mask-based faithfulness metrics."*

**Về DSDNet (Feb 2026, Sensors):**
> *"DSDNet [V] proposes a decoupled dual-stream architecture in which a frozen, pretrained segmentation branch supplies spatial priors to guide classification. While this design demonstrates that segmentation priors improve diagnostic robustness, it differs from our work in three key respects: (1) the segmentation and classification branches are fully decoupled and trained independently, precluding joint optimization; (2) no XAI method is benchmarked or evaluated against ground-truth annotations; and (3) the system does not investigate whether segmentation supervision — as opposed to segmentation priors alone — is causally responsible for improved explanation faithfulness, which is the central question of our study."*

> **Ghi chú dùng DSDNet:** Đây là paper gần nhất về "segmentation helps classification" nhưng angle hoàn toàn khác. Mình cần mention nó để cho thấy community đang cùng hướng đến segmentation-aided diagnosis — nhưng chưa ai hỏi câu hỏi XAI faithfulness.

---

## 2. CONTRIBUTIONS (theo thứ tự ưu tiên)

### #1 — PRIMARY Empirical Finding (không ai có, không thể bị invalidate)
**"Multi-task training alone is insufficient for faithful XAI — segmentation supervision is the critical ingredient."**

Chứng minh qua 3-configuration ablation:
- **Config A**: Single-task → XAI metrics thấp
- **Config B**: Multi-task, không supervision → XAI ≈ A ← *finding quan trọng*
- **Config C**: Multi-task, có supervision → XAI tăng mạnh

> Key message: **B ≈ A << C**. Architecture không quyết định — supervision mới là.

### #2 — BENCHMARK
**Benchmark đầu tiên so sánh 5 XAI methods với 5 GT-mask-based faithfulness metrics trên breast ultrasound.**

Bảng 5×5 trên BUSI. Khác Sci. Reports 2025: GT-mask-based (không phải model-agnostic metrics).

### #3 — FRAMEWORK
**MT-FaithXAI với Conditional Loss cho normal class** — novel loss design xử lý đúng kỹ thuật khi không có GT mask.

### #4 — GENERALIZATION
**First cross-dataset quantitative XAI faithfulness evaluation: BUSI → BUS-BRA + BUS-UCLM.**

Các paper trước chỉ báo cáo Dice/Accuracy, không có XAI faithfulness trên các dataset này.

---

## 3. DATASETS

### 3.1 Tổng quan

| Dataset | Modality | Classes | Images | GT Mask | Vai trò |
|---|---|---|---|---|---|
| **BUSI** | Ultrasound | benign / malignant / normal | 780 | ✅ | Train + Test chính |
| **BUS-BRA** | Ultrasound | benign / malignant | 1,875 | ✅ | Cross-dataset validation |
| **BUS-UCLM** | Ultrasound | benign / malignant / **normal** | 683 | ✅ | Cross-dataset validation #2 |

> **⚠️ BUS-UCLM class distribution thực tế:** 419 normal (61%) + 174 benign + 90 malignant. XAI faithfulness metrics chỉ có ý nghĩa khi có GT lesion mask. **Protocol đã chốt: chỉ tính XAI metrics trên 264 images có lesion (benign + malignant).** 419 normal images được dùng riêng để đo false-positive rate của decoder (expected: M̂ ≈ 0 → decoder đã học "im lặng"). Ghi rõ trong paper: *"XAI faithfulness evaluated on 264 lesion-containing images; false-positive rate of the segmentation output reported separately for 419 normal cases."*

### 3.2 Data Splitting

```
BUSI (780 images):
  Train: 70% = 546  (stratified theo class)
  Val:   10% = 78
  Test:  20% = 156

BUS-BRA (1,875 images): test only (zero-shot cross-dataset)
  → Tất cả 1,875 images đều có lesion → dùng toàn bộ cho XAI metrics

BUS-UCLM (683 images):  test only (zero-shot cross-dataset)
  → XAI metrics: chỉ 264 images có lesion (benign + malignant)
  → False-positive eval: 419 normal images (riêng)
```

### 3.3 Folder Structure (cấu trúc thực tế sau khi unzip)

```
/workspace/data/
│
├── busi/
│   └── Dataset_BUSI_with_GT/        ← root thực tế sau unzip
│       ├── benign/
│       │   ├── benign (1).png
│       │   ├── benign (1)_mask.png
│       │   ├── benign (100).png
│       │   ├── benign (100)_mask.png
│       │   ├── benign (100)_mask_1.png   ← ⚠️ multiple masks — cần merge
│       │   └── ...
│       ├── malignant/
│       │   ├── malignant (1).png
│       │   ├── malignant (1)_mask.png
│       │   └── ...
│       └── normal/
│           ├── normal (1).png
│           ├── normal (1)_mask.png        ← ⚠️ tồn tại nhưng là blank mask
│           └── ...
│
├── busbra/
│   └── BUSBRA/                      ← root thực tế sau unzip
│       ├── bus_data.csv             ← ⚠️ label nằm ở đây, không có subfolder class
│       ├── 5-fold-cv.csv
│       ├── 10-fold-cv.csv
│       ├── Images/
│       │   ├── bus_0001-l.png       ← l = left breast, r = right breast
│       │   ├── bus_0001-r.png
│       │   └── ...
│       └── Masks/
│           ├── mask_0001-l.png
│           ├── mask_0001-r.png
│           └── ...
│
└── busuclm/
    └── (nested folders)
        ├── BUS-UCLM/
        │   ├── INFO.csv             ← metadata + label
        │   ├── images/              ← ảnh gốc
        │   └── masks/               ← ⚠️ RGB masks: green=benign, red=malignant
        └── bus_uclm_separated/      ← ⚠️ dùng cái này để lấy label
            ├── benign/
            ├── malign/              ← ⚠️ tên folder là "malign" không phải "malignant"
            └── normal/
```

---

**Parsing logic cho từng dataset:**

#### BUSI — 3 vấn đề cần xử lý

```python
import os, glob
import cv2
import numpy as np

BUSI_ROOT = "/workspace/data/busi/Dataset_BUSI_with_GT"

def get_busi_samples():
    """
    Returns list of (image_path, mask_path, label) tuples.
    Xử lý: multiple masks → merge bằng logical OR.
    Normal mask blank → vẫn trả về zeros mask (Conditional Loss xử lý).
    """
    samples = []
    for label in ["benign", "malignant", "normal"]:
        folder = os.path.join(BUSI_ROOT, label)
        # Lấy tất cả ảnh (không phải mask)
        images = sorted([
            f for f in glob.glob(os.path.join(folder, "*.png"))
            if "_mask" not in f
        ])
        for img_path in images:
            stem = img_path.replace(".png", "")
            # Thu thập tất cả mask files cho ảnh này
            mask_files = sorted(glob.glob(f"{stem}_mask*.png"))

            if len(mask_files) == 0:
                # Normal images đôi khi không có mask
                merged_mask = None
            elif len(mask_files) == 1:
                merged_mask = mask_files[0]
            else:
                # Multiple masks → merge (logical OR)
                merged_mask = _merge_masks(mask_files)  # returns np.array

            samples.append((img_path, merged_mask, label))
    return samples

def _merge_masks(mask_paths):
    """Merge nhiều mask thành 1 bằng logical OR."""
    merged = None
    for path in mask_paths:
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        m = (m > 127).astype(np.float32)
        merged = m if merged is None else np.maximum(merged, m)
    return merged  # np.array [H, W], float32, values 0/1
```

#### BUS-BRA — label từ CSV cột `Pathology`, ID cột `ID`

```python
import pandas as pd

BUSBRA_ROOT = "/workspace/data/busbra/BUSBRA"

def get_busbra_samples():
    """
    Returns list of (image_path, mask_path, label) tuples.
    CSV columns confirmed: ID, Case, Histology, Pathology, BIRADS, Device, ...
    Label = cột 'Pathology' (values: 'malignant', 'benign')
    Image ID = cột 'ID' (values: 'bus_0001-l', 'bus_0001-r', 'bus_0006-s', ...)
    Suffix: -l (left), -r (right), -s (single view)
    """
    df = pd.read_csv(os.path.join(BUSBRA_ROOT, "bus_data.csv"))

    samples = []
    for _, row in df.iterrows():
        img_id    = str(row["ID"]).strip()          # e.g. "bus_0001-l"
        raw_label = str(row["Pathology"]).strip().lower()

        if raw_label == "malignant":
            label = "malignant"
        elif raw_label == "benign":
            label = "benign"
        else:
            continue  # skip unexpected values

        img_name  = f"{img_id}.png"                 # bus_0001-l.png
        mask_name = img_name.replace("bus_", "mask_")  # mask_0001-l.png

        img_path  = os.path.join(BUSBRA_ROOT, "Images", img_name)
        mask_path = os.path.join(BUSBRA_ROOT, "Masks", mask_name)

        if os.path.exists(img_path) and os.path.exists(mask_path):
            samples.append((img_path, mask_path, label))

    return samples
```

> **Ghi chú:** BUS-BRA không có class `normal` — chỉ có `benign` và `malignant`. Khi test cross-dataset, dùng model 3-class nhưng bỏ qua normal head (Option A đã chốt). Suffix `-s` (single view) xử lý giống `-l`/`-r`, không cần case riêng.

#### BUS-UCLM — dùng `bus_uclm_separated/` cho label, `masks/` cho GT

```python
import glob, os

# Tìm đường dẫn thực tế (nested folders có spaces trong tên)
def find_busuclm_root(base="/workspace/data/busuclm"):
    for root, dirs, files in os.walk(base):
        if "INFO.csv" in files:
            return root  # trả về thư mục chứa INFO.csv + images/ + masks/
    raise FileNotFoundError("BUS-UCLM root not found")

def find_busuclm_separated(base="/workspace/data/busuclm"):
    for root, dirs, files in os.walk(base):
        if "bus_uclm_separated" in root and any(
            d in dirs for d in ["benign", "malign", "normal"]
        ):
            return root
    raise FileNotFoundError("bus_uclm_separated not found")

def get_busuclm_samples():
    """
    Dùng bus_uclm_separated/ để lấy label.
    Dùng masks/ (RGB) cho GT mask.
    """
    uclm_root = find_busuclm_root()
    sep_root  = find_busuclm_separated()

    mask_dir = os.path.join(uclm_root, "masks")

    samples = []
    # ⚠️ Folder tên là "malign" không phải "malignant"
    label_map = {"benign": "benign", "malign": "malignant", "normal": "normal"}

    for folder_name, label in label_map.items():
        folder = os.path.join(sep_root, folder_name)
        if not os.path.exists(folder):
            continue
        for img_name in sorted(os.listdir(folder)):
            if not img_name.endswith(".png"):
                continue
            img_path  = os.path.join(folder, img_name)
            mask_path = os.path.join(mask_dir, img_name)  # same filename

            if os.path.exists(mask_path):
                samples.append((img_path, mask_path, label))
            elif label == "normal":
                samples.append((img_path, None, label))  # normal có thể không có mask

    return samples

def parse_busuclm_mask(mask_path):
    """RGB mask → binary (1=lesion, 0=background)."""
    if mask_path is None:
        return None
    mask_rgb = cv2.imread(mask_path)
    if mask_rgb is None:
        return None
    mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)
    # Any non-black pixel = lesion region
    binary = np.any(mask_rgb > 30, axis=-1).astype(np.float32)
    return binary
```

> **⚠️ Việc bắt buộc trước khi code dataset class:** In ra `bus_data.csv` header và 3 dòng đầu để xác nhận tên cột label. Tất cả parsing code trên đã có fallback nhưng cần verify 1 lần.

### 3.4 Augmentation

Áp dụng cho training set (BUSI) — **sync augmentation**: cùng transform cho cả ảnh và mask.

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

train_transform = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.RandomRotate90(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                       rotate_limit=15, p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.2,
                               contrast_limit=0.2, p=0.4),
    A.GaussNoise(var_limit=(5.0, 25.0), p=0.2),
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
], additional_targets={"mask": "mask"})

val_test_transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
], additional_targets={"mask": "mask"})
```

> **Không augment mask với brightness/noise** — `additional_targets={"mask": "mask"}` đảm bảo flip/rotate đồng bộ, nhưng color transforms chỉ apply cho ảnh.

### 3.5 Xử lý Normal class — Conditional Loss (Option C)

```python
def conditional_seg_loss(M_hat, M_gt, label, lambda1=0.5, lambda2=0.5):
    bce = F.binary_cross_entropy(M_hat, M_gt)   # M_gt = zeros cho normal
    if label != "normal":
        dice = dice_loss(M_hat, M_gt)
        return lambda1 * dice + lambda2 * bce
    else:
        return lambda2 * bce                     # Không Dice → tránh NaN
```

**Tại sao Option C:**

| Tiêu chí | Option A (bỏ normal) | Option B (zero+Dice) | **Option C ✅** |
|---|---|---|---|
| Tránh NaN (Dice chia 0) | ✅ | ❌ | ✅ |
| Decoder học "im lặng" với normal | ❌ | ✅ | ✅ |
| Tận dụng 266 ảnh normal | ❌ | ✅ | ✅ |

---

## 4. ARCHITECTURE

### 4.1 Tổng quan MT-FaithXAI

```
Input (224×224×3)
    │
┌───▼──────────────────────────────────────┐
│  Swin-T Encoder (ImageNet-22K pretrained) │
│                                           │
│  Stage 1 → F₁: 56×56×96   ─────────────┐ │
│  Stage 2 → F₂: 28×28×192  ───────────┐ │ │
│  Stage 3 → F₃: 14×14×384  ─────────┐ │ │ │
│  Stage 4 → F₄:  7×7×768   (bottleneck) │ │ │
└────────────────┬────────────────────┘─┘─┘ │
                 │         skip connections  │
       ┌─────────┴──────────┐
       │                    │
┌──────▼──────┐    ┌────────▼──────────────────────┐
│ Classification│   │ Segmentation Decoder           │
│    Head       │   │ (skip connections + Attention) │
│               │   │                               │
│ AvgPool →     │   │ F₄→upsample→+F₃→Conv         │
│ Linear(512)→  │   │ →upsample→+F₂→Conv           │
│ BN→ReLU→      │   │ →upsample→+F₁→Conv           │
│ Dropout(0.4)→ │   │ →upsample→Conv1×1→Sigmoid     │
│ Linear(256)→  │   │                               │
│ Softmax(K)    │   │ Output: M̂ ∈ [0,1]^{224×224}   │
└──────┬────────┘   └───────────────┬───────────────┘
       │                            │
      ŷ (probs)          M̂ (localization/XAI map)
```

### 4.2 Decoder chi tiết

```python
decode_channels = [384, 192, 96, 48]
# Block 1:  7×7×768  → upsample → 14×14 + F₃(14×14×384) → Conv → 14×14×384
# Block 2: 14×14×384 → upsample → 28×28 + F₂(28×28×192) → Conv → 28×28×192
# Block 3: 28×28×192 → upsample → 56×56 + F₁(56×56×96)  → Conv → 56×56×96
# Block 4: 56×56×96  → upsample → 112×112                → Conv → 112×112×48
# Final:  112×112×48 → upsample → 224×224 → Conv1×1 → Sigmoid → M̂
```

*Decoder có Attention Gate để tăng focus vào lesion region.*

### 4.3 Loss Function

$$\mathcal{L}_{total} = \mathcal{L}_{cls} + \mathcal{L}_{seg}^{*}$$

$$\mathcal{L}_{seg}^{*} = \begin{cases} \lambda_1 \cdot \mathcal{L}_{dice}(\hat{M}, M_{gt}) + \lambda_2 \cdot \mathcal{L}_{bce}(\hat{M}, M_{gt}) & \text{if benign/malignant} \\ \lambda_2 \cdot \mathcal{L}_{bce}(\hat{M}, \mathbf{0}) & \text{if normal} \end{cases}$$

Default: $\lambda_1 = \lambda_2 = 0.5$ — tune qua ablation.

---

## 5. XAI FRAMEWORK

### 5.1 5 Methods

| # | Method | Category | Thư viện | Ghi chú |
|---|---|---|---|---|
| **1** | **MT-FaithXAI (Ours)** | Faithful by design | — | Seg map trực tiếp |
| 2 | **GradCAM** | CNN gradient | pytorch-grad-cam | Baseline phổ biến nhất |
| 3 | **GradCAM++** | CNN gradient improved | pytorch-grad-cam | 1 dòng switch |
| 4 | **SHAP GradientExplainer** | Game-theory | shap | ⚠️ Không dùng DeepExplainer |
| 5 | **Gradient Attention Rollout** | Transformer-native | timm + pytorch-grad-cam | Swin-T specific |

```python
# ✅ DÙNG — GradientExplainer hoạt động với Transformer:
explainer = shap.GradientExplainer(model, background_tensor)
shap_values = explainer.shap_values(X_batch)

# ❌ KHÔNG DÙNG — DeepExplainer chỉ work với CNN:
# explainer = shap.DeepExplainer(model, background)
```

**Narrative cho paper:**
```
GradCAM            → "CNN baseline — vẫn unfaithful"
GradCAM++          → "CNN improved — vẫn không đủ"
SHAP               → "Game-theory nổi tiếng — vẫn thua khi không có supervision"
Attention Rollout  → "Transformer-native — ngạc nhiên: vẫn kém"
Ours               → Best trên tất cả 5 metrics ← proof supervision matters
```

### 5.2 5 Metrics

| Metric | Formula | Cần GT mask? | Note |
|---|---|---|---|
| **Dice** | $\frac{2\|\hat{M}_{0.5} \cap M_{gt}\|}{\|\hat{M}_{0.5}\| + \|M_{gt}\|}$ | ✅ | Chỉ cho method có seg output |
| **IoU** | $\frac{\|\hat{M}_{0.5} \cap M_{gt}\|}{\|\hat{M}_{0.5} \cup M_{gt}\|}$ | ✅ | Chỉ cho method có seg output |
| **PG** | $\frac{1}{N}\sum_i \mathbb{1}[\arg\max(\hat{M}_i) \in M_{gt,i}]$ | ✅ | Tất cả methods |
| **EPG** | $\frac{1}{N}\sum_i \frac{\sum_{(h,w) \in M_{gt}} \hat{M}_i^{h,w}}{\sum_{h,w} \hat{M}_i^{h,w}}$ | ✅ | Tất cả methods |
| **Deletion AUC** | AUC của accuracy drop khi xóa pixels theo thứ tự importance | ❌ | Perturbation-based |

*Dice/IoU chỉ áp dụng cho MT-FaithXAI (vì output là seg map). PG/EPG/Deletion AUC áp dụng cho tất cả 5 methods.*

---

## 6. EXPERIMENT PLAN

### Phase 0: Setup (Tuần 1)

- [ ] RunPod pod + Network Volume 50 GB mount tại `/workspace`
- [ ] Chạy `setup.sh` (clone repo, install deps, wandb login)
- [ ] **Dataset download từ Google Drive** — xem script `download_datasets.sh` bên dưới (chạy 1 lần duy nhất)
- [ ] `python -c "import torch; print(torch.cuda.get_device_name(0))"` → "NVIDIA RTX 4000 Ada"
- [ ] BF16 test: `torch.zeros(1).to('cuda').to(torch.bfloat16)` không lỗi
- [ ] BUSI loaded: `len(train)=546`, `len(val)=78`; BUS-BRA loaded: 1875; BUS-UCLM: 683
- [ ] Verify `shap.GradientExplainer` hoạt động với Swin-T forward pass
- [ ] Conditional Loss: 1 normal batch → loss không NaN
- [ ] 1 forward pass: `model(torch.randn(2,3,224,224).cuda())` → `(logits, seg_map)` shapes đúng
- [ ] Checkpoint save/load test: save → load → loss match
- [ ] **[ATTENTION ROLLOUT TEST]** — xem mục Phase 0 note bên dưới

---

#### 📥 Dataset Download từ Google Drive (1 lần duy nhất)

**Bước chuẩn bị — làm trên máy local trước khi lên RunPod:**

1. Upload 3 dataset lên Google Drive dưới dạng **file ZIP** (không phải folder):
   ```
   busi.zip       ← toàn bộ BUSI dataset
   busbra.zip     ← toàn bộ BUS-BRA dataset
   busuclm.zip    ← toàn bộ BUS-UCLM dataset
   ```

2. Với mỗi file ZIP, click chuột phải → **"Share"** → **"Anyone with the link"** → Copy link.

3. Link sẽ có dạng:
   ```
   https://drive.google.com/file/d/FILE_ID_HERE/view?usp=sharing
   ```
   Lấy phần `FILE_ID_HERE` — đó là ID cần dùng.

4. Điền 3 ID vào script `download_datasets.sh` bên dưới.

---

**Script `download_datasets.sh` — chạy 1 lần trên RunPod:**

```bash
#!/bin/bash
# download_datasets.sh
# Chạy 1 lần duy nhất. Data lưu trên Network Volume → persist khi pod restart.
# Usage: bash download_datasets.sh

set -e

# ── ĐIỀN FILE ID TỪ GOOGLE DRIVE VÀO ĐÂY ──────────────────────────────────
BUSI_ID="1_4FJ-fBA0OJP30bbOg6TEsfh-AYUTl1q"
BUSBRA_ID="1Wqp6r8z4GnYzmwzOZpmlBYog9H4G2Vob"
BUSUCLM_ID="1wluwUfaOpwaLw2D_3MDR6Vx2ny4oCYJK"
# ───────────────────────────────────────────────────────────────────────────

DATA_DIR="/workspace/data"
mkdir -p "$DATA_DIR"

# Kiểm tra data đã tồn tại chưa (tránh download lại)
if [ -d "$DATA_DIR/busi" ] && [ -d "$DATA_DIR/busbra" ] && [ -d "$DATA_DIR/busuclm" ]; then
    echo "[✓] Datasets already exist at $DATA_DIR — skipping download."
    exit 0
fi

echo "[1/4] Installing gdown..."
pip install -q gdown

echo "[2/4] Downloading BUSI..."
gdown --fuzzy "https://drive.google.com/file/d/${BUSI_ID}/view" \
      -O "$DATA_DIR/busi.zip"

echo "[3/4] Downloading BUS-BRA..."
gdown --fuzzy "https://drive.google.com/file/d/${BUSBRA_ID}/view" \
      -O "$DATA_DIR/busbra.zip"

echo "[4/4] Downloading BUS-UCLM..."
gdown --fuzzy "https://drive.google.com/file/d/${BUSUCLM_ID}/view" \
      -O "$DATA_DIR/busuclm.zip"

echo "[5/4] Unzipping..."
cd "$DATA_DIR"
unzip -q busi.zip    -d busi    && rm busi.zip
unzip -q busbra.zip  -d busbra  && rm busbra.zip
unzip -q busuclm.zip -d busuclm && rm busuclm.zip

echo "[✓] All datasets ready at $DATA_DIR"
ls -lh "$DATA_DIR"
```

**Verify sau khi download:**

```bash
# Kiểm tra cấu trúc thư mục và số lượng ảnh
python - <<'EOF'
import os, glob

datasets = {
    "BUSI":    ("/workspace/data/busi",    ["*.png", "*.jpg"]),
    "BUS-BRA": ("/workspace/data/busbra",  ["*.png", "*.jpg"]),
    "BUS-UCLM":("/workspace/data/busuclm", ["*.png", "*.jpg"]),
}

for name, (path, patterns) in datasets.items():
    if not os.path.exists(path):
        print(f"[✗] {name}: NOT FOUND at {path}")
        continue
    total = sum(len(glob.glob(f"{path}/**/{p}", recursive=True)) for p in patterns)
    print(f"[✓] {name}: {total} images found at {path}")

# Expected:
# BUSI:     ~780 images
# BUS-BRA:  ~1875 images
# BUS-UCLM: ~683 images
EOF
```

**Lưu ý quan trọng:**

| Tình huống | Xử lý |
|---|---|
| File ZIP > 100 MB → Google hiện virus warning | `gdown --fuzzy` xử lý tự động |
| File ZIP > 2 GB → gdown timeout | Dùng `rclone` thay thế (xem note dưới) |
| Pod restart | Data vẫn còn vì lưu trên Network Volume `/workspace` |
| Pod bị xoá | Data mất — phải chạy lại `download_datasets.sh` |

**Fallback nếu gdown fail với file lớn (rclone):**

```bash
# Cài rclone
curl https://rclone.org/install.sh | sudo bash

# Config Google Drive một lần (theo wizard)
rclone config
# → chọn "Google Drive", đặt tên remote là "gdrive"
# → sau đó copy file bằng:

rclone copy gdrive:"mt-faithxai/busi.zip"    /workspace/data/
rclone copy gdrive:"mt-faithxai/busbra.zip"  /workspace/data/
rclone copy gdrive:"mt-faithxai/busuclm.zip" /workspace/data/
```

#### ⚠️ Phase 0 Note: Test Attention Rollout với Swin-T (blocking decision)

Attention Rollout gốc (Abnar & Zuidema 2020) thiết kế cho ViT thuần, không phải Swin-T (shifted window attention). Cần verify trước khi commit vào plan.

**Test procedure — 3 bước, mỗi bước ~10 phút:**

**Bước 1: Thử `pytorch-grad-cam` built-in (nhanh nhất)**

```python
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import timm, torch

model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=3)
model.eval().cuda()

# Swin-T target layer cho GradCAM — last stage norm
target_layers = [model.layers[-1].blocks[-1].norm1]

cam = GradCAM(model=model, target_layers=target_layers)
input_tensor = torch.randn(1, 3, 224, 224).cuda()
targets = [ClassifierOutputTarget(0)]

grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
# ✅ Pass nếu: grayscale_cam.shape == (1, 224, 224), không NaN, không all-zero
print(grayscale_cam.shape, grayscale_cam.min(), grayscale_cam.max())
```

**Bước 2: Implement Gradient Attention Rollout thủ công (GMAR-style)**

```python
import torch, timm
import numpy as np

def gradient_attention_rollout_swin(model, input_tensor, target_class):
    """
    Gradient-weighted Attention Rollout cho Swin-T.
    Với mỗi stage, lấy attention weights × gradient, rollout qua 4 stages.
    """
    model.eval()
    attention_maps = []
    gradients = []

    def attn_hook(module, input, output):
        # output = (attn_output, attn_weights) hoặc chỉ attn_output tuỳ version
        # Swin-T WindowAttention trả về attn_weights nếu có output_attn=True
        if isinstance(output, tuple):
            attention_maps.append(output[1].detach())  # [B, heads, N, N]

    def grad_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    # Register hooks trên tất cả WindowAttention blocks
    hooks = []
    for layer in model.layers:
        for block in layer.blocks:
            h1 = block.attn.register_forward_hook(attn_hook)
            h2 = block.attn.register_backward_hook(grad_hook)
            hooks.extend([h1, h2])

    # Forward + backward
    input_tensor.requires_grad_(True)
    output = model(input_tensor)
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0, target_class] = 1
    output.backward(gradient=one_hot)

    for h in hooks:
        h.remove()

    # Nếu không có attn_weights (timm mặc định không output): fallback
    if len(attention_maps) == 0:
        print("[WARNING] No attention maps captured — Swin-T version không support output_attn")
        return None

    # Rollout qua các attention maps
    rollout = torch.eye(attention_maps[0].shape[-1]).cuda()
    for attn in attention_maps:
        attn_avg = attn.mean(dim=1)        # average over heads: [B, N, N]
        attn_avg = attn_avg + torch.eye(attn_avg.shape[-1]).cuda()
        attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
        rollout = torch.matmul(rollout, attn_avg[0])

    # Resize to 224×224
    h = w = int(rollout.shape[-1] ** 0.5)
    heatmap = rollout[0].reshape(h, w).cpu().numpy()
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap

model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=3)
model.cuda()
x = torch.randn(1, 3, 224, 224).cuda()
result = gradient_attention_rollout_swin(model, x, target_class=0)

# ✅ Pass nếu: result không None, shape (h, w), giá trị trong [0,1]
# ❌ Fail nếu: result is None → xem bước 3
```

**Bước 3: Nếu Bước 2 fail → kiểm tra `output_attn` flag**

```python
# timm Swin-T có thể cần patch để output attention weights
# Thử với attention_mode argument hoặc monkey-patch
import timm
model = timm.create_model(
    'swin_tiny_patch4_window7_224',
    pretrained=True,
    num_classes=3,
    # Một số version timm hỗ trợ:
    # attn_drop_rate=0.0  (không phải output flag nhưng verify model init)
)
# Nếu WindowAttention không expose weights → implement custom wrapper
# HOẶC chuyển sang XGradCAM làm Transformer-native method thay thế
```

**Tiêu chí PASS/FAIL và quyết định:**

| Kết quả Bước 1+2 | Quyết định |
|---|---|
| Cả hai PASS, heatmap có spatial structure rõ | Giữ Attention Rollout trong plan ✅ |
| Bước 1 PASS, Bước 2 fail (no attn weights) | Thay Attention Rollout bằng **XGradCAM** (có trong pytorch-grad-cam, Transformer-compatible) ⚠️ |
| Cả hai FAIL | Thay bằng **EigenGradCAM** hoặc **LayerCAM** từ pytorch-grad-cam ⚠️ |

> **Nếu phải thay thế:** Cập nhật narrative trong paper — "CNN-native (GradCAM, GradCAM++) vs Transformer-optimized (XGradCAM) vs Game-theory (SHAP) vs Ours". Vẫn đủ 4 categories, vẫn compelling.

---

### Phase 1: Baselines (Tuần 2)

| Exp | Model | Loss | Target |
|---|---|---|---|
| EXP-1.1 | DenseNet121 single-task | $L_{cls}$ | ~89.87% acc (reproduce) |
| EXP-1.2 | EfficientNet-B4 single-task | $L_{cls}$ | >90% acc |
| EXP-1.3 | **Swin-T single-task** | $L_{cls}$ | >91% acc ← **save as Config A** |

> EXP-1.3 = **Config A** của ablation. Lưu checkpoint ngay.

---

### Phase 2: Multi-task Training (Tuần 3–4)

**2A: Config B — Insurance Experiment (CHẠY ĐẦU TIÊN)**

| Exp | Config | Loss | Mục đích |
|---|---|---|---|
| **EXP-2.CONFIG-B** | Multi-task, decoder có nhưng λ=0 | $L_{cls}$ only | "Architecture alone ≠ faithful" |

> Decoder tồn tại nhưng không được train. Expected: XAI(B) ≈ XAI(A) → key finding.

**2B: Lambda tuning → tìm Config C tốt nhất**

| Exp | λ₁ (Dice) | λ₂ (BCE) | Metric |
|---|---|---|---|
| EXP-2.1 | 0.3 | 0.3 | Acc + Dice + IoU |
| **EXP-2.2** | **0.5** | **0.5** | Acc + Dice + IoU ← Default |
| EXP-2.3 | 0.7 | 0.3 | Acc + Dice + IoU |
| EXP-2.4 | 0.3 | 0.7 | Acc + Dice + IoU |

Best config từ 2B → **Config C**. Save checkpoint.

---

### Phase 3+4A: XAI Eval + Config A/B/C Ablation (Tuần 5–6, chạy song song)

**3A: BUSI test set — 5 methods × 5 metrics**

| Method | Dice | IoU | PG | EPG | Deletion AUC |
|---|---|---|---|---|---|
| MT-FaithXAI (Ours) | ✅ | ✅ | ✅ | ✅ | ✅ |
| GradCAM | — | — | ✅ | ✅ | ✅ |
| GradCAM++ | — | — | ✅ | ✅ | ✅ |
| SHAP GradientExplainer | — | — | ✅ | ✅ | ✅ |
| Attention Rollout | — | — | ✅ | ✅ | ✅ |

**3B: BUS-BRA subsample (200 ảnh) — Repeat 5 methods**

**4A: Full Config A/B/C comparison (section nổi bật nhất của paper)**

| Config | Acc | Dice | PG | EPG | Del. AUC |
|---|---|---|---|---|---|
| A: Single-task | ~90% | N/A | ~42% | ~36% | Low |
| B: MT, no supervision | ~91% | ~28%* | ~43% | ~37% | Low |
| **C: MT, WITH supervision** | **~92%** | **~68%** | **~75%** | **~70%** | **High** |

*B ≈ A → empirical proof that **supervision, not architecture, is the key ingredient***

---

### Phase 4B: Component Ablation (Tuần 7, Full Track only)

| Exp | Config | Mục đích |
|---|---|---|
| EXP-4.1 | w/o skip connections | Impact lên Dice/IoU |
| EXP-4.2 | w/o class weight | Impact lên Accuracy |
| EXP-4.3 | Dice only (λ₂=0) | BCE có cần không |
| EXP-4.4 | Normal dùng Option A | Validate Conditional Loss |
| **EXP-4.5** | **Full MT-FaithXAI** | **Best config** |

---

### Phase 5: Cross-dataset Generalization (Tuần 8)

| Exp | Train | Test | Metrics |
|---|---|---|---|
| EXP-5.1 | BUSI | BUS-BRA (1,875) | Acc, Dice, IoU, PG, EPG, Del. AUC |
| EXP-5.2 | BUSI | BUS-UCLM (683) | Acc, Dice, IoU, PG, EPG, Del. AUC |

**Mục tiêu:** Dice drop < 10% so với BUSI test → framework generalizes.

---

### Phase 6: SOTA Comparison (Tuần 9, Full Track)

| Method | Acc | Dice/IoU | XAI Eval? |
|---|---|---|---|
| DNBCD (DenseNet121, reproduce) | 89.87% | N/A | ❌ |
| Multi-task seg+cls (CMPB Dec 2024) | ~82% F1 | 81.95% DSC | ❌ |
| HAU-Net (2023) | 88.73% | 83.11% | ❌ |
| Swin-Net (2024, seg only) | N/A | 85.59% IoU | ❌ |
| HyFormer-Net (preprint) | 93.2% | 76.1% | ⚠️ IoU self-only |
| **MT-FaithXAI (Ours)** | **≥91%** | **≥65%** | **✅ 5 metrics, 5 methods** |

---

## 7. HARDWARE & HYPERPARAMETERS

### RunPod Setup

```
Pod type:   On-Demand (không dùng Spot — checkpoint mất khi interrupt)
GPU:        1× RTX 4000 Ada (20 GB)
Container:  runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04
Volume:     Network Volume 50 GB → /workspace (persist khi stop/restart)
```

### Hyperparameters (RTX 4000 Ada Optimized)

| Param | Value | Ghi chú |
|---|---|---|
| Image size | 224×224 | Pretrained weights |
| Batch size | **32** | 20 GB VRAM cho phép |
| Precision | **bf16** | Ada native |
| Optimizer | AdamW | weight_decay=1e-4 |
| **LR encoder** | **1e-5** | Differential LR — bảo toàn pretrained |
| **LR heads** | **1e-4** | Decoder + cls head học nhanh hơn |
| Scheduler | CosineAnnealingLR | T_max=50, eta_min=1e-6 |
| Max epochs | 50 | Early stopping patience=10 |
| Num workers | 4 | RunPod |
| **Seed** | **42** | 1 seed cho tất cả runs |
| Lambda1 (Dice) | 0.5 | Tune trong ablation |
| Lambda2 (BCE) | 0.5 | Tune trong ablation |

**Differential LR — lý do chọn thay freeze schedule:**

Encoder Swin-T đã pretrained trên ImageNet-22K. Dùng lr nhỏ hơn 10× cho encoder giữ nguyên features tốt mà không cần quản lý freeze/unfreeze schedule. Đây là standard practice 2024–2025.

```python
optimizer = AdamW([
    {"params": model.encoder.parameters(), "lr": 1e-5},
    {"params": model.decoder.parameters(), "lr": 1e-4},
    {"params": model.cls_head.parameters(), "lr": 1e-4},
], weight_decay=1e-4)
```

### BF16 Implementation

```python
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    logits, seg_map = model(images)
    loss = criterion(logits, seg_map, labels, masks)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### Ước tính thời gian & chi phí

```
BUSI: 546 train, batch=32 → ~17 batches/epoch
1 epoch ≈ 7 giây | 50 epochs ≈ 6 phút/run | seed=42 only

Toàn bộ (1 seed cho tất cả):
  Phase 0 (setup):    ~30 phút
  Phase 1 (baselines, 3 models × 1 seed): ~18 phút
  Phase 2 (Config B + 4 lambda runs × 1 seed): ~30 phút
  Phase 3+4A (XAI eval + ablation): ~1 giờ
  Phase 4B (component ablation, 5 runs): ~30 phút
  Phase 5 (cross-dataset): ~30 phút
  ───────────────────────────────────
  TỔNG: ~3–4 giờ GPU time → ~$2–3

Chi phí thực tế (debug + training):
  Training: ~4h × $0.57 = ~$2.28
  Debug/setup: ~10h × $0.57 = ~$5.70
  Storage (1 tháng): ~$1.00
  TỔNG: ~$9–12
```

---

## 8. CHECKPOINT STRATEGY

### Cấu trúc thư mục

```
/workspace/
├── checkpoints/
│   ├── config_a/
│   │   ├── seed42_best.pth
│   │   └── seed42_last.pth
│   ├── config_b/
│   │   ├── seed42_best.pth
│   │   └── seed42_last.pth
│   ├── config_c_0.3_0.3/
│   ├── config_c_0.5_0.5/    ← likely best Config C
│   ├── config_c_0.7_0.3/
│   ├── config_c_0.3_0.7/
│   └── best_overall.pth     ← symlink → best Config C checkpoint
├── results/
│   ├── busi_xai_metrics.csv
│   ├── busbra_xai_metrics.csv
│   └── busuclm_xai_metrics.csv
└── logs/
```

### CheckpointManager

```python
class CheckpointManager:
    def save(self, state, val_loss, tag=""):
        # Luôn lưu last để resume
        torch.save(state, f"{self.save_dir}/{tag}last.pth")
        # Lưu best nếu là val_loss tốt nhất
        if not self.history or val_loss < min(v for v, _ in self.history):
            torch.save(state, f"{self.save_dir}/{tag}best.pth")

def load_checkpoint(path, model, optimizer=None, scheduler=None):
    checkpoint = torch.load(path, map_location='cuda')
    model.load_state_dict(checkpoint['model_state_dict'])
    # ... load optimizer, scheduler states
    return checkpoint.get('epoch', 0)
```

### Resume training

```bash
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 \
                --resume /workspace/checkpoints/config_c_0.5_0.5/seed42_last.pth
```

### Cloud backup

```bash
# WandB Artifacts (free 100 GB)
wandb artifact put --name "config_c_seed42_best" --type "model" \
                   /workspace/checkpoints/config_c_0.5_0.5/seed42_best.pth

# HuggingFace Hub (unlimited free cho model weights)
# Khuyến nghị cho final best models
```

---

## 9. CODE STRUCTURE

```
mt-faithxai/                    ← GitHub repo
├── setup.sh                    ← First-time pod setup (không bao gồm data download)
├── download_datasets.sh        ← Download từ Google Drive, chạy 1 lần duy nhất
├── restart.sh                  ← Mỗi lần restart pod
├── requirements.txt
├── run_all.sh                  ← Master script
│
├── data/
│   ├── busi_dataset.py
│   ├── busbra_dataset.py
│   └── busuclm_dataset.py
│
├── models/
│   ├── swin_encoder.py
│   ├── seg_decoder.py          ← Với Attention Gate
│   └── mt_faithxai.py
│
├── losses/
│   └── conditional_loss.py
│
├── xai/
│   ├── gradcam_methods.py      ← GradCAM, GradCAM++, Attention Rollout
│   ├── shap_gradient.py        ← GradientExplainer wrapper
│   ├── deletion_auc.py         ← Perturbation-based metric
│   └── metrics.py              ← Dice, IoU, PG, EPG + Otsu threshold
│
├── utils/
│   ├── checkpoint.py
│   ├── seed.py                 ← set_seed(42) — 1 seed duy nhất
│   ├── make_split.py           ← generate busi_split_seed42.json, chạy 1 lần
│   └── cloud_backup.py
│
├── configs/
│   ├── config_a.yaml           ← Single-task
│   ├── config_b.yaml           ← MT no supervision
│   ├── config_c_0.3_0.3.yaml
│   ├── config_c_0.5_0.5.yaml   ← Default best
│   ├── config_c_0.7_0.3.yaml
│   └── config_c_0.3_0.7.yaml
│
├── train.py                    ← --config --seed --resume --phase
├── evaluate_xai.py             ← Chạy 5 methods, xuất CSV
└── ablation.py
```

### Config mẫu (config_c_0.5_0.5.yaml)

```yaml
model:
  backbone: "swin_tiny_patch4_window7_224"
  pretrained: true
  num_classes: 3
  decoder_channels: [384, 192, 96, 48]
  use_attention_gate: true

training:
  seed: 42
  epochs: 50
  batch_size: 32
  precision: "bf16"
  optimizer: "adamw"
  lr_encoder: 1e-5          # differential LR — encoder
  lr_heads: 1e-4            # differential LR — decoder + cls_head
  weight_decay: 1e-4
  scheduler: "cosine"
  t_max: 50
  eta_min: 1e-6
  early_stopping_patience: 10

loss:
  lambda1: 0.5
  lambda2: 0.5
  normal_dice: false        # Conditional Loss Option C

data:
  image_size: 224
  num_workers: 4
  pin_memory: true
  # Paths phản ánh cấu trúc thực tế sau unzip
  busi_root:   "/workspace/data/busi/Dataset_BUSI_with_GT"
  busbra_root: "/workspace/data/busbra/BUSBRA"
  busuclm_base: "/workspace/data/busuclm"   # auto-discover nested path
  split_file:  "/workspace/data/busi_split_seed42.json"

checkpoint:
  save_dir: "/workspace/checkpoints/config_c_0.5_0.5"

wandb:
  project: "mt-faithxai"
  name: "config_c_lambda0.5_0.5_seed42"
```

> **`split_file`:** File JSON lưu danh sách filename cho train/val/test (generated bằng `python utils/make_split.py --seed 42`). Commit vào repo để split giống nhau giữa mọi experiment — không bao giờ random split lại khi train.

---

## 10. HAI CON ĐƯỜNG SUBMIT

### Fast Track — 10 tuần (ưu tiên)

```
Tuần 1:   Phase 0 (setup)
Tuần 2:   Phase 1 (baselines)
Tuần 3–4: Phase 2 (Config B + C)
Tuần 5–6: Phase 3 + 4A (XAI eval + A/B/C ablation — song song)
Tuần 7:   Phase 5 (cross-dataset)
Tuần 8–10: Paper writing
→ Submit: ~cuối tháng 6/2026
```

Bỏ qua: Phase 4B (component ablation chi tiết), Phase 6 (SOTA table đầy đủ).

### Full Track — 14 tuần

Chạy đầy đủ Phase 0–6 + writing 5 tuần. Bảng đầy đủ, ablation sâu hơn.

---

## 11. PAPER STRUCTURE

```
Title: "Faithful or Deceptive? Benchmarking XAI Faithfulness for Breast
        Ultrasound via Segmentation-Supervised Multi-Task Learning"

Abstract:
  - Hook: "High accuracy ≠ faithful explanations — XAI washing"
  - Gap: No systematic quantitative XAI faithfulness benchmark for breast US
  - Method: MT-FaithXAI + benchmark 5 methods × 5 metrics
  - Key finding: "Config B ≈ Config A; Config C >> Config B
                  → Supervision, not architecture, is the critical factor"
  - Results: Ours best cross-metric, cross-dataset validated

1. Introduction
2. Related Work
   2.1 Multi-task seg+cls for breast US
   2.2 XAI methods in medical imaging
   2.3 Quantitative XAI faithfulness evaluation
   2.4 Gap analysis table
3. Methodology
   3.1 Problem formulation
   3.2 MT-FaithXAI architecture
   3.3 Conditional Loss (Option C)
   3.4 XAI benchmark: 5 methods, 5 metrics
4. Experiments
   4.1 Datasets + splitting
   4.2 Implementation details
   4.3 Config A/B/C ablation ← SECTION NỔI BẬT NHẤT
   4.4 XAI faithfulness benchmark (bảng 5×5)
   4.5 Classification + segmentation vs SOTA
   4.6 Component ablation (Full Track)
   4.7 Cross-dataset: BUSI → BUS-BRA + BUS-UCLM
   4.8 Qualitative visualization (4–6 ảnh)
5. Discussion
6. Conclusion
```

> **Framing quan trọng:** Section 4.3 (A/B/C ablation) xuất hiện TRƯỚC 4.4 (benchmark). Reviewer hiểu *tại sao* benchmark matter trước khi thấy bảng số.

---

## 12. RISK REGISTER

| ID | Rủi ro | Xác suất | Impact | Mitigation |
|---|---|---|---|---|
| R1 | HyFormer-Net được accept journal trước | Trung bình | Trung bình | Fast Track; differentiate rõ (sentence đã có); Contribution #1 độc lập hoàn toàn |
| R2 | Claim "first cross-dataset" bị reject | Cao | Cao | ✅ ĐÃ SỬA: chỉ claim "first XAI cross-dataset faithfulness" |
| R3 | SHAP GradientExplainer quá chậm với Swin-T | Trung bình | Trung bình | Giảm background samples về 50, test samples về 100; báo cáo runtime như phụ metric |
| R4 | Deletion AUC implementation phức tạp | Thấp | Thấp | Implement thủ công từ Rong et al. 2022 Alg.1 nếu library không work |
| R5 | Kết quả thực nghiệm không match expected | Thấp | Cao | Debug Conditional Loss trước; visual check 20 ảnh đầu; fallback: "Ours là duy nhất có Dice/IoU với GT" vẫn valid |

---

## 13. JOURNAL STRATEGY

| Journal | IF (2024) | Review time | Scope | Priority |
|---|---|---|---|---|
| **BSPC** | ~5.1 | **6–8 tuần** | Medical signal, ultrasound, XAI ✅ | **#1** |
| **CIBM** | ~7.7 | 8–10 tuần | Broad, XAI + multi-task ✅ | **#2** |
| **ESWA** | ~7.5 | 12–16 tuần | AI applications ✅ | **#3** |

---

## 14. GIT WORKFLOW

```bash
# Local → push → pull trên RunPod
git add models/ losses/ configs/
git commit -m "feat: add attention gate, update conditional loss"
git push origin main

# RunPod
cd /workspace/mt-faithxai && git pull origin main
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42

# Commit results
git add results/
git commit -m "results: config_c seed=42 BUSI XAI metrics"
git push origin main
```

`.gitignore`:
```
*.pth
*.pt
/workspace/checkpoints/
wandb/
```

---

## 15. REQUIREMENTS

```txt
torch==2.2.1
torchvision==0.17.1
timm==1.0.3
albumentations==1.4.3
Pillow==10.2.0
opencv-python==4.9.0.80
grad-cam==1.5.0
shap==0.45.0
torchmetrics==1.3.2
scikit-image==0.22.0
scikit-learn==1.4.1
wandb==0.16.4
huggingface_hub==0.21.4
pyyaml==6.0.1
tqdm==4.66.2
numpy==1.26.4
pandas==2.2.1
matplotlib==3.8.3
seaborn==0.13.2
gdown==5.2.0
```

---

## 16. TIMELINE TỔNG HỢP

| Phase | Compute | Thực tế (code+debug) | Milestone |
|---|---|---|---|
| 0: Setup | ~30 phút | **3–4 ngày** | Repo ready, datasets loaded, Attention Rollout test done |
| 1: Baselines | ~18 phút | **2–3 ngày** | Config A checkpoint (seed=42) |
| 2: Config B + C | ~30 phút | **5–7 ngày** | Config B, C checkpoints (seed=42) |
| 3+4A: XAI + A/B/C | ~1 giờ | **3–4 ngày** | Main table + key finding |
| 4B: Component ablation | ~30 phút | **2–3 ngày** | Ablation table (Full only) |
| 5: Cross-dataset | ~30 phút | **1–2 ngày** | BUS-BRA + UCLM results |
| 6: SOTA comparison | 0 compute | **1 ngày** | Final comparison (Full only) |
| Writing + revision | — | **3 tuần (Fast) / 5 tuần (Full)** | Draft → submission |
| **Tổng GPU** | **~3–4 giờ** | — | **~$9–12 tổng** |
| **Submit Fast** | — | **~Tuần 10** | **BSPC** |
| **Submit Full** | — | **~Tuần 14–15** | **BSPC/CIBM** |

---

*Unified Plan v1.5 — FINAL — 2026-03-24.*  
*Literature scan ×2 confirmed: gap intact, no blocking competitor. Dataset structures verified. All implementation gaps resolved.*  
*Infrastructure: RunPod 1× RTX 4000 Ada (20 GB). Seed=42. Differential LR. Google Drive datasets.*  
*→ Bước tiếp theo: implement `utils/make_split.py`*
