# Tembok Ratapan Reborn — DateraQuest 2.0 Fine-Grained Plant Classification

<p align="center"><img src="assets/pipeline-overview.gif" alt="DateraQuest 2.0 Scratch MIM-HOG SSL, Grassmann Subspace, and Adaptive Grayscale Gating Pipeline" width="100%"></p>

**Top 5 Finalist — DateraQuest 2.0 Machine Learning Competition**  
Team **Tembok Ratapan Reborn**, Faculty of Computer Science, Universitas Brawijaya: **Aditya Akbar**, **Muhammad Faris El Hakim**, and **Dionisius Seraf Saputra**.

---

## Achievement & Overview

**Team Tembok Ratapan Reborn placed Top 5 Finalist in DateraQuest 2.0** for fine-grained plant species classification across **30 classes** (`3,014` labeled training images, `2,010` unlabeled test images) evaluated by **Macro F1-Score**.

Built under a strict **`pretrained=False`** constraint (all backbones and experts trained from random initialization with zero external ImageNet weights), the solution pairs exploratory domain-shift diagnostics with targeted representation learning:

1. **Own-Fold MIM-HOG Self-Supervised Pretraining**: Mask-aware `ResNet34d` (`320×320`) reconstructs 9-bin Histogram of Oriented Gradients (HOG) descriptors under `50%` online content masking, lowering held-out masked reconstruction MSE by ~`7×` (`0.2060 → 0.0293`, `0.858` cosine similarity).
2. **4D Grassmann Class Representation (GCR) + Paired Dual-View JS Consistency**: Models intra-class botanical organ diversity (flowers, thorny stems, bark, foliage, canopies) using `4D` orthonormal class subspaces $U_c$ (`z_c = 25 \|U_c^\top \tilde{h}\|_2`) trained jointly on clean and online-corrupted `448×448` pairs.
3. **Deterministic Pixel-Level Grayscale Specialist Gate (`g(x) ≤ 2/255`)**: Routes pure RGB images (`100% P_RGB`) while activating a `50/50` blend (`0.5 P_RGB + 0.5 P_Gray`) with a dedicated from-scratch `SE-ResNeXt26d` grayscale expert (`320×320`) exclusively when true grayscale inputs are detected (`+2.29 pp` Macro-F1 on the grayscale gate subset; **`0.82076`** combined pre-RBF frozen OOF Macro-F1).
4. **Offline Uncertainty-Gated Gaussian RBF Post-Processing**: Combines the 3-fold SSL ensemble with three prior RGB candidate predictions across `200` visual and uncertainty features for final unlabeled test export (`2,010` valid rows).

This repository contains the complete reproducible report notebook, publication-grade diagnostic figures, and setup documentation. Raw competition images, model checkpoints, and private credentials are **not** included. See [Reproducibility](REPRODUCIBILITY.md) and [Honest Limitations](#honest-limitations) before interpreting the reported metrics.

---

## Problem & Severe Test Domain Shift

Exploratory Data Analysis (EDA) across the official `3,014` training images (support `47–169` per class, median `608×1024 px`) and `2,010` test images revealed two coupled failure modes:

- **Intra-Class Organ Diversity**: A single species label (e.g., *Apocynacaea* or *Ceiba pentandra*) spans close-up blossoms, thorny trunks, bark textures, and full tree canopies—making single-prototype color matching brittle.
- **Severe Input Quality & Domain Shift**: Despite identical median pixel dimensions (`608×1024 px`), the official test split undergoes aggressive degradation relative to clean training photos:

| Domain | Images | Median File Size | Median JPEG Quality | True Grayscale (`g(x) ≤ 2/255`) | Substantial Dark/Occluded Area | Median Saturation | Adversarial AUC vs. Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Clean Train** | 3,014 | 226.55 KiB | 92.0 | 0.03% (1) | 0.0% (0) | 0.365 | **1.00000** |
| **Frozen Test-Like (`v1`)** | 3,014 | ~43 KiB | 21.0 | 9.42% (284) | 12.9% (389) | 0.287 | **0.96046** |
| **Official Test** | 2,010 | 29.18 KiB (`7.8× ↓`) | 21.0 | **10.55% (212)** | 23.6% (475) | 0.391 | — |

<p align="center"><img src="assets/domain-shift-roc.png" alt="Adversarial validation ROC/AUC across Clean Train, JPEG-only, and Frozen Test-Like vs Official Test" width="88%"></p>

Because Clean Train vs. Test achieves an adversarial validation AUC of `1.00000` (and JPEG-only still yields `0.98895`), we constructed a deterministic **Frozen Test-Like (`v1`)** OOF benchmark (`AUC = 0.96046` vs. test) capturing `Q=21` JPEG compression, `~9.4%` true grayscale conversion, hue/saturation shifts, blur, and local dark occlusions—while explicitly acknowledging residual color/detail differences (`0.96046`) rather than treating `frozen_v1` as an exact copy of test.

---

## Methodology

### 1. Strict `pretrained=False` & Own-Fold OOF Isolation

All encoders and specialist branches are initialized **from random weights** (`pretrained=False`) across a fixed 3-fold stratified split (`StratifiedKFold(3, shuffle=True, random_state=42)`, seed `42 + k`). For each fold `k ∈ {0, 1, 2}`:
- Only the `2,009–2,010` fit images of fold `k` enter MIM-HOG pretraining (unlabeled, fit-only normalization) and supervised training.
- Zero holdout images (`1,004–1,005`) or official test images (`2,010`) enter MIM-HOG or supervised optimization (`0 / 0` leakage audit verified).

### 2. Own-Fold MIM-HOG Self-Supervised Pretraining

Inspired by **SparK** (masking-aware sparse CNN computation + hierarchical multiscale decoder) and **FastMIM** (9-bin HOG structural targets), each fold pretrains a `ResNet34d` encoder for `100` epochs at `320×320` resolution:
- **Online Content Masking (`50%`)**: Masks valid content patches ($v_u$) online so black letterbox padding is excluded from the loss.
- **9-Bin HOG Target**: Predicts local gradient orientation histograms rather than raw RGB pixels, forcing the scratch encoder to learn leaf venation, petal contours, and bark geometry invariant to color loss or hue distortion.
- **Encoder Transfer Only**: After pretraining, the multiscale decoder is discarded and only the `ResNet34d` encoder weights initialize the downstream supervised classifier on the identical fit split.

### 3. 4D Grassmann Class Representation (GCR) & Paired Dual-View JS Consistency

To represent multi-modal plant organs within a single species, the `448×448` RGB classifier replaces a single linear prototype vector $w_c$ with a **4-dimensional orthonormal basis** $U_c \in \mathbb{R}^{D \times 4}$ ($U_c^\top U_c = I$) per class:

$$z_c = 25 \cdot \lVert U_c^\top \tilde{h} \rVert_2, \qquad \tilde{h} = \frac{h}{\lVert h \rVert_2}$$

Each training image generates two geometrically aligned views at `448×448`: **View A** (clean) and **View B** (online JPEG, color/hue/gray, blur, and local occlusion degradations), trained jointly with label-smoothed cross-entropy ($\epsilon = 0.1$) and ramped Jensen–Shannon divergence consistency:

$$\mathcal{L}_{\text{sup}} = 0.5\,\mathrm{CE}_{0.1}(z_{\text{aug}}, y) + 0.5\,\mathrm{CE}_{0.1}(z_{\text{clean}}, y) + \lambda(t)\,\mathrm{JS}(p_{\text{aug}}, p_{\text{clean}})$$

### 4. Deterministic Pixel-Level Grayscale Specialist Gate (`g(x) ≤ 2/255`)

EDA sensitivity checks established a sharp separation between true grayscale test photos (`211 → 212 → 213` images across thresholds `1/255 → 2/255 → 4/255`) and color images. We train an independent **Grayscale Specialist** (`SE-ResNeXt26d`, `pretrained=False`, `320×320`, 3 replicated grayscale channels, up to `120` epochs) on the identical 3-fold assignment and apply a deterministic pixel-channel spread gate at inference:

$$g(x) = \frac{1}{HW} \sum_{i,j} \frac{\max_c x_{i,j,c} - \min_c x_{i,j,c}}{255}$$

- If $g(x) \le 2/255$ (`0.007843`): activate **50/50 Blend** (`0.5 P_RGB + 0.5 P_Gray`).
- Otherwise: use **RGB Branch Only** (`1.0 P_RGB`, avoiding `238` regressions vs. `103` fixes observed when forcing the gray expert globally across all `2,730` RGB holdout images).

### 5. Offline Uncertainty-Gated Gaussian RBF Post-Processing

For final test inference (`2,010` images), the 3-fold SSL+Gate probabilities $P_{\text{SSL}}$ are blended with the mean of three documented prior RGB candidate runs ($P_{\text{base}} = 0.5 P_{\text{SSL}} + 0.5\,\text{Mean}(P_{\text{prev}, 1..3})$), embedded into a **200-dimensional** feature vector (`107` visual features + `30` log-probs + `30` probs + `30` 6-model disagreements + `3` uncertainty metrics), and fused with a `2,010`-center Gaussian RBF model ($K(x,z) = \exp(-\gamma \lVert x - z \rVert_2^2)$) whose coefficients were ridge-fitted offline on reference pseudo-labels:

$$g = \operatorname{clip}(0.15 + 0.35 H + 0.25 U + 0.10 D + 0.10 G + 0.05 L,\; 0.15,\; 1.0), \qquad \ell_c = \log P_{\text{base}, c} + g \log P_{\text{RBF}, c}$$

A confidence-gated margin refinement (`m = 0.05 + 0.20g`) shifts `621` of `2,010` (`30.90%`) test predictions relative to the pre-RBF ensemble.

---

## Controlled OOF Results (Pre-RBF)

All validation scores below are **pooled 3-fold OOF Macro-F1** evaluated **before** RBF post-processing under matched `ResNet34d + GCR` backbones, splits, and supervised learning rate (`0.001`), with `95%` paired bootstrap confidence intervals (`500` class-stratified resamples over fixed checkpoints):

| Model / Variant | Clean Holdout | Frozen Test-Like (`v1`) | Grayscale Probe | Hue-Shift Probe | JPEG-Only | Occlusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gray Expert Only` (`SE-ResNeXt26d`) | 0.77807 | 0.77358 | 0.77827 | 0.76700 | 0.77678 | 0.77807 |
| `No-SSL (Matched Random Init)` | **0.82055** | 0.80096 | 0.78392 | 0.76817 | **0.81922** | 0.81344 |
| `MIM-HOG (Ours, RGB Branch)` | 0.81745 | 0.81847 | 0.81054 | **0.80431** | 0.81687 | **0.81421** |
| **$\Delta$ `MIM-HOG` minus `No-SSL` [95% CI]** | `-0.31 pp` `[-1.51, +0.72]` | **`+1.75 pp`** `[+0.60, +2.95]` | **`+2.66 pp`** `[+1.55, +3.83]` | **`+3.61 pp`** `[+2.41, +4.66]` | `-0.24 pp` | `+0.08 pp` |
| `MIM-HOG + Gray Gate (50/50 Blend)` | 0.81745 | **0.82076** | **0.81754** | — | — | — |

### Grayscale Gate Subset Breakdown (`g(x) ≤ 2/255` on Frozen Holdout)

| Evaluation Population | Images | RGB Only (`MIM-HOG`) | `50/50 Blend` Gate | Delta | Net Decision Changes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Grayscale Gate Active** | 284 | 0.78052 | **0.80343** | **`+2.29 pp`** | **11 fixes vs. 4 regressions** |
| Outside Gate (Pure RGB) | 2,730 | 0.82116 | 0.82116 | `+0.00 pp` | 0 changes (unchanged) |
| **All Frozen Holdout (Pre-RBF)** | 3,014 | 0.81847 | **0.82076** | `+0.23 pp` `[-0.04, +0.52]` | **+7 net fixes** |

---

## Supporting Diagnostic Figures

### 1. MIM-HOG Structural Reconstruction (Fold 0)
<p align="center"><img src="assets/mim-hog-reconstruction.png" alt="Trained MIM-HOG decoder reconstruction vs random initialization on fit and unseen holdout examples" width="90%"></p>

The trained `ResNet34d` MIM decoder lowers masked 9-bin HOG MSE by `~7×` vs. random initialization (`0.2060 → 0.0293` on holdout examples; `0.858` cosine similarity), confirming structural edge and texture learning under `50%` patch masking.

### 2. Controlled SSL Ablation & 95% Paired Bootstrap Intervals
<p align="center"><img src="assets/ssl-ablation-bootstrap.png" alt="Controlled No-SSL vs MIM-HOG ablation and 95% paired bootstrap intervals" width="92%"></p>

MIM-HOG improves robustness across every color/quality-degraded probe (`+1.75 pp` frozen test-like, `+2.66 pp` grayscale, `+3.61 pp` hue shift) with a small, non-significant `-0.31 pp` trade-off on clean holdout images (`95%` CI crosses zero).

### 3. Grayscale Discovery & Adaptive Pixel Gate Routing
<p align="center"><img src="assets/grayscale-gate-routing.png" alt="Official test grayscale discovery and expert routing comparison" width="92%"></p>

Selective `50/50` blending inside the `g(x) ≤ 2/255` gate (`0.82076` frozen, `0.81754` gray probe) outperforms `Gray Only` (`0.77358`), `Hard Route` (`0.81932` frozen / `0.77827` gray probe), and `RGB Only` (`0.81847`).

### 4. Error Analysis & Pre-RBF Grad-CAM Audit
<p align="center"><img src="assets/gradcam-audit.png" alt="Pre-RBF Grad-CAM localization audit on correct and organ-confusion holdout cases" width="90%"></p>

Cross-checking clean vs. frozen predictions on identical holdout IDs shows **`506 / 559` (`90.5%`)** of frozen errors were already misclassified on clean images (led by *Apocynacaea* at `37.21%` error and *Ceiba pentandra* at `31.03%` error). Across `24` audited pre-RBF Grad-CAM cases (`9` correct, `15` errors, `0` OOF reproduction mismatches), hotspots remain plant-centered even on errors—pinpointing fine-grained organ confusion rather than background shortcuts.

---

## Honest Limitations

1. **Strict Separation of OOF Validation vs. Offline RBF Test Post-Processing**: The `0.82076` Macro-F1 score is measured **before** Gaussian RBF post-processing on labeled 3-fold OOF holdout data (`frozen_v1`). The RBF parameters (`2,010` radial centers and coefficients) were ridge-fitted offline on reference pseudo-labels rather than official test ground truth, and the margin rule shifts `621 / 2,010` (`30.90%`) test decisions. Without labeled test ground truth, post-RBF test accuracy cannot be independently measured and is strictly excluded from OOF Macro-F1 claims.
2. **GCR Head Not Isolated from Linear Head**: Both the `No-SSL` control and `MIM-HOG` runs use the `4D` Grassmann subspace head; a standalone controlled ablation of `GCR` vs. a standard linear head (and organ-specific supervision) remains future work.
3. **Single Base Seed & Development Holdout Selection**: Experiments use one base seed sequence (`42 + k`), ID-level stratified splits (without near-duplicate scene grouping), and holdout-based early stopping/checkpoint selection; paired bootstrap intervals condition on fixed checkpoints and do not capture full retraining variance.
4. **Compute & Runtime Envelope**: Training was executed on an `NVIDIA A100-SXM4-80GB` (`PyTorch 2.14.1+cu130`); exact bitwise reproducibility across different GPU architectures or CUDA builds is not guaranteed.

---

## Repository Contents

| Path | Description |
| --- | --- |
| [notebook/DateraQuest2_TembokRatapanReborn.ipynb](notebook/DateraQuest2_TembokRatapanReborn.ipynb) | Complete technical report (Indonesian), EDA domain-shift audit, own-fold `MIM-HOG` + `GCR` + `SE-ResNeXt26d` training code, error/Grad-CAM audit, and RBF inference export. |
| [assets/pipeline-overview.gif](assets/pipeline-overview.gif) | Animated 5-stage end-to-end architecture walkthrough using extracted plant, HOG, grayscale, and Grad-CAM visuals. |
| [assets/](assets/) | High-resolution diagnostic figures (`domain-shift-roc.png`, `mim-hog-reconstruction.png`, `ssl-ablation-bootstrap.png`, `grayscale-gate-routing.png`, `gradcam-audit.png`). |
| [datasets/](datasets/) | Local-only directory for the official dataset (`train/`, `test/`, `train.csv`, `sample_submission.csv`); raw data and checkpoints are excluded by `.gitignore`. |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Input directory contract, pinned dependencies, and execution guide. |
| [requirements.txt](requirements.txt) | Python dependencies matching the recorded CUDA `13.0` training environment. |
