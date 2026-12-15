# Reproducibility

## What Is and Is Not Included

This repository contains the complete technical report notebook (`notebook/DateraQuest2_TembokRatapanReborn.ipynb`) with its rendered report figures and embedded post-processing artifacts (`PREVIOUS_SUBMISSIONS` and `RBF_PARAMETERS` JSON structures required for deterministic test inference), plus high-resolution static/animated showcase assets under `assets/`.

Official competition images (`train/`, `test/`), `train.csv`, `sample_submission.csv`, and trained model checkpoints (`.pt` / `.pth` / `.ckpt`) are **not** included. Place authorized dataset files locally under `datasets/` (ignored by Git except `datasets/.gitkeep`).

Because every backbone (`ResNet34d` MIM/supervised and `SE-ResNeXt26d` grayscale expert) is instantiated with **`pretrained=False`**, running the notebook requires **zero external pretrained weights, Hugging Face tokens, or internet weight downloads**.

---

## Required Local Input Layout

Place the official DateraQuest 2.0 dataset files under `datasets/dateraquest-2-0/` (or point `DATERA_DATA_ROOT` to your local dataset directory):

```text
datasets/dateraquest-2-0/
├── train/                  # 3,014 labeled training images
├── test/                   # 2,010 unlabeled test images
├── train.csv               # 3,014 rows, 30 unique labels
└── sample_submission.csv   # 2,010 unique test IDs
```

The notebook validates at startup that `len(train) == 3014`, `train.id.is_unique`, `train.label.nunique() == 30`, `len(template) == 2010`, and `template.id.is_unique`. Do not commit raw dataset files, `.zip` archives, or credentials to Git.

---

## Environment

The recorded training run used **Python 3.12** on Linux with an **NVIDIA A100-SXM4-80GB** (`CUDA 13.0`) and **PyTorch `2.14.1+cu130`**. `requirements.txt` pins the exact versions observed in the notebook runtime log:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Note:** Adjust `--extra-index-url` in `requirements.txt` if your local CUDA driver targets a different PyTorch wheel index (e.g., `cu124` or `cu126`). A CUDA-capable GPU is strongly recommended; running 3 folds × (`100` MIM epochs + up to `220` RGB epochs + up to `120` grayscale epochs) on CPU is not practical.

---

## Running the Notebook

1. Point `DATERA_DATA_ROOT` to your local dataset folder and launch JupyterLab:

```sh
export DATERA_DATA_ROOT="$(pwd)/datasets/dateraquest-2-0"
jupyter lab notebook/DateraQuest2_TembokRatapanReborn.ipynb
```

2. Key runtime toggles inside the notebook:
   - `INSTALL_DEPENDENCIES` (Cell 3): Set to `False` if you already installed `requirements.txt` in your active virtual environment.
   - `RUN_ABLATION` (Cell 7): Defaults to `False`, which runs the full main 3-fold `MIM-HOG` + `ResNet34d/GCR` + `SE-ResNeXt26d` pipeline and exports `submission_ssl_radial_postprocess.csv` while displaying the documented ablation history (`ABLATION_HISTORY`). Set `RUN_ABLATION = True` only if you want to retrain the matched `No-SSL` and variant controls from scratch.
3. Generated outputs are written under `./ssl_mim_rbf_full_output/` (including `submission_ssl_radial_postprocess.csv`, `final_confidences.npy`, `learned_radial_corrector.joblib`, and `result.json`), which are ignored by `.gitignore`.

---

## Interpreting Metrics & Scope

- **Pre-RBF OOF Macro-F1 (`0.82076`)**: Computed strictly over the `3,014` labeled training IDs held out across the 3 stratified folds (`seed = 42 + k`) on the deterministic `frozen_v1` test-like benchmark (`0 / 0` holdout leakage into MIM or supervised fit).
- **Offline RBF Post-Processing**: `PREVIOUS_SUBMISSIONS` and `RBF_PARAMETERS` are stored inline for deterministic test score fusion (`2,010` rows). Because the RBF coefficients were ridge-fitted offline on reference pseudo-labels and test ground truth is unavailable, post-RBF shifts (`621 / 2,010` test predictions) are **not** evaluated as Macro-F1 gains and must remain separated from the `0.82076` OOF validation claim.
- **Cross-Hardware Determinism**: Stratified folds, frozen corruptions, and training seeds (`42 + k`) are fixed, though exact floating-point agreement across different GPU architectures, cuDNN versions, or PyTorch builds is not guaranteed.
