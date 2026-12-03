# abCAN-DRUGS: Structure-Based Antibody Affinity & Mutation Engineering Workbench

[![CI](https://github.com/AnirudhRao-24/abCAN-DRUGS-/actions/workflows/ci.yml/badge.svg)](https://github.com/AnirudhRao-24/abCAN-DRUGS-/actions/workflows/ci.yml)

![abCAN Architecture](data/architecture.png)

**abCAN-DRUGS** is an end-to-end geometric deep learning platform and interactive 3D molecular workbench for predicting how amino-acid mutations change antibody–antigen binding affinity ($\Delta\Delta G$, in kcal/mol) — **requiring only the wild-type complex structure (`.pdb`) and target mutations**, without needing mutant crystal structures.

Built on the **abCAN** (*Attention Network for Predicting Mutant Antibody Affinity*, Gong et al., *Briefings in Bioinformatics* 2025) architecture and upgraded with mathematically exact antisymmetry, strict mutation validation, VRAM-efficient GPU training, calibrated uncertainty estimation, developability screening, and a modern React + 3Dmol.js interface.

---

## Why Use abCAN-DRUGS?

- **No mutant structures needed:** Predicts $\Delta\Delta G$ directly from wild-type backbone geometry (`N`, `CA`, `C`, `O`) and sequence substitutions.
- **Mathematically antisymmetric readout:** Enforces $\Delta\Delta G(\text{WT} \to \text{Mut}) = -\Delta\Delta G(\text{Mut} \to \text{WT})$ and $\Delta\Delta G(\text{WT} \to \text{WT}) = 0.0$ strictly by construction in [scripts/model.py](scripts/model.py).
- **Four interactive optimization workflows (plus 3D click-to-select):**
  1. **Single-Site Saturation:** Screen all 19 standard amino-acid substitutions at any residue (or click any antibody residue directly on the 3D structure).
  2. **Combinatorial Multi-Site Search:** Evaluate Cartesian combinations of top-$k$ substitutions across 2–4 selected sites.
  3. **Global Interface Screen:** Automatically detects 5.0 Å paratope–epitope interface residues, scans the full binding interface with live progress polling, and visualizes results in an interactive **Residue × 20-AA ΔΔG Heatmap**.
  4. **Interface Alanine Scan:** Ranks energetic binding hotspots across the antibody interface with an interactive **Hotspot Bar Chart**.
- **Reliable confidence, safety checks & structural exports:** 5-pass MC-Dropout uncertainty ($\Delta\Delta G \pm \sigma$) paired with sequence & steric developability checks (unpaired `Cys`, `N-X-S/T` glycosylation, `NG`/`NS`/`NT` deamidation, `DG`/`DS` isomerization, $\Delta q$ net charge shifts, and side-chain volume clash/cavity heuristics `ΔVol`) in [scripts/developability.py](scripts/developability.py), plus one-click **CSV**, engineered **FASTA**, and **PyMOL (`.pml`)** exports.
- **Strict PDB-to-mutation verification:** Explicitly catches missing chains or residue mismatches (`MutationMismatchError` in [scripts/process_input.py](scripts/process_input.py)) rather than silently skipping or corrupting predictions, and supports long chains up to `L_max = 800`.

---

## Understanding Predictions ($\Delta\Delta G$)

In binding thermodynamics ($\Delta\Delta G = \Delta G_{\text{mutant}} - \Delta G_{\text{wild-type}}$):
- **$\Delta\Delta G < 0$ kcal/mol:** Stronger binding (affinity-enhancing mutation).
- **$\Delta\Delta G > 0$ kcal/mol:** Weaker binding (destabilizing / hotspot loss).
- **$\Delta\Delta G = 0$ kcal/mol:** Neutral / wild-type.

---

## Model Performance & Benchmarks

The repository ships a **single** consolidated checkpoint ([ckpt/pre-trained_model.pt](ckpt/pre-trained_model.pt), `17.2 MB`, `2.59M` parameters, `L_max = 800`), fine-tuned on an **RTX 3050 Laptop GPU (4 GB VRAM)** across `4,872` cleaned complexes curated from **SKEMPI 2.0** and **AB-Bind** (`scripts/prepare_datasets.py`) with zero PDB-level overlap across splits.

| Evaluation Set | Coverage | Correlation (`PCC`) | Rank (`Spearman`) | `RMSE` (kcal/mol) | `MAE` (kcal/mol) | Metrics File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **M305 Antibody Benchmark** | `226 / 308` | **0.8527** | **0.8998** | **1.2930** | **0.7296** | [m305_predictions_metrics.json](results/m305_predictions_metrics.json) |
| **Zero-Overlap Antibody Holdout** | `230 / 258` | **0.8514** | **0.7473** | **0.8014** | **0.5318** | [ab_test_predictions_metrics.json](results/ab_test_predictions_metrics.json) |
| **Zero-Overlap General Proteins** | `851 / 879` | **0.3690** | **0.3333** | **1.8254** | **1.0543** | [test_predictions_metrics.json](results/test_predictions_metrics.json) |

### Key Takeaways & Scope
- Compared to the original repository checkpoint on `M305`, fine-tuning reduced `RMSE` by **38%** (`2.0822 → 1.2930`), reduced `MAE` by **39%** (`1.2029 → 0.7296`), increased `PCC` (`0.7727 → 0.8527`), and raised $R^2$ (`0.0555 → 0.6373`).
- **Calibrated MC-Dropout Uncertainty (`uncertainty_scale = 22.2229` on `val.csv`):** On `M305`, uncertainty tracks error (`r = 0.3573`, low-uncertainty MAE `0.3372` vs. high-uncertainty MAE `1.0373`), with calibrated 1σ coverage reaching **79%–94%** across evaluation splits (`94%` on M305 & antibody holdout, `79%` on general proteins).
- **Intended domain:** Built specifically for **antibody–antigen** interactions (`~85–90%` correlation). Unseen general non-antibody protein complexes (`SKEMPI 2.0`) have much higher structural diversity and experimental noise (`~0.37` PCC, matching the non-homologous cross-family behavior reported in Table 2 of the abCAN paper).

---

## Quick Start

### Prerequisites
- **Python 3.10+** (3.11 recommended)
- **Node.js 18+** & `npm`
- **Optional GPU:** NVIDIA CUDA GPU (runs comfortably on a 4 GB RTX 3050 for both inference and training)

### 1. Install Dependencies

**Backend (Python):**
```bash
pip install -r requirements.txt
```
> **GPU Note (Windows / CUDA):** If `pip` installs a CPU-only PyTorch wheel, install the CUDA build matching your driver (e.g., `pip install torch==2.1.2+cu118 --index-url https://download.pytorch.org/whl/cu118`). Note `requirements.txt` pins `numpy<2.0.0` and `scipy<1.14.0` for compatibility.

**Frontend (React 19 + Vite 8 + 3Dmol.js):**
```bash
cd frontend
npm install
cd ..
```

### 2. Run the Full Application

**Windows One-Click Launcher:**
```cmd
start_abCAN.bat
```
This opens the FastAPI backend (`http://127.0.0.1:8000`), starts the Vite dashboard (`http://localhost:5173`), and launches your browser.

**Manual Launch (two terminals for hot-reload dev):**
```bash
# Terminal 1 — Backend API
python server.py

# Terminal 2 — Frontend UI
cd frontend
npm run dev
```

**Single-Command Production Launch (after `npm run build`) or Docker:**
```bash
# Serves both FastAPI API and built UI from http://127.0.0.1:8000
cd frontend && npm run build && cd ..
python server.py

# Or run via Docker
docker build -t abcan-drugs .
docker run -p 8000:8000 abcan-drugs
```

<details>
<summary>Backend Deployment & Security Environment Variables</summary>

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ABCAN_HOST` | `127.0.0.1` | FastAPI bind address |
| `ABCAN_PORT` | `8000` | FastAPI listen port |
| `ABCAN_CKPT` | `ckpt/pre-trained_model.pt` | Checkpoint path loaded on startup |
| `ABCAN_ALLOWED_ORIGINS` | `http://localhost:5173,...` | Comma-separated CORS origins |
| `ABCAN_MAX_UPLOAD_MB` | `20` | Max `.pdb` upload size (MB) |
| `ABCAN_CACHE_MAX_STRUCTURES` | `32` | Max parsed complexes kept in RAM |
| `ABCAN_UPLOAD_DIR` | `uploads` | Runtime staged/uploaded PDB folder |
| `ABCAN_DATA_DIR` | `data` | Bundled dataset directory |

*(All uploads enforce strict filename sanitization, UTF-8/text validation, and `ATOM`/`HETATM` verification.)*

</details>

---

## CLI Usage (Prediction & Optimization)

### Single or Multi-Site $\Delta\Delta G$ Prediction (`predict.py`)
Format mutations as `<WildType><Chain><ResNum><Mutant>` (e.g., `VH50T`) or comma-separated for simultaneous mutations:
```bash
python predict.py ./data/2B2X.pdb HL_A VH50T,EH64K,FH99W,QL28S,YL52N
```

### Saturation Scan, Combinatorial Search & Alanine Scan (`optimize.py`)
```bash
# 1. Single-site saturation scan with 5x MC-Dropout uncertainty
python optimize.py ./data/pdbs/1a22.pdb A_B --single A:25 --mc_samples 5

# 2. Multi-site combinatorial optimization (top 3 per site)
python optimize.py ./data/2B2X.pdb HL_A --multi H:50 L:28 --top_k 3 --mc_samples 5

# 3. Full 5.0 A interface Alanine hotspot scan
python optimize.py ./data/pdbs/1a22.pdb A_B --alanine --mc_samples 5
```

---

## Training, Fine-Tuning & Evaluation

### 1. Build Cleaned Zero-Leakage Splits (`scripts/prepare_datasets.py`)
Combines `data/external/skempi2/skempi_v2.csv`, `data/external/ab_bind/AB-Bind_experimental_data.csv`, and local/RCSB PDB structures, removes unmappable rows, and writes zero-PDB-overlap splits into `data/cleaned_splits/` and `data/cleaned_pdbs/`:
```bash
python -u scripts/prepare_datasets.py
```

### 2. Fine-Tune From Existing Checkpoint (`scripts/train.py`)
Uses dynamic coarse-grained padding and VRAM token-budget mini-batching (`~1.4 GiB` peak VRAM on an RTX 3050) with `AdamW`, `CosineAnnealingLR`, `SmoothL1 + PCC` loss, and early stopping:
```bash
python -u scripts/train.py \
  --train_csv data/cleaned_splits/train.csv \
  --val_csv data/cleaned_splits/val.csv \
  --test_csv data/cleaned_splits/test.csv \
  --pdb_dir data/cleaned_pdbs \
  --resume ckpt/pre-trained_model.pt \
  --save_path ckpt/custom_model.pt \
  --epochs 12 --batch_size 8 --grad_accum 2 \
  --lr 1.5e-4 --pcc_weight 0.15 --antibody_weight 2.0 \
  --patience 5 --L_max 800 --seed 42
```

### 3. Resume Interrupted Training or Train From Scratch
```bash
# Build splits (optionally group chains >= 80% identity into same split)
python -u scripts/prepare_datasets.py --seq_identity 0.80

# Resume a paused checkpoint with optimizer & scheduler states restored
python -u scripts/train.py --resume ckpt/custom_model.pt --resume_optimizer --save_path ckpt/custom_model.pt --epochs 8

# Train with offline cached ESM-2 embeddings inside 4 GB VRAM
python -u scripts/cache_esm.py --out_dir data/esm_cache
python -u scripts/train.py --esm_cache_dir data/esm_cache --save_path ckpt/esm_model.pt --epochs 15 --batch_size 8 --grad_accum 2 --L_max 800

# Train 100% from random initialization (omit --resume)
python -u scripts/train.py --save_path ckpt/scratch_model.pt --epochs 20 --batch_size 8 --grad_accum 2 --lr 3e-4 --L_max 800 --seed 42
```
Training automatically calibrates `uncertainty_scale` on `val.csv`, and saves `*_history.csv`, `*_run.json`, and held-out test metrics (`*_test_predictions.csv`).

### 4. Evaluate Any Checkpoint (`scripts/evaluate_pretrained.py`)
```bash
# General zero-overlap test split
python -u scripts/evaluate_pretrained.py --csv data/cleaned_splits/test.csv --pdb_dir data/cleaned_pdbs --ckpt ckpt/pre-trained_model.pt --output results/test_predictions.csv --metrics_out results/test_predictions_metrics.json --mc_samples 5

# M305 antibody benchmark
python -u scripts/evaluate_pretrained.py --csv data/M305.csv --pdb_dir data/pdbs --ckpt ckpt/pre-trained_model.pt --output results/m305_predictions.csv --metrics_out results/m305_predictions_metrics.json --mc_samples 5
```

---

## Testing & Code Verification

Run the automated backend/API/science unit tests and frontend linter + production build:

```bash
# Backend & model property tests (14 test cases: parsing, steric/dev checks, antisymmetry, API endpoints)
python -m unittest discover -s tests -v

# Frontend lint & production bundle
cd frontend
npm run lint
npm run build
```

---

## Project Layout

```text
abCAN-DRUGS/
├── ckpt/
│   └── pre-trained_model.pt        # Single active checkpoint (2.59M params, L_max=800)
├── data/
│   ├── M305.csv                    # Antibody benchmark dataset
│   ├── pdbs/ & splits/             # Bundled 344 complexes and original splits
│   ├── cleaned_pdbs/               # Validated 349 training/eval PDBs
│   ├── cleaned_splits/             # Zero-leakage train/val/test/antibody_test CSVs
│   └── external/                   # SKEMPI 2.0 CSV & AB-Bind CSV + PDBs
├── frontend/
│   ├── index.html                  # App shell & favicon
│   └── src/                        # React 19 UI (App.jsx, main.jsx, index.css)
├── results/                        # Saved benchmark metrics, predictions & retrain logs
├── scripts/
│   ├── model.py                    # Progressive Encoding + antisymmetric Decoder (supports cached ESM-2)
│   ├── process_input.py            # PDB parser, 5A interface extraction & mutation checks
│   ├── developability.py           # Sequence liability & charge shift checks
│   ├── prepare_datasets.py         # Dataset cleaning, 80% seq clustering & zero-leakage splitting
│   ├── cache_esm.py                # Offline ESM-2 residue embedding extractor
│   ├── train.py                    # VRAM-budgeted training, fine-tuning & uncertainty calibration
│   └── evaluate_pretrained.py      # Batched evaluation & MC-dropout calibration
├── .github/workflows/ci.yml        # Automated GitHub Actions CI (lint, build, unittest)
├── Dockerfile                      # Multi-stage production container image
├── tests/test_abcan.py             # Automated unit & FastAPI integration suite (14 tests)
├── predict.py                      # Single/multi-mutation CLI predictor
├── optimize.py                     # Saturation, combinatorial & Alanine scan CLI
├── server.py                       # FastAPI REST backend (+ static UI serving when built)
├── requirements.txt                # Python dependencies
└── start_abCAN.bat                 # Windows one-click server + UI launcher
```

---

## API Overview

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /health` | Service status, active compute device (`cuda`/`cpu`), and loaded model state |
| `GET /model-info` | Active checkpoint hyperparameters and training provenance |
| `GET /benchmarks` | Saved `m305`, `antibody_test`, and `test` split metrics, calibration, and scatter points |
| `GET /structures` & `GET /structures/{filename}/inspect` | Available `.pdb` complexes, chain extraction, and 5.0 Å interface sites |
| `POST /upload`, `POST /fetch-pdb`, & `GET /pdb/{filename}` | Validated `.pdb` upload, one-click RCSB ID download, and structure retrieval |
| `POST /optimize/single` | 19-variant saturation mutagenesis at a position (`mc_samples`, `include_developability`) |
| `POST /optimize/multi` | Multi-site combinatorial variant scoring |
| `POST /optimize/screen` & `/screen/start` & `/screen/status/{job_id}` | Synchronous and async full-interface mutation screening (+ heatmap `matrix_results`) |
| `POST /optimize/alanine-scan` | 5.0 Å interface Alanine hotspot ranking |
| `POST /explain` | Antigen distance, partner contacts ($\le 5.0$ Å), and developability flags |

---

## Citation & License

This platform builds upon the **abCAN** architecture and methodology. If you use it in research, please cite the original authors:

> Gong C., Weng N., Liu H., Qian Z., Shen Y., Liu H., Ming W. *abCAN: a practical and novel attention network for predicting mutant antibody affinity.* **Briefings in Bioinformatics**, 2025, 26(5), bbaf464. [https://doi.org/10.1093/bib/bbaf464](https://doi.org/10.1093/bib/bbaf464)

The abCAN paper is published under the Creative Commons Attribution Non-Commercial License (**CC BY-NC 4.0**). Use external datasets (**SKEMPI 2.0**, **AB-Bind**) in accordance with their respective academic citations and licenses.
