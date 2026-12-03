# abCAN-DRUGS: Antibody Mutation Affinity Analysis

![abCAN Architecture](data/architecture.png)

**abCAN-DRUGS** is a computational biology platform built on the **abCAN** (*Attention Network for Predicting Mutant Antibody Affinity*) geometric deep learning architecture.

It provides an end-to-end pipeline for predicting mutation-induced binding affinity changes ($\Delta\Delta G$, in kcal/mol) in antibody–antigen complexes using wild-type 3D backbone coordinates, featuring batched inference, MC-Dropout uncertainty estimation, interface Alanine scanning, sequence developability liability screening, and an interactive 3D molecular workbench.

---

## Key Capabilities

1. **Guided Structure & Chain Selection**: Pick from 340+ bundled antibody–antigen complexes (`data/pdbs/`) or upload/drop custom `.pdb` files, then assign chains visually (`Ab` | `Ag` | `Off`) without typing chain codes.
2. **Four Assay Workflows**:
   - **Single Site**: Saturation scan of all 19 standard amino acid substitutions at a selected antibody residue.
   - **Combinatorial**: Multi-site Cartesian evaluation of top-$k$ substitutions per hotspot.
   - **Global Interface Screen**: Automated 5.0 Å interface detection and batched scanning across the entire paratope with live progress tracking.
   - **Interface Alanine Scan**: Mutates every interface antibody residue to Alanine to rank energetic binding hotspots.
3. **MC-Dropout Uncertainty & Developability Checks**: Optional 5× stochastic dropout passes ($\Delta\Delta G \pm \sigma$) paired with sequence liability checks (unpaired Cys, `N-X-S/T` glycosylation, `NG/NS/NT` deamidation, `DG/DS` isomerization, and $\Delta q$ charge shift).
4. **Interactive 3D Workbench**: Hardware-accelerated 3Dmol.js viewport with Cartoon / Sticks / Surface modes, Antibody vs. Antigen chain coloring, 5.0 Å interface footprint overlay, clickable partner contact chips, session run history, and CSV export.

---

## Architecture Overview

- **Model (`scripts/model.py`)**: Three-stage progressive encoder (`coord_mpn` PSE, `seq_mpn` RPSE, `rnn` + dual global/interface attention CRPSE) with interface-preserving coarse-graining and an antisymmetric $\Delta\Delta G$ readout (`mlp([h_wt, h_mut]) - mlp([h_mut, h_wt])`).
- **Pretrained Checkpoint (`ckpt/pre-trained_model.pt`)**: 2,588,641 parameters (`esm=None`, `W_s` 21-AA embedding, `hidden_size=128`, `depth=4`, `k_neighbors=9`, `L_max=450`).
- **Backend (`server.py`)**: FastAPI REST service with structure/chain inspection, threadpool-offloaded batched inference, background screening job tracking, and benchmark reporting.
- **Frontend (`frontend/`)**: React 19 + Vite 8 + 3Dmol.js workbench styled after Apple Human Interface Guidelines.

---

## Installation & Running

### Prerequisites
- Python 3.10+
- Node.js 18+

### 1. Backend Setup
```bash
pip install -r requirements.txt
python server.py
```
*Backend runs on `http://127.0.0.1:8000` by default. Deployment & security env vars:*
- `ABCAN_HOST` (default `127.0.0.1`), `ABCAN_PORT` (default `8000`)
- `ABCAN_CKPT` (default `ckpt/pre-trained_model.pt`)
- `ABCAN_ALLOWED_ORIGINS` (comma-separated CORS origins; defaults to localhost `5173`/`4173`)
- `ABCAN_MAX_UPLOAD_MB` (default `20`), `ABCAN_CACHE_MAX_STRUCTURES` (default `32`)
- `ABCAN_UPLOAD_DIR` (default `uploads`), `ABCAN_DATA_DIR` (default `data`)

*(Uploads enforce strict `.pdb` filename sanitization, streaming size limits, UTF-8/text & `ATOM`/`HETATM` validation, and atomic temporary-file parsing.)*

### 2. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
*Dashboard runs on `http://localhost:5173`.*

On Windows, you can also launch both with `start_abCAN.bat`.

---

## API Reference

- `GET /health` — Service health, compute device, and model load status.
- `GET /model-info` — Active checkpoint configuration and training provenance.
- `GET /benchmarks` — Saved M305 evaluation metrics and parity plot points.
- `GET /structures` — Lists uploaded and bundled `.pdb` complexes with dataset chain presets.
- `GET /structures/{filename}/inspect` — Extracts chains, residue counts, interface sites, and antibody residue lists.
- `POST /upload` & `GET /pdb/{filename}` — Uploads/serves sanitized `.pdb` files in `uploads/`.
- `POST /optimize/single` — Evaluates all 19 substitutions at a target position (`mc_samples`, `include_developability`).
- `POST /optimize/multi` — Evaluates combinatorial mutations across multiple sites.
- `POST /optimize/screen` — Synchronous global 5.0 Å interface screen (top 100 candidates).
- `POST /optimize/screen/start` & `GET /optimize/screen/status/{job_id}` — Asynchronous interface screen with per-residue progress polling.
- `POST /optimize/alanine-scan` — Ranks binding hotspots across the 5.0 Å interface.
- `POST /explain` — Returns antigen distance, interface status, sequence neighborhood, partner contacts ($\le 5.0$ Å), and developability liabilities.

---

## CLI Usage, Training & Testing

### Single Prediction
```bash
python predict.py ./data/2B2X.pdb HL_A VH50T,EH64K,FH99W,QL28S,YL52N
```

### Optimization & Alanine Scan
```bash
python optimize.py ./data/pdbs/1a22.pdb A_B --single A:25 --mc_samples 5
python optimize.py ./data/pdbs/1a22.pdb A_B --alanine
```

### Benchmark Evaluation & MC-Dropout Calibration
```bash
python scripts/evaluate_pretrained.py --csv data/splits/test.csv --mc_samples 5 --output results/test_predictions.csv
```
Outputs predictions (`results/test_predictions.csv`), skipped-row diagnostics (`results/test_predictions_skipped.csv`), and summary + calibration metrics (`results/test_predictions_metrics.json`).

### Reproducible Training / Fine-Tuning
```bash
python scripts/train.py --train_csv data/splits/train.csv --val_csv data/splits/val.csv --test_csv data/splits/test.csv --seed 42 --save_path ckpt/custom_model.pt
```
Saves deterministic checkpoints (config, seed, optimizer/scheduler states, epoch history), training curves (`*_history.csv`), reproducible run manifest (`*_run.json`), and final held-out test metrics (`*_test_predictions.csv`).

### Automated Test Suite
```bash
python -m unittest discover -s tests -v
```
