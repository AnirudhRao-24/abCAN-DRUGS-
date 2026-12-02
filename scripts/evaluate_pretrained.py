import argparse
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:
    pearsonr = None
    spearmanr = None

# Ensure the parent directory is in the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.model import Decoder
from scripts.process_input import MutationMismatchError, Proteins, completize, get_chains_dict


def resolve_pdb_path(pdb_dir: str, pdb_id: str) -> str | None:
    """Find a PDB file in pdb_dir matching pdb_id case-insensitively."""
    direct = os.path.join(pdb_dir, f"{pdb_id}.pdb")
    if os.path.exists(direct):
        return direct
    target_lower = f"{pdb_id.lower()}.pdb"
    for entry in os.listdir(pdb_dir):
        if entry.lower() == target_lower:
            return os.path.join(pdb_dir, entry)
    return None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression and correlation metrics using NumPy/Pandas (and SciPy if compatible)."""
    if pearsonr is not None and spearmanr is not None:
        pcc, _ = pearsonr(y_true, y_pred)
        spearman, _ = spearmanr(y_true, y_pred)
    else:
        pcc = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else float('nan')
        rx = pd.Series(y_true).rank().to_numpy()
        ry = pd.Series(y_pred).rank().to_numpy()
        spearman = float(np.corrcoef(rx, ry)[0, 1]) if len(y_true) > 1 else float('nan')
    diff = y_true - y_pred
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float('nan')
    return {
        'pcc': float(pcc),
        'spearman': float(spearman),
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate pretrained abCAN model on a benchmark CSV split.")
    parser.add_argument('--csv', default='data/splits/test.csv', help="Path to evaluation CSV file")
    parser.add_argument('--pdb_dir', default='data/pdbs', help="Directory containing PDB files")
    parser.add_argument('--ckpt', default='ckpt/pre-trained_model.pt', help="Path to model checkpoint")
    parser.add_argument('--output', default='results/m515_predictions.csv', help="Output CSV path for predictions")
    parser.add_argument('--metrics_out', default=None, help="Optional JSON path for summary metrics")
    parser.add_argument('--limit', type=int, default=None, help="Optional max number of rows to evaluate")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load checkpoint and derive model configuration directly from it
    print(f"Loading checkpoint from {args.ckpt}...")
    ckpt = torch.load(args.ckpt, map_location=device)
    config = argparse.Namespace(**ckpt['config'])

    model = Decoder(config).to(device)
    model.load_state_dict(ckpt['model_state'], strict=False)
    model.eval()

    print(f"Loading evaluation dataset from {args.csv}...")
    df = pd.read_csv(args.csv)
    if args.limit is not None:
        df = df.head(args.limit)

    protein_cache: dict[tuple[str, str], Proteins] = {}
    records = []
    skipped = []

    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
            pdb_id = str(row['pdb']).strip()
            partners = str(row['partners(A_B)']).strip()
            mutation = str(row['mutation']).strip()
            ddg_true = float(row['ddG'])

            cache_key = (pdb_id.lower(), partners)
            if cache_key not in protein_cache:
                pdb_path = resolve_pdb_path(args.pdb_dir, pdb_id)
                if pdb_path is None:
                    skipped.append((idx, pdb_id, mutation, "PDB file not found"))
                    continue
                try:
                    protein_cache[cache_key] = Proteins(pdb_path, partners)
                except Exception as exc:
                    skipped.append((idx, pdb_id, mutation, f"PDB parse error: {exc}"))
                    continue

            protein = protein_cache[cache_key]
            try:
                mut_proteins = get_chains_dict(mutation, copy.deepcopy(protein.complex))
                complex_features = completize(mut_proteins, esm=None if config.esm is None else True)
                complex_features[-1] = None  # Pretrained model expects 6 features (no B-factor)
                complex_features = [
                    c.to(device) if isinstance(c, torch.Tensor) else c for c in complex_features
                ]
                pred = model(*complex_features)
                records.append({
                    'pdb': pdb_id,
                    'partners': partners,
                    'mutation': mutation,
                    'True_ddG': ddg_true,
                    'Pred_ddG': float(pred.item()),
                })
            except (MutationMismatchError, ValueError, RuntimeError) as exc:
                skipped.append((idx, pdb_id, mutation, str(exc)))

    if not records:
        print("No samples were successfully evaluated.")
        if skipped:
            print(f"Skipped {len(skipped)} samples; first error: {skipped[0]}")
        sys.exit(1)

    results_df = pd.DataFrame(records)
    metrics = compute_metrics(results_df['True_ddG'].to_numpy(), results_df['Pred_ddG'].to_numpy())

    print(f"\n--- Evaluation Metrics ({len(results_df)}/{len(df)} evaluated, {len(skipped)} skipped) ---")
    print(f"PCC:      {metrics['pcc']:.4f}")
    print(f"RMSE:     {metrics['rmse']:.4f}")
    print(f"Spearman: {metrics['spearman']:.4f}")
    print(f"MAE:      {metrics['mae']:.4f}")
    print(f"R2:       {metrics['r2']:.4f}")
    print("-------------------------------------------------------------")

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    results_df.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

    metrics_path = args.metrics_out
    if metrics_path is None:
        stem, _ = os.path.splitext(args.output)
        metrics_path = f"{stem}_metrics.json"
    metrics_payload = {
        'csv': args.csv,
        'ckpt': args.ckpt,
        'total_rows': int(len(df)),
        'evaluated': int(len(results_df)),
        'skipped': int(len(skipped)),
        'metrics': metrics,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics to {metrics_path}")


if __name__ == '__main__':
    main()
