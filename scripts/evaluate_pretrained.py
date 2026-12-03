import argparse
from collections import Counter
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

from scripts.model import Decoder, load_torch_file
from scripts.process_input import MutationMismatchError, Proteins, completize, get_chains_dict, strip_residues_copy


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


def _corr_pair(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (pearson, spearman) between two arrays without hard SciPy dependency."""
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan'), float('nan')
    if pearsonr is not None and spearmanr is not None:
        p, _ = pearsonr(x, y)
        s, _ = spearmanr(x, y)
        return float(p), float(s)
    p = float(np.corrcoef(x, y)[0, 1])
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    s = float(np.corrcoef(rx, ry)[0, 1])
    return p, s


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression and correlation metrics using NumPy/Pandas (and SciPy if compatible)."""
    pcc, spearman = _corr_pair(y_true, y_pred)
    diff = y_true - y_pred
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float('nan')
    return {
        'pcc': pcc,
        'spearman': spearman,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
    }


def compute_calibration_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray) -> dict:
    """Analyze whether larger MC-dropout uncertainties correspond to larger prediction errors."""
    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2
    pcc_err, spearman_err = _corr_pair(y_std, abs_err)

    # Interval coverage under Gaussian N(pred, std^2)
    valid_std = y_std > 1e-8
    cov_1sigma = float(np.mean(abs_err <= y_std)) if len(abs_err) else float('nan')
    cov_2sigma = float(np.mean(abs_err <= 2.0 * y_std)) if len(abs_err) else float('nan')
    mean_z = float(np.mean(abs_err[valid_std] / y_std[valid_std])) if np.any(valid_std) else float('nan')

    # Tertile binning by predicted uncertainty (Low / Medium / High)
    bins = []
    if len(y_std) >= 3:
        order = np.argsort(y_std, kind='mergesort')
        splits = np.array_split(order, 3)
        labels = ['Low Uncertainty', 'Medium Uncertainty', 'High Uncertainty']
        for label, idx in zip(labels, splits):
            bins.append({
                'bin': label,
                'count': int(len(idx)),
                'mean_std': round(float(np.mean(y_std[idx])), 4),
                'mae': round(float(np.mean(abs_err[idx])), 4),
                'rmse': round(float(np.sqrt(np.mean(sq_err[idx]))), 4),
            })

    monotonic = (
        len(bins) == 3 and bins[2]['mae'] > bins[0]['mae']
    )

    return {
        'uncertainty_abs_error_pcc': round(pcc_err, 4) if not np.isnan(pcc_err) else None,
        'uncertainty_abs_error_spearman': round(spearman_err, 4) if not np.isnan(spearman_err) else None,
        'coverage_1sigma': round(cov_1sigma, 4),
        'coverage_2sigma': round(cov_2sigma, 4),
        'mean_normalized_error_z': round(mean_z, 4) if not np.isnan(mean_z) else None,
        'high_uncertainty_has_higher_mae': bool(monotonic),
        'tertiles': bins,
    }


def _classify_skip_reason(exc: Exception) -> str:
    msg = str(exc)
    if isinstance(exc, MutationMismatchError):
        return 'wt_residue_mismatch'
    if 'not found' in msg and 'chain' in msg.lower():
        return 'chain_mismatch'
    if 'L_max' in msg:
        return 'exceeds_l_max'
    if 'Invalid mutation format' in msg or 'Invalid chains' in msg:
        return 'invalid_format'
    return 'parse_or_runtime_error'


def evaluate_dataframe(
    model,
    df: pd.DataFrame,
    pdb_dir: str,
    device: torch.device,
    l_max: int,
    esm_mode=None,
    mc_samples: int = 1,
    desc: str = "Evaluating",
):
    """Evaluate a dataframe of mutations, returning (results_df, skipped_df, skip_counts)."""
    protein_cache: dict[tuple[str, str], Proteins | Exception] = {}
    records = []
    skipped = []
    skip_counts: Counter = Counter()

    mc_passes = max(1, int(mc_samples))
    was_training = model.training

    try:
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=desc):
            pdb_id = str(row['pdb']).strip()
            partners = str(row['partners(A_B)']).strip()
            mutation = str(row['mutation']).strip()
            ddg_true = float(row['ddG'])

            cache_key = (pdb_id.lower(), partners)
            if cache_key not in protein_cache:
                pdb_path = resolve_pdb_path(pdb_dir, pdb_id)
                if pdb_path is None:
                    protein_cache[cache_key] = FileNotFoundError(f"PDB file '{pdb_id}.pdb' not found")
                else:
                    try:
                        protein_cache[cache_key] = strip_residues_copy(Proteins(pdb_path, partners).complex)
                    except Exception as exc:
                        protein_cache[cache_key] = exc

            cached = protein_cache[cache_key]
            if isinstance(cached, Exception):
                reason = 'pdb_not_found' if isinstance(cached, FileNotFoundError) else _classify_skip_reason(cached)
                skip_counts[reason] += 1
                skipped.append({
                    'row_index': int(idx),
                    'pdb': pdb_id,
                    'partners': partners,
                    'mutation': mutation,
                    'reason': reason,
                    'detail': str(cached),
                })
                continue

            try:
                mut_proteins = get_chains_dict(mutation, copy.deepcopy(cached))
                if any(len(c['mask']) > l_max for c in mut_proteins):
                    raise ValueError(f"Chain length exceeds L_max ({l_max})")
                complex_features = completize(mut_proteins, esm=None if esm_mode is None else True)
                complex_features[-1] = None
                complex_features = [
                    c.to(device) if isinstance(c, torch.Tensor) else c for c in complex_features
                ]

                if mc_passes > 1:
                    model.train()
                else:
                    model.eval()

                with torch.no_grad():
                    if mc_passes > 1:
                        batched_mc = [
                            c.repeat(mc_passes, *([1] * (c.dim() - 1))) if isinstance(c, torch.Tensor) else c
                            for c in complex_features
                        ]
                        preds = model(*batched_mc).detach().cpu().view(-1).tolist()
                    else:
                        preds = [float(model(*complex_features).item())]

                pred_mean = float(np.mean(preds))
                row_rec = {
                    'pdb': pdb_id,
                    'partners': partners,
                    'mutation': mutation,
                    'True_ddG': ddg_true,
                    'Pred_ddG': pred_mean,
                    'Abs_Error': abs(ddg_true - pred_mean),
                }
                if mc_passes > 1:
                    scale = float(getattr(model, 'uncertainty_scale', 1.0))
                    row_rec['Pred_std'] = float(np.std(preds)) * scale
                records.append(row_rec)
            except Exception as exc:
                reason = _classify_skip_reason(exc)
                skip_counts[reason] += 1
                skipped.append({
                    'row_index': int(idx),
                    'pdb': pdb_id,
                    'partners': partners,
                    'mutation': mutation,
                    'reason': reason,
                    'detail': str(exc),
                })
    finally:
        model.train(was_training)

    return pd.DataFrame(records), pd.DataFrame(skipped), dict(skip_counts)


def main():
    parser = argparse.ArgumentParser(description="Evaluate pretrained abCAN model on a benchmark CSV split.")
    parser.add_argument('--csv', default='data/splits/test.csv', help="Path to evaluation CSV file")
    parser.add_argument('--pdb_dir', default='data/pdbs', help="Directory containing PDB files")
    parser.add_argument('--ckpt', default='ckpt/pre-trained_model.pt', help="Path to model checkpoint")
    parser.add_argument('--output', default='results/test_predictions.csv', help="Output CSV path for predictions")
    parser.add_argument('--metrics_out', default=None, help="Optional JSON path for summary metrics")
    parser.add_argument('--mc_samples', type=int, default=1, help="MC-dropout passes (>1 enables calibration analysis)")
    parser.add_argument('--limit', type=int, default=None, help="Optional max number of rows to evaluate")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print(f"Loading checkpoint from {args.ckpt}...")
    ckpt = load_torch_file(args.ckpt, map_location=device)
    cfg_dict = dict(ckpt['config'])
    if 'uncertainty_scale' in ckpt and 'uncertainty_scale' not in cfg_dict:
        cfg_dict['uncertainty_scale'] = ckpt['uncertainty_scale']
    config = argparse.Namespace(**cfg_dict)

    model = Decoder(config).to(device)
    model.load_state_dict(ckpt['model_state'], strict=False)
    model.uncertainty_scale = float(ckpt.get('uncertainty_scale', cfg_dict.get('uncertainty_scale', 1.0)))
    model.eval()

    print(f"Loading evaluation dataset from {args.csv}...")
    df = pd.read_csv(args.csv)
    if args.limit is not None:
        df = df.head(args.limit)

    results_df, skipped_df, skip_counts = evaluate_dataframe(
        model,
        df,
        args.pdb_dir,
        device,
        l_max=config.L_max,
        esm_mode=config.esm,
        mc_samples=args.mc_samples,
        desc="Evaluating",
    )

    if results_df.empty:
        print("No samples were successfully evaluated.")
        print(f"Skip reasons: {skip_counts}")
        sys.exit(1)

    metrics = compute_metrics(results_df['True_ddG'].to_numpy(), results_df['Pred_ddG'].to_numpy())
    calibration = None
    if args.mc_samples > 1 and 'Pred_std' in results_df.columns:
        calibration = compute_calibration_metrics(
            results_df['True_ddG'].to_numpy(),
            results_df['Pred_ddG'].to_numpy(),
            results_df['Pred_std'].to_numpy(),
        )

    print(f"\n--- Evaluation Metrics ({len(results_df)}/{len(df)} evaluated, {len(skipped_df)} skipped) ---")
    print(f"PCC:      {metrics['pcc']:.4f}")
    print(f"RMSE:     {metrics['rmse']:.4f}")
    print(f"Spearman: {metrics['spearman']:.4f}")
    print(f"MAE:      {metrics['mae']:.4f}")
    print(f"R2:       {metrics['r2']:.4f}")
    if skip_counts:
        print(f"Skip reasons: {skip_counts}")
    if calibration:
        print("\n--- MC-Dropout Calibration Analysis ---")
        print(f"Uncertainty vs |Error| PCC:      {calibration['uncertainty_abs_error_pcc']}")
        print(f"Uncertainty vs |Error| Spearman: {calibration['uncertainty_abs_error_spearman']}")
        print(f"1-sigma coverage: {calibration['coverage_1sigma']:.2%}, 2-sigma coverage: {calibration['coverage_2sigma']:.2%}")
        for b in calibration['tertiles']:
            print(f"  {b['bin']:18s}: n={b['count']}, mean_std={b['mean_std']:.4f}, MAE={b['mae']:.4f}, RMSE={b['rmse']:.4f}")
    print("-------------------------------------------------------------")

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    results_df.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

    stem, _ = os.path.splitext(args.output)
    skipped_path = f"{stem}_skipped.csv"
    skipped_df.to_csv(skipped_path, index=False)
    print(f"Saved skipped-row log to {skipped_path}")

    metrics_path = args.metrics_out or f"{stem}_metrics.json"
    metrics_payload = {
        'csv': args.csv,
        'ckpt': args.ckpt,
        'mc_samples': int(args.mc_samples),
        'total_rows': int(len(df)),
        'evaluated': int(len(results_df)),
        'skipped': int(len(skipped_df)),
        'skip_reasons': skip_counts,
        'metrics': metrics,
        'calibration': calibration,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics to {metrics_path}")


if __name__ == '__main__':
    main()
