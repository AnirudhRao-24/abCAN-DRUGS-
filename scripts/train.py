import argparse
import copy
from datetime import datetime, timezone
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.evaluate_pretrained import (
    compute_calibration_metrics,
    compute_metrics,
    evaluate_dataframe,
    resolve_pdb_path,
)
from scripts.model import Decoder, load_torch_file
from scripts.process_input import MutationMismatchError, Proteins, completize, get_chains_dict, strip_residues_copy


def set_deterministic(seed: int, strict_algorithms: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = not strict_algorithms
    if strict_algorithms:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def collate_batch(batch: list, device: torch.device):
    """Pad variable (C, L) sample tensors into a single batch on `device`."""
    b_size = len(batch)
    max_c = max(item[0][0].size(1) for item in batch)
    max_l = max(item[0][0].size(2) for item in batch)

    X = torch.zeros(b_size, max_c, max_l, 4, 3, dtype=torch.float32)
    is_emb = batch[0][0][1].dim() == 4
    if is_emb:
        esm_dim = batch[0][0][1].size(3)
        oS = torch.zeros(b_size, max_c, max_l, esm_dim, dtype=torch.float32)
        mS = torch.zeros(b_size, max_c, max_l, esm_dim, dtype=torch.float32)
    else:
        oS = torch.zeros(b_size, max_c, max_l, dtype=torch.long)
        mS = torch.zeros(b_size, max_c, max_l, dtype=torch.long)
    L_t = torch.zeros(b_size, max_c, max_l, dtype=torch.float32)
    mask = torch.zeros(b_size, max_c, max_l, dtype=torch.float32)
    targets = torch.empty(b_size, dtype=torch.float32)
    weights = torch.empty(b_size, dtype=torch.float32)

    for i, (feats, ddg, weight) in enumerate(batch):
        c_i, l_i = feats[0].size(1), feats[0].size(2)
        X[i, :c_i, :l_i] = feats[0][0]
        oS[i, :c_i, :l_i] = feats[1][0]
        mS[i, :c_i, :l_i] = feats[2][0]
        L_t[i, :c_i, :l_i] = feats[3][0]
        mask[i, :c_i, :l_i] = feats[4][0]
        targets[i] = ddg.view(-1)[0]
        weights[i] = float(weight)

    return (
        [X.to(device), oS.to(device), mS.to(device), L_t.to(device), mask.to(device), None],
        targets.to(device),
        weights.to(device),
    )


def _pack_token_budget_batches(ordered: list, max_batch_size: int, max_tokens: int) -> list[list]:
    """Pack samples into mini-batches bounded by both item count and padded C*L token budget."""
    batches: list[list] = []
    cur_batch: list = []
    cur_max_c = 0
    cur_max_l = 0

    for item in ordered:
        c_i = item[0][0].size(1)
        l_i = item[0][0].size(2)
        next_c = max(cur_max_c, c_i)
        next_l = max(cur_max_l, l_i)
        next_cost = (len(cur_batch) + 1) * next_c * next_l
        if cur_batch and (len(cur_batch) >= max_batch_size or next_cost > max_tokens):
            batches.append(cur_batch)
            cur_batch = [item]
            cur_max_c = c_i
            cur_max_l = l_i
        else:
            cur_batch.append(item)
            cur_max_c = next_c
            cur_max_l = next_l

    if cur_batch:
        batches.append(cur_batch)
    return batches


def make_length_bucketed_batches(samples: list, batch_size: int, max_tokens: int = 2800) -> list[list]:
    """Create randomized mini-batches grouped near similar complex sizes within a VRAM token budget."""
    sorted_samples = sorted(
        samples,
        key=lambda item: (item[0][0].size(1), item[0][0].size(2) + random.uniform(-40.0, 40.0)),
    )
    batches = _pack_token_budget_batches(sorted_samples, max_batch_size=max(1, batch_size), max_tokens=max_tokens)
    random.shuffle(batches)
    return batches


def build_samples(
    csv_path: str,
    pdb_dir: str,
    l_max: int,
    limit: int | None = None,
    antibody_weight: float = 1.0,
    esm_cache_dir: str | None = None,
):
    """Parse CSV mutations against PDBs and prepare cached feature tensors."""
    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    esm_cache = None
    if esm_cache_dir:
        idx_path = os.path.join(esm_cache_dir, 'embeddings_by_seq.pt')
        if not os.path.exists(idx_path):
            raise FileNotFoundError(
                f"ESM cache index not found at {idx_path}. Run `python scripts/cache_esm.py` first."
            )
        esm_cache = load_torch_file(idx_path, map_location='cpu')

    has_ab_col = 'is_antibody' in df.columns
    protein_cache: dict[tuple[str, str], dict | None] = {}
    samples = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {os.path.basename(csv_path)}"):
        pdb_id = str(row['pdb']).strip()
        partners = str(row['partners(A_B)']).strip()
        mutation = str(row['mutation']).strip()
        ddg_true = float(row['ddG'])
        is_ab = bool(row['is_antibody']) if has_ab_col else (str(row.get('Source', '')).upper() == 'AB-BIND')
        weight = float(antibody_weight) if is_ab else 1.0

        key = (pdb_id.lower(), partners)
        if key not in protein_cache:
            pdb_path = resolve_pdb_path(pdb_dir, pdb_id)
            if pdb_path is None:
                protein_cache[key] = None
                skipped += 1
                continue
            try:
                protein_cache[key] = strip_residues_copy(Proteins(pdb_path, partners).complex)
            except Exception:
                protein_cache[key] = None
                skipped += 1
                continue

        prot_complex = protein_cache[key]
        if prot_complex is None:
            skipped += 1
            continue

        try:
            mut_proteins = get_chains_dict(mutation, copy.deepcopy(prot_complex))
            if any(len(c['mask']) > l_max for c in mut_proteins):
                skipped += 1
                continue
            feats = completize(mut_proteins, esm=None)
            if esm_cache is not None:
                c_count = len(mut_proteins)
                l_count = feats[0].size(2)
                sample_emb_dim = next(iter(esm_cache.values())).size(-1)
                emb_o = torch.zeros(1, c_count, l_count, sample_emb_dim, dtype=torch.float32)
                emb_m = torch.zeros(1, c_count, l_count, sample_emb_dim, dtype=torch.float32)
                for ci, pair in enumerate(mut_proteins):
                    ori_s = pair['ori_seq']
                    mut_s = pair['mut_seq']
                    if ori_s not in esm_cache or mut_s not in esm_cache:
                        raise ValueError("Missing cached ESM embedding for chain sequence.")
                    emb_o[0, ci, :len(ori_s)] = esm_cache[ori_s].float()
                    emb_m[0, ci, :len(mut_s)] = esm_cache[mut_s].float()
                feats[1] = emb_o
                feats[2] = emb_m
            feats[-1] = None
            samples.append((feats, torch.tensor([ddg_true], dtype=torch.float32), weight))
        except (MutationMismatchError, ValueError, RuntimeError):
            skipped += 1

    print(f"Prepared {len(samples)} samples from {csv_path} ({skipped} skipped).")
    return samples


def evaluate_samples(model, samples, device, batch_size: int = 8, max_tokens: int = 2400):
    model.eval()
    y_true, y_pred = [], []
    losses = []

    ordered = sorted(samples, key=lambda item: (item[0][0].size(1), item[0][0].size(2)))
    eval_batches = _pack_token_budget_batches(ordered, max_batch_size=max(1, batch_size), max_tokens=max_tokens)
    with torch.no_grad():
        for chunk in eval_batches:
            try:
                tensors, targets, _ = collate_batch(chunk, device)
                preds = model(*tensors).view(-1)
                batch_losses = F.smooth_l1_loss(preds, targets, beta=1.0, reduction='none')
                losses.extend(batch_losses.detach().cpu().tolist())
                y_true.extend(targets.detach().cpu().tolist())
                y_pred.extend(preds.detach().cpu().tolist())
            except RuntimeError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for item in chunk:
                    feats, ddg, _ = item
                    tensors = [t.to(device) if isinstance(t, torch.Tensor) else t for t in feats]
                    target = ddg.to(device).view(-1)
                    pred = model(*tensors).view(-1)
                    loss = F.smooth_l1_loss(pred, target, beta=1.0)
                    losses.append(float(loss.item()))
                    y_true.append(float(target.item()))
                    y_pred.append(float(pred.item()))

    if not y_true:
        return {
            'loss': float('nan'),
            'pcc': float('nan'),
            'spearman': float('nan'),
            'rmse': float('nan'),
            'mae': float('nan'),
            'r2': float('nan'),
        }

    metrics = compute_metrics(np.asarray(y_true), np.asarray(y_pred))
    metrics['loss'] = float(np.mean(losses))
    return metrics


def calibrate_uncertainty_scale(model, samples, device, mc_samples: int = 5) -> float:
    """Calibrate MC-dropout std multiplier on validation residuals for ~68% 1-sigma coverage."""
    if not samples or mc_samples < 2:
        return 1.0
    was_training = model.training
    model.train()
    y_true, y_pred, y_raw_std = [], [], []
    ordered = sorted(samples, key=lambda item: (item[0][0].size(1), item[0][0].size(2)))
    eval_batches = _pack_token_budget_batches(ordered, max_batch_size=8, max_tokens=2000)

    try:
        with torch.no_grad():
            for chunk in eval_batches:
                tensors, targets, _ = collate_batch(chunk, device)
                passes = [model(*tensors).detach().cpu().view(-1).numpy() for _ in range(mc_samples)]
                arr = np.stack(passes, axis=0)
                y_pred.extend(arr.mean(axis=0).tolist())
                y_raw_std.extend(arr.std(axis=0).tolist())
                y_true.extend(targets.detach().cpu().tolist())
    finally:
        model.train(was_training)

    if not y_true:
        return 1.0
    abs_err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    raw_std = np.maximum(np.asarray(y_raw_std), 1e-4)
    ratios = abs_err / raw_std
    scale = float(np.clip(np.quantile(ratios, 0.6827), 1.0, 25.0))
    return round(scale, 4)


def _window_pcc_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if preds.numel() < 3:
        return preds.new_tensor(0.0)
    vx = preds - preds.mean()
    vy = targets - targets.mean()
    denom = torch.sqrt((vx * vx).sum() * (vy * vy).sum() + 1e-8)
    if denom.item() < 1e-6:
        return preds.new_tensor(0.0)
    return 1.0 - (vx * vy).sum() / denom


def main():
    parser = argparse.ArgumentParser(description="Reproducible GPU/CPU training & fine-tuning pipeline for abCAN.")
    parser.add_argument('--train_csv', default='data/cleaned_splits/train.csv')
    parser.add_argument('--val_csv', default='data/cleaned_splits/val.csv')
    parser.add_argument('--test_csv', default='data/cleaned_splits/test.csv', help="Held-out test split evaluated after training")
    parser.add_argument('--pdb_dir', default='data/cleaned_pdbs')
    parser.add_argument('--resume', default=None, help="Optional checkpoint path to resume/fine-tune from")
    parser.add_argument('--resume_optimizer', action='store_true', help="Restore optimizer and scheduler states from --resume")
    parser.add_argument('--save_path', default='ckpt/improved_model.pt', help="Output checkpoint path")
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=8, help="Mini-batch size for padded GPU training")
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_accum', type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument('--pcc_weight', type=float, default=0.25, help="Weight on batch Pearson correlation loss")
    parser.add_argument('--antibody_weight', type=float, default=2.0, help="Sample loss multiplier for antibody complexes")
    parser.add_argument('--patience', type=int, default=6, help="Early-stopping patience on validation score")
    parser.add_argument('--L_max', type=int, default=650)
    parser.add_argument('--esm_cache_dir', default=None, help="Directory with precomputed ESM-2 embeddings from scripts/cache_esm.py")
    parser.add_argument('--limit', type=int, default=None, help="Optional max rows per split (for smoke tests)")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--strict_deterministic', action='store_true', help="Force strict deterministic CUDA kernels (slower)")
    args = parser.parse_args()

    set_deterministic(args.seed, strict_algorithms=args.strict_deterministic)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device} (seed={args.seed})")

    config_dict = {
        'esm': 'cached' if args.esm_cache_dir else None,
        'esm_dim': 1280,
        'uncertainty_scale': 1.0,
        'batch_tokens': 70,
        'L_max': args.L_max,
        'depth': 4,
        'vocab_size': 21,
        'block_size': 32,
        'num_rbf': 8,
        'pos_dims': 16,
        'k_neighbors': 9,
        'hidden_size': 128,
        'dropout': 0.1,
        'seq_neighbors': 30,
    }

    resume_ckpt = None
    if args.resume:
        resume_ckpt = load_torch_file(args.resume, map_location=device)
        config_dict = dict(resume_ckpt['config'])
        config_dict['L_max'] = max(int(config_dict.get('L_max', 450)), int(args.L_max))
        if args.esm_cache_dir:
            config_dict['esm'] = 'cached'
            config_dict['esm_dim'] = int(config_dict.get('esm_dim', 1280))
        print(f"Resuming/fine-tuning from {args.resume} (L_max={config_dict['L_max']}, esm={config_dict.get('esm')})")

    config = argparse.Namespace(**config_dict)
    model = Decoder(config).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt['model_state'], strict=False)

    train_samples = build_samples(
        args.train_csv,
        args.pdb_dir,
        config.L_max,
        limit=args.limit,
        antibody_weight=args.antibody_weight,
        esm_cache_dir=args.esm_cache_dir,
    )
    val_samples = build_samples(
        args.val_csv,
        args.pdb_dir,
        config.L_max,
        limit=args.limit,
        antibody_weight=1.0,
        esm_cache_dir=args.esm_cache_dir,
    )

    if not train_samples:
        print("No valid training samples found. Exiting.")
        sys.exit(1)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    start_epoch = 1
    history: list[dict] = []

    if resume_ckpt is not None and args.resume_optimizer:
        if 'optimizer_state' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer_state'])
        if 'scheduler_state' in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt['scheduler_state'])
        history = list(resume_ckpt.get('history', []))
        prev_epoch = resume_ckpt.get('training_metadata', {}).get('epochs_completed')
        if isinstance(prev_epoch, int) and prev_epoch > 0:
            start_epoch = prev_epoch + 1

    best_score = float('inf')
    best_val_rmse = float('inf')
    best_val_pcc = float('nan')
    if resume_ckpt is not None and args.resume_optimizer:
        prev_meta = resume_ckpt.get('training_metadata', {})
        prev_rmse = prev_meta.get('best_val_rmse')
        prev_pcc = prev_meta.get('best_val_pcc')
        if isinstance(prev_rmse, (int, float)) and not np.isnan(prev_rmse):
            best_val_rmse = float(prev_rmse)
            best_val_pcc = float(prev_pcc) if isinstance(prev_pcc, (int, float)) else float('nan')
            pcc_part = best_val_pcc if not np.isnan(best_val_pcc) else 0.0
            best_score = best_val_rmse - 0.5 * pcc_part
    no_improve_epochs = 0
    os.makedirs(os.path.dirname(args.save_path) or '.', exist_ok=True)
    save_stem, _ = os.path.splitext(args.save_path)

    run_config = {
        'seed': args.seed,
        'train_csv': args.train_csv,
        'val_csv': args.val_csv,
        'test_csv': args.test_csv,
        'pdb_dir': args.pdb_dir,
        'resume': args.resume,
        'resume_optimizer': bool(args.resume_optimizer),
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'grad_accum': args.grad_accum,
        'pcc_weight': args.pcc_weight,
        'antibody_weight': args.antibody_weight,
        'patience': args.patience,
        'L_max': config.L_max,
        'device': str(device),
        'torch_version': torch.__version__,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    }

    if val_samples:
        base_val = evaluate_samples(model, val_samples, device)
        print(
            f"Epoch 000 (Baseline) | val_rmse={base_val['rmse']:.4f} | val_mae={base_val['mae']:.4f} | "
            f"val_pcc={base_val['pcc']:.4f} | val_spearman={base_val['spearman']:.4f}"
        )

    end_epoch = start_epoch + args.epochs - 1
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        batches = make_length_bucketed_batches(train_samples, max(1, args.batch_size), max_tokens=2000)
        optimizer.zero_grad()
        epoch_losses = []

        for step, batch in enumerate(tqdm(batches, desc=f"Epoch {epoch}/{end_epoch}"), start=1):
            try:
                tensors, targets, weights = collate_batch(batch, device)
                preds = model(*tensors).view(-1)
                reg_loss = (weights * F.smooth_l1_loss(preds, targets, beta=1.0, reduction='none')).mean()
                pcc_loss = (
                    _window_pcc_loss(preds, targets)
                    if (args.pcc_weight > 0 and preds.numel() >= 4)
                    else preds.new_tensor(0.0)
                )
                loss = reg_loss + args.pcc_weight * pcc_loss
                (loss / args.grad_accum).backward()
                epoch_losses.append(float(loss.item()))
                del tensors, preds, reg_loss, pcc_loss, loss
            except RuntimeError:
                optimizer.zero_grad()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # Fall back to single-sample accumulation on oversized batches
                for feats, ddg, sample_w in batch:
                    s_tensors = [t.to(device) if isinstance(t, torch.Tensor) else t for t in feats]
                    s_target = ddg.to(device).view(-1)
                    try:
                        s_pred = model(*s_tensors).view(-1)
                        s_loss = float(sample_w) * F.smooth_l1_loss(s_pred, s_target, beta=1.0)
                        (s_loss / (args.grad_accum * max(1, len(batch)))).backward()
                        epoch_losses.append(float(s_loss.item()))
                    except RuntimeError:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue

            if step % args.grad_accum == 0 or step == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]['lr'])
        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float('nan')

        if val_samples:
            val_metrics = evaluate_samples(model, val_samples, device)
            print(
                f"Epoch {epoch:03d} | lr={current_lr:.6f} | train_loss={train_loss:.4f} | "
                f"val_rmse={val_metrics['rmse']:.4f} | val_mae={val_metrics['mae']:.4f} | "
                f"val_pcc={val_metrics['pcc']:.4f} | val_spearman={val_metrics['spearman']:.4f}"
            )
            # Composite score favors low RMSE and high PCC
            pcc_val = val_metrics['pcc'] if not np.isnan(val_metrics['pcc']) else 0.0
            score = val_metrics['rmse'] - 0.5 * pcc_val
            improved = score < best_score
            if improved:
                best_score = score
                best_val_rmse = val_metrics['rmse']
                best_val_pcc = val_metrics['pcc']
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
        else:
            val_metrics = {
                'loss': float('nan'),
                'rmse': float('nan'),
                'mae': float('nan'),
                'pcc': float('nan'),
                'spearman': float('nan'),
            }
            improved = True

        history.append({
            'epoch': epoch,
            'lr': current_lr,
            'train_loss': train_loss,
            'val_loss': val_metrics['loss'],
            'val_rmse': val_metrics['rmse'],
            'val_mae': val_metrics.get('mae', float('nan')),
            'val_pcc': val_metrics['pcc'],
            'val_spearman': val_metrics.get('spearman', float('nan')),
        })

        if improved:
            torch.save(
                {
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'config': config_dict,
                    'history': history,
                    'training_metadata': {
                        **run_config,
                        'epochs_completed': epoch,
                        'best_val_rmse': best_val_rmse,
                        'best_val_pcc': best_val_pcc,
                    },
                },
                args.save_path,
            )
            print(f"Saved improved checkpoint to {args.save_path}")
        elif args.patience > 0 and no_improve_epochs >= args.patience:
            print(f"Early stopping after {no_improve_epochs} epochs without validation improvement.")
            break

    history_csv = f"{save_stem}_history.csv"
    pd.DataFrame(history).to_csv(history_csv, index=False)
    print(f"Saved training curve to {history_csv}")

    best_ckpt = load_torch_file(args.save_path, map_location=device)
    model.load_state_dict(best_ckpt['model_state'], strict=False)
    calibrated_scale = 1.0
    if val_samples:
        calibrated_scale = calibrate_uncertainty_scale(model, val_samples, device, mc_samples=5)
        print(f"Calibrated MC-Dropout uncertainty_scale on val split: {calibrated_scale:.4f}")
    model.uncertainty_scale = calibrated_scale
    config_dict['uncertainty_scale'] = calibrated_scale
    best_ckpt['uncertainty_scale'] = calibrated_scale
    best_ckpt.setdefault('config', {})['uncertainty_scale'] = calibrated_scale
    best_ckpt.setdefault('training_metadata', {})['uncertainty_scale'] = calibrated_scale
    best_ckpt['history'] = history
    torch.save(best_ckpt, args.save_path)

    test_summary = None
    if args.test_csv and os.path.exists(args.test_csv) and config.esm != 'cached':
        print(f"\nEvaluating best checkpoint ({args.save_path}) on held-out test split {args.test_csv}...")
        model.eval()

        test_df = pd.read_csv(args.test_csv)
        if args.limit is not None:
            test_df = test_df.head(args.limit)

        test_preds, test_skipped, test_skip_counts = evaluate_dataframe(
            model,
            test_df,
            args.pdb_dir,
            device,
            l_max=config.L_max,
            esm_mode=config.esm,
            mc_samples=5,
            desc="Testing",
        )
        if not test_preds.empty:
            test_metrics = compute_metrics(test_preds['True_ddG'].to_numpy(), test_preds['Pred_ddG'].to_numpy())
            cal = None
            if 'Pred_std' in test_preds.columns:
                cal = compute_calibration_metrics(
                    test_preds['True_ddG'].to_numpy(),
                    test_preds['Pred_ddG'].to_numpy(),
                    test_preds['Pred_std'].to_numpy(),
                )
            test_summary = {
                'csv': args.test_csv,
                'total_rows': int(len(test_df)),
                'evaluated': int(len(test_preds)),
                'skipped': int(len(test_skipped)),
                'skip_reasons': test_skip_counts,
                'metrics': test_metrics,
                'calibration': cal,
            }
            test_preds.to_csv(f"{save_stem}_test_predictions.csv", index=False)
            test_skipped.to_csv(f"{save_stem}_test_skipped.csv", index=False)
            print(
                f"Final Test Metrics ({test_summary['evaluated']}/{test_summary['total_rows']}): "
                f"PCC={test_metrics['pcc']:.4f}, Spearman={test_metrics['spearman']:.4f}, "
                f"RMSE={test_metrics['rmse']:.4f}, MAE={test_metrics['mae']:.4f}"
            )
            best_ckpt['history'] = history
            best_ckpt['training_metadata']['final_test_metrics'] = test_summary
            torch.save(best_ckpt, args.save_path)

    run_report_path = f"{save_stem}_run.json"
    with open(run_report_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'run_config': run_config,
                'model_config': config_dict,
                'best_val_rmse': best_val_rmse,
                'best_val_pcc': best_val_pcc,
                'history': history,
                'final_test_metrics': test_summary,
            },
            f,
            indent=2,
        )
    print(f"Saved reproducible run manifest to {run_report_path}")


if __name__ == '__main__':
    main()
