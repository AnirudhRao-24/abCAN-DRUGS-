import argparse
import copy
import json
import os
import random
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.evaluate_pretrained import compute_metrics, evaluate_dataframe, resolve_pdb_path
from scripts.model import Decoder
from scripts.process_input import MutationMismatchError, Proteins, completize, get_chains_dict


def set_deterministic(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and enable deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def build_samples(csv_path: str, pdb_dir: str, l_max: int, limit: int | None = None):
    """Parse CSV mutations against PDBs and prepare cached feature tensors."""
    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    protein_cache: dict[tuple[str, str], Proteins | None] = {}
    samples = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {os.path.basename(csv_path)}"):
        pdb_id = str(row['pdb']).strip()
        partners = str(row['partners(A_B)']).strip()
        mutation = str(row['mutation']).strip()
        ddg_true = float(row['ddG'])

        key = (pdb_id.lower(), partners)
        if key not in protein_cache:
            pdb_path = resolve_pdb_path(pdb_dir, pdb_id)
            if pdb_path is None:
                protein_cache[key] = None
                skipped += 1
                continue
            try:
                protein_cache[key] = Proteins(pdb_path, partners)
            except Exception:
                protein_cache[key] = None
                skipped += 1
                continue

        prot = protein_cache[key]
        if prot is None:
            skipped += 1
            continue

        try:
            mut_proteins = get_chains_dict(mutation, copy.deepcopy(prot.complex))
            if any(len(c['mask']) > l_max for c in mut_proteins):
                skipped += 1
                continue
            feats = completize(mut_proteins, esm=None)
            feats[-1] = None
            samples.append((feats, torch.tensor([ddg_true], dtype=torch.float32)))
        except (MutationMismatchError, ValueError, RuntimeError):
            skipped += 1

    print(f"Prepared {len(samples)} samples from {csv_path} ({skipped} skipped).")
    return samples


def evaluate_samples(model, samples, device):
    model.eval()
    y_true, y_pred = [], []
    losses = []

    with torch.no_grad():
        for feats, ddg in samples:
            tensors = [t.to(device) if isinstance(t, torch.Tensor) else t for t in feats]
            target = ddg.to(device)
            loss, pred = model(*tensors, ddg_true=target)
            losses.append(float(loss.item()))
            y_true.append(float(target.item()))
            y_pred.append(float(pred.item()))

    if not y_true:
        return {'loss': float('nan'), 'pcc': float('nan'), 'spearman': float('nan'), 'rmse': float('nan'), 'mae': float('nan'), 'r2': float('nan')}

    metrics = compute_metrics(np.asarray(y_true), np.asarray(y_pred))
    metrics['loss'] = float(np.mean(losses))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Reproducible training/fine-tuning pipeline for abCAN.")
    parser.add_argument('--train_csv', default='data/splits/train.csv')
    parser.add_argument('--val_csv', default='data/splits/val.csv')
    parser.add_argument('--test_csv', default='data/splits/test.csv', help="Held-out test split evaluated after training")
    parser.add_argument('--pdb_dir', default='data/pdbs')
    parser.add_argument('--resume', default=None, help="Optional checkpoint path to resume/fine-tune from")
    parser.add_argument('--resume_optimizer', action='store_true', help="Restore optimizer and scheduler states from --resume")
    parser.add_argument('--save_path', default='ckpt/custom_model.pt', help="Output checkpoint path")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--grad_accum', type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument('--L_max', type=int, default=450)
    parser.add_argument('--limit', type=int, default=None, help="Optional max rows per split (for smoke tests)")
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_deterministic(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device} (seed={args.seed})")

    config_dict = {
        'esm': None,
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
        resume_ckpt = torch.load(args.resume, map_location=device)
        config_dict = dict(resume_ckpt['config'])
        print(f"Resuming/fine-tuning from {args.resume}")

    config = argparse.Namespace(**config_dict)
    model = Decoder(config).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt['model_state'], strict=False)

    train_samples = build_samples(args.train_csv, args.pdb_dir, config.L_max, limit=args.limit)
    val_samples = build_samples(args.val_csv, args.pdb_dir, config.L_max, limit=args.limit)

    if not train_samples:
        print("No valid training samples found. Exiting.")
        sys.exit(1)

    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.85)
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

    best_val_rmse = float('inf')
    best_val_pcc = float('nan')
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
        'lr': args.lr,
        'grad_accum': args.grad_accum,
        'device': str(device),
        'torch_version': torch.__version__,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    }

    end_epoch = start_epoch + args.epochs - 1
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        random.shuffle(train_samples)
        optimizer.zero_grad()
        epoch_losses = []

        for step, (feats, ddg) in enumerate(tqdm(train_samples, desc=f"Epoch {epoch}/{end_epoch}"), start=1):
            tensors = [t.to(device) if isinstance(t, torch.Tensor) else t for t in feats]
            target = ddg.to(device)
            try:
                loss, _ = model(*tensors, ddg_true=target)
            except RuntimeError:
                continue

            (loss / args.grad_accum).backward()
            epoch_losses.append(float(loss.item()))

            if step % args.grad_accum == 0 or step == len(train_samples):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]['lr'])
        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float('nan')

        if val_samples:
            val_metrics = evaluate_samples(model, val_samples, device)
            print(
                f"Epoch {epoch:03d} | lr={current_lr:.6f} | train_mse={train_loss:.4f} | "
                f"val_mse={val_metrics['loss']:.4f} | val_rmse={val_metrics['rmse']:.4f} | val_pcc={val_metrics['pcc']:.4f}"
            )
            improved = val_metrics['rmse'] < best_val_rmse
            if improved:
                best_val_rmse = val_metrics['rmse']
                best_val_pcc = val_metrics['pcc']
        else:
            val_metrics = {'loss': float('nan'), 'rmse': float('nan'), 'mae': float('nan'), 'pcc': float('nan'), 'spearman': float('nan')}
            improved = True

        history.append({
            'epoch': epoch,
            'lr': current_lr,
            'train_mse': train_loss,
            'val_mse': val_metrics['loss'],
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

    # Persist full training curve CSV
    history_csv = f"{save_stem}_history.csv"
    pd.DataFrame(history).to_csv(history_csv, index=False)
    print(f"Saved training curve to {history_csv}")

    # Evaluate the best saved checkpoint on the held-out test split
    test_summary = None
    if args.test_csv and os.path.exists(args.test_csv):
        print(f"\nEvaluating best checkpoint ({args.save_path}) on held-out test split {args.test_csv}...")
        best_ckpt = torch.load(args.save_path, map_location=device)
        model.load_state_dict(best_ckpt['model_state'], strict=False)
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
            mc_samples=1,
            desc="Testing",
        )
        if not test_preds.empty:
            test_metrics = compute_metrics(test_preds['True_ddG'].to_numpy(), test_preds['Pred_ddG'].to_numpy())
            test_summary = {
                'csv': args.test_csv,
                'total_rows': int(len(test_df)),
                'evaluated': int(len(test_preds)),
                'skipped': int(len(test_skipped)),
                'skip_reasons': test_skip_counts,
                'metrics': test_metrics,
            }
            test_preds.to_csv(f"{save_stem}_test_predictions.csv", index=False)
            test_skipped.to_csv(f"{save_stem}_test_skipped.csv", index=False)
            print(
                f"Final Test Metrics ({test_summary['evaluated']}/{test_summary['total_rows']}): "
                f"PCC={test_metrics['pcc']:.4f}, RMSE={test_metrics['rmse']:.4f}, MAE={test_metrics['mae']:.4f}"
            )
            best_ckpt['history'] = history
            best_ckpt['training_metadata']['final_test_metrics'] = test_summary
            torch.save(best_ckpt, args.save_path)
        else:
            test_summary = {
                'csv': args.test_csv,
                'total_rows': int(len(test_df)),
                'evaluated': 0,
                'skipped': int(len(test_skipped)),
                'skip_reasons': test_skip_counts,
                'metrics': None,
            }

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
