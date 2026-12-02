import argparse
import copy
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.evaluate_pretrained import compute_metrics, resolve_pdb_path
from scripts.model import Decoder
from scripts.process_input import MutationMismatchError, Proteins, completize, get_chains_dict


def build_samples(csv_path: str, pdb_dir: str, l_max: int, limit: int | None = None):
    """Parse CSV mutations against PDBs and prepare cached feature tensors."""
    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    protein_cache: dict[tuple[str, str], Proteins] = {}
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
            # Skip chains that exceed L_max after parsing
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
        return {'loss': float('nan'), 'pcc': float('nan'), 'rmse': float('nan')}

    metrics = compute_metrics(np.asarray(y_true), np.asarray(y_pred))
    metrics['loss'] = float(np.mean(losses))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune abCAN on antibody-antigen ddG datasets.")
    parser.add_argument('--train_csv', default='data/splits/train.csv')
    parser.add_argument('--val_csv', default='data/splits/val.csv')
    parser.add_argument('--pdb_dir', default='data/pdbs')
    parser.add_argument('--resume', default=None, help="Optional checkpoint path to fine-tune from")
    parser.add_argument('--save_path', default='ckpt/custom_model.pt', help="Output checkpoint path")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--grad_accum', type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument('--L_max', type=int, default=450)
    parser.add_argument('--limit', type=int, default=None, help="Optional max rows per split (for smoke tests)")
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")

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

    best_val_rmse = float('inf')
    best_val_pcc = float('nan')
    os.makedirs(os.path.dirname(args.save_path) or '.', exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_samples)
        optimizer.zero_grad()
        epoch_losses = []

        for step, (feats, ddg) in enumerate(tqdm(train_samples, desc=f"Epoch {epoch}/{args.epochs}"), start=1):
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
        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float('nan')

        if val_samples:
            val_metrics = evaluate_samples(model, val_samples, device)
            print(
                f"Epoch {epoch:03d} | train_mse={train_loss:.4f} | "
                f"val_mse={val_metrics['loss']:.4f} | val_rmse={val_metrics['rmse']:.4f} | val_pcc={val_metrics['pcc']:.4f}"
            )
            improved = val_metrics['rmse'] < best_val_rmse
            if improved:
                best_val_rmse = val_metrics['rmse']
                best_val_pcc = val_metrics['pcc']
        else:
            val_metrics = {'loss': train_loss, 'rmse': float('nan'), 'pcc': float('nan')}
            improved = True

        if improved:
            torch.save(
                {
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'config': config_dict,
                    'training_metadata': {
                        'train_csv': args.train_csv,
                        'val_csv': args.val_csv,
                        'epochs_completed': epoch,
                        'best_val_rmse': best_val_rmse,
                        'best_val_pcc': best_val_pcc,
                        'resumed_from': args.resume,
                    },
                },
                args.save_path,
            )
            print(f"Saved improved checkpoint to {args.save_path}")


if __name__ == '__main__':
    main()
