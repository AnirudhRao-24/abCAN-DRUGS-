"""Offline ESM-2 sequence embedding pre-computation for low-VRAM training.

Extracts residue embeddings once onto disk so `scripts/train.py --esm_cache_dir ...`
can train with evolutionary features inside a 4 GB VRAM GPU.
"""
import argparse
import copy
import os
import sys

import pandas as pd
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.evaluate_pretrained import resolve_pdb_path
from scripts.model import load_torch_file
from scripts.process_input import MutationMismatchError, Proteins, get_chains_dict, strip_residues_copy


def main():
    parser = argparse.ArgumentParser(description="Precompute ESM-2 chain embeddings onto disk.")
    parser.add_argument(
        '--csvs',
        nargs='+',
        default=[
            'data/cleaned_splits/train.csv',
            'data/cleaned_splits/val.csv',
            'data/cleaned_splits/test.csv',
        ],
    )
    parser.add_argument('--pdb_dir', default='data/cleaned_pdbs')
    parser.add_argument('--out_dir', default='data/esm_cache')
    parser.add_argument('--esm_model', default='esm2_t33_650M_UR50D', choices=['esm2_t6_8M_UR50D', 'esm2_t12_35M_UR50D', 'esm2_t33_650M_UR50D'])
    parser.add_argument('--L_max', type=int, default=800)
    args = parser.parse_args()

    try:
        import esm
    except ImportError as exc:
        raise ImportError("fair-esm is required: pip install fair-esm") from exc

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.hub.set_dir('./model/esm')

    loader = getattr(esm.pretrained, args.esm_model)
    esm_model, alphabet = loader()
    esm_model = esm_model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = esm_model.num_layers

    protein_cache: dict[tuple[str, str], dict | None] = {}
    unique_seqs: set[str] = set()

    for csv_path in args.csvs:
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Scanning {os.path.basename(csv_path)}"):
            pdb_id = str(row['pdb']).strip()
            partners = str(row['partners(A_B)']).strip()
            mutation = str(row['mutation']).strip()
            key = (pdb_id.lower(), partners)
            if key not in protein_cache:
                pdb_path = resolve_pdb_path(args.pdb_dir, pdb_id)
                if not pdb_path:
                    protein_cache[key] = None
                    continue
                try:
                    protein_cache[key] = strip_residues_copy(Proteins(pdb_path, partners).complex)
                except Exception:
                    protein_cache[key] = None
                    continue
            comp = protein_cache[key]
            if comp is None:
                continue
            try:
                mut_pairs = get_chains_dict(mutation, copy.deepcopy(comp))
                if any(len(c['mask']) > args.L_max for c in mut_pairs):
                    continue
                for pair in mut_pairs:
                    unique_seqs.add(pair['ori_seq'])
                    unique_seqs.add(pair['mut_seq'])
            except (MutationMismatchError, ValueError, RuntimeError):
                continue

    sorted_seqs = sorted(s for s in unique_seqs if s)
    print(f"Extracting {args.esm_model} (layer {repr_layer}) for {len(sorted_seqs)} unique sequences on {device}...")

    out_path = os.path.join(args.out_dir, 'embeddings_by_seq.pt')
    embeddings: dict[str, torch.Tensor] = load_torch_file(out_path, map_location='cpu') if os.path.exists(out_path) else {}

    with torch.no_grad():
        for seq in tqdm(sorted_seqs, desc="ESM-2"):
            if seq in embeddings:
                continue
            _, _, tokens = batch_converter([("chain", seq)])
            tokens = tokens.to(device)
            res = esm_model(tokens, repr_layers=[repr_layer], return_contacts=False)
            rep = res['representations'][repr_layer][0, 1:len(seq) + 1].half().cpu()
            embeddings[seq] = rep

    torch.save(embeddings, out_path)
    print(f"Saved {len(embeddings)} cached embeddings to {out_path}")


if __name__ == '__main__':
    main()
