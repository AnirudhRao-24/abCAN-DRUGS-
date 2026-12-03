import argparse
import copy
import itertools
import math
import sys

import numpy as np
import torch

from scripts.developability import assess_developability
from scripts.model import Decoder, load_torch_file
from scripts.process_input import MutationMismatchError, Proteins, alphabet, completize, get_chains_dict, strip_residues_copy


def _run_model_batch(model, feature_list, device, batch_size=32, mc_samples=1):
    """Run batched forward passes over a list of completize() feature tuples.

    When mc_samples > 1, runs stochastic MC-dropout passes (dropout active,
    no gradients) and returns (means, stds). Otherwise returns (preds, None).
    """
    if not feature_list:
        return [], None

    n_total = len(feature_list)
    mc_passes = max(1, int(mc_samples))
    was_training = model.training
    all_pass_preds = []

    try:
        if mc_passes > 1:
            model.train()
        else:
            model.eval()

        with torch.no_grad():
            for _ in range(mc_passes):
                preds = []
                for start in range(0, n_total, batch_size):
                    chunk = feature_list[start : start + batch_size]
                    batched = [
                        torch.cat([item[i] for item in chunk], dim=0).to(device)
                        for i in range(5)
                    ] + [None]
                    out = model(*batched)
                    preds.extend(out.detach().cpu().view(-1).tolist())
                all_pass_preds.append(preds)
    finally:
        model.train(was_training)

    arr = np.asarray(all_pass_preds, dtype=np.float64)
    means = arr.mean(axis=0).tolist()
    scale = float(getattr(model, "uncertainty_scale", 1.0))
    stds = (arr.std(axis=0) * scale).tolist() if mc_passes > 1 else None
    return means, stds


def predict_mutations_batch(model, protein_complex, device, mutation_strs, batch_size=32, mc_samples=1):
    """Evaluate a list of mutation strings in batches, returning aligned results."""
    valid_muts = []
    feature_list = []
    base_complex = strip_residues_copy(protein_complex)

    for mut_str in mutation_strs:
        strct = copy.deepcopy(base_complex)
        try:
            mut_proteins = get_chains_dict(mut_str, strct)
            complex_features = completize(mut_proteins, esm=None)
            complex_features[-1] = None
            valid_muts.append(mut_str)
            feature_list.append(complex_features)
        except MutationMismatchError as e:
            print(f"Mutation Mismatch Error ({mut_str}): {e}")
        except Exception as e:
            print(f"Error applying mutation ({mut_str}): {e}")

    means, stds = _run_model_batch(model, feature_list, device, batch_size=batch_size, mc_samples=mc_samples)
    out = []
    for idx, mut_str in enumerate(valid_muts):
        item = {"mutation": mut_str, "ddg": float(means[idx])}
        if stds is not None:
            item["ddg_std"] = float(stds[idx])
        out.append(item)
    return out


def predict_mutation(model, protein_complex, esm_model_info, device, mutation_str, mc_samples=1):
    res = predict_mutations_batch(model, protein_complex, device, [mutation_str], batch_size=1, mc_samples=mc_samples)
    if not res:
        return None
    return res[0]["ddg"]


def get_wildtype(protein_complex, position_str):
    # position_str is like A:25
    if ':' not in position_str:
        raise ValueError(f"Invalid position '{position_str}'. Expected '<Chain>:<Position>', e.g. 'A:25'.")
    chain_name, pos_str = position_str.split(':', 1)
    chain_name = chain_name.strip()
    pos = int(pos_str.strip())
    if chain_name not in protein_complex:
        raise ValueError(f"Chain {chain_name} not found in PDB.")

    seq_index = protein_complex[chain_name]['seq_index']
    if pos not in seq_index:
        raise ValueError(f"Position {pos} not found in chain {chain_name}.")

    idx = seq_index.index(pos)
    wt_aa = protein_complex[chain_name]['sequence'][idx]
    return wt_aa, chain_name, pos


def optimize_position(
    model,
    protein_complex,
    esm_model_info,
    device,
    pos_str,
    top_k=None,
    mc_samples=1,
    include_developability=False,
):
    wt_aa, chain_name, pos = get_wildtype(protein_complex, pos_str)
    print(f"Optimizing position {pos_str} (Wildtype: {wt_aa})")

    standard_aas = [a for a in alphabet if a not in ['-', wt_aa]]
    mut_strs = [f"{wt_aa}{chain_name}{pos}{mut_aa}" for mut_aa in standard_aas]

    results = predict_mutations_batch(
        model, protein_complex, device, mut_strs, batch_size=len(mut_strs), mc_samples=mc_samples
    )
    if include_developability:
        for r in results:
            r["developability"] = assess_developability(protein_complex, r["mutation"])

    # Sort by ddG (most negative / stabilizing first)
    results = sorted(results, key=lambda x: x['ddg'])

    if top_k is not None:
        results = results[:top_k]

    return results


def identify_interface_residues(protein_complex_obj, chains_info, distance_threshold=5.0):
    """
    Identifies all antibody residues that are within `distance_threshold` of the antigen.
    protein_complex_obj is an instance of Proteins (from process_input).
    chains_info is a string like "A_B" where left of '_' is antibody, right is antigen.
    """
    ab_chains = chains_info.split('_')[0]
    interface_residues = []

    for chain_id in ab_chains:
        if chain_id not in protein_complex_obj.complex:
            continue

        seq_index = protein_complex_obj.complex[chain_id]['seq_index']
        for pos in seq_index:
            ctx = protein_complex_obj.get_structural_context(chain_id, pos, chains_info)
            if ctx and ctx.get('distance_to_antigen') is not None and ctx['distance_to_antigen'] <= distance_threshold:
                interface_residues.append(f"{chain_id}:{pos}")

    return interface_residues


def run_alanine_scan(
    model,
    protein_complex_obj,
    chains_info,
    device,
    distance_threshold=5.0,
    mc_samples=1,
    include_developability=False,
):
    """Mutate every antibody interface residue to Alanine (or Glycine if WT is Ala) to rank binding hotspots."""
    interface_residues = identify_interface_residues(protein_complex_obj, chains_info, distance_threshold)
    if not interface_residues:
        return []

    mut_strs = []
    pos_by_mut = {}
    for pos_str in interface_residues:
        wt_aa, chain_name, pos = get_wildtype(protein_complex_obj.complex, pos_str)
        target_aa = 'G' if wt_aa == 'A' else 'A'
        mut_str = f"{wt_aa}{chain_name}{pos}{target_aa}"
        mut_strs.append(mut_str)
        pos_by_mut[mut_str] = pos_str

    results = predict_mutations_batch(
        model, protein_complex_obj.complex, device, mut_strs, batch_size=32, mc_samples=mc_samples
    )
    for r in results:
        r["position"] = pos_by_mut.get(r["mutation"], "")
        if include_developability:
            r["developability"] = assess_developability(protein_complex_obj.complex, r["mutation"])

    # Highest positive ddG = greatest loss of affinity when mutated to Ala -> top hotspot
    results.sort(key=lambda x: x['ddg'], reverse=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Mutation Optimization Workflow")
    parser.add_argument('complex_pdb', type=str, help="Path to complex PDB")
    parser.add_argument('chains_info', type=str, help="e.g. A_B")
    parser.add_argument('--single', type=str, nargs='+', help="Single positions to optimize, e.g. A:25 B:10")
    parser.add_argument('--multi', type=str, nargs='+', help="Multi positions for combinatorial optimization, e.g. A:25 B:10")
    parser.add_argument('--alanine', action='store_true', help="Run full interface Alanine scan")
    parser.add_argument('--mc_samples', type=int, default=1, help="Number of MC-dropout passes (>1 for uncertainty)")
    parser.add_argument('--top_k', type=int, default=3, help="Top K candidates to keep for combinatorial optimization")
    parser.add_argument('--load_model', default='./ckpt/pre-trained_model.pt')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    ckpt = load_torch_file(args.load_model, map_location=device)
    config = ckpt['config']
    config_namespace = argparse.Namespace(**config)
    weight = ckpt['model_state']

    model = Decoder(config_namespace).to(device)
    model.load_state_dict(weight, strict=False)
    model.eval()

    print(f"Parsing PDB {args.complex_pdb} with chains {args.chains_info}...")
    try:
        protein = Proteins(args.complex_pdb, args.chains_info)
    except Exception as e:
        print(f"Error parsing PDB: {e}")
        sys.exit(1)

    if args.single:
        print("\n--- SINGLE MUTATION OPTIMIZATION ---")
        for pos_str in args.single:
            res = optimize_position(
                model, protein.complex, None, device, pos_str, mc_samples=args.mc_samples
            )
            print(f"\nTop Candidates for {pos_str}:")
            for i, r in enumerate(res[:5]):
                std_txt = f" ± {r['ddg_std']:.3f}" if 'ddg_std' in r else ""
                print(f"  {i+1}. {r['mutation']}: {r['ddg']:.3f}{std_txt} kcal/mol")

    if args.multi:
        print("\n--- MULTI-POSITION COMBINATORIAL OPTIMIZATION ---")
        candidate_lists = []
        for pos_str in args.multi:
            res = optimize_position(
                model, protein.complex, None, device, pos_str, top_k=args.top_k, mc_samples=args.mc_samples
            )
            candidate_lists.append([r['mutation'] for r in res])

        num_combos = math.prod(len(c) for c in candidate_lists)
        print(f"\nEvaluating {num_combos} combinations...")

        combos = [",".join(combo) for combo in itertools.product(*candidate_lists)]
        combo_results = predict_mutations_batch(
            model, protein.complex, device, combos, batch_size=32, mc_samples=args.mc_samples
        )
        combo_results.sort(key=lambda x: x['ddg'])
        print("\nTop Combinatorial Candidates:")
        for i, r in enumerate(combo_results[:10]):
            std_txt = f" ± {r['ddg_std']:.3f}" if 'ddg_std' in r else ""
            print(f"  {i+1}. {r['mutation']}: {r['ddg']:.3f}{std_txt} kcal/mol")

    if args.alanine:
        print("\n--- INTERFACE ALANINE SCAN (HOTSPOTS) ---")
        hotspots = run_alanine_scan(model, protein, args.chains_info, device, mc_samples=args.mc_samples)
        for i, r in enumerate(hotspots[:15]):
            std_txt = f" ± {r['ddg_std']:.3f}" if 'ddg_std' in r else ""
            print(f"  {i+1}. {r['mutation']} ({r['position']}): {r['ddg']:.3f}{std_txt} kcal/mol")
