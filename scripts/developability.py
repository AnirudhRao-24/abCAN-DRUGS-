import re
from scripts.process_input import parse_single_mutation

_CHARGE_MAP = {
    "K": 1.0,
    "R": 1.0,
    "H": 0.1,
    "D": -1.0,
    "E": -1.0,
}

_GLYCO_RE = re.compile(r"N[^P][ST]")


def _window_motifs(seq: str, idx: int) -> set[str]:
    """Extract sequence liability motifs overlapping residue index `idx`."""
    motifs = set()
    n = len(seq)

    # 3-mer window for N-X-S/T glycosylation
    for start in range(max(0, idx - 2), min(n - 2, idx) + 1):
        tri = seq[start : start + 3]
        if _GLYCO_RE.match(tri):
            motifs.add(f"N-glycosylation ({tri})")

    # 2-mer windows for deamidation / isomerization
    for start in range(max(0, idx - 1), min(n - 1, idx) + 1):
        di = seq[start : start + 2]
        if di in {"NG", "NS", "NT"}:
            motifs.add(f"Deamidation ({di})")
        elif di in {"DG", "DS"}:
            motifs.add(f"Isomerization ({di})")

    return motifs


def assess_developability(protein_complex: dict, mutation_str: str) -> dict:
    """Evaluate sequence-level developability liabilities introduced by a mutation string."""
    flags: list[str] = []
    delta_charge = 0.0
    high_risk = False

    # Build mutable sequence copies per chain
    chain_seqs = {cid: data["sequence"] for cid, data in protein_complex.items() if "sequence" in data}
    tokens = [t.strip() for t in mutation_str.split(",") if t.strip()]

    for tok in tokens:
        try:
            ori_aa, chain_id, pos, _, new_aa = parse_single_mutation(tok)
        except ValueError:
            continue

        delta_charge += _CHARGE_MAP.get(new_aa, 0.0) - _CHARGE_MAP.get(ori_aa, 0.0)

        if new_aa == "C" and ori_aa != "C":
            flags.append(f"Unpaired Cys introduced ({tok})")
            high_risk = True
        elif new_aa in {"M", "W"} and ori_aa != new_aa:
            flags.append(f"Oxidation/hydrophobic motif ({tok})")

        chain_data = protein_complex.get(chain_id)
        if not chain_data or pos not in chain_data.get("seq_index", []):
            continue

        idx = chain_data["seq_index"].index(pos)
        wt_seq = chain_seqs[chain_id]
        mut_seq = wt_seq[:idx] + new_aa + wt_seq[idx + 1 :]
        chain_seqs[chain_id] = mut_seq

        new_motifs = _window_motifs(mut_seq, idx) - _window_motifs(wt_seq, idx)
        for motif in sorted(new_motifs):
            flags.append(f"{motif} at {chain_id}:{pos}")
            if "N-glycosylation" in motif:
                high_risk = True

    risk_level = "high" if high_risk else ("moderate" if flags else "low")
    return {
        "flags": flags,
        "delta_charge": round(delta_charge, 1),
        "risk_level": risk_level,
    }
