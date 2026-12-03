import copy
import math
import os
import random
import re
import shutil
import sys
import urllib.request

import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.process_input import MutationMismatchError, Proteins, get_chains_dict, strip_residues_copy

R_KCAL = 1.98720425864083e-3


def _parse_temp(val) -> float:
    if pd.isna(val):
        return 298.15
    m = re.search(r"(\d+(?:\.\d+)?)", str(val))
    return float(m.group(1)) if m else 298.15


def _fetch_rcsb_pdb(pdb_id: str, dst_dir: str) -> str | None:
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, f"{pdb_id.upper()}.pdb")
    if os.path.exists(dst) and os.path.getsize(dst) > 100:
        return dst
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r, open(dst, "wb") as f:
            f.write(r.read())
        if os.path.getsize(dst) > 100:
            return dst
    except Exception:
        if os.path.exists(dst):
            os.remove(dst)
    return None


def _find_local_pdb(pdb_id: str, search_dirs: list[str]) -> str | None:
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for cand in (f"{pdb_id}.pdb", f"{pdb_id.upper()}.pdb", f"{pdb_id.lower()}.pdb"):
            p = os.path.join(d, cand)
            if os.path.isfile(p) and os.path.getsize(p) > 100:
                return p
    return None


def _validate_row(protein_cache: dict, pdb_path: str, partners: str, mut_candidates: list[str]):
    """Try each mutation string candidate against `pdb_path` + `partners`; return valid mutation string or None."""
    key = (pdb_path, partners)
    if key not in protein_cache:
        try:
            prot = Proteins(pdb_path, partners)
            protein_cache[key] = strip_residues_copy(prot.complex)
        except Exception as exc:
            protein_cache[key] = exc
    prot_complex = protein_cache[key]
    if isinstance(prot_complex, Exception):
        return None

    for mut_str in mut_candidates:
        if not mut_str or mut_str.lower() == "nan":
            continue
        try:
            _ = get_chains_dict(mut_str, copy.deepcopy(prot_complex))
            return mut_str
        except (MutationMismatchError, ValueError, KeyError, IndexError):
            continue
    return None


def main():
    out_pdb_dir = "data/cleaned_pdbs"
    out_split_dir = "data/cleaned_splits"
    rcsb_dir = "data/external/skempi2/PDBs"
    os.makedirs(out_pdb_dir, exist_ok=True)
    os.makedirs(out_split_dir, exist_ok=True)

    protein_cache = {}
    records = []
    seen_keys = set()

    # 1. Process AB-Bind (antibody-antigen focused)
    ab_csv = "data/external/ab_bind/AB-Bind_experimental_data.csv"
    if os.path.exists(ab_csv):
        ab_df = pd.read_csv(ab_csv, encoding="latin-1")
        for _, row in tqdm(ab_df.iterrows(), total=len(ab_df), desc="Validating AB-Bind"):
            pdb_id = str(row["#PDB"]).strip()
            partners = str(row["Partners(A_B)"]).strip()
            mut = str(row["Mutation"]).strip()
            try:
                ddg = float(row["ddG(kcal/mol)"])
            except Exception:
                continue
            if not math.isfinite(ddg) or "_" not in partners:
                continue

            pdb_path = _find_local_pdb(pdb_id, ["data/external/ab_bind/PDBs", "data/pdbs"])
            if not pdb_path:
                continue
            valid_mut = _validate_row(protein_cache, pdb_path, partners, [mut])
            if valid_mut is None:
                continue

            dst_pdb = os.path.join(out_pdb_dir, f"{pdb_id.lower()}.pdb")
            if not os.path.exists(dst_pdb):
                shutil.copy(pdb_path, dst_pdb)

            dedup_key = (pdb_id.lower(), partners, ",".join(sorted(m.strip() for m in valid_mut.split(","))))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            records.append({
                "pdb": pdb_id.lower(),
                "partners(A_B)": partners,
                "mutation": valid_mut,
                "ddG": ddg,
                "Source": "AB-BIND",
                "is_antibody": True,
            })

    # 2. Process SKEMPI 2.0
    sk_csv = "data/external/skempi2/skempi_v2.csv"
    if os.path.exists(sk_csv):
        sk_df = pd.read_csv(sk_csv, sep=";")
        for _, row in tqdm(sk_df.iterrows(), total=len(sk_df), desc="Validating SKEMPI 2.0"):
            raw_pdb = str(row["#Pdb"]).strip()
            parts = raw_pdb.split("_")
            if len(parts) < 3:
                continue
            pdb_id = parts[0].strip()
            partners = f"{parts[1].strip()}_{parts[2].strip()}"

            try:
                kd_mut = float(row["Affinity_mut_parsed"])
                kd_wt = float(row["Affinity_wt_parsed"])
            except Exception:
                continue
            if not (math.isfinite(kd_mut) and math.isfinite(kd_wt) and kd_mut > 0 and kd_wt > 0):
                continue

            temp = _parse_temp(row.get("Temperature"))
            ddg = R_KCAL * temp * math.log(kd_mut / kd_wt)
            if not math.isfinite(ddg):
                continue

            mut_cleaned = str(row.get("Mutation(s)_cleaned", "")).strip()
            mut_pdb = str(row.get("Mutation(s)_PDB", "")).strip()
            candidates = [mut_cleaned, mut_pdb]

            # Prefer RCSB official PDB first if local repo PDB fails, or try local first then RCSB fallback
            local_pdb = _find_local_pdb(pdb_id, [rcsb_dir, "data/pdbs", "data/external/ab_bind/PDBs"])
            valid_mut = _validate_row(protein_cache, local_pdb, partners, candidates) if local_pdb else None
            chosen_pdb = local_pdb

            if valid_mut is None:
                rcsb_pdb = _fetch_rcsb_pdb(pdb_id, rcsb_dir)
                if rcsb_pdb and rcsb_pdb != local_pdb:
                    valid_mut = _validate_row(protein_cache, rcsb_pdb, partners, candidates)
                    if valid_mut is not None:
                        chosen_pdb = rcsb_pdb

            if valid_mut is None or chosen_pdb is None:
                continue

            # Ensure cleaned_pdbs stores the exact PDB that validated this record
            dst_pdb = os.path.join(out_pdb_dir, f"{pdb_id.lower()}.pdb")
            if not os.path.exists(dst_pdb):
                shutil.copy(chosen_pdb, dst_pdb)
            else:
                # Re-validate against dst_pdb to prevent two numbering schemes colliding for the same pdb_id
                if _validate_row(protein_cache, dst_pdb, partners, [valid_mut]) is None:
                    continue

            hold_type = str(row.get("Hold_out_type", ""))
            is_ab = "AB/AG" in hold_type

            dedup_key = (pdb_id.lower(), partners, ",".join(sorted(m.strip() for m in valid_mut.split(","))))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            records.append({
                "pdb": pdb_id.lower(),
                "partners(A_B)": partners,
                "mutation": valid_mut,
                "ddG": ddg,
                "Source": "SKEMPI_2.0",
                "is_antibody": is_ab,
            })

    full_df = pd.DataFrame(records)
    full_df.to_csv(os.path.join(out_split_dir, "all_clean.csv"), index=False)

    # Group split by PDB (zero complex overlap between train / val / test), stratified by is_antibody
    rng = random.Random(42)
    pdb_meta = full_df.groupby("pdb")["is_antibody"].any().to_dict()
    ab_pdbs = sorted([k for k, v in pdb_meta.items() if v])
    other_pdbs = sorted([k for k, v in pdb_meta.items() if not v])
    rng.shuffle(ab_pdbs)
    rng.shuffle(other_pdbs)

    def _split_list(items, val_frac=0.12, test_frac=0.12):
        n = len(items)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        test_set = set(items[:n_test])
        val_set = set(items[n_test : n_test + n_val])
        train_set = set(items[n_test + n_val :])
        return train_set, val_set, test_set

    ab_tr, ab_va, ab_te = _split_list(ab_pdbs)
    ot_tr, ot_va, ot_te = _split_list(other_pdbs)

    train_pdbs = ab_tr | ot_tr
    val_pdbs = ab_va | ot_va
    test_pdbs = ab_te | ot_te

    assert not (train_pdbs & val_pdbs) and not (train_pdbs & test_pdbs) and not (val_pdbs & test_pdbs)

    train_df = full_df[full_df["pdb"].isin(train_pdbs)].reset_index(drop=True)
    val_df = full_df[full_df["pdb"].isin(val_pdbs)].reset_index(drop=True)
    test_df = full_df[full_df["pdb"].isin(test_pdbs)].reset_index(drop=True)
    ab_test_df = test_df[test_df["is_antibody"]].reset_index(drop=True)

    train_df.to_csv(os.path.join(out_split_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(out_split_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(out_split_dir, "test.csv"), index=False)
    ab_test_df.to_csv(os.path.join(out_split_dir, "antibody_test.csv"), index=False)

    print(f"\nCleaned dataset summary:")
    print(f"  all_clean.csv     : {len(full_df)} rows across {full_df['pdb'].nunique()} PDBs (antibody rows={full_df['is_antibody'].sum()})")
    print(f"  train.csv         : {len(train_df)} rows ({len(train_pdbs)} PDBs)")
    print(f"  val.csv           : {len(val_df)} rows ({len(val_pdbs)} PDBs)")
    print(f"  test.csv          : {len(test_df)} rows ({len(test_pdbs)} PDBs)")
    print(f"  antibody_test.csv : {len(ab_test_df)} rows ({ab_test_df['pdb'].nunique()} PDBs)")


if __name__ == "__main__":
    main()
