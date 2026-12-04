import argparse
import asyncio
import copy
import io
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from fastapi import HTTPException, UploadFile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from optimize import identify_interface_residues, optimize_position, predict_mutations_batch, run_alanine_scan
from scripts.developability import assess_developability
from scripts.evaluate_pretrained import compute_calibration_metrics
from scripts.model import Decoder, load_torch_file
from scripts.process_input import (
    MutationMismatchError,
    Proteins,
    completize,
    get_chains_dict,
    parse_chains_info,
    parse_single_mutation,
)
import server


def _pdb_atom_line(serial: int, atom_name: str, res_name: str, chain: str, res_seq: int, icode: str, x: float, y: float, z: float) -> str:
    return (
        f"ATOM  {serial:5d} {atom_name:<4s} {res_name:>3s} {chain:1s}{res_seq:4d}{icode:1s}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {atom_name.strip()[0]:>2s}\n"
    )


def _write_synthetic_pdb(lines: list[str]) -> str:
    fd, path = tempfile.mkstemp(suffix=".pdb")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.writelines(lines)
        f.write("END\n")
    return path


class TestParsingAndEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protein_1a22 = Proteins("data/pdbs/1a22.pdb", "A_B")
        cls.protein_2b2x = Proteins("data/2B2X.pdb", "HL_A")

    def test_parse_single_mutation_formats(self):
        self.assertEqual(parse_single_mutation("FA25L"), ("F", "A", 25, "", "L"))
        self.assertEqual(parse_single_mutation("FA25AL"), ("F", "A", 25, "A", "L"))
        self.assertEqual(parse_single_mutation("C:D101A"), ("D", "C", 101, "", "A"))
        self.assertEqual(parse_single_mutation("H:Y-5BS"), ("Y", "H", -5, "B", "S"))
        with self.assertRaises(ValueError):
            parse_single_mutation("INVALID")

    def test_parse_chains_info_validation(self):
        self.assertEqual(parse_chains_info("HL_A"), ("HL", "A"))
        for bad in ["", "AB", "A_", "_B", "A_B_C"]:
            with self.assertRaises(ValueError):
                parse_chains_info(bad)

    def test_insertion_codes_parsing_and_non_mutating_coords(self):
        # Synthetic PDB with insertion code 10A on chain A close to chain B
        lines = []
        serial = 1
        # Chain A: res 9 (ALA), res 10 (PHE), res 10A (TYR), res 11 (GLY)
        for res_seq, icode, resn, offset in [
            (9, " ", "ALA", 0.0),
            (10, " ", "PHE", 3.8),
            (10, "A", "TYR", 7.6),
            (11, " ", "GLY", 11.4),
        ]:
            for aname, dx, dy, dz in [("N", 0.0, 0.0, 0.0), ("CA", 1.4, 0.0, 0.0), ("C", 2.0, 1.2, 0.0), ("O", 1.5, 2.3, 0.0)]:
                lines.append(_pdb_atom_line(serial, aname, resn, "A", res_seq, icode, offset + dx, dy, dz))
                serial += 1
        # Chain B within 4 A of chain A
        for res_seq, resn, offset in [(1, "ASP", 3.8), (2, "LYS", 7.6)]:
            for aname, dx, dy, dz in [("N", 0.0, 3.2, 0.0), ("CA", 1.4, 3.2, 0.0), ("C", 2.0, 4.4, 0.0), ("O", 1.5, 5.5, 0.0)]:
                lines.append(_pdb_atom_line(serial, aname, resn, "B", res_seq, " ", offset + dx, dy, dz))
                serial += 1

        pdb_path = _write_synthetic_pdb(lines)
        try:
            prot = Proteins(pdb_path, "A_B")
            self.assertIn("residues_icode", prot.complex["A"])
            self.assertIn("A", prot.complex["A"]["residues_icode"][10])
            self.assertEqual(prot.complex["A"]["residues_icode"][10]["A"]["aa_name"], "Y")

            snapshot = copy.deepcopy(prot.complex["A"]["coords"])
            mut_pairs = get_chains_dict("YA10AL", prot.complex)
            # Original cached coords must remain untouched
            self.assertEqual(prot.complex["A"]["coords"], snapshot)
            # Mutated sequence should have L at pos 10
            idx10 = prot.complex["A"]["seq_index"].index(10)
            self.assertEqual(mut_pairs[0]["mut_seq"][idx10], "L")
        finally:
            os.remove(pdb_path)

    def test_multiple_simultaneous_mutations(self):
        # Cross-chain 5-mutation input on 2B2X (chains H, L, A)
        mut_str = "VH50T,EH64K,FH99W,QL28S,YL52N"
        pairs = get_chains_dict(mut_str, copy.deepcopy(self.protein_2b2x.complex))
        self.assertEqual(len(pairs), 3)
        feats = completize(pairs, esm=None)
        self.assertEqual(feats[0].shape[0], 1)
        self.assertEqual(feats[0].shape[1], 3)

        dev = assess_developability(self.protein_2b2x.complex, mut_str)
        self.assertIn(dev["risk_level"], {"low", "moderate", "high"})

    def test_empty_interface_distant_chains(self):
        # Two chains separated by 60 A -> empty interface
        lines = []
        serial = 1
        for res_seq in [1, 2, 3]:
            for aname, dx, dy in [("N", 0.0, 0.0), ("CA", 1.4, 0.0), ("C", 2.0, 1.2), ("O", 1.5, 2.3)]:
                lines.append(_pdb_atom_line(serial, aname, "ALA", "A", res_seq, " ", res_seq * 3.8 + dx, dy, 0.0))
                serial += 1
        for res_seq in [1, 2, 3]:
            for aname, dx, dy in [("N", 0.0, 0.0), ("CA", 1.4, 0.0), ("C", 2.0, 1.2), ("O", 1.5, 2.3)]:
                lines.append(_pdb_atom_line(serial, aname, "GLY", "B", res_seq, " ", res_seq * 3.8 + dx, dy + 60.0, 0.0))
                serial += 1

        pdb_path = _write_synthetic_pdb(lines)
        try:
            prot = Proteins(pdb_path, "A_B")
            self.assertEqual(identify_interface_residues(prot, "A_B", distance_threshold=5.0), [])
            ckpt = load_torch_file("ckpt/pre-trained_model.pt", map_location="cpu")
            model = Decoder(argparse.Namespace(**ckpt["config"]))
            model.eval()
            self.assertEqual(run_alanine_scan(model, prot, "A_B", torch.device("cpu")), [])
        finally:
            os.remove(pdb_path)

    def test_unusual_pdb_negative_resseq_missing_o_and_hetatm(self):
        # Negative residue numbers, missing 'O' atom, and a HETATM ligand line
        lines = []
        serial = 1
        for res_seq, resn, omit_o in [(-2, "ALA", False), (-1, "PHE", True), (2, "GLY", False)]:
            for aname, dx, dy in [("N", 0.0, 0.0), ("CA", 1.4, 0.0), ("C", 2.0, 1.2), ("O", 1.5, 2.3)]:
                if omit_o and aname == "O":
                    continue
                lines.append(_pdb_atom_line(serial, aname, resn, "A", res_seq, " ", (res_seq + 3) * 3.8 + dx, dy, 0.0))
                serial += 1
        lines.append(
            f"HETATM{serial:5d}  C1  LIG A 900       5.000   5.000   5.000  1.00 30.00           C\n"
        )
        serial += 1
        for res_seq, resn in [(10, "ASP"), (11, "LYS")]:
            for aname, dx, dy in [("N", 0.0, 3.0), ("CA", 1.4, 3.0), ("C", 2.0, 4.2), ("O", 1.5, 5.3)]:
                lines.append(_pdb_atom_line(serial, aname, resn, "B", res_seq, " ", res_seq * 0.5 + dx, dy, 0.0))
                serial += 1

        pdb_path = _write_synthetic_pdb(lines)
        try:
            prot = Proteins(pdb_path, "A_B")
            self.assertIn(-2, prot.complex["A"]["seq_index"])
            self.assertIn(-1, prot.complex["A"]["seq_index"])
            # Missing 'O' atom defaults to [0.0, 0.0, 0.0]
            idx_neg1 = prot.complex["A"]["seq_index"].index(-1)
            self.assertEqual(prot.complex["A"]["coords"]["O"][idx_neg1], [0.0, 0.0, 0.0])
            # Mutate negative residue index -1
            pairs = get_chains_dict("FA-1W", copy.deepcopy(prot.complex))
            self.assertEqual(pairs[0]["mut_seq"][idx_neg1], "W")
        finally:
            os.remove(pdb_path)

    def test_structural_context_and_mismatch_error(self):
        with self.assertRaises(MutationMismatchError):
            get_chains_dict("AA25L", self.protein_1a22.complex)

        ctx = self.protein_1a22.get_structural_context("A", 25, "A_B")
        self.assertIsNotNone(ctx)
        self.assertTrue(ctx["is_interface"])
        self.assertLessEqual(ctx["distance_to_antigen"], 5.0)

        contacts = self.protein_1a22.get_partner_contacts("A", 25, "A_B", radius=5.0)
        self.assertGreater(len(contacts), 0)
        self.assertEqual(contacts[0]["chain"], "B")


class TestDevelopabilityAndCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protein_1a22 = Proteins("data/pdbs/1a22.pdb", "A_B")

    def test_unpaired_cys_and_charge_shift(self):
        cys = assess_developability(self.protein_1a22.complex, "FA25C")
        self.assertEqual(cys["risk_level"], "high")
        self.assertTrue(any("Unpaired Cys" in f for f in cys["flags"]))

        lys = assess_developability(self.protein_1a22.complex, "FA25K")
        self.assertEqual(lys["delta_charge"], 1.0)

    def test_steric_clash_and_cavity_heuristics(self):
        # Find a real Ala/Gly position and Trp/Phe/Tyr position on chain A for 1a22
        seq_a = self.protein_1a22.complex["A"]["sequence"]
        idx_a = self.protein_1a22.complex["A"]["seq_index"]
        small_pos = next((pos for aa, pos in zip(seq_a, idx_a) if aa in {"G", "A", "S"}), None)
        large_pos = next((pos for aa, pos in zip(seq_a, idx_a) if aa in {"F", "Y", "W"}), None)
        self.assertIsNotNone(small_pos)
        self.assertIsNotNone(large_pos)

        small_wt = seq_a[idx_a.index(small_pos)]
        clash = assess_developability(
            self.protein_1a22.complex,
            f"{small_wt}A{small_pos}W",
            min_distance_to_antigen=3.2,
        )
        self.assertGreater(clash["delta_volume"], 90.0)
        self.assertEqual(clash["risk_level"], "high")
        self.assertTrue(any("steric clash" in f.lower() for f in clash["flags"]))

        large_wt = seq_a[idx_a.index(large_pos)]
        cavity = assess_developability(self.protein_1a22.complex, f"{large_wt}A{large_pos}G")
        self.assertLess(cavity["delta_volume"], -70.0)
        self.assertTrue(any("cavity loss" in f.lower() for f in cavity["flags"]))

    def test_calibration_metrics(self):
        y_true = np.array([0.0, 0.2, 1.0, 2.5, 4.0, 5.0])
        y_pred = np.array([0.05, 0.25, 0.8, 1.9, 2.8, 3.0])
        y_std = np.array([0.1, 0.15, 0.3, 0.7, 1.3, 2.1])
        cal = compute_calibration_metrics(y_true, y_pred, y_std)
        self.assertGreater(cal["uncertainty_abs_error_pcc"], 0.9)
        self.assertTrue(cal["high_uncertainty_has_higher_mae"])
        self.assertEqual(len(cal["tertiles"]), 3)


class TestModelProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ckpt = load_torch_file("ckpt/pre-trained_model.pt", map_location="cpu")
        cls.model = Decoder(argparse.Namespace(**ckpt["config"]))
        cls.model.load_state_dict(ckpt["model_state"], strict=False)
        cls.model.eval()
        cls.protein = Proteins("data/pdbs/1a22.pdb", "A_B")

    def test_strict_antisymmetry_and_silent_mutation_zero(self):
        # Silent mutation FA25F must evaluate to exact 0.0
        X_s, oS_s, mS_s, L_s, M_s, _ = completize(get_chains_dict("FA25F", copy.deepcopy(self.protein.complex)), esm=None)
        with torch.no_grad():
            ddg_silent = self.model(X_s, oS_s, mS_s, L_s, M_s, None).item()
        self.assertAlmostEqual(ddg_silent, 0.0, places=5)

        # Forward vs reverse swap must satisfy ddG(WT->Mut) == -ddG(Mut->WT) strictly
        feats = completize(get_chains_dict("FA25L", copy.deepcopy(self.protein.complex)), esm=None)
        X, oS, mS, L, M, _ = feats
        with torch.no_grad():
            ddg_fwd = self.model(X, oS, mS, L, M, None).item()
            ddg_rev = self.model(X, mS, oS, L, M, None).item()
        self.assertAlmostEqual(ddg_fwd, -ddg_rev, places=5)

        # Multi-mutation batch equivalence
        muts = ["FA25L", "FA25W", "FA25A"]
        batch_res = predict_mutations_batch(self.model, self.protein.complex, torch.device("cpu"), muts)
        self.assertEqual(len(batch_res), 3)
        self.assertAlmostEqual(batch_res[0]["ddg"], ddg_fwd, places=4)

    def test_mc_dropout_and_alanine_scan(self):
        res = optimize_position(
            self.model, self.protein.complex, None, torch.device("cpu"), "A:25", top_k=5, mc_samples=3
        )
        self.assertEqual(len(res), 5)
        self.assertIn("ddg_std", res[0])
        self.assertGreaterEqual(res[0]["ddg_std"], 0.0)

        # Verify uncertainty_scale linearly scales calibrated ddg_std
        orig_scale = getattr(self.model, "uncertainty_scale", 1.0)
        try:
            self.model.uncertainty_scale = 1.0
            torch.manual_seed(7)
            r1 = predict_mutations_batch(self.model, self.protein.complex, torch.device("cpu"), ["FA25L"], mc_samples=4)[0]
            self.model.uncertainty_scale = 10.0
            torch.manual_seed(7)
            r2 = predict_mutations_batch(self.model, self.protein.complex, torch.device("cpu"), ["FA25L"], mc_samples=4)[0]
            self.assertAlmostEqual(r2["ddg_std"], r1["ddg_std"] * 10.0, places=4)
        finally:
            self.model.uncertainty_scale = orig_scale

        # Verify cached ESM mode preserves antisymmetry & silent zero
        esm_cfg = argparse.Namespace(
            esm="cached", esm_dim=32, uncertainty_scale=1.0, batch_tokens=70, L_max=64,
            depth=2, vocab_size=21, block_size=32, num_rbf=8, pos_dims=16,
            k_neighbors=9, hidden_size=32, dropout=0.1, seq_neighbors=30,
        )
        esm_model = Decoder(esm_cfg)
        esm_model.eval()
        X, _, _, L, M, _ = completize(get_chains_dict("FA25L", copy.deepcopy(self.protein.complex)), esm=None)
        emb_wt = torch.randn(1, X.size(1), X.size(2), 32)
        emb_mut = torch.randn(1, X.size(1), X.size(2), 32)
        with torch.no_grad():
            self.assertAlmostEqual(esm_model(X, emb_wt, emb_wt, L, M, None).item(), 0.0, places=5)
            fwd = esm_model(X, emb_wt, emb_mut, L, M, None).item()
            rev = esm_model(X, emb_mut, emb_wt, L, M, None).item()
        self.assertAlmostEqual(fwd, -rev, places=5)

        hotspots = run_alanine_scan(self.model, self.protein, "A_B", torch.device("cpu"))
        self.assertGreater(len(hotspots), 0)
        self.assertGreaterEqual(hotspots[0]["ddg"], hotspots[-1]["ddg"])


class TestServerAPIAndProtections(unittest.TestCase):
    def test_sanitize_filename_and_upload_content_guards(self):
        for bad in ["../secret.pdb", "sub/a.pdb", "bad.txt", "", "..", ".hidden.pdb", "bad name?.pdb"]:
            with self.assertRaises(HTTPException) as ctx:
                server.sanitize_pdb_filename(bad)
            self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(server.sanitize_pdb_filename("1a22.pdb"), "1a22.pdb")

        # Binary / empty / non-ATOM uploads must be rejected
        for bad_bytes in [b"", b"\x00\x01\x02binary", b"HEADER JUST TEXT NO ATOMS\nEND\n"]:
            with self.assertRaises(HTTPException) as ctx:
                server.validate_pdb_bytes(bad_bytes)
            self.assertEqual(ctx.exception.status_code, 400)

    def test_upload_oversize_and_chain_role_changes(self):
        async def _run():
            async with server.lifespan(server.app):
                # Oversize upload test
                orig_limit = server.MAX_UPLOAD_BYTES
                try:
                    server.MAX_UPLOAD_BYTES = 100
                    big_upload = UploadFile(filename="too_big.pdb", file=io.BytesIO(b"ATOM  " * 40))
                    with self.assertRaises(HTTPException) as ctx:
                        server.upload_pdb(file=big_upload, chains="A_B")
                    self.assertEqual(ctx.exception.status_code, 413)
                finally:
                    server.MAX_UPLOAD_BYTES = orig_limit

                # Upload without explicit chains auto-infers HL_A
                hl_lines = []
                serial = 1
                for chain_id, y_off in [("H", 0.0), ("L", 3.5), ("A", 7.0)]:
                    for aname, dx, dy in [("N", 0.0, 0.0), ("CA", 1.4, 0.0), ("C", 2.0, 1.2), ("O", 1.5, 2.3)]:
                        hl_lines.append(_pdb_atom_line(serial, aname, "ALA", chain_id, 1, " ", dx, y_off + dy, 0.0))
                        serial += 1
                hl_name = "ci_infer_hla.pdb"
                hl_upload = UploadFile(filename=hl_name, file=io.BytesIO("".join(hl_lines).encode("utf-8")))
                try:
                    inferred_up = server.upload_pdb(file=hl_upload, chains=None)
                    self.assertEqual(inferred_up["chains"], "HL_A")
                finally:
                    (server.UPLOAD_DIR / hl_name).unlink(missing_ok=True)
                    with server.CACHE_LOCK:
                        for k in [k for k in server.PROTEINS_OBJ_CACHE if k[0] == hl_name]:
                            del server.PROTEINS_OBJ_CACHE[k]

                # Chain-role swap (A_B -> B_A) updates interface positions & cache
                insp_ab = server.inspect_structure("1a22.pdb", chains="A_B")
                insp_ba = server.inspect_structure("1a22.pdb", chains="B_A")
                self.assertEqual(insp_ab["suggested_chains"], "A_B")
                self.assertEqual(insp_ba["suggested_chains"], "B_A")
                self.assertTrue(all(p.startswith("A:") for p in insp_ab["interface_positions"]))
                self.assertTrue(all(p.startswith("B:") for p in insp_ba["interface_positions"]))
                self.assertIn(("1a22.pdb", "B_A"), server.PROTEINS_OBJ_CACHE)

                # Multi-mutation explain endpoint
                exp_multi = server.explain_prediction(
                    server.ExplainRequest(filename="2B2X.pdb", mutation="VH50T,QL28S", chains="HL_A")
                )
                self.assertEqual(len(exp_multi["contexts"]), 2)

                # Missing job returns 404
                with self.assertRaises(HTTPException) as missing_job:
                    server.get_screen_status("nonexistent")
                self.assertEqual(missing_job.exception.status_code, 404)

                # Invalid RCSB PDB ID rejects cleanly with 400
                for bad_id in ["", "123", "TOO_LONG", "12$%"]:
                    with self.assertRaises(HTTPException) as bad_req:
                        server.fetch_rcsb_pdb(server.FetchPdbRequest(pdb_id=bad_id))
                    self.assertEqual(bad_req.exception.status_code, 400)

                # Benchmarks expose m305, antibody_test, and test splits when present
                bench = server.get_benchmarks()
                self.assertTrue(bench["available"])
                self.assertIn("m305", bench["splits"])
                self.assertIn("antibody_test", bench["splits"])
                self.assertIn("test", bench["splits"])

                # Health, model-info, and structures endpoints
                health = server.health_check()
                self.assertEqual(health["status"], "ok")
                self.assertTrue(health["model_loaded"])
                minfo = server.model_info()
                self.assertIn("config", minfo)
                structs = server.list_structures()
                self.assertGreater(len(structs["structures"]), 0)

                # Single-site optimization endpoint
                single = server.optimize_single(
                    server.SingleOptRequest(filename="1a22.pdb", position="A:25", chains="A_B")
                )
                self.assertEqual(len(single["results"]), 19)
                self.assertIn("developability", single["results"][0])

                # Multi-site combinatorial endpoint
                multi = server.optimize_multi(
                    server.MultiOptRequest(filename="1a22.pdb", positions=["A:25", "A:26"], top_k=2, chains="A_B")
                )
                self.assertEqual(len(multi["results"]), 4)

                # Alanine scan endpoint
                ala = server.optimize_alanine_scan(
                    server.AlanineScanRequest(filename="1a22.pdb", chains="A_B")
                )
                self.assertGreater(len(ala["results"]), 0)

                # Async screen job start + polling with full matrix_results (use compact 12-residue PDB so CPU CI runs <2s)
                tiny_lines = []
                serial = 1
                for res_seq in range(1, 7):
                    for aname, dx, dy in [("N", 0.0, 0.0), ("CA", 1.4, 0.0), ("C", 2.0, 1.2), ("O", 1.5, 2.3)]:
                        tiny_lines.append(_pdb_atom_line(serial, aname, "PHE", "A", res_seq, " ", res_seq * 3.8 + dx, dy, 0.0))
                        serial += 1
                for res_seq in range(1, 7):
                    for aname, dx, dy in [("N", 0.0, 3.2), ("CA", 1.4, 3.2), ("C", 2.0, 4.4), ("O", 1.5, 5.5)]:
                        tiny_lines.append(_pdb_atom_line(serial, aname, "ALA", "B", res_seq, " ", res_seq * 3.8 + dx, dy, 0.0))
                        serial += 1
                tiny_name = "ci_tiny_screen.pdb"
                tiny_upload = UploadFile(filename=tiny_name, file=io.BytesIO("".join(tiny_lines).encode("utf-8")))
                up_res = server.upload_pdb(file=tiny_upload, chains="A_B")
                self.assertEqual(up_res["filename"], tiny_name)
                try:
                    started = server.start_optimize_screen(
                        server.ScreenRequest(filename=tiny_name, chains="A_B")
                    )
                    self.assertIn("job_id", started)
                    job_id = started["job_id"]
                    job_status = None
                    for _ in range(300):
                        job_status = server.get_screen_status(job_id)
                        if job_status["status"] in {"completed", "error"}:
                            break
                        await asyncio.sleep(0.1)
                    self.assertIsNotNone(job_status)
                    self.assertEqual(job_status["status"], "completed")
                    self.assertEqual(len(job_status["results"]), 100)
                    self.assertEqual(len(job_status["matrix_results"]), 114)
                finally:
                    (server.UPLOAD_DIR / tiny_name).unlink(missing_ok=True)
                    with server.CACHE_LOCK:
                        for k in [k for k in server.PROTEINS_OBJ_CACHE if k[0] == tiny_name]:
                            del server.PROTEINS_OBJ_CACHE[k]

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
