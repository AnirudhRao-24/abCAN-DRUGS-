import argparse
import asyncio
import copy
import os
import sys
import unittest

import torch
from fastapi import HTTPException

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from optimize import optimize_position, predict_mutations_batch, run_alanine_scan
from scripts.developability import assess_developability
from scripts.model import Decoder
from scripts.process_input import (
    MutationMismatchError,
    Proteins,
    completize,
    get_chains_dict,
    parse_chains_info,
    parse_single_mutation,
)
import server


class TestParsingAndStructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protein_1a22 = Proteins("data/pdbs/1a22.pdb", "A_B")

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

    def test_non_mutating_coords_and_mismatch_error(self):
        snapshot = copy.deepcopy(self.protein_1a22.complex["A"]["coords"])
        _ = get_chains_dict("FA25L", self.protein_1a22.complex)
        self.assertEqual(self.protein_1a22.complex["A"]["coords"], snapshot)

        with self.assertRaises(MutationMismatchError):
            get_chains_dict("AA25L", self.protein_1a22.complex)

    def test_structural_context_and_partner_contacts(self):
        ctx = self.protein_1a22.get_structural_context("A", 25, "A_B")
        self.assertIsNotNone(ctx)
        self.assertTrue(ctx["is_interface"])
        self.assertLessEqual(ctx["distance_to_antigen"], 5.0)

        contacts = self.protein_1a22.get_partner_contacts("A", 25, "A_B", radius=5.0)
        self.assertGreater(len(contacts), 0)
        self.assertEqual(contacts[0]["chain"], "B")


class TestDevelopability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protein_1a22 = Proteins("data/pdbs/1a22.pdb", "A_B")

    def test_unpaired_cys_and_charge_shift(self):
        cys = assess_developability(self.protein_1a22.complex, "FA25C")
        self.assertEqual(cys["risk_level"], "high")
        self.assertTrue(any("Unpaired Cys" in f for f in cys["flags"]))

        lys = assess_developability(self.protein_1a22.complex, "FA25K")
        self.assertEqual(lys["delta_charge"], 1.0)


class TestModelProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ckpt = torch.load("ckpt/pre-trained_model.pt", map_location="cpu")
        cls.model = Decoder(argparse.Namespace(**ckpt["config"]))
        cls.model.load_state_dict(ckpt["model_state"], strict=False)
        cls.model.eval()
        cls.protein = Proteins("data/pdbs/1a22.pdb", "A_B")

    def test_antisymmetry_and_batch_equivalence(self):
        feats = completize(get_chains_dict("FA25L", copy.deepcopy(self.protein.complex)), esm=None)
        X, oS, mS, L, M, _ = feats
        with torch.no_grad():
            ddg_fwd = self.model(X, oS, mS, L, M, None).item()
            ddg_rev = self.model(X, mS, oS, L, M, None).item()
        # The MLP difference before self.project is antisymmetric, so WT->Mut and Mut->WT flip sign
        self.assertLess(ddg_fwd, 0.0)
        self.assertGreater(ddg_rev, 0.0)
        self.assertLess(abs(ddg_fwd + ddg_rev), 0.5)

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

        hotspots = run_alanine_scan(self.model, self.protein, "A_B", torch.device("cpu"))
        self.assertGreater(len(hotspots), 0)
        self.assertGreaterEqual(hotspots[0]["ddg"], hotspots[-1]["ddg"])


class TestServerAPI(unittest.TestCase):
    def test_sanitize_filename_blocks_traversal(self):
        for bad in ["../secret.pdb", "sub/a.pdb", "bad.txt", "", ".."]:
            with self.assertRaises(HTTPException) as ctx:
                server.sanitize_pdb_filename(bad)
            self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(server.sanitize_pdb_filename("1a22.pdb"), "1a22.pdb")

    def test_endpoints_in_process(self):
        async def _run():
            async with server.lifespan(server.app):
                health = server.health_check()
                self.assertTrue(health["model_loaded"])

                structs = server.list_structures()
                self.assertGreater(len(structs["structures"]), 300)

                insp = server.inspect_structure("2B2X.pdb")
                self.assertEqual(insp["suggested_chains"], "HL_A")

                single = server.optimize_single(
                    server.SingleOptRequest(filename="1a22.pdb", position="A:25", chains="A_B", mc_samples=2)
                )
                self.assertEqual(len(single["results"]), 19)
                self.assertIn("developability", single["results"][0])

                exp = server.explain_prediction(
                    server.ExplainRequest(filename="1a22.pdb", mutation="FA25L", chains="A_B")
                )
                self.assertGreater(len(exp["contexts"][0]["partner_contacts"]), 0)

                bench = server.get_benchmarks()
                self.assertIn("available", bench)

                with self.assertRaises(HTTPException) as missing_job:
                    server.get_screen_status("nonexistent")
                self.assertEqual(missing_job.exception.status_code, 404)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
