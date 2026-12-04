from collections import OrderedDict
from contextlib import asynccontextmanager
import argparse
import itertools
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import List, Optional
import urllib.error
import urllib.request
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import pandas as pd
import torch
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

from optimize import (
    identify_interface_residues,
    optimize_position,
    predict_mutations_batch,
    run_alanine_scan,
)
from scripts.developability import assess_developability
from scripts.model import Decoder, load_torch_file
from scripts.process_input import Proteins, parse_chains_info, parse_single_mutation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("abcan.server")

UPLOAD_DIR = Path(os.environ.get("ABCAN_UPLOAD_DIR", "uploads")).resolve()
DATA_DIR = Path(os.environ.get("ABCAN_DATA_DIR", "data")).resolve()
PDB_LIBRARY_DIR = (DATA_DIR / "pdbs").resolve()
DEFAULT_PDB_SRC = PDB_LIBRARY_DIR / "1a22.pdb"
CKPT_PATH = Path(os.environ.get("ABCAN_CKPT", "ckpt/pre-trained_model.pt"))
FEATURED_PDBS = {"1a22.pdb", "2b2x.pdb", "1ahw.pdb", "1bj1.pdb", "1cz8.pdb"}

API_HOST = os.environ.get("ABCAN_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("ABCAN_PORT", "8000"))
MAX_UPLOAD_BYTES = int(float(os.environ.get("ABCAN_MAX_UPLOAD_MB", "20")) * 1024 * 1024)
MAX_CACHE_STRUCTURES = int(os.environ.get("ABCAN_CACHE_MAX_STRUCTURES", "32"))
MAX_SCREEN_JOBS = int(os.environ.get("ABCAN_MAX_SCREEN_JOBS", "50"))
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ABCAN_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if o.strip()
]

_SAFE_PDB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.pdb$", re.IGNORECASE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL = None
MODEL_CONFIG: dict = {}
TRAINING_METADATA: dict = {}
MODEL_LOCK = threading.Lock()
PDB_PRESETS: dict[str, str] = {}

# Bounded LRU cache of parsed Proteins objects keyed by (safe_filename, chains)
PROTEINS_OBJ_CACHE: OrderedDict[tuple[str, str], Proteins] = OrderedDict()
LAST_CHAINS_BY_FILE: dict[str, str] = {}
CACHE_LOCK = threading.Lock()

# Background screening job registry
SCREEN_JOBS: OrderedDict[str, dict] = OrderedDict()
SCREEN_JOBS_LOCK = threading.Lock()


def sanitize_pdb_filename(filename: str) -> str:
    """Validate and return a safe PDB basename confined to UPLOAD_DIR."""
    if not filename or filename in {".", ".."} or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    name = Path(filename).name
    if name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Filename must not contain path separators.")
    if not _SAFE_PDB_NAME_RE.match(name):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDB filename. Use alphanumeric characters, '.', '_', or '-' ending in .pdb.",
        )
    resolved = (UPLOAD_DIR / name).resolve()
    if resolved.parent != UPLOAD_DIR:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    return name


def validate_pdb_bytes(raw_bytes: bytes) -> None:
    """Ensure uploaded content is readable text containing PDB ATOM/HETATM records."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDB file is empty.")
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="Uploaded file is not valid text.")
    if "\x00" in text:
        raise HTTPException(status_code=400, detail="Binary content is not allowed in .pdb uploads.")
    if not any(line.startswith(("ATOM  ", "HETATM")) for line in text.splitlines()):
        raise HTTPException(status_code=400, detail="Uploaded file does not contain any PDB ATOM/HETATM records.")


def load_model():
    global MODEL, MODEL_CONFIG, TRAINING_METADATA
    if MODEL is None:
        if not CKPT_PATH.exists():
            raise FileNotFoundError(f"Checkpoint not found at {CKPT_PATH}")
        ckpt = load_torch_file(str(CKPT_PATH), map_location=device)
        MODEL_CONFIG = dict(ckpt["config"])
        TRAINING_METADATA = dict(ckpt.get("training_metadata", {}))
        config = argparse.Namespace(**MODEL_CONFIG)
        MODEL = Decoder(config).to(device)
        MODEL.load_state_dict(ckpt["model_state"], strict=False)
        MODEL.uncertainty_scale = float(ckpt.get("uncertainty_scale", MODEL_CONFIG.get("uncertainty_scale", 1.0)))
        MODEL.eval()
        logger.info("Loaded abCAN model from %s on %s (uncertainty_scale=%.4f)", CKPT_PATH, device, MODEL.uncertainty_scale)


def _load_pdb_presets():
    global PDB_PRESETS
    presets: dict[str, str] = {}
    csv_files = [
        DATA_DIR / "M305.csv",
        DATA_DIR / "splits" / "train.csv",
        DATA_DIR / "splits" / "val.csv",
        DATA_DIR / "splits" / "test.csv",
    ]
    for csv_path in csv_files:
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path, usecols=["pdb", "partners(A_B)"])
            for _, row in df.drop_duplicates().iterrows():
                pdb_key = str(row["pdb"]).strip().lower()
                partners = str(row["partners(A_B)"]).strip()
                if pdb_key and "_" in partners:
                    presets.setdefault(pdb_key, partners)
        except Exception as exc:
            logger.warning("Could not load presets from %s: %s", csv_path, exc)
    PDB_PRESETS = presets


def _find_library_pdb(safe_name: str) -> Optional[Path]:
    target_lower = safe_name.lower()
    for directory in (DATA_DIR, PDB_LIBRARY_DIR):
        if not directory.exists():
            continue
        direct = directory / safe_name
        if direct.is_file():
            return direct
        for entry in directory.iterdir():
            if entry.is_file() and entry.name.lower() == target_lower:
                return entry
    return None


def ensure_pdb_in_uploads(filename: str) -> tuple[str, Path]:
    """Ensure a requested PDB from uploads or the bundled PDB library is staged in UPLOAD_DIR."""
    safe_name = sanitize_pdb_filename(filename)
    dst = UPLOAD_DIR / safe_name
    if dst.exists():
        return safe_name, dst

    src = _find_library_pdb(safe_name)
    if src is not None:
        shutil.copy(str(src), str(dst))
        return safe_name, dst

    raise HTTPException(status_code=404, detail=f"PDB file '{safe_name}' not found.")


def get_or_parse_protein(filename: str, chains: Optional[str] = None) -> tuple[str, str, Proteins]:
    """Return a cached Proteins object, re-parsing automatically if chains changed."""
    safe_name, pdb_path = ensure_pdb_in_uploads(filename)
    with CACHE_LOCK:
        effective_chains = (chains or LAST_CHAINS_BY_FILE.get(safe_name) or "A_B").strip()
        parse_chains_info(effective_chains)
        cache_key = (safe_name, effective_chains)
        if cache_key in PROTEINS_OBJ_CACHE:
            PROTEINS_OBJ_CACHE.move_to_end(cache_key)
            LAST_CHAINS_BY_FILE[safe_name] = effective_chains
            return safe_name, effective_chains, PROTEINS_OBJ_CACHE[cache_key]

    protein = Proteins(str(pdb_path), effective_chains)
    with CACHE_LOCK:
        PROTEINS_OBJ_CACHE[cache_key] = protein
        PROTEINS_OBJ_CACHE.move_to_end(cache_key)
        while len(PROTEINS_OBJ_CACHE) > MAX_CACHE_STRUCTURES:
            PROTEINS_OBJ_CACHE.popitem(last=False)
        LAST_CHAINS_BY_FILE[safe_name] = effective_chains
    return safe_name, effective_chains, protein


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _load_pdb_presets()
    load_model()
    if DEFAULT_PDB_SRC.exists():
        try:
            get_or_parse_protein("1a22.pdb", "A_B")
            logger.info("Pre-cached default structure 1a22.pdb (A_B)")
        except Exception as exc:
            logger.warning("Failed to pre-cache default structure 1a22.pdb: %s", exc)
    yield


app = FastAPI(title="abCAN-DRUGS API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok", "device": str(device), "model_loaded": MODEL is not None}


@app.get("/model-info")
def model_info():
    with CACHE_LOCK:
        cached = [{"filename": f, "chains": c} for f, c in PROTEINS_OBJ_CACHE.keys()]
    return {
        "device": str(device),
        "checkpoint": str(CKPT_PATH),
        "config": MODEL_CONFIG,
        "training_metadata": TRAINING_METADATA or None,
        "cached_structures": cached,
    }


def _load_benchmark_entry(stem: str):
    metrics_path = Path(f"results/{stem}_metrics.json")
    preds_path = Path(f"results/{stem}.csv")
    if not metrics_path.exists() or not preds_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    df = pd.read_csv(preds_path)
    points = []
    for _, r in df.iterrows():
        pt = {
            "pdb": str(r["pdb"]),
            "mutation": str(r["mutation"]),
            "true": round(float(r["True_ddG"]), 3),
            "pred": round(float(r["Pred_ddG"]), 3),
        }
        if "Pred_std" in df.columns and pd.notna(r.get("Pred_std")):
            pt["std"] = round(float(r["Pred_std"]), 3)
        points.append(pt)
    return {"summary": summary, "points": points}


@app.get("/benchmarks")
def get_benchmarks():
    """Return saved M305, unseen antibody holdout, and general test metrics & calibration."""
    try:
        m305_entry = _load_benchmark_entry("m305_predictions")
        ab_test_entry = _load_benchmark_entry("ab_test_predictions") or _load_benchmark_entry("improved_ab_test")
        test_entry = _load_benchmark_entry("test_predictions")
        primary = m305_entry or ab_test_entry or test_entry
        if primary is None:
            return {"available": False}
        return {
            "available": True,
            "summary": primary["summary"],
            "points": primary["points"],
            "splits": {
                "m305": m305_entry,
                "antibody_test": ab_test_entry,
                "test": test_entry,
            },
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _infer_default_chains_from_bytes(raw_bytes: bytes, pdb_key: str, requested_chains: Optional[str]) -> str:
    """Resolve valid partner chain assignment (e.g. 'HL_A' or first_second) for raw PDB bytes."""
    if requested_chains and "_" in requested_chains.strip():
        return requested_chains.strip()
    if pdb_key.lower() in PDB_PRESETS:
        return PDB_PRESETS[pdb_key.lower()]

    chains_found = []
    seen = set()
    for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  ") and len(line) > 21:
            ch = line[21].strip() or "A"
            if ch not in seen:
                seen.add(ch)
                chains_found.append(ch)
    if "H" in seen and "L" in seen and len(chains_found) >= 3:
        rest = "".join(c for c in chains_found if c not in {"H", "L"})
        return f"HL_{rest}"
    if len(chains_found) >= 2:
        return f"{chains_found[0]}_{chains_found[1]}"
    return "A_B"


def _stage_validated_pdb(safe_name: str, raw_bytes: bytes, chains: str) -> dict:
    """Validate, parse, atomically stage into UPLOAD_DIR, and cache a PDB file."""
    validate_pdb_bytes(raw_bytes)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = UPLOAD_DIR / safe_name
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=UPLOAD_DIR, delete=False, suffix=".tmp") as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        protein = Proteins(str(tmp_path), chains)
        os.replace(str(tmp_path), str(file_path))
        tmp_path = None

        with CACHE_LOCK:
            stale_keys = [k for k in PROTEINS_OBJ_CACHE if k[0] == safe_name]
            for k in stale_keys:
                del PROTEINS_OBJ_CACHE[k]
            cache_key = (safe_name, chains)
            PROTEINS_OBJ_CACHE[cache_key] = protein
            PROTEINS_OBJ_CACHE.move_to_end(cache_key)
            LAST_CHAINS_BY_FILE[safe_name] = chains
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "filename": safe_name,
        "chains": chains,
        "size_bytes": len(raw_bytes),
    }


@app.post("/upload")
def upload_pdb(file: UploadFile = File(...), chains: Optional[str] = Form(None)):
    safe_name = sanitize_pdb_filename(file.filename or "")
    requested_chains = (chains or "").strip()
    if requested_chains:
        try:
            parse_chains_info(requested_chains)
        except ValueError as exc:
            return {"error": str(exc)}

    chunks = []
    total_size = 0
    while True:
        chunk = file.file.read(65536)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed upload size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    effective_chains = requested_chains or _infer_default_chains_from_bytes(
        raw_bytes, Path(safe_name).stem, None
    )
    try:
        parse_chains_info(effective_chains)
        staged = _stage_validated_pdb(safe_name, raw_bytes, effective_chains)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to upload/parse %s", safe_name)
        return {"error": str(exc)}

    return {**staged, "message": "Uploaded and parsed successfully"}


class FetchPdbRequest(BaseModel):
    pdb_id: str
    chains: Optional[str] = None


@app.post("/fetch-pdb")
def fetch_rcsb_pdb(req: FetchPdbRequest):
    """Fetch a wild-type PDB directly from RCSB by 4-character PDB ID and stage it."""
    pdb_id = req.pdb_id.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{4}", pdb_id):
        raise HTTPException(status_code=400, detail="PDB ID must be exactly 4 alphanumeric characters (e.g. 1CZ8).")

    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "abCAN-DRUGS/1.0"})
        with urllib.request.urlopen(request, timeout=15) as resp:
            raw_bytes = resp.read(MAX_UPLOAD_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise HTTPException(status_code=404 if exc.code == 404 else 502, detail=f"RCSB returned HTTP {exc.code} for {pdb_id}.")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to download {pdb_id} from RCSB: {exc}")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"RCSB structure exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    safe_name = f"{pdb_id.lower()}.pdb"
    effective_chains = _infer_default_chains_from_bytes(raw_bytes, pdb_id, req.chains)
    try:
        parse_chains_info(effective_chains)
        staged = _stage_validated_pdb(safe_name, raw_bytes, effective_chains)
    except HTTPException:
        raise
    except Exception as exc:
        return {"error": str(exc)}

    return {**staged, "pdb_id": pdb_id, "message": f"Fetched {pdb_id} from RCSB and parsed successfully"}


@app.get("/structures")
def list_structures():
    """List uploaded and bundled library PDB structures with optional chain presets."""
    entries_by_lower: dict[str, dict] = {}

    def register(path: Path, source: str):
        key = path.name.lower()
        stem = path.stem.lower()
        existing = entries_by_lower.get(key)
        if existing is not None:
            if source == "uploaded":
                existing["source"] = "uploaded"
            return
        entries_by_lower[key] = {
            "filename": path.name,
            "pdb_id": path.stem.upper(),
            "source": source,
            "featured": key in FEATURED_PDBS,
            "preset_chains": PDB_PRESETS.get(stem),
        }

    if UPLOAD_DIR.exists():
        for p in sorted(UPLOAD_DIR.glob("*.pdb")):
            register(p, "uploaded")
    if DATA_DIR.exists():
        for p in sorted(DATA_DIR.glob("*.pdb")):
            register(p, "sample")
    if PDB_LIBRARY_DIR.exists():
        for p in sorted(PDB_LIBRARY_DIR.glob("*.pdb")):
            register(p, "library")

    items = sorted(
        entries_by_lower.values(),
        key=lambda x: (
            0 if x["featured"] else (1 if x["source"] == "uploaded" else 2),
            x["filename"].lower(),
        ),
    )
    return {"structures": items}


@app.get("/structures/{filename}/inspect")
def inspect_structure(filename: str, chains: Optional[str] = None):
    """Inspect chains, residues, and interface positions for a PDB structure."""
    safe_name, pdb_path = ensure_pdb_in_uploads(filename)
    parser = PDBParser(QUIET=True)
    try:
        model = parser.get_structure("structure", str(pdb_path))[0]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse PDB '{safe_name}': {exc}")

    chain_summaries = []
    residues_by_chain: dict[str, list[dict]] = {}
    available_chain_ids: list[str] = []

    for chain in model:
        cid = str(chain.get_id())
        seen_pos = set()
        res_list = []
        for residue in chain:
            if is_aa(residue.get_resname(), standard=True) and residue.get_id()[2] == " ":
                pos = int(residue.get_id()[1])
                if pos in seen_pos:
                    continue
                seen_pos.add(pos)
                res_list.append({
                    "pos": pos,
                    "aa": seq1(residue.get_resname(), custom_map={"UNK": "X"}),
                    "is_interface": False,
                })
        if res_list:
            available_chain_ids.append(cid)
            residues_by_chain[cid] = res_list
            chain_summaries.append({"id": cid, "residue_count": len(res_list)})

    if len(available_chain_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail=f"Structure '{safe_name}' has fewer than 2 protein chains ({available_chain_ids}).",
        )

    avail_set = set(available_chain_ids)

    def is_valid_chains(c_str: Optional[str]) -> bool:
        if not c_str or "_" not in c_str:
            return False
        try:
            ab, ag = parse_chains_info(c_str)
            return set(ab).issubset(avail_set) and set(ag).issubset(avail_set) and not (set(ab) & set(ag))
        except ValueError:
            return False

    stem_lower = Path(safe_name).stem.lower()
    preset = PDB_PRESETS.get(stem_lower)
    if is_valid_chains(chains):
        effective_chains = chains.strip()
    elif is_valid_chains(LAST_CHAINS_BY_FILE.get(safe_name)):
        effective_chains = LAST_CHAINS_BY_FILE[safe_name]
    elif is_valid_chains(preset):
        effective_chains = preset
    elif "H" in avail_set and "L" in avail_set and len(available_chain_ids) >= 3:
        rest = [c for c in available_chain_ids if c not in {"H", "L"}]
        effective_chains = f"HL_{''.join(rest)}"
    else:
        effective_chains = f"{''.join(available_chain_ids[:-1])}_{available_chain_ids[-1]}"

    interface_positions: list[str] = []
    try:
        _, effective_chains, protein_obj = get_or_parse_protein(safe_name, effective_chains)
        interface_positions = identify_interface_residues(protein_obj, effective_chains, distance_threshold=5.0)
        iface_set = set(interface_positions)
        for cid, res_list in residues_by_chain.items():
            for item in res_list:
                item["is_interface"] = f"{cid}:{item['pos']}" in iface_set
    except Exception as exc:
        logger.warning("Could not compute interface for %s (%s): %s", safe_name, effective_chains, exc)

    return {
        "filename": safe_name,
        "chains": chain_summaries,
        "suggested_chains": effective_chains,
        "residues_by_chain": residues_by_chain,
        "interface_positions": interface_positions,
    }


@app.get("/pdb/{filename}")
def get_pdb(filename: str):
    safe_name, file_path = ensure_pdb_in_uploads(filename)
    return FileResponse(str(file_path), media_type="chemical/x-pdb", filename=safe_name)


class SingleOptRequest(BaseModel):
    filename: str
    position: str
    chains: Optional[str] = None
    mc_samples: int = Field(default=1, ge=1, le=20)
    include_developability: bool = True


@app.post("/optimize/single")
def optimize_single(req: SingleOptRequest):
    try:
        _, effective_chains, protein_obj = get_or_parse_protein(req.filename, req.chains)
        with MODEL_LOCK:
            res = optimize_position(
                MODEL,
                protein_obj.complex,
                None,
                device,
                req.position,
                mc_samples=req.mc_samples,
                include_developability=False,
            )
        if req.include_developability:
            min_dist = None
            if ":" in req.position:
                c_id, p_str = req.position.split(":", 1)
                try:
                    ctx = protein_obj.get_structural_context(c_id.strip(), int(p_str.strip()), effective_chains)
                    min_dist = ctx.get("distance_to_antigen") if ctx else None
                except ValueError:
                    min_dist = None
            for r in res:
                r["developability"] = assess_developability(
                    protein_obj.complex, r["mutation"], min_distance_to_antigen=min_dist
                )
        return {"results": res}
    except HTTPException:
        raise
    except Exception as exc:
        return {"error": str(exc)}


class MultiOptRequest(BaseModel):
    filename: str
    positions: List[str] = Field(..., min_length=1, max_length=5)
    top_k: int = Field(default=3, ge=1, le=19)
    chains: Optional[str] = None
    mc_samples: int = Field(default=1, ge=1, le=20)
    include_developability: bool = True


@app.post("/optimize/multi")
def optimize_multi(req: MultiOptRequest):
    if not req.positions:
        return {"error": "At least one target position is required."}
    try:
        _, _, protein_obj = get_or_parse_protein(req.filename, req.chains)
        with MODEL_LOCK:
            candidate_lists = []
            for pos_str in req.positions:
                res = optimize_position(
                    MODEL, protein_obj.complex, None, device, pos_str, top_k=req.top_k, mc_samples=1
                )
                candidate_lists.append([r["mutation"] for r in res])

            combos = [",".join(combo) for combo in itertools.product(*candidate_lists)]
            combo_results = predict_mutations_batch(
                MODEL,
                protein_obj.complex,
                device,
                combos,
                batch_size=32,
                mc_samples=req.mc_samples,
            )

        if req.include_developability:
            for r in combo_results:
                r["developability"] = assess_developability(protein_obj.complex, r["mutation"])

        combo_results.sort(key=lambda x: x["ddg"])
        return {"results": combo_results}
    except HTTPException:
        raise
    except Exception as exc:
        return {"error": str(exc)}


class ScreenRequest(BaseModel):
    filename: str
    chains: str
    mc_samples: int = Field(default=1, ge=1, le=10)
    include_developability: bool = True


@app.post("/optimize/screen")
def optimize_screen(req: ScreenRequest):
    try:
        _, effective_chains, protein_obj = get_or_parse_protein(req.filename, req.chains)
        interface_residues = identify_interface_residues(protein_obj, effective_chains, distance_threshold=5.0)
        if not interface_residues:
            return {"error": "No interface residues found within 5.0 Å."}

        all_results = []
        with MODEL_LOCK:
            for pos_str in interface_residues:
                res = optimize_position(
                    MODEL,
                    protein_obj.complex,
                    None,
                    device,
                    pos_str,
                    top_k=None,
                    mc_samples=req.mc_samples,
                    include_developability=req.include_developability,
                )
                for r in res:
                    r["position"] = pos_str
                    all_results.append(r)

        all_results.sort(key=lambda x: x["ddg"])
        return {"results": all_results[:100], "matrix_results": all_results}
    except HTTPException:
        raise
    except Exception as exc:
        return {"error": str(exc)}


@app.post("/optimize/screen/start")
def start_optimize_screen(req: ScreenRequest):
    """Start an interface screen in the background and return a job_id for progress polling."""
    try:
        _, effective_chains, protein_obj = get_or_parse_protein(req.filename, req.chains)
        interface_residues = identify_interface_residues(protein_obj, effective_chains, distance_threshold=5.0)
        if not interface_residues:
            return {"error": "No interface residues found within 5.0 Å."}

        job_id = uuid.uuid4().hex[:12]
        with SCREEN_JOBS_LOCK:
            while len(SCREEN_JOBS) >= MAX_SCREEN_JOBS:
                oldest_key = next(iter(SCREEN_JOBS))
                if SCREEN_JOBS[oldest_key]["status"] == "running" and len(SCREEN_JOBS) > 1:
                    break
                SCREEN_JOBS.popitem(last=False)
            SCREEN_JOBS[job_id] = {
                "job_id": job_id,
                "status": "running",
                "done": 0,
                "total": len(interface_residues),
                "current_residue": interface_residues[0],
                "results": None,
                "error": None,
            }

        def _worker():
            try:
                all_results = []
                for idx, pos_str in enumerate(interface_residues):
                    with SCREEN_JOBS_LOCK:
                        SCREEN_JOBS[job_id]["current_residue"] = pos_str
                    with MODEL_LOCK:
                        res = optimize_position(
                            MODEL,
                            protein_obj.complex,
                            None,
                            device,
                            pos_str,
                            top_k=None,
                            mc_samples=req.mc_samples,
                            include_developability=req.include_developability,
                        )
                    for r in res:
                        r["position"] = pos_str
                        all_results.append(r)
                    with SCREEN_JOBS_LOCK:
                        SCREEN_JOBS[job_id]["done"] = idx + 1

                all_results.sort(key=lambda x: x["ddg"])
                with SCREEN_JOBS_LOCK:
                    SCREEN_JOBS[job_id]["status"] = "completed"
                    SCREEN_JOBS[job_id]["current_residue"] = None
                    SCREEN_JOBS[job_id]["results"] = all_results[:100]
                    SCREEN_JOBS[job_id]["matrix_results"] = all_results
            except Exception as exc:
                logger.exception("Background interface screen job %s failed", job_id)
                with SCREEN_JOBS_LOCK:
                    SCREEN_JOBS[job_id]["status"] = "error"
                    SCREEN_JOBS[job_id]["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "total": len(interface_residues)}
    except HTTPException:
        raise
    except Exception as exc:
        return {"error": str(exc)}


@app.get("/optimize/screen/status/{job_id}")
def get_screen_status(job_id: str):
    """Return progress and results for a background interface screening job."""
    with SCREEN_JOBS_LOCK:
        job = SCREEN_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Screening job '{job_id}' not found.")
        return dict(job)


class AlanineScanRequest(BaseModel):
    filename: str
    chains: str
    mc_samples: int = Field(default=1, ge=1, le=20)
    include_developability: bool = True


@app.post("/optimize/alanine-scan")
def optimize_alanine_scan(req: AlanineScanRequest):
    try:
        _, effective_chains, protein_obj = get_or_parse_protein(req.filename, req.chains)
        with MODEL_LOCK:
            hotspots = run_alanine_scan(
                MODEL,
                protein_obj,
                effective_chains,
                device,
                distance_threshold=5.0,
                mc_samples=req.mc_samples,
                include_developability=req.include_developability,
            )
        if not hotspots:
            return {"error": "No interface residues found within 5.0 Å."}
        return {"results": hotspots}
    except HTTPException:
        raise
    except Exception as exc:
        return {"error": str(exc)}


class ExplainRequest(BaseModel):
    filename: str
    mutation: str  # e.g. FA25L or FA25L,DA26C
    chains: str


@app.post("/explain")
def explain_prediction(req: ExplainRequest):
    try:
        _, effective_chains, protein_obj = get_or_parse_protein(req.filename, req.chains)
        muts = [m.strip() for m in req.mutation.split(",") if m.strip()]
        contexts = []

        for mut in muts:
            ori_aa, chain_id, pos, icode, new_aa = parse_single_mutation(mut)
            ctx = protein_obj.get_structural_context(chain_id, pos, effective_chains)
            if ctx:
                contexts.append({
                    "mutation": mut,
                    "chain": chain_id,
                    "position": pos,
                    "icode": icode,
                    "original_residue": ori_aa,
                    "new_residue": new_aa,
                    "distance_to_antigen": ctx["distance_to_antigen"],
                    "is_interface": ctx["is_interface"],
                    "neighborhood": ctx["neighborhood"],
                    "partner_contacts": protein_obj.get_partner_contacts(
                        chain_id, pos, effective_chains, radius=5.0
                    ),
                    "developability": assess_developability(
                        protein_obj.complex, mut, min_distance_to_antigen=ctx["distance_to_antigen"]
                    ),
                })

        return {"contexts": contexts}
    except HTTPException:
        raise
    except Exception as exc:
        return {"error": str(exc)}


FRONTEND_DIST_DIR = Path(__file__).resolve().parent / "frontend" / "dist"
if (FRONTEND_DIST_DIR / "index.html").is_file():
    if (FRONTEND_DIST_DIR / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def serve_frontend_index():
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))

    @app.get("/favicon.svg", include_in_schema=False)
    def serve_frontend_favicon():
        icon = FRONTEND_DIST_DIR / "favicon.svg"
        if not icon.is_file():
            raise HTTPException(status_code=404, detail="Favicon not found.")
        return FileResponse(str(icon))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=API_HOST, port=API_PORT)
