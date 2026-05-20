

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import List

import pandas as pd
from tqdm import tqdm

# Make `from src.*` imports work when run as a script
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.chemistry.filters import apply_seed_filter  # noqa: E402
from src.data.load_guacamol import load_guacamol_smiles  # noqa: E402

logger = logging.getLogger(__name__)

def load_seeds(path: str) -> List[dict]:
    """
    Load a seeds file and return a list of seed dicts.

    Supports two formats:
      • JSON with a top-level "seeds" key  →  {"seeds": [...], "stats": {...}}
        (written by the old filter_seeds.py / save_seeds helper)
      • Plain JSON list                    →  [{...}, ...]
      • CSV file (.csv)                    →  each row becomes a dict,
        must have at minimum a "smiles" column

    Every returned dict is guaranteed to have a "smiles" key.
    """
    path = str(path)

    if path.endswith(".csv"):
        df = pd.read_csv(path)
        if "smiles" not in df.columns:
            raise ValueError(f"CSV {path} has no 'smiles' column")
        return df.to_dict(orient="records")

    with open(path) as f:
        data = json.load(f)

    # Dict with "seeds" wrapper  {"seeds": [...]}
    if isinstance(data, dict) and "seeds" in data:
        records = data["seeds"]
    # Plain list
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError(
            f"Unrecognised format in {path}. "
            "Expected a JSON list or a dict with a 'seeds' key."
        )

    # Normalise: ensure every record has a "smiles" key
    out = []
    for r in records:
        if isinstance(r, str):
            # bare SMILES string
            out.append({"smiles": r})
        elif isinstance(r, dict):
            if "smiles" not in r:
                raise ValueError(
                    f"Seed record in {path} is missing 'smiles' key: {r}"
                )
            out.append(r)
        else:
            raise ValueError(f"Unexpected record type {type(r)} in {path}")

    return out

def filter_seeds(
    smiles_list: List[str],
    n_target: int = 300,
    *,
    progress: bool = True,
) -> pd.DataFrame:
    """
    Run all SMILES through canonicalization + 10-gate filter; keep the first
    `n_target` that pass. Returns a DataFrame.
    """
    records = []
    iterator = tqdm(smiles_list, disable=not progress, desc="Filtering")
    failure_counts: dict = {}

    for smi in iterator:
        if len(records) >= n_target:
            break
        res = apply_seed_filter(smi)
        if res.passed:
            records.append({
                "smiles_raw":  smi,
                "smiles":      res.canonical_smiles,
                "qed":         res.qed,
                "mw":          res.mw,
                "sa":          res.sa,
                "heavy_atoms": res.heavy_atoms,
            })
        else:
            reason = (res.failure_reason or "unknown").split(":")[0]
            failure_counts[reason] = failure_counts.get(reason, 0) + 1

    logger.info("Kept %d / %d targeted seeds", len(records), n_target)
    logger.info(
        "Failure histogram: %s",
        sorted(failure_counts.items(), key=lambda kv: -kv[1])[:15],
    )
    return pd.DataFrame(records)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  default="data/raw/guacamol_test.smi",
                    help="GuacaMol .smi file from load_guacamol.py")
    ap.add_argument("--out",    default="data/processed/seeds_filtered.csv")
    ap.add_argument("--n",      type=int, default=300,
                    help="number of seeds to keep")
    ap.add_argument("--scan",   type=int, default=20000,
                    help="how many input molecules to scan to find N passing")
    ap.add_argument("--seed",   type=int, default=42)
    args = ap.parse_args()

    smiles = load_guacamol_smiles(args.input, sample=args.scan, seed=args.seed)
    df = filter_seeds(smiles, n_target=args.n)

    if len(df) < args.n:
        logger.warning(
            "Only %d/%d seeds passed — increase --scan or relax gates.",
            len(df), args.n,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    logger.info("Wrote %d seeds to %s", len(df), args.out)


if __name__ == "__main__":
    main()