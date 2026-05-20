"""
Download and parse the GuacaMol test split (~240k SMILES from ChEMBL 24).

Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §3.1
Brown et al., GuacaMol: Benchmarking models for de novo molecular design,
J. Chem. Inf. Model., 2019.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import List
from urllib.request import urlretrieve

import pandas as pd

logger = logging.getLogger(__name__)


# Official GuacaMol release URL (mirror on Figshare). The test split is the
# canonical evaluation set; we use it as our seed source.
GUACAMOL_URLS = {
    "test": "https://ndownloader.figshare.com/files/13612757",      # ~240k SMILES
}


def download_guacamol(split: str, out_path: str, force: bool = False) -> str:
    """
    Download a GuacaMol split to `out_path`. Returns the path.

    If the file already exists and force=False, skips the download.
    """
    if split not in GUACAMOL_URLS:
        raise ValueError(f"unknown GuacaMol split: {split!r}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if os.path.exists(out_path) and not force:
        logger.info("GuacaMol %s split already downloaded -> %s", split, out_path)
        return out_path

    url = GUACAMOL_URLS[split]
    logger.info("Downloading GuacaMol %s split from %s ...", split, url)
    try:
        urlretrieve(url, out_path)
    except Exception as e:
        logger.error("Download failed: %s", e)
        raise
    logger.info("Saved to %s", out_path)
    return out_path


def load_guacamol_smiles(path: str, sample: int = 0, seed: int = 42) -> List[str]:
    """
    Load all SMILES from a GuacaMol .smi file.

    If `sample > 0`, return a random sample of that size (deterministic seed).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    smiles: List[str] = []
    with open(path, "r") as f:
        for line in f:
            tok = line.strip().split()
            if tok:
                smiles.append(tok[0])
    logger.info("Loaded %d SMILES from %s", len(smiles), path)
    if sample and sample < len(smiles):
        import random
        rng = random.Random(seed)
        smiles = rng.sample(smiles, sample)
        logger.info("Sampled down to %d SMILES (seed=%d)", len(smiles), seed)
    return smiles


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=list(GUACAMOL_URLS))
    ap.add_argument("--out", default="data/raw/guacamol_test.smi")
    ap.add_argument("--force", action="store_true",
                    help="Re-download even if file exists")
    args = ap.parse_args()
    download_guacamol(args.split, args.out, force=args.force)


if __name__ == "__main__":
    main()
