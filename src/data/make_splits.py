"""
Stratified 80/20 split of seeds by QED quartile.

Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §3.3
  - 240 train seeds / 60 eval seeds.
  - Eval seeds are locked first and never used in any training stage.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

logger = logging.getLogger(__name__)


def stratified_split(df: pd.DataFrame, eval_frac: float = 0.20,
                     seed: int = 42) -> tuple:
    """
    Stratify by QED quartile, then sample eval_frac from each quartile.
    Returns (train_df, eval_df).
    """
    if "qed" not in df.columns:
        raise ValueError("input dataframe must contain a 'qed' column")

    df = df.copy()
    # qcut handles equal-frequency quartiles (handles ties via duplicates="drop")
    df["qed_quartile"] = pd.qcut(df["qed"], q=4, labels=False, duplicates="drop")

    rng = np.random.RandomState(seed)
    eval_indices = []
    for q, sub in df.groupby("qed_quartile"):
        idx = sub.index.to_numpy()
        rng.shuffle(idx)
        n_eval = int(round(len(idx) * eval_frac))
        eval_indices.extend(idx[:n_eval].tolist())

    eval_df = df.loc[eval_indices].drop(columns=["qed_quartile"]).reset_index(drop=True)
    train_df = df.drop(index=eval_indices).drop(columns=["qed_quartile"]).reset_index(drop=True)
    return train_df, eval_df


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/seeds_filtered.csv")
    ap.add_argument("--train-out", default="data/processed/seeds_train.csv")
    ap.add_argument("--eval-out", default="data/processed/seeds_eval.csv")
    ap.add_argument("--eval-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    logger.info("Loaded %d seeds from %s", len(df), args.input)

    train_df, eval_df = stratified_split(df, eval_frac=args.eval_frac, seed=args.seed)
    logger.info("Split: %d train / %d eval", len(train_df), len(eval_df))

    os.makedirs(os.path.dirname(args.train_out), exist_ok=True)
    train_df.to_csv(args.train_out, index=False)
    eval_df.to_csv(args.eval_out, index=False)
    logger.info("Wrote %s and %s", args.train_out, args.eval_out)

    # Lock eval split: emit a small companion file so it's clear this set
    # must not be touched during training.
    lock_path = args.eval_out + ".lock"
    with open(lock_path, "w") as f:
        f.write("EVAL SPLIT LOCKED. Do not consume during SFT or GRPO training.\n")
        f.write(f"size={len(eval_df)} seed={args.seed} frac={args.eval_frac}\n")
    logger.info("Wrote eval lock marker -> %s", lock_path)


if __name__ == "__main__":
    main()
