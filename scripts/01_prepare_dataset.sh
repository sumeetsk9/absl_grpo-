
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# echo "[1/4] Downloading GuacaMol test split ..."
# python -m src.data.load_guacamol \
#     --split test \
#     --out data/raw/guacamol_test.smi

echo "[2/4] Canonicalizing + 10-gate filtering (target 300 seeds) ..."
python -m src.data.filter_seeds \
    --input /mnt/Data/User-data/numol/mol-grpo-optimizer/data/raw/guacamol_v1_test.smiles \
    --out data/processed/seeds_filtered.csv \
    --n 300 \
    --scan 30000 \
    --seed 42

echo "[3/4] Creating stratified 80/20 train/eval split ..."
python -m src.data.make_splits \
    --input data/processed/seeds_filtered.csv \
    --train-out data/processed/seeds_train.csv \
    --eval-out data/processed/seeds_eval.csv \
    --eval-frac 0.20 \
    --seed 42

echo "[4/4] Generating synthetic SFT variants with CoT traces ..."
python -m src.data.generate_variants \
    --seeds data/processed/seeds_train.csv \
    --out data/processed/sft_variants.jsonl \
    --top-min 3 \
    --top-max 5 \
    --seed 42

echo "Dataset prep complete."
ls -la data/processed/
