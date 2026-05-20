
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

#MODE="${1:-both}"
MODE="abls"

if [[ "$MODE" == "plain" || "$MODE" == "both" ]]; then
    echo "[Plain GRPO baseline]"
    python -m src.training.train_grpo \
        --config configs/grpo_config.yaml \
        --plain
fi

if [[ "$MODE" == "abls" || "$MODE" == "both" ]]; then
    echo "[ABLS-Mol GRPO (full augmentations)]"
    python -m src.training.train_grpo \
        --config configs/grpo_config.yaml
fi

echo "GRPO training complete."
