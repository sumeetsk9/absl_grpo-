
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "--dry-run" ]]; then
    python -m src.training.train_sft --config configs/sft_config.yaml --dry-run
    exit 0
fi

python -m src.training.train_sft --config configs/sft_config.yaml
