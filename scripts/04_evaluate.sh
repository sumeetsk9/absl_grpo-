
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"


if [[ $# -gt 0 ]]; then
    python -m src.evaluation.evaluate \
        --config configs/eval_config.yaml \
        --conditions "$@"
else
    python -m src.evaluation.evaluate \
        --config configs/eval_config.yaml
fi

echo "Evaluation complete. See results/evaluation/ for outputs."
