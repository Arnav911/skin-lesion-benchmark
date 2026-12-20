#!/usr/bin/env bash
# D-030 ViT-B/16 fine-tuning split into ~6 h sessions on the MacBook (MPS, ~45 img/s train).
#   bash scripts/finetune_batches.sh <1-8>     run one batch      bash scripts/finetune_batches.sh list
# Each batch is a list of whole stages (an inner fold or a final model). Finished stages are skipped, so a batch
# that is stopped (Ctrl-C) or crashes can simply be rerun: only the stage in progress is repeated. Stages
# reseed, so the split gives the same result as one long run. Estimates scale the ResNet-50 stage times by 2.5;
# early stopping makes each stage vary by roughly +-30 %.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-vit_base_patch16_224}
A=all_training_cohorts
batch() {
  case "$1" in
    1) echo "$A:inner0,$A:inner1|~5.4 h" ;;
    2) echo "$A:inner2,$A:final,isic2020:inner0|~5.3 h (DDI + Fitzpatrick17k unit done)" ;;
    3) echo "isic2020:inner1,isic2020:inner2,isic2020:final,ham10000:inner0|~5.9 h (ISIC 2020 unit done)" ;;
    4) echo "ham10000:inner1,ham10000:inner2,ham10000:final|~5.0 h (HAM10000 unit done)" ;;
    5) echo "pad_ufes_20:inner0,pad_ufes_20:inner1|~5.8 h" ;;
    6) echo "pad_ufes_20:inner2,pad_ufes_20:final|~4.4 h (PAD-UFES-20 unit done)" ;;
    7) echo "bcn20000:inner0,bcn20000:inner1|~5.1 h" ;;
    8) echo "bcn20000:inner2,bcn20000:final|~4.0 h (BCN20000 unit done; all 5 units)" ;;
    *) return 1 ;;
  esac
}
if [[ "${1:-}" == "list" ]]; then
  for i in 1 2 3 4 5 6 7 8; do b=$(batch $i); printf "batch %s  %-22s %s\n" "$i" "${b#*|}" "${b%|*}"; done
  exit 0
fi
b=$(batch "${1:-}") || { echo "usage: $0 <1-8> | list" >&2; exit 2; }
echo "batch $1: ${b%|*}  (${b#*|})"
"$PY" scripts/finetune.py --model "$MODEL" --stages "${b%|*}"
