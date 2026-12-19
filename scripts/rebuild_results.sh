#!/usr/bin/env bash
# Rebuild every reported number, table and figure from the saved model outputs (no training, no feature extraction).
#
#   bash scripts/rebuild_results.sh            # rebuild results/summary, results/figures, results/paper
#   bash scripts/rebuild_results.sh --check    # same, then compare with the summaries that were there before
#
# Inputs it needs (made by the run scripts, see README / docs/decisions.md): results/{grouped_cv,loso}/<model>/seed*/,
# results/leaky_{group,image}/, results/ak_{benign,malignant}/, results/xai*/, data/audit/, data/splits/,
# data/processed/manifest.csv. Optional: results/melanoma/ (D-031), results/finetune_nested/ (D-030).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
CHECK=0
[[ "${1:-}" == "--check" ]] && CHECK=1

if (( CHECK )); then
  REF="$(mktemp -d)/summary_before"
  cp -R results/summary "$REF"
  echo "reference copy: $REF"
fi

step() { echo; echo "== $*"; "$PY" "$@"; }

step scripts/aggregate.py                  # E3/E4: loso_metrics, indomain_vs_loso, delta_vs_baseline, friedman
step scripts/source_audit.py               # E1: source-only controls, source prior, cohort identity (D-018)
step scripts/leakage_compare.py            # E1/H1: leaky vs cleaned splits (D-029)
step scripts/isic_dup_check.py             # E1: ISIC 2020 look-alike pairs (D-027)
step scripts/dynamics_cards.py             # E2/H2: dynamics cards, h2_test (D-021)
step scripts/scaling_curves.py             # E2: data-scaling curves (D-022)
step scripts/equity.py                     # E5: Fitzpatrick strata and gaps (D-023)
step scripts/operating_point.py            # E7: threshold transfer, decision curves (D-026)
step scripts/e7_extras.py                  # E7: majority baseline, per-class errors, power (D-032)
step scripts/ak_compare.py                 # D-028: actinic keratosis label policy
step scripts/xai_analysis.py --xai-dir xai # E6/H4 (D-024/D-025)
for s in 1 2; do
  if [[ -d results/xai_seed$s ]]; then step scripts/xai_analysis.py --xai-dir xai_seed$s; fi
done
if [[ -d results/xai_seed1 && -d results/xai_seed2 ]]; then step scripts/xai_stability.py; fi   # D-033
if [[ -f results/summary/melanoma/loso_metrics.csv ]]; then step scripts/aggregate.py --sub melanoma; fi   # D-031
if [[ -f results/finetune_nested/resnet50/seed0/run.json ]]; then step scripts/finetune_compare.py; fi   # D-030
step scripts/paper_tables.py

if (( CHECK )); then
  step scripts/check_rebuild.py "$REF" results/summary
fi
echo; echo "rebuild finished"
