#!/usr/bin/env bash
# D-002 sensitivity analysis: rerun the protocol with actinic keratosis labelled malignant or benign.
#
#   bash scripts/ak_sensitivity.sh malignant
#   bash scripts/ak_sensitivity.sh benign
#
# Same frozen protocol as configs/default.yaml (configs/ak_<policy>.yaml differs only in paths, labels, seeds):
# manifest -> features for the added AK images (existing features reused) -> leakage audit -> grouped splits
# -> nested linear probes, LOSO and pooled grouped CV, seed 0, every model. Outputs in results/ak_<policy>/.
set -euo pipefail
P="$1"
case "$P" in malignant|benign) ;; *) echo "policy must be malignant or benign" >&2; exit 2;; esac
cd "$(dirname "$0")/.."
CFG="configs/ak_$P.yaml"
PROC="data/processed_ak_$P"
AUD="data/audit_ak_$P"

python scripts/build_manifest.py --config "$CFG" --labels "configs/labels_ak_$P.yaml"

# reuse every existing feature file (APFS clone, no extra space); only the AK images are extracted
mkdir -p "$PROC/features" "$AUD"
for f in data/processed/features/*; do
  [ -e "$PROC/features/$(basename "$f")" ] || cp -c "$f" "$PROC/features/" 2>/dev/null || cp "$f" "$PROC/features/"
done
[ -e "$AUD/image_hashes.csv" ] || cp data/audit/image_hashes.csv "$AUD/"
python scripts/extract_features.py --config "$CFG" --model all

python scripts/audit_duplicates.py --config "$CFG"
python scripts/make_splits.py --config "$CFG"
python scripts/run_cv.py --config "$CFG" --model all --design loso --seed all
python scripts/run_cv.py --config "$CFG" --model all --design grouped_cv --seed all
