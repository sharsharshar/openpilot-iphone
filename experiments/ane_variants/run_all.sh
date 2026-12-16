#!/bin/sh
# One command: models/driving_supercombo.onnx -> fp32 model -> lean model -> all variants -> verification -> Core ML packages and op counts
#              -> ANEForge static checks -> controls -> models/variants/summary.md
#
#   sh experiments/ane_variants/run_all.sh
#
# Environment (all optional):
#   PY          python with numpy, onnx, onnxruntime, torch, onnx2torch, coremltools (default: python3)
#   ANEFORGE    a clone of https://github.com/sbryngelson/ANEForge (commit 34c18a7); without it the ANEForge step is skipped
#   REAL_REF    a longer real-footage reference npz (experiments/real_footage/build_reference.py makes it); default: the 40 real
#               frames and outputs committed in fixtures/ ("fixtures")
#   ORT_THREADS threads for onnxruntime and torch (default 2)
# OUT   output directory (default models/variants/, git-ignored).
# Writes everything under $OUT. About 10 minutes on 4 cores with 2 threads.
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-python3}
REAL=${REAL_REF:-fixtures}
export ORT_THREADS=${ORT_THREADS:-2} OMP_NUM_THREADS=${ORT_THREADS:-2}
OUT=${OUT:-models/variants}
A=experiments/ane_variants
mkdir -p $OUT
$PY -I scripts/make_fp32.py models/driving_supercombo.onnx $OUT/_fp32.onnx
$PY -I scripts/make_lean.py $OUT/_fp32.onnx $OUT/_lean > $OUT/make_lean.log
$PY -I $A/make_variants.py $OUT/_lean/driving_supercombo_lean_fp32.onnx $OUT
rm -f $OUT/verify.json $OUT/coreml.json $OUT/aneforge.json
$PY -I $A/verify_variants.py $OUT all --real "$REAL" --fp16w --json $OUT/verify.json
$PY -I $A/convert_variants.py $OUT all --json $OUT/coreml.json 2>&1 | grep -v "passes/s\|ops/s\|Saving value type\|Tuple detected"
$PY -I $A/convert_variants.py $OUT base,ALL_DROPIN_noB,ALL_noB --io16 --json $OUT/coreml.json 2>&1 | grep -v "passes/s\|ops/s\|Saving value type\|Tuple detected"
$PY -I $A/check_stem_fold.py $OUT
$PY -I $A/fp16_exactness.py $OUT
$PY -I $A/mac_count.py $OUT/base.onnx $OUT/ALL_DROPIN_noB.onnx --json $OUT/mac_count.json > $OUT/mac_count.txt
$PY -I $A/inventory.py $OUT/base.onnx $OUT/ALL_DROPIN_noB.onnx --json $OUT/inventory.json > $OUT/inventory.txt
if [ -n "$ANEFORGE" ]; then $PY -I $A/aneforge_check.py "$ANEFORGE" $OUT all --json $OUT/aneforge.json; fi
JOBS=ulp_stem,ulp_all $PY -I $A/precision_controls.py $OUT "$REAL" $OUT/controls.json
$PY -I $A/make_report.py $OUT
