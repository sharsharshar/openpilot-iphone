#!/bin/sh
# One clip of the "More clips" study. Usage: run_clip_pe.sh <clip_dir> <python>
# <clip_dir> holds fcamera.hevc, ecamera.hevc, log.pkl, real_reference_fp32[_<tag>].npz, real_meta.npz (made by experiments/real_footage/run_clip.sh).
# Model: RF_MODEL (float32 ONNX) and RF_TAG as in experiments/real_footage (default: models/driving_supercombo_fp32.onnx, reference real_reference_fp32.npz).
# Optional environment: PE_OUT (output directory, default <clip_dir>/phone_errors), PE_FRAMES (where the decoded frames go, default $PE_OUT/frames;
# the directory is shared between models: if f_nv12.bin and e_nv12.bin are already there they are not decoded again and not deleted),
# PE_THREADS (onnxruntime threads per process, default 2), PE_NF (frames, 600).
# Decodes the first 600 frames of both cameras to NV12 (about 2.1 GB per camera for 1928x1208), checks the harness against the stored reference,
# writes check PNGs, runs the `more` group (two processes), then deletes the decoded frames it made.
set -e
D=$1; PY=$2; HERE=$(cd "$(dirname "$0")" && pwd); OUT=${PE_OUT:-$D/phone_errors}; mkdir -p "$OUT"
FR=${PE_FRAMES:-$OUT/frames}; mkdir -p "$FR"; export PE_OUT="$OUT" PE_FRAMES="$FR"
MADE=0
if [ ! -f "$D/f_nv12.bin" ]; then
  for p in f:fcamera e:ecamera; do
    [ -f "$FR/${p%%:*}_nv12.bin.done" ] && continue
    ffmpeg -loglevel error -y -threads 2 -i "$D/${p#*:}.hevc" -frames:v 600 -pix_fmt nv12 -f rawvideo "$FR/${p%%:*}_nv12.bin"; touch "$FR/${p%%:*}_nv12.bin.done"; MADE=1
  done
fi
export RF_SCRATCH="$D"
"$PY" -I "$HERE/check_reference.py" > "$OUT/check_reference.log" 2>&1
"$PY" -I "$HERE/check_images.py" > "$OUT/check_images.log" 2>&1
"$PY" -I "$HERE/run_all.py" oob > "$OUT/oob.log" 2>&1
"$PY" -I "$HERE/run_all.py" more zzz_none > /dev/null 2>&1          # writes more/_base.npz only
"$PY" -I "$HERE/run_all.py" more ctl_ cal_ foc_ > "$OUT/run_A.log" 2>&1 &
"$PY" -I "$HERE/run_all.py" more wide_ narrow_ one_ ios_ drop img_ > "$OUT/run_B.log" 2>&1 &
wait
if [ "$MADE" = 1 ] && [ -z "$PE_KEEP_FRAMES" ]; then rm -f "$FR/f_nv12.bin" "$FR/e_nv12.bin" "$FR"/*.done; fi
