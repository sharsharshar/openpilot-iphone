#!/bin/sh
# Drive the whole experiment, one clip at a time (disk: decoded frames of one clip at a time, deleted afterwards).
# Usage: run_all_clips.sh <python> <cereal_dir> <name>=<clip_dir>:<loops> ...
#   e.g. run_all_clips.sh $PY $SCRATCH/real/cereal original=$SCRATCH/real:4 gm=$SCRATCH/real_more/gm:8
# Model: RF_MODEL (and RF_TAG) as in cal_common.py, taken from the environment.
# Environment: CAL_WORKERS (processes, default 4; the old-model study used 4), CAL_THREADS (onnxruntime threads per process, default 1),
#   CAL_PRESET (run_clip.py --preset, default full; "study" for the openpilot 1.0 repeat),
#   CAL_OLD_MODEL=<old fp32 onnx> (optional): after the main runs, run the tasks in CAL_OLD_TAGS (default: the fixed-angle runs and cl1_zero) with that
#   model and RF_TAG=old on the same decoded frames (results go to <clip>/calibration/results_old/).
# Needs ffmpeg for clips whose frames were deleted. Results do not depend on the thread count (100 steps with 1, 2 and 4 threads are bit-identical
# to the stored reference; the 1.0 repeat reproduces the stored reference of both models exactly with 1 thread).
set -e
HERE=$(cd "$(dirname "$0")" && pwd); PY=$1; CER=$2; shift 2
NW=${CAL_WORKERS:-4}; PRESET=${CAL_PRESET:-full}
OLD_TAGS=${CAL_OLD_TAGS:-open_logged,open_zero,open_yaw+2,open_yaw-2,open_yaw+5,open_yaw-5,open_pitch+2,open_pitch-2,open_pitch+5,open_pitch-5,cl1_zero}
for spec in "$@"; do
  name=${spec%%=*}; rest=${spec#*=}; D=${rest%%:*}; L=${rest#*:}
  mkdir -p "$D/calibration"
  "$PY" -I "$HERE/extract_cal_log.py" "$D" "$CER" > "$D/calibration/extract.log" 2>&1
  mine=0
  if [ ! -f "$D/f_nv12.bin" ] && [ ! -f "$D/calibration/f_nv12.bin" ]; then "$HERE/decode_clip.sh" "$D" > "$D/calibration/decode.log" 2>&1; mine=1; fi
  i=0; while [ $i -lt "$NW" ]; do
    CAL_CLIP_DIR=$D CAL_LOOPS=$L CAL_THREADS=${CAL_THREADS:-1} "$PY" -I "$HERE/run_clip.py" --preset "$PRESET" --part $i/$NW > "$D/calibration/run${RF_TAG:+_$RF_TAG}_$i.log" 2>&1 &
    i=$((i+1))
  done
  wait
  CAL_CLIP_DIR=$D CAL_LOOPS=$L "$PY" -I "$HERE/obs_check.py" > "$D/calibration/obs_check${RF_TAG:+_$RF_TAG}.log" 2>&1
  CAL_CLIP_DIR=$D CAL_LOOPS=$L "$PY" -I "$HERE/analyze.py" > "$D/calibration/analyze${RF_TAG:+_$RF_TAG}.log" 2>&1
  if [ -n "$CAL_OLD_MODEL" ]; then
    # tasks are split over the workers by hand: --tags gives an explicit list, one list per worker
    i=0; for tg in $(echo "$OLD_TAGS" | tr ',' '\n' | awk -v n="$NW" '{a[NR%n]=a[NR%n] (a[NR%n]?",":"") $0} END{for(k=0;k<n;k++) if(a[k]!="") print a[k]}'); do
      RF_MODEL=$CAL_OLD_MODEL RF_TAG=old CAL_CLIP_DIR=$D CAL_LOOPS=$L CAL_THREADS=${CAL_THREADS:-1} "$PY" -I "$HERE/run_clip.py" --tags "$tg" > "$D/calibration/run_old_$i.log" 2>&1 &
      i=$((i+1))
    done
    wait
    RF_MODEL=$CAL_OLD_MODEL RF_TAG=old CAL_CLIP_DIR=$D CAL_LOOPS=$L "$PY" -I "$HERE/obs_check.py" > "$D/calibration/obs_check_old.log" 2>&1
    RF_MODEL=$CAL_OLD_MODEL RF_TAG=old CAL_CLIP_DIR=$D CAL_LOOPS=$L "$PY" -I "$HERE/analyze.py" > "$D/calibration/analyze_old.log" 2>&1
  fi
  [ $mine = 1 ] && rm -f "$D/calibration/f_nv12.bin" "$D/calibration/e_nv12.bin"
  echo "$name done"
done
