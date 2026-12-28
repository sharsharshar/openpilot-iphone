# drive_check

One report about one drive recording (`docs/DRIVE_RECORDING.md`), on a Mac or Linux. It answers: is the recording complete,
did calibration converge and does it agree with the sensors, what did the model want against what the driver did, and which
moments differ most. Everything stays on this computer. Reports show where and how you drove, so keep them with the
recording (the default `<recording>/report/`, git ignored under `drives/`).

## Install

```sh
python3 -m venv ~/drive_check_venv
~/drive_check_venv/bin/pip install -r experiments/drive_check/requirements.txt
brew install ffmpeg          # Mac; Linux: apt install ffmpeg
```

numpy and matplotlib are enough for the report. ffprobe (from ffmpeg) counts video frames. A C compiler (Xcode command
line tools) rechecks `model.csv` against `outputs.f32`. `onnxruntime` is for `--model-check` and `--raw`, `rawpy` only for
`--raw`.

## Use

Copy the drive folder from the phone into `drives/` (Finder, the phone's Files tab), then from the repository root:

```sh
P=~/drive_check_venv/bin/python
$P experiments/drive_check/drive_check.py drives/20270102-101500                    # report.md, plots, summary.json in drives/.../report/
$P experiments/drive_check/drive_check.py drives/20270102-101500 --model-check      # also run the model again on the video
$P experiments/drive_check/drive_check.py drives/20270102-101500 --raw              # also develop raw bursts
$P experiments/drive_check/drive_check.py drives/20270102-101500 --model-check --calib 0 -1.5 0.8   # other angles, degrees
```

Options: `--out DIR`, `--no-video` (skip the frame count), `--max-steps N`, `--model PATH` (default
`models/driving_supercombo.onnx`), `--threads N`. `--model-check` takes about as long as the drive or longer on a CPU: start
with `--max-steps 1200`. `--calib` also replaces the calibration used to turn the gyro.

## How to read it

- **Calibration.** Gravity and the gyro's turn axis give pitch and roll, the accelerometer against GPS speed gives yaw.
  They refer to the car's level and travel direction, not to the road in the picture, so about 1 degree of disagreement is
  expected. The model never corrects roll.
- **Model against driver** is open loop. Measured curvature is gyro yaw rate in the calibrated frame divided by GPS speed.
  Only stretches with a usable GPS speed (fixes at most 3 s apart, `speed_acc` below 2 m/s) are compared, and the model's
  curvature is computed again with that speed. The delay is the shift with the best correlation, positive when the driver
  follows the model. GPS delay is estimated from course rate against gyro and removed (only possible with turns on the drive).
- **Raw bursts.** `comma` removes black level, applies a fixed daylight white balance, the file's colour matrix, openpilot's
  OS04C10 gamma curve and its limited range BT.601 YUV at half resolution. `comma_ccm` uses the OS04C10 colour matrix
  instead (it was made for another sensor). `plain` is as shot white balance, sRGB, full range BT.709. The field of view is
  found by matching each developed photo to its video frame. No lens shading, noise reduction or auto exposure.

## Assumptions not yet checked on an iPhone

- `calib.csv` `status` is a number as in calibrationd (0 uncalibrated, 1 calibrated, 2 invalid, 3 recalibrating) or those words.
- `imu.csv` accelerometer keeps Core Motion's sign (points down at rest). A value near 1 is taken to be in g and scaled.
- `gps.csv` `t` is the fix time on the host clock. `course` is clockwise from north.
- `.mov` frames are 8 bit 4:2:0 in the same order as `index_in_segment` from 0; no rotation is applied when reading.
- `fx, fy, cx, cy` describe the video frame as stored.
- Raw DNGs are Bayer (not ProRAW) and see at least what the video sees.

## Test with made up recordings

```sh
$P experiments/drive_check/test_drive_check.py                               # motion, faults, nonsense, raw development
$P experiments/drive_check/test_drive_check.py --clip /path/fcamera.hevc     # also the model on a recording cut from a road clip
$P experiments/drive_check/make_synthetic.py /tmp/syn --seconds 120          # one recording to look at
```

`make_synthetic.py` options: `--rpy R P Y`, `--lat-delay`, `--lon-delay`, `--video pattern|clip`, `--clip`, `--raw`,
`--no-gap`, `--no-cut`. Keep clips and generated recordings outside the repository.
