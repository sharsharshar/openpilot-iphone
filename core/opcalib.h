/* opcalib: C99 port of the Calibrator class of openpilot v1.0 selfdrive/locationd/calibrationd.py (MIT): where the camera
   points relative to the direction of travel, from the model's pose output. No allocation; the caller owns the struct.
   Call opcalib_update once per model step (20 Hz upstream). Block sizes and smoothing count steps, not seconds.
   openpilot picks its pitch limits by comma device type; a phone is none of them, so the general (not comma four) limits
   are used: pitch -5.2 to +9.7 deg (positive = camera points down), yaw +-3.96 deg. Roll is not estimated.
   See core/tests/test_opcalib.py for the comparison against upstream. */
#ifndef OPCALIB_H
#define OPCALIB_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPCALIB_BLOCK_SIZE 100
#define OPCALIB_INPUTS_NEEDED 5
#define OPCALIB_INPUTS_WANTED 50
#define OPCALIB_STATE_MAX 512   /* bytes that always hold opcalib_save's text */

enum { OPCALIB_UNCALIBRATED = 0, OPCALIB_CALIBRATED = 1, OPCALIB_INVALID = 2, OPCALIB_RECALIBRATING = 3 };

typedef struct {
  double trans[3], trans_std[3];             /* pose: translation velocity in the warped camera frame, m/s */
  double rot[3];                             /* pose: rotation rate, rad/s; rot[2] is the yaw rate calibrationd gates on */
  double wide_from_device_euler[3];
  double road_trans[3], road_trans_std[3];   /* road_transform translation; [2] is the camera height, m */
} opcalib_pose_t;

typedef struct {
  /* Readable by the caller. rpy is the unsmoothed estimate: warp with opcalib_get_rpy instead. */
  double rpy[3];
  double calib_spread[3];                    /* max - min over the valid blocks: roll, pitch, yaw */
  double height;
  double wide_from_device_euler[3];
  int status;                                /* OPCALIB_* */
  int valid_blocks;
  /* Internal. */
  double rpys[OPCALIB_INPUTS_WANTED][3];
  double wides[OPCALIB_INPUTS_WANTED][3];
  double heights[OPCALIB_INPUTS_WANTED];
  double old_rpy[3], old_rpy_weight;
  int idx, block_idx, seeded;
} opcalib_t;

/* Initialise or forget everything (use after the phone was remounted). */
void opcalib_reset(opcalib_t *c);

/* Take pose, wide_from_device_euler and road_transform from the raw model output (OP_OUT_LEN floats) as modeld does. */
void opcalib_parse(const float *outputs, opcalib_pose_t *out);

/* One model step. v_ego in m/s (negative or NaN = unknown, the step is not used). warp_rpy is the roll, pitch, yaw the
   warp of this step used; NULL means opcalib_get_rpy() as it is now, which is what calibrationd assumes.
   Returns 1 if the step was used for calibration, 0 if it was rejected. Non-finite inputs are always rejected. */
int opcalib_update(opcalib_t *c, double v_ego, const float *outputs, const double warp_rpy[3]);
int opcalib_update_pose(opcalib_t *c, double v_ego, const opcalib_pose_t *pose, const double warp_rpy[3]);

/* The smoothed roll, pitch, yaw for the warp (calibrationd's published rpyCalib). */
void opcalib_get_rpy(const opcalib_t *c, double rpy[3]);
/* calibrationd's calPerc, 0 to 100. */
int opcalib_percent(const opcalib_t *c);

/* Write what calibrationd keeps between drives (smoothed rpy, valid blocks, wide_from_device_euler, height) as text.
   Returns the length, or 0 if buf is too small. */
size_t opcalib_save(const opcalib_t *c, char *buf, size_t size);
/* Resume from that text as calibrationd does at start. Returns 1 on success; on any doubt returns 0 and leaves *c alone. */
int opcalib_load(opcalib_t *c, const char *text);

#ifdef __cplusplus
}
#endif
#endif
