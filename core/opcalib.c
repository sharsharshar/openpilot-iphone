/* See opcalib.h. Names and order of operations follow calibrationd.py v1.0. */
#include "opcalib.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF /* match unfused math of the reference */
#endif

#define PI 3.14159265358979323846
#define RADIANS(d) ((d) * (PI / 180.0))

#define MIN_SPEED_FILTER (15 * 0.44704)
#define MAX_VEL_ANGLE_STD RADIANS(0.25)
#define MAX_YAW_RATE_FILTER RADIANS(2.0)
#define MAX_HEIGHT_STD exp(-3.5)
#define SMOOTH_CYCLES 10
#define MAX_ALLOWED_YAW_SPREAD RADIANS(2.0)
#define MAX_ALLOWED_PITCH_SPREAD RADIANS(4.0)
#define HEIGHT_INIT 1.22
#define PITCH_MIN (-0.09074112085129739)
#define PITCH_MAX 0.17
#define YAW_MIN (-0.06912048084718224)
#define YAW_MAX 0.06912048084718235
#define CLIP_MARGIN .005

/* Not in openpilot: bounds that only a broken input or saved file can exceed. */
#define MAX_ANGLE PI
#define MAX_HEIGHT 100.0

/* model output slices pose, wide_from_device_euler, road_transform: means then log stds */
#define OFF_POSE 887
#define OFF_WIDE 899
#define OFF_ROAD_TRANSFORM 905

static int is_bounded(double v, double limit) { return v >= -limit && v <= limit; }   /* false for NaN */
static int is_bounded3(const double v[3], double limit) {
  return is_bounded(v[0], limit) && is_bounded(v[1], limit) && is_bounded(v[2], limit);
}
static int is_finite(double v) { return isfinite(v) != 0; }
static double clip(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

static double safe_exp(float x) { return (double)(float)exp(x > 11.0f ? 11.0 : (double)x); }

void opcalib_parse(const float *o, opcalib_pose_t *p) {
  for (int i = 0; i < 3; i++) {
    p->trans[i] = o[OFF_POSE + i];
    p->rot[i] = o[OFF_POSE + 3 + i];
    p->trans_std[i] = safe_exp(o[OFF_POSE + 6 + i]);
    p->wide_from_device_euler[i] = o[OFF_WIDE + i];
    p->road_trans[i] = o[OFF_ROAD_TRANSFORM + i];
    p->road_trans_std[i] = safe_exp(o[OFF_ROAD_TRANSFORM + 6 + i]);
  }
}

static void rot_from_euler(const double e[3], double r[3][3]) {
  double cx = cos(e[0]), sx = sin(e[0]), cy = cos(e[1]), sy = sin(e[1]), cz = cos(e[2]), sz = sin(e[2]);
  /* Rz Ry Rx */
  r[0][0] = cz * cy; r[0][1] = cz * sy * sx - sz * cx; r[0][2] = cz * sy * cx + sz * sx;
  r[1][0] = sz * cy; r[1][1] = sz * sy * sx + cz * cx; r[1][2] = sz * sy * cx - cz * sx;
  r[2][0] = -sy;     r[2][1] = cy * sx;                r[2][2] = cy * cx;
}

static void euler_from_rot(double r[3][3], double e[3]) {
  double w, x, y, z, s, trace = r[0][0] + r[1][1] + r[2][2];
  if (trace > 0) {
    s = 0.5 / sqrt(trace + 1.0); w = 0.25 / s;
    x = (r[2][1] - r[1][2]) * s; y = (r[0][2] - r[2][0]) * s; z = (r[1][0] - r[0][1]) * s;
  } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
    s = 2.0 * sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]);
    w = (r[2][1] - r[1][2]) / s; x = 0.25 * s; y = (r[0][1] + r[1][0]) / s; z = (r[0][2] + r[2][0]) / s;
  } else if (r[1][1] > r[2][2]) {
    s = 2.0 * sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]);
    w = (r[0][2] - r[2][0]) / s; x = (r[0][1] + r[1][0]) / s; y = 0.25 * s; z = (r[1][2] + r[2][1]) / s;
  } else {
    s = 2.0 * sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]);
    w = (r[1][0] - r[0][1]) / s; x = (r[0][2] + r[2][0]) / s; y = (r[1][2] + r[2][1]) / s; z = 0.25 * s;
  }
  if (w < 0) { w = -w; x = -x; y = -y; z = -z; }
  e[0] = atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
  e[1] = asin(clip(2 * (w * y - z * x), -1.0, 1.0));
  e[2] = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

void opcalib_get_rpy(const opcalib_t *c, double rpy[3]) {
  double w = c->old_rpy_weight;
  for (int i = 0; i < 3; i++)
    rpy[i] = w > 0 ? w * c->old_rpy[i] + (1.0 - w) * c->rpy[i] : c->rpy[i];
}

static void update_status(opcalib_t *c) {
  /* the current block is not part of the window */
  double rpy[3] = {0}, wide[3] = {0}, height = 0, lo[3] = {0}, hi[3] = {0};
  int n = 0;
  for (int b = 0; b < OPCALIB_INPUTS_WANTED; b++) {
    if (!(b < c->block_idx || (b > c->block_idx && b < c->valid_blocks))) continue;
    for (int i = 0; i < 3; i++) {
      double v = c->rpys[b][i];
      rpy[i] += v;
      wide[i] += c->wides[b][i];
      if (n == 0 || v < lo[i]) lo[i] = v;
      if (n == 0 || v > hi[i]) hi[i] = v;
    }
    height += c->heights[b];
    n++;
  }
  for (int i = 0; i < 3; i++) {
    if (n) {
      c->rpy[i] = rpy[i] / n;
      c->wide_from_device_euler[i] = wide[i] / n;
    }
    c->calib_spread[i] = n ? fabs(hi[i] - lo[i]) : 0.0;
  }
  if (n) c->height = height / n;

  if (c->valid_blocks < OPCALIB_INPUTS_NEEDED)
    c->status = c->status == OPCALIB_RECALIBRATING ? OPCALIB_RECALIBRATING : OPCALIB_UNCALIBRATED;
  else if (PITCH_MIN < c->rpy[1] && c->rpy[1] < PITCH_MAX && YAW_MIN < c->rpy[2] && c->rpy[2] < YAW_MAX)
    c->status = OPCALIB_CALIBRATED;
  else
    c->status = OPCALIB_INVALID;
}

/* Calibrator.reset: every block holds the same values. Leaves status, seeded and calib_spread. */
static void reset_blocks(opcalib_t *c, const double rpy[3], int valid_blocks, const double wide[3], double height) {
  double r[3], w[3];
  memcpy(r, rpy, sizeof r);
  memcpy(w, wide, sizeof w);
  memcpy(c->rpy, r, sizeof r);
  memcpy(c->wide_from_device_euler, w, sizeof w);
  c->height = height;
  c->valid_blocks = valid_blocks;
  for (int b = 0; b < OPCALIB_INPUTS_WANTED; b++) {
    memcpy(c->rpys[b], r, sizeof r);
    memcpy(c->wides[b], w, sizeof w);
    c->heights[b] = height;
  }
  c->idx = 0;
  c->block_idx = 0;
  memset(c->old_rpy, 0, sizeof c->old_rpy);
  c->old_rpy_weight = 0.0;
}

static void start(opcalib_t *c, const double rpy[3], int valid_blocks, const double wide[3], double height) {
  memset(c, 0, sizeof *c);
  c->status = OPCALIB_UNCALIBRATED;
  reset_blocks(c, rpy, valid_blocks, wide, height);
  c->seeded = c->valid_blocks > 0;
  update_status(c);
}

void opcalib_reset(opcalib_t *c) {
  const double zero[3] = {0, 0, 0};
  start(c, zero, 0, zero, HEIGHT_INIT);
}

static double moving_avg(double prev, double val, int idx) {
  return (idx * prev + ((double)OPCALIB_BLOCK_SIZE - idx) * val) / (double)OPCALIB_BLOCK_SIZE;
}

int opcalib_update_pose(opcalib_t *c, double v_ego, const opcalib_pose_t *p, const double warp_rpy[3]) {
  double decayed = c->old_rpy_weight - 1.0 / SMOOTH_CYCLES;
  c->old_rpy_weight = decayed > 0.0 ? decayed : 0.0;

  /* openpilot lets NaN through here (it becomes zero angles, or stays in the height average) */
  if (!(is_finite(v_ego) && is_finite(p->trans[0]) && is_finite(p->trans[1]) && is_finite(p->trans[2]) &&
        is_finite(p->rot[2]) && is_finite(p->trans_std[1]) && is_finite(p->road_trans_std[2]) &&
        is_bounded3(p->wide_from_device_euler, MAX_ANGLE) && is_bounded(p->road_trans[2], MAX_HEIGHT) &&
        (!warp_rpy || is_bounded3(warp_rpy, MAX_ANGLE))))
    return 0;

  int straight_and_fast = v_ego > MIN_SPEED_FILTER && p->trans[0] > MIN_SPEED_FILTER && fabs(p->rot[2]) < MAX_YAW_RATE_FILTER;
  int rpy_certain = atan2(p->trans_std[1], p->trans[0]) < MAX_VEL_ANGLE_STD;
  int height_certain = p->road_trans_std[2] < MAX_HEIGHT_STD;
  if (!(straight_and_fast && ((rpy_certain && height_certain) || c->valid_blocks < OPCALIB_INPUTS_NEEDED)))
    return 0;

  double observed[3] = {0, -atan2(p->trans[2], p->trans[0]), atan2(p->trans[1], p->trans[0])};
  double base[3], a[3][3], b[3][3], m[3][3], rpy[3];
  if (warp_rpy) memcpy(base, warp_rpy, sizeof base);
  else opcalib_get_rpy(c, base);
  rot_from_euler(base, a);
  rot_from_euler(observed, b);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) m[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
  euler_from_rot(m, rpy);
  rpy[1] = clip(rpy[1], PITCH_MIN - CLIP_MARGIN, PITCH_MAX + CLIP_MARGIN);
  rpy[2] = clip(rpy[2], YAW_MIN - CLIP_MARGIN, YAW_MAX + CLIP_MARGIN);

  int k = c->block_idx;
  for (int i = 0; i < 3; i++) {
    c->rpys[k][i] = moving_avg(c->rpys[k][i], rpy[i], c->idx);
    c->wides[k][i] = moving_avg(c->wides[k][i], p->wide_from_device_euler[i], c->idx);
  }
  c->heights[k] = moving_avg(c->heights[k], p->road_trans[2], c->idx);

  c->idx = (c->idx + 1) % OPCALIB_BLOCK_SIZE;
  if (c->idx == 0 && !c->seeded) {
    /* the first block's rpy can be degrees off: it only moves the warp and is not counted */
    c->seeded = 1;
    memcpy(c->rpy, c->rpys[0], sizeof c->rpy);
  } else if (c->idx == 0) {
    c->block_idx++;
    if (c->block_idx > c->valid_blocks) c->valid_blocks = c->block_idx;
    c->block_idx %= OPCALIB_INPUTS_WANTED;
  }

  update_status(c);

  /* too much spread: assume the mount moved, restart from the last block and blend over to it */
  if ((c->calib_spread[1] > MAX_ALLOWED_PITCH_SPREAD || c->calib_spread[2] > MAX_ALLOWED_YAW_SPREAD) &&
      c->status == OPCALIB_CALIBRATED) {
    double last[3], mean[3];
    const double zero[3] = {0, 0, 0};
    memcpy(last, c->rpys[(c->block_idx + OPCALIB_INPUTS_WANTED - 1) % OPCALIB_INPUTS_WANTED], sizeof last);
    memcpy(mean, c->rpy, sizeof mean);
    reset_blocks(c, last, 0, zero, HEIGHT_INIT);
    memcpy(c->old_rpy, mean, sizeof mean);
    c->old_rpy_weight = 1.0;
    c->status = OPCALIB_RECALIBRATING;
  }
  return 1;
}

int opcalib_update(opcalib_t *c, double v_ego, const float *outputs, const double warp_rpy[3]) {
  opcalib_pose_t p;
  opcalib_parse(outputs, &p);
  return opcalib_update_pose(c, v_ego, &p, warp_rpy);
}

int opcalib_percent(const opcalib_t *c) {
  int p = 100 * ((c->seeded + c->valid_blocks) * OPCALIB_BLOCK_SIZE + c->idx) / ((1 + OPCALIB_INPUTS_NEEDED) * OPCALIB_BLOCK_SIZE);
  return p < 100 ? p : 100;
}

size_t opcalib_save(const opcalib_t *c, char *buf, size_t size) {
  double rpy[3];
  const double *w = c->wide_from_device_euler;
  opcalib_get_rpy(c, rpy);
  int n = snprintf(buf, size, "opcalib 1\nrpy %.17g %.17g %.17g\nvalid_blocks %d\nwide %.17g %.17g %.17g\nheight %.17g\nend\n",
                   rpy[0], rpy[1], rpy[2], c->valid_blocks, w[0], w[1], w[2], c->height);
  return n > 0 && (size_t)n < size ? (size_t)n : 0;
}

int opcalib_load(opcalib_t *c, const char *text) {
  double rpy[3], wide[3], height;
  int blocks, end = -1;
  if (!text || sscanf(text, "opcalib 1 rpy %lf %lf %lf valid_blocks %3d wide %lf %lf %lf height %lf end%n",
                      &rpy[0], &rpy[1], &rpy[2], &blocks, &wide[0], &wide[1], &wide[2], &height, &end) != 8 || end < 0)
    return 0;
  if (text[end + strspn(text + end, " \r\n")] != '\0') return 0;
  const double slack = CLIP_MARGIN + 1e-9;
  if (!(is_bounded(rpy[0], 0.5) && rpy[1] >= PITCH_MIN - slack && rpy[1] <= PITCH_MAX + slack &&
        rpy[2] >= YAW_MIN - slack && rpy[2] <= YAW_MAX + slack && blocks >= 0 && blocks <= OPCALIB_INPUTS_WANTED &&
        is_bounded3(wide, MAX_ANGLE) && is_bounded(height, MAX_HEIGHT)))
    return 0;
  start(c, rpy, blocks, wide, height);
  return 1;
}
