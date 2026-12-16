#include "opcore.h"
#include <math.h>
#include <string.h>

const float OP_T_IDXS[OP_IDX_N] = {
  0.0f, 0.009765625f, 0.0390625f, 0.087890625f, 0.15625f, 0.244140625f, 0.3515625f, 0.478515625f, 0.625f,
  0.791015625f, 0.9765625f, 1.181640625f, 1.40625f, 1.650390625f, 1.9140625f, 2.197265625f, 2.5f,
  2.822265625f, 3.1640625f, 3.525390625f, 3.90625f, 4.306640625f, 4.7265625f, 5.166015625f, 5.625f,
  6.103515625f, 6.6015625f, 7.119140625f, 7.65625f, 8.212890625f, 8.7890625f, 9.384765625f, 10.0f };
const float OP_X_IDXS[OP_IDX_N] = {
  0.0f, 0.1875f, 0.75f, 1.6875f, 3.0f, 4.6875f, 6.75f, 9.1875f, 12.0f, 15.1875f, 18.75f, 22.6875f, 27.0f,
  31.6875f, 36.75f, 42.1875f, 48.0f, 54.1875f, 60.75f, 67.6875f, 75.0f, 82.6875f, 90.75f, 99.1875f, 108.0f,
  117.1875f, 126.75f, 136.6875f, 147.0f, 157.6875f, 168.75f, 180.1875f, 192.0f };

/* ------------------------------------------------------------------ warp matrix */

/* Warp destination is the 512x256 luma plane (model_w x model_h in tinygrad); the packed model image is
   6 x 128 x 256. Intrinsics of the model frames: openpilot common/transformations/model.py
   (medmodel: f=910, cx=256, cy=47.6; sbigmodel: f=455, cx=256, cy=0.5*(256+47.6)). */
static void inv3(const double a[9], double o[9]) {
  double c00 = a[4]*a[8] - a[5]*a[7], c01 = a[5]*a[6] - a[3]*a[8], c02 = a[3]*a[7] - a[4]*a[6];
  double det = a[0]*c00 + a[1]*c01 + a[2]*c02;
  double id = 1.0 / det;
  o[0] = c00*id;                       o[1] = (a[2]*a[7] - a[1]*a[8])*id;  o[2] = (a[1]*a[5] - a[2]*a[4])*id;
  o[3] = c01*id;                       o[4] = (a[0]*a[8] - a[2]*a[6])*id;  o[5] = (a[2]*a[3] - a[0]*a[5])*id;
  o[6] = c02*id;                       o[7] = (a[1]*a[6] - a[0]*a[7])*id;  o[8] = (a[0]*a[4] - a[1]*a[3])*id;
}
static void mul3(const double a[9], const double b[9], double o[9]) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      o[i*3 + j] = a[i*3]*b[j] + a[i*3 + 1]*b[3 + j] + a[i*3 + 2]*b[6 + j];
}

void op_warp_matrix(const float cam_intrinsics[9], const float rpy_calib[3], int big_model, float out_m[9]) {
  /* view_frame_from_device_frame = device_frame_from_view_frame^T */
  static const double V[9] = {0, 1, 0,  0, 0, 1,  1, 0, 0};
  const double f = big_model ? 455.0 : 910.0;
  const double cy = big_model ? 0.5 * (256.0 + 47.6) : 47.6;
  const double Km[9] = {f, 0, 256.0,  0, f, cy,  0, 0, 1};
  double KV[9], calib_from_model[9];
  mul3(Km, V, KV);                      /* model K @ view_from_calib(0,0,0)[:, :3] */
  inv3(KV, calib_from_model);

  /* rot_from_euler: Rz(yaw) @ Ry(pitch) @ Rx(roll) */
  double cx = cos((double)rpy_calib[0]), sx = sin((double)rpy_calib[0]);
  double cyy = cos((double)rpy_calib[1]), sy = sin((double)rpy_calib[1]);
  double cz = cos((double)rpy_calib[2]), sz = sin((double)rpy_calib[2]);
  const double Rx[9] = {1, 0, 0,  0, cx, -sx,  0, sx, cx};
  const double Ry[9] = {cyy, 0, sy,  0, 1, 0,  -sy, 0, cyy};
  const double Rz[9] = {cz, -sz, 0,  sz, cz, 0,  0, 0, 1};
  double t1[9], dev_from_calib[9], K[9], t2[9], cam_from_calib[9], m[9];
  mul3(Rz, Ry, t1);
  mul3(t1, Rx, dev_from_calib);
  for (int i = 0; i < 9; i++) K[i] = (double)cam_intrinsics[i];
  mul3(K, V, t2);
  mul3(t2, dev_from_calib, cam_from_calib);
  mul3(cam_from_calib, calib_from_model, m);
  for (int i = 0; i < 9; i++) out_m[i] = (float)m[i];
}

/* ------------------------------------------------------------------ frame warp */

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF /* match unfused float32 math of the reference */
#endif

/* Nearest-neighbour perspective sample, as tinygrad warp_perspective_tinygrad: integer destination
   coordinates (no +0.5 pixel-centre shift), float32 math, round-half-to-even, clamp to the source rectangle.
   Plane sampler: src(row, col) = base[row*stride + col*step]. */
static inline int clampi(float v, int hi) {
  float r = rintf(v);
  if (!(r > 0.0f)) return 0;            /* also maps NaN to 0 */
  if (r > (float)hi) return hi;
  return (int)r;
}

static void warp_plane(const uint8_t *base, int stride, int step, int src_w, int src_h,
                       const float M[9], int dst_w, int dst_h, float *out) {
  for (int yy = 0; yy < dst_h; yy++) {
    for (int xx = 0; xx < dst_w; xx++) {
      float fx = (float)xx, fy = (float)yy;
      float sx = M[0]*fx + M[1]*fy + M[2];
      float sy = M[3]*fx + M[4]*fy + M[5];
      float sw = M[6]*fx + M[7]*fy + M[8];
      sx = sx / sw; sy = sy / sw;
      int ix = clampi(sx, src_w - 1), iy = clampi(sy, src_h - 1);
      out[(size_t)yy * dst_w + xx] =
          (float)base[(size_t)iy * stride + (size_t)ix * step];
    }
  }
}

void op_frame_to_model_input(const uint8_t *y, int y_stride, const uint8_t *uv, int uv_stride,
                             int width, int height, const float m[9], float *out) {
  /* UV_SCALE @ M @ UV_SCALE_INV == elementwise scale (tinygrad frame_prepare_tinygrad) */
  const float mu[9] = {m[0], m[1], m[2]*0.5f,  m[3], m[4], m[5]*0.5f,  m[6]*2.0f, m[7]*2.0f, m[8]};
  const int plane = OP_IMG_H * OP_IMG_W;
  /* luma: 512x256 warp, deinterleaved into channels 0..3 as [r%2 + 2*(c%2)] -> (even/even, odd/even, even/odd, odd/odd) */
  for (int ch = 0; ch < 4; ch++) {
    int dr = ch & 1, dc = ch >> 1;
    float *o = out + ch * plane;
    /* dst luma coords: x = 2*c + dc, y = 2*r + dr */
    for (int r = 0; r < OP_IMG_H; r++) {
      for (int c = 0; c < OP_IMG_W; c++) {
        float fx = (float)(2*c + dc), fy = (float)(2*r + dr);
        float sx = m[0]*fx + m[1]*fy + m[2];
        float sy = m[3]*fx + m[4]*fy + m[5];
        float sw = m[6]*fx + m[7]*fy + m[8];
        sx = sx / sw; sy = sy / sw;
        int ix = clampi(sx, width - 1), iy = clampi(sy, height - 1);
        o[r*OP_IMG_W + c] = (float)y[(size_t)iy * y_stride + ix];
      }
    }
  }
  /* chroma: 256x128 warps of the deinterleaved U and V planes (size width/2 x height/2) */
  for (int ch = 0; ch < 2; ch++) {
    warp_plane(uv + ch, uv_stride, 2, width / 2, height / 2, mu, OP_IMG_W, OP_IMG_H,
               out + (4 + ch) * plane);
  }
}

/* ------------------------------------------------------------------ output parser */

/* upstream safe_exp clips the argument at 11; sigmoid(x) = 1 / (1 + safe_exp(-x)) */
static float op_sigmoid(float x) {
  double e = -(double)x;
  if (e > 11.0) e = 11.0;
  return (float)(1.0 / (1.0 + exp(e)));
}

/* Output layout of the openpilot 1.0 small model ("outputs" [1][2580]); these are the `output_slices` stored in the
   model's ONNX metadata. Only what the parser reads is named. Each mdn block holds the means first, then the stds. */
#define OFF_LANE_LINES      0     /* 0:528     4 lines x 33 x (y, z): 264 means, then 264 stds */
#define OFF_LANE_LINES_PROB 528   /* 528:536   4 x (logit of "not present", logit of "present") */
#define OFF_ROAD_EDGES      536   /* 536:800   2 edges x 33 x (y, z): 132 means, then 132 stds */
#define OFF_PLAN            917   /* 917:1907  33 x 15 means (pos, vel, acc, euler, rate), then 33 x 15 stds */
#define OFF_LEAD            1907  /* 1907:2051 144 = 2 x 72; the first 72 are the 3 hypotheses x 6 t x (x, y, v, a) means */
#define OFF_LEAD_PROB       2051  /* 2051:2054 3 logits (now, +2 s, +4 s) */
#define OFF_ACTION          2062  /* 2062:2066 action[0] = curvature numerator, action[1] = acceleration (m/s^2); [2], [3] unused by modeld */

#define DT_MDL 0.05
#define LONG_SMOOTH_SECONDS 0.3
#define LAT_SMOOTH_SECONDS 0.0
#define MIN_LAT_CONTROL_SPEED 0.3
#define MIN_ACTION_SPEED 2.5   /* modeld.py: desired_curvature = action[0,0] / max(2.5, v_ego)**2 */

static double smooth_value(double val, double prev, double tau) {
  double alpha = tau > 0.0 ? 1.0 - exp(-DT_MDL / tau) : 1.0;
  return alpha * val + (1.0 - alpha) * prev;
}

void op_parse_outputs(const float *o, float v_ego_in, float lat_t_in, float long_t_in,
                      const op_result_t *prev, op_result_t *out) {
  /* The model has an `action` output, so modeld's get_action_from_model takes its `action` branch and the action times
     (which only the plan branch uses) are not needed here; they stay in the signature, the model still takes them as input. */
  (void)lat_t_in; (void)long_t_in;
  /* Copy prev first so that out == prev works. */
  const float prev_curv = prev ? prev->desired_curvature : 0.0f;
  const float prev_acc = prev ? prev->desired_accel : 0.0f;

  const float *plan = o + OFF_PLAN;
  for (int i = 0; i < OP_IDX_N; i++) {
    for (int k = 0; k < 3; k++) {
      out->plan_pos[i][k] = plan[i*15 + k];
      out->plan_vel[i][k] = plan[i*15 + 3 + k];
    }
  }
  for (int l = 0; l < OP_NUM_LANE_LINES; l++) {
    for (int i = 0; i < OP_IDX_N; i++) {
      out->lane_lines[l][i][0] = o[OFF_LANE_LINES + (l*OP_IDX_N + i)*2];
      out->lane_lines[l][i][1] = o[OFF_LANE_LINES + (l*OP_IDX_N + i)*2 + 1];
    }
    out->lane_line_probs[l] = op_sigmoid(o[OFF_LANE_LINES_PROB + 2*l + 1]);
  }
  for (int e = 0; e < OP_NUM_ROAD_EDGES; e++)
    for (int i = 0; i < OP_IDX_N; i++) {
      out->road_edges[e][i][0] = o[OFF_ROAD_EDGES + (e*OP_IDX_N + i)*2];
      out->road_edges[e][i][1] = o[OFF_ROAD_EDGES + (e*OP_IDX_N + i)*2 + 1];
    }
  out->lead_prob = op_sigmoid(o[OFF_LEAD_PROB]);
  out->lead_x = o[OFF_LEAD]; out->lead_y = o[OFF_LEAD + 1]; out->lead_v = o[OFF_LEAD + 2];

  /* modeld.py get_action_from_model, `action` branch:
       desired_accel = action[0,1]; desired_curvature = action[0,0] / max(2.5, v_ego)**2
       stop = should_stop(v_ego, desired_accel)                       (v_ego < 0.3 and a < 0.1, on the unsmoothed value)
       desired_accel smoothed with tau 0.3 s against the previous action
       desired_curvature smoothed with tau 0.0 s (= unsmoothed) above 0.3 m/s, else the previous curvature held */
  double v_ego = v_ego_in > 0.0f ? (double)v_ego_in : 0.0;   /* modeld: v_ego = max(vEgo, 0) */
  double a_raw = o[OFF_ACTION + 1];
  double vc = v_ego > MIN_ACTION_SPEED ? v_ego : MIN_ACTION_SPEED;
  double curv = (double)o[OFF_ACTION] / (vc * vc);

  int stop = (v_ego < 0.3 && a_raw < 0.1) ? 1 : 0;
  double acc = smooth_value(a_raw, prev_acc, LONG_SMOOTH_SECONDS);
  if (v_ego > MIN_LAT_CONTROL_SPEED) curv = smooth_value(curv, prev_curv, LAT_SMOOTH_SECONDS);
  else curv = prev_curv;
  out->desired_curvature = (float)curv;
  out->desired_accel = (float)acc;
  out->should_stop = stop;
}

/* ------------------------------------------------------------------ frame history */

#define HIST_FRAME (OP_HIST_CAMS * OP_IMG_LEN)   /* one step: both cameras */

void op_hist_reset(op_hist_t *h) {
  memset(h->buf, 0, OP_HIST_BYTES);
  h->head = 0;
}

void op_hist_init(op_hist_t *h, uint8_t *buf) {
  h->buf = buf;
  op_hist_reset(h);
}

static void hist_advance(op_hist_t *h) { h->head = (h->head + 1) % OP_HIST_LEN; }

void op_hist_push_u8(op_hist_t *h, const uint8_t *frame) {
  memcpy(h->buf + (size_t)h->head * HIST_FRAME, frame, HIST_FRAME);
  hist_advance(h);
}

void op_hist_push_f32(op_hist_t *h, const float *frame) {
  uint8_t *dst = h->buf + (size_t)h->head * HIST_FRAME;
  for (size_t i = 0; i < HIST_FRAME; i++) {
    float v = rintf(frame[i]);
    dst[i] = !(v > 0.0f) ? 0 : (v > 255.0f ? 255 : (uint8_t)v);   /* NaN -> 0 */
  }
  hist_advance(h);
}

void op_hist_fill_stack(const op_hist_t *h, float *img_stack) {
  /* After a push, head is the slot of the image pushed OP_HIST_LEN-1 steps ago and head-1 the newest.
     The model uses frames 0 and 4 of the 5 kept, i.e. oldest and newest. */
  const int oldest = h->head, newest = (h->head + OP_HIST_LEN - 1) % OP_HIST_LEN;
  for (int cam = 0; cam < OP_HIST_CAMS; cam++) {
    const uint8_t *o = h->buf + (size_t)oldest * HIST_FRAME + (size_t)cam * OP_IMG_LEN;
    const uint8_t *n = h->buf + (size_t)newest * HIST_FRAME + (size_t)cam * OP_IMG_LEN;
    float *d = img_stack + (size_t)cam * 2 * OP_IMG_LEN;
    for (int i = 0; i < OP_IMG_LEN; i++) d[i] = (float)o[i];
    for (int i = 0; i < OP_IMG_LEN; i++) d[OP_IMG_LEN + i] = (float)n[i];
  }
}
