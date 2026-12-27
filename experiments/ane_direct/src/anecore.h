/* anecore: the parts of the direct Neural Engine runner that need no Apple code. Plain C99, built into the app and
 * tested on Linux (tests/run_tests.sh): half floats, surface layouts and stride copies, the MIL text of a program
 * (parse, cut into pieces, rank-4 wrapper), a small CPU executor for some MIL ops, weight file assembly, port and
 * state pairing, timing statistics. */
#ifndef ANECORE_H
#define ANECORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AC_MAXRANK 5
#define AC_NAME 128
#define AC_MIN_SURFACE 16384   /* smaller ANE output surfaces are reported to fail silently */

/* ---------------------------------------------------------------- half precision (round to nearest, ties to even) */
uint16_t ac_f32_to_f16(float f);
float ac_f16_to_f32(uint16_t h);
void ac_f32_to_f16_n(const float *src, uint16_t *dst, size_t n);
void ac_f16_to_f32_n(const uint16_t *src, float *dst, size_t n);

/* ---------------------------------------------------------------- surface layouts */
typedef struct {
    size_t dim[5];      /* batches, depth, channels, height, width; their product is the element count */
    size_t stride[4];   /* bytes per step of: batch, depth, channel (plane), row */
    size_t elem;        /* 2 = fp16, 4 = fp32 */
} ac_layout;

/* What the loaded model reports for one port. -1 means "not reported". */
typedef struct {
    long batches, depth, channels, height, width;
    long batch_stride, depth_stride, plane_stride, row_stride;
} ac_reported;

size_t ac_elements(const long *shape, int rank);
/* The layout used when the model reports nothing: shape right-aligned to N,D,C,H,W, rows padded to 64 bytes. */
int ac_layout_assume(const long *shape, int rank, size_t elem, ac_layout *out);
/* Layout from the reported values. Returns 0 (and why) when they cannot describe the MIL shape without reordering. */
int ac_layout_reported(const long *shape, int rank, size_t elem, const ac_reported *r, ac_layout *out, char *why, size_t why_len);
size_t ac_layout_bytes(const ac_layout *l);                  /* bytes from the surface start to one past the last element */
int ac_layout_equal(const ac_layout *a, const ac_layout *b);
void ac_pack_f32(const ac_layout *l, void *surface, const float *src);       /* dense row-major source */
void ac_pack_f16(const ac_layout *l, void *surface, const uint16_t *src);
void ac_unpack_f32(const ac_layout *l, const void *surface, float *dst);
void ac_unpack_f16(const ac_layout *l, const void *surface, uint16_t *dst);

/* ---------------------------------------------------------------- MIL text */
typedef struct {
    char name[AC_NAME];
    char dtype[8];              /* fp16, fp32, int32, uint16, bool, string */
    int rank;
    long shape[AC_MAXRANK];
    int def_stmt;               /* statement that defines it, -1 for a function parameter */
    int is_const;
} ac_value;

typedef struct ac_mil ac_mil;

ac_mil *ac_mil_parse(const char *text, size_t len, char *err, size_t err_len);
void ac_mil_free(ac_mil *m);
int ac_mil_num_params(const ac_mil *m);
const ac_value *ac_mil_param(const ac_mil *m, int i);
int ac_mil_num_outputs(const ac_mil *m);
const ac_value *ac_mil_output(const ac_mil *m, int i);
const char *ac_mil_param_name(const ac_mil *m, int i);     /* "" when out of range */
const char *ac_mil_output_name(const ac_mil *m, int i);
/* Operations are the statements that are not const(). */
int ac_mil_num_ops(const ac_mil *m);
const char *ac_mil_op_type(const ac_mil *m, int k);
int ac_mil_op_inputs(const ac_mil *m, int k, const ac_value **vals, int max);    /* non-const inputs, argument order */
int ac_mil_op_outputs(const ac_mil *m, int k, const ac_value **vals, int max);
/* A new program made of the operations [first, last). Values it needs from outside become parameters; values used
 * after it (or returned by the original) become outputs. malloc'ed text, NULL on error. */
char *ac_mil_cut(const ac_mil *m, int first, int last, char *err, size_t err_len);
/* The same program with every input and output of rank below 4 passed as rank 4 (leading ones added) and reshaped
 * inside. The new port names end in "__r4". */
char *ac_mil_rank4(const ac_mil *m, char *err, size_t err_len);

/* CPU executor, for the chain fallback and for the fake ANE in tests: plain loops for the operations the programs
 * use. Correct rather than fast. */
int ac_host_can(const ac_mil *m, int k);
/* `in` follows ac_mil_op_inputs, `out` follows ac_mil_op_outputs, all dense float. weights may be NULL. */
int ac_host_exec(const ac_mil *m, int k, const float *const *in, float *const *out,
                 const uint8_t *weights, size_t weights_len, char *err, size_t err_len);

/* ---------------------------------------------------------------- weight files */
/* Builds a program's weights/weight.bin from the shipped model's weight.bin (`base`) and a small file of blobs that
 * cannot be copied from it (`extra`), following a recipe text (see make_programs.py). Checks a hash of every blob.
 * *out is malloc'ed. */
int ac_weights_build(const char *recipe, const uint8_t *base, size_t base_len, const uint8_t *extra, size_t extra_len,
                     uint8_t **out, size_t *out_len, char *err, size_t err_len);
uint64_t ac_fnv1a64(const void *p, size_t n);
/* Weight file holding one fp16 blob; the blob's MIL offset is 64. malloc'ed, size in *out_len. */
uint8_t *ac_weights_single(const uint16_t *data, size_t n, size_t *out_len);

/* ---------------------------------------------------------------- ports */
/* For each wanted name, its index in `have` ("@input"/"@output" suffixes ignored). Returns 1 when every name is
 * found exactly once. */
int ac_match_names(const char *const *want, int n, const char *const *have, int m, int *index);
/* rank[i] = position of names[i] in byte order. */
void ac_name_order(const char *const *names, int n, int *rank);
/* out_for_in[i] = index of the output "next_<input i>" with the same element count, else -1. */
void ac_state_pairs(const ac_value *const *ins, int n_in, const ac_value *const *outs, int n_out, int *out_for_in);

/* ---------------------------------------------------------------- statistics */
/* Sorts `v` in place. p95 is the nearest-rank value. */
void ac_stats(double *v, int n, double *median, double *p95);
void ac_diff(const float *got, const float *want, size_t n, double *max_abs, double *mean_abs);

#ifdef __cplusplus
}
#endif
#endif
