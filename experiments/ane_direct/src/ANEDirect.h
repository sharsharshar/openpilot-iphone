/* ANEDirect: compiles a MIL program with Apple's private AppleNeuralEngine.framework classes and evaluates it on the
 * Neural Engine without Core ML. For the owner's own device only; never for the App Store. Plain C interface.
 * A runner is used by one thread at a time. Nothing here allocates during ane_step (Apple's evaluate may). */
#ifndef ANEDIRECT_H
#define ANEDIRECT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ane_runner ane_runner;
typedef void (*ane_log_fn)(void *ctx, const char *line);

/* How MIL port names are matched to the model's symbol indices. AUTO takes what the loaded model reports and falls
 * back to byte order of the names (a third party's report for macOS), saying so in the log. */
enum { ANE_ORDER_AUTO = 0, ANE_ORDER_NAME = 1, ANE_ORDER_SIGNATURE = 2 };

/* Where ane_open stopped. COMPILE and LOAD are the Neural Engine's own answer to the program; the others are not. */
enum { ANE_OPEN_OK = 0, ANE_OPEN_PROGRAM, ANE_OPEN_CLASSES, ANE_OPEN_COMPILE, ANE_OPEN_LOAD, ANE_OPEN_LAYOUT, ANE_OPEN_SURFACE };

typedef struct {
    const char *program_dir;     /* model.mil and, if the program has constants, weights/weight.bin */
    unsigned qos;                /* 0: 21 */
    int order;                   /* ANE_ORDER_... */
    int assume_layout;           /* 1: ignore the reported strides, use 64-byte rows */
    int rank4_ports;             /* 1: give the compiler the program with every port wrapped to four dimensions; such a port
                                    is then called <name>__r4 */
    int no_state;                /* 1: do not carry next_state_x into state_x */
    int purge_first;             /* 1: ask Apple to drop its compiled copy first, to time a cold compile */
    int skip_whole;              /* ane_chain_open only: the whole program is known to fail, start with parts of it */
    double compile_timeout_s;    /* 0: 180. Used for compile, load and unload */
    double eval_timeout_s;       /* 0: 5 */
    ane_log_fn log;
    void *log_ctx;
    int *stage;                  /* if not NULL, ane_open writes an ANE_OPEN_... value here */
    const char *class_prefix;    /* tests only: use <prefix>_ANERequest etc. and do not load Apple's framework */
} ane_options;

typedef struct {
    const char *name;            /* owned by the runner */
    const char *dtype;           /* "fp16" or "fp32": what the surface holds */
    int rank;
    long shape[5];
    long elements;
    int is_state;                /* carried by the runner; pass NULL for it to ane_step */
} ane_port;

typedef struct {
    double compile_s, load_s;
    int compiled_before;         /* 1/0 as Apple answers before compiling, -1: cannot ask */
    int weights_offset;          /* "offset" in the weights dictionary that compiled, -1: no weights */
    int zero_copy_states, copied_states;
    int assumed_layouts;         /* ports placed without a usable report */
    int assumed_order;
} ane_info;

typedef struct { double pack_ms, eval_ms, unpack_ms; } ane_timing;

/* NULL on failure, with Apple's text (or ours) in err. */
ane_runner *ane_open(const ane_options *options, char *err, size_t err_len);
void ane_close(ane_runner *r);
const ane_info *ane_get_info(const ane_runner *r);
int ane_num_inputs(const ane_runner *r);
int ane_num_outputs(const ane_runner *r);
int ane_input_port(const ane_runner *r, int i, ane_port *out);
int ane_output_port(const ane_runner *r, int i, ane_port *out);
int ane_find_input(const ane_runner *r, const char *name);     /* index or -1 */
int ane_find_output(const ane_runner *r, const char *name);

/* One frame: pack the inputs, evaluate, unpack the outputs. `inputs` and `outputs` have one dense row-major float
 * array per port, in signature order; NULL skips a port (state inputs keep the carried value). Returns 0 and the
 * reason on failure; after a timeout the runner is dead. */
int ane_step(ane_runner *r, const float *const *inputs, float *const *outputs, ane_timing *t, char *err, size_t err_len);

/* The same in parts, also with half floats. */
int ane_set_input_f32(ane_runner *r, int i, const float *src);
int ane_set_input_f16(ane_runner *r, int i, const uint16_t *src);
int ane_eval(ane_runner *r, ane_timing *t, char *err, size_t err_len);
int ane_get_output_f32(const ane_runner *r, int i, float *dst);
int ane_get_output_f16(const ane_runner *r, int i, uint16_t *dst);
void ane_reset_state(ane_runner *r);     /* states back to zero */

#ifdef __cplusplus
}
#endif
#endif
