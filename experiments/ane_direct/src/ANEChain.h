/* The fallback when a program does not compile whole: finds which operations the compiler refuses, splits the program
 * around them and runs the pieces one after another, doing the refused operations on the CPU (slowly: the chain is
 * for finding out and for correct numbers, not for speed). Plain C over ANEDirect.h and anecore.h. */
#ifndef ANECHAIN_H
#define ANECHAIN_H

#include "ANEDirect.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ane_chain ane_chain;

/* `options->program_dir` is the whole program. Pieces are written under `work_dir`. Compiling stops after
 * `budget_s` seconds (what is left is then reported as not tried). NULL only when the program cannot be read;
 * a chain that does not cover every operation is returned and says so. */
ane_chain *ane_chain_open(const ane_options *options, const char *work_dir, double budget_s, char *err, size_t err_len);
void ane_chain_close(ane_chain *c);
int ane_chain_complete(const ane_chain *c);          /* 1: ane_chain_step can run */
int ane_chain_segments(const ane_chain *c, int *on_ane, int *on_cpu);   /* returns the number of segments */
const char *ane_chain_report(const ane_chain *c);    /* text: segments, refused operations, Apple's words */

/* As ane_step, with the program's inputs and outputs in signature order. State inputs are carried here. */
int ane_chain_step(ane_chain *c, const float *const *inputs, float *const *outputs, ane_timing *t, double *cpu_ms,
                   char *err, size_t err_len);
void ane_chain_reset_state(ane_chain *c);

#ifdef __cplusplus
}
#endif
#endif
