/* A stand-in for Apple's private ANE classes (prefix "Fake"), so that everything around the real compiler can be
 * tested. It "compiles" by parsing the MIL with anecore, reports its own surface layouts, reads the surfaces by
 * those layouts and runs the operations on the CPU. It says nothing about what Apple's compiler accepts. */
#ifndef FAKE_ANE_H
#define FAKE_ANE_H

enum { FAKE_REPORT_FULL, FAKE_REPORT_NONE, FAKE_REPORT_PERMUTED, FAKE_REPORT_STATE_STRIDE,
       FAKE_REPORT_OTHER_KEYS /* 64-byte rows, reported under names the runner does not know */ };

typedef struct {
    int report;              /* FAKE_REPORT_... */
    char reject_ops[128];    /* op types, space separated: compiling a program that has one fails */
    int need_weights_offset; /* the weights dictionary offset that compiles */
    int need_rank4;          /* compiling a program with a port of lower rank fails */
    double hang_s;           /* evaluate sleeps this long */
    int raise;               /* evaluate raises an exception */
    int fail_eval;           /* evaluate returns NO with an error */
    /* counters */
    int compiles, loads, evals, unloads;
    void *state_in_surface;  /* IOSurface read for the input named state_s in the last evaluate */
} fake_config;

extern fake_config gFake;
void fake_reset(void);

#endif
