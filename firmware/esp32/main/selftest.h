// The scripted comparison run. selftest_script.c is portable and also built for the host (host/build.sh).
#ifndef SELFTEST_H
#define SELFTEST_H
#include <stdint.h>
// cycles: a free running cycle counter for timing, or NULL.
void selftest_run(uint32_t (*cycles)(void));
void selftest_main(void);  // firmware only
#endif
