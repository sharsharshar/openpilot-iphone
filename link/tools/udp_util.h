// Shared by the two bench programs. macOS and Linux.
#include <arpa/inet.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "opl_proto.h"

static inline uint64_t mono_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
}

static inline uint32_t random_u32(void) {
  uint32_t v = 0;
  FILE *f = fopen("/dev/urandom", "rb");
  if (!f || fread(&v, sizeof(v), 1, f) != 1) {
    fprintf(stderr, "cannot read /dev/urandom\n");
    exit(1);
  }
  fclose(f);
  return v;
}

static inline void load_key(const char *path, uint8_t key[OPL_KEY_LEN]) {
  uint8_t b[128];
  FILE *f = path ? fopen(path, "rb") : NULL;
  if (!f) {
    fprintf(stderr, "a key file is required: -k FILE (32 raw bytes or 64 hex digits)\n");
    exit(1);
  }
  const size_t n = fread(b, 1, sizeof(b), f);
  fclose(f);
  if (!opl_key_parse(b, n, key)) {
    fprintf(stderr, "%s: not a key (32 raw bytes or 64 hex digits)\n", path);
    exit(1);
  }
}
