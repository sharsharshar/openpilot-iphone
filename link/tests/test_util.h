#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "opl_proto.h"

static unsigned long checks __attribute__((unused));
#define CHECK(x) do { checks++; if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

// Recompute the tag after editing a message, to reach the checks behind it.
static inline void resign(uint8_t *m, size_t n, const uint8_t key[32]) {
  uint8_t mac[32];
  opl_hmac_sha256(key, 32, m, n - OPL_TAG_LEN, mac);
  memcpy(m + n - OPL_TAG_LEN, mac, OPL_TAG_LEN);
}
