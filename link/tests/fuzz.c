// Decoder fuzz target. Raw input tests the outer checks; the re-tagged copy gets past the HMAC to the payload parsers.
// Built as a libFuzzer target, or with -DOPL_RANDOM_FUZZ as a standalone random mutator.
#include <stdint.h>
#include "opl_client.h"
#include "test_util.h"

static const uint8_t KEY[32] = {1, 2, 3};
static opl_client_t *C;

static void one(const uint8_t *d, size_t n) {
  opl_msg_t m;
  opl_event_t ev;
  if (!C) {
    C = malloc(opl_client_size());
    opl_client_config_t cfg = opl_client_default_config();
    opl_client_init(C, &cfg, KEY);
    opl_client_start(C, 0, 5);
  }
  opl_client_on_datagram(C, 1, d, n, &ev);
  if (opl_decode(d, n, KEY, &m) == OPL_OK) abort();  // forged tag
  if (n < OPL_HEADER_LEN + OPL_TAG_LEN || n > OPL_MAX_DATAGRAM) return;
  uint8_t *x = malloc(n);
  memcpy(x, d, n);
  x[0] = 'O'; x[1] = 'L'; x[2] = OPL_VERSION; x[22] = x[23] = 0;
  const size_t len = n - OPL_HEADER_LEN - OPL_TAG_LEN;
  x[20] = (uint8_t)len;
  x[21] = (uint8_t)(len >> 8);
  resign(x, n, KEY);
  if (opl_decode(x, n, KEY, &m) == OPL_OK) {
    // whatever decodes must re-encode to the same bytes
    uint8_t out[OPL_MAX_DATAGRAM];
    if (opl_encode(out, sizeof(out), m.type, m.session, m.seq, m.t_us, m.payload, m.len, KEY) != n || memcmp(out, x, n)) abort();
    opl_can_iter_t it;
    opl_can_frame_t f;
    if ((m.type == OPL_CAN_TX || m.type == OPL_CAN_RX) && opl_can_begin(m.payload, m.len, &it)) {
      while (opl_can_next(&it, &f)) {}
      if (it.left) abort();
    }
  }
  uint8_t type;
  uint32_t nonce;
  if (opl_peek_version(x, n, KEY, &type, &nonce) != 0) abort();  // our own version
  x[2] = d[2] == OPL_VERSION ? 1 : d[2];
  resign(x, n, KEY);
  (void)opl_peek_version(x, n, KEY, &type, &nonce);
  opl_client_on_datagram(C, 2, x, n, &ev);
  x[2] = OPL_VERSION;
  resign(x, n, KEY);
  opl_client_on_datagram(C, 2, x, n, &ev);
  if (ev.kind == OPL_EV_CAN_RX) {
    opl_can_frame_t f;
    while (opl_can_next(&ev.can, &f)) {}
  }
  free(x);
}

int LLVMFuzzerTestOneInput(const uint8_t *d, size_t n) {
  one(d, n);
  return 0;
}

#ifdef OPL_RANDOM_FUZZ
#include <time.h>
static uint64_t s = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)s; }
int main(int argc, char **argv) {
  const int seconds = argc > 1 ? atoi(argv[1]) : 30;
  const time_t end = time(NULL) + seconds;
  unsigned long n = 0;
  while (time(NULL) < end) {
    for (int k = 0; k < 1000; k++, n++) {
      uint8_t b[OPL_MAX_DATAGRAM + 8];
      size_t len = (rnd() % 4) ? 40 + rnd() % 100 : rnd() % sizeof(b);
      for (size_t i = 0; i < len; i++) b[i] = (rnd() % 3) ? (uint8_t)(rnd() % 4) : (uint8_t)rnd();
      static const uint8_t types[] = {1, 2, 3, 4, 0x10, 0x11, 0x12, 0x13, 0x14, 0x20, 0x21};
      if (len > 3 && rnd() % 8) b[3] = types[rnd() % sizeof(types)];
      uint8_t *t = malloc(len ? len : 1);
      memcpy(t, b, len);
      one(t, len);
      free(t);
    }
  }
  printf("random fuzz: %lu inputs, no failure\n", n);
  return 0;
}
#endif
