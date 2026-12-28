/* Sanitizer fuzz of opcalib: random model outputs and damaged state files must leave the state finite.
   Prints sizeof(opcalib_t) for test_opcalib.py. */
#include "../opcalib.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long long s = 88172645463325252ull;
static unsigned rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (unsigned)(s >> 16); }

static void check(const opcalib_t *c, const char *what) {
  double r[3];
  opcalib_get_rpy(c, r);
  int bad = !isfinite(c->height) || !isfinite(c->old_rpy_weight) || c->valid_blocks < 0 || c->valid_blocks > OPCALIB_INPUTS_WANTED ||
            c->status < 0 || c->status > 3 || opcalib_percent(c) < 0 || opcalib_percent(c) > 100;
  for (int i = 0; i < 3; i++) bad |= !isfinite(r[i]) || !isfinite(c->rpy[i]) || !isfinite(c->wide_from_device_euler[i]) || !isfinite(c->calib_spread[i]);
  for (int b = 0; b < OPCALIB_INPUTS_WANTED; b++)
    for (int i = 0; i < 3; i++) bad |= !isfinite(c->rpys[b][i]) || !isfinite(c->wides[b][i]) || !isfinite(c->heights[b]);
  if (bad) { fprintf(stderr, "state poisoned: %s\n", what); exit(1); }
}

int main(void) {
  static float out[2580];
  opcalib_t c;
  long used = 0, loaded = 0;
  opcalib_reset(&c);
  for (long step = 0; step < 200000; step++) {
    /* a plausible driving row, then damage */
    memset(out, 0, sizeof out);
    out[887] = 20.0f; out[888] = (float)((int)(rnd() % 200) - 100) / 100.0f; out[889] = (float)((int)(rnd() % 200) - 100) / 100.0f;
    for (int i = 0; i < 6; i++) { out[893 + i] = -6.0f; out[911 + i] = -6.0f; }
    out[907] = 1.2f;
    for (int n = rnd() % 4; n > 0; n--) {
      unsigned bits = rnd();
      memcpy(&out[887 + rnd() % 30], &bits, 4);
    }
    double warp[3] = {0, 0, 0}, v = rnd() % 16 ? 20.0 : (rnd() % 2 ? NAN : -1.0);
    if (rnd() % 16 == 0) warp[rnd() % 3] = rnd() % 2 ? NAN : 1e300;
    used += opcalib_update(&c, v, out, rnd() % 2 ? warp : NULL);
    if (step % 97 == 0) check(&c, "update");
    if (step % 5000 == 4999) opcalib_reset(&c);
  }
  check(&c, "update");

  char good[OPCALIB_STATE_MAX], text[OPCALIB_STATE_MAX];
  size_t n = opcalib_save(&c, good, sizeof good);
  if (!n || opcalib_save(&c, text, n) != 0 || opcalib_save(&c, text, 0) != 0) return fprintf(stderr, "save size check\n"), 1;
  for (long k = 0; k < 200000; k++) {
    size_t len = n;
    memcpy(text, good, n + 1);
    for (int e = 1 + rnd() % 4; e > 0; e--) {
      unsigned kind = rnd() % 4;
      if (kind == 0) len = rnd() % (len + 1);
      else if (kind == 1 && len) text[rnd() % len] = (char)rnd();
      else if (kind == 2 && len) text[rnd() % len] = "0123456789.-+einaf \n"[rnd() % 20];
      else if (len + 1 < sizeof text) { size_t at = rnd() % (len + 1); memmove(text + at + 1, text + at, len - at); text[at] = "123459e"[rnd() % 7]; len++; }
      text[len] = '\0';
    }
    char *exact = malloc(strlen(text) + 1);
    strcpy(exact, text);
    opcalib_t d = c;
    if (opcalib_load(&d, exact)) { loaded++; check(&d, "load"); }
    else if (memcmp(&d, &c, sizeof d)) return fprintf(stderr, "failed load changed the state\n"), 1;
    free(exact);
  }
  if (opcalib_load(&c, NULL)) return 1;
  printf("sizeof %zu used %ld loaded %ld\n", sizeof(opcalib_t), used, loaded);
  return 0;
}
