/* Command line over anecore, for check_programs.py:
 *   anetool weights <recipe> <base weight.bin> <extra.bin> <out>
 *   anetool cut <mil> <first> <last> <out mil>
 *   anetool rank4 <mil> <out mil>
 *   anetool ops <mil>                      "index type cpu" per operation
 *   anetool host <mil> <weight.bin> <dir>  runs every CPU operation: inputs <dir>/<op>.in<i>, outputs <dir>/<op>.out<i> (float32) */
#include "anecore.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = (uint8_t *)malloc((size_t)n + 1);
    if (!p || fread(p, 1, (size_t)n, f) != (size_t)n) exit(2);
    p[n] = 0;
    fclose(f);
    *len = (size_t)n;
    return p;
}

static void spit(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n || fclose(f)) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
}

int main(int argc, char **argv) {
    char err[300] = "";
    size_t n, bl, el, wl = 0;
    if (argc == 6 && !strcmp(argv[1], "weights")) {
        uint8_t *recipe = slurp(argv[2], &n), *base = slurp(argv[3], &bl), *extra = slurp(argv[4], &el), *w;
        if (!ac_weights_build((char *)recipe, base, bl, extra, el, &w, &wl, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
        spit(argv[5], w, wl);
        return 0;
    }
    if (argc < 3) return 2;
    uint8_t *text = slurp(argv[2], &n);
    ac_mil *m = ac_mil_parse((char *)text, n, err, sizeof err);
    if (!m) { fprintf(stderr, "%s\n", err); return 1; }
    if (argc == 6 && !strcmp(argv[1], "cut")) {
        char *t = ac_mil_cut(m, atoi(argv[3]), atoi(argv[4]), err, sizeof err);
        if (!t) { fprintf(stderr, "%s\n", err); return 1; }
        spit(argv[5], t, strlen(t));
    } else if (argc == 4 && !strcmp(argv[1], "rank4")) {
        char *t = ac_mil_rank4(m, err, sizeof err);
        if (!t) { fprintf(stderr, "%s\n", err); return 1; }
        spit(argv[3], t, strlen(t));
    } else if (argc == 3 && !strcmp(argv[1], "ops")) {
        for (int k = 0; k < ac_mil_num_ops(m); k++) printf("%d %s %d\n", k, ac_mil_op_type(m, k), ac_host_can(m, k));
    } else if (argc == 5 && !strcmp(argv[1], "host")) {
        uint8_t *w = slurp(argv[3], &wl);
        for (int k = 0; k < ac_mil_num_ops(m); k++) {
            if (!ac_host_can(m, k)) continue;
            const ac_value *iv[64], *ov[64];
            int ni = ac_mil_op_inputs(m, k, iv, 64), no = ac_mil_op_outputs(m, k, ov, 64);
            const float *in[64];
            float *out[64];
            char path[1024];
            for (int i = 0; i < ni; i++) {
                snprintf(path, sizeof path, "%s/%d.in%d", argv[4], k, i);
                size_t len;
                in[i] = (const float *)slurp(path, &len);
                if (len != 4 * ac_elements(iv[i]->shape, iv[i]->rank)) { fprintf(stderr, "op %d: bad input size\n", k); return 1; }
            }
            for (int i = 0; i < no; i++) out[i] = (float *)malloc(4 * ac_elements(ov[i]->shape, ov[i]->rank));
            if (!ac_host_exec(m, k, in, out, w, wl, err, sizeof err)) { fprintf(stderr, "op %d: %s\n", k, err); return 1; }
            for (int i = 0; i < no; i++) {
                snprintf(path, sizeof path, "%s/%d.out%d", argv[4], k, i);
                spit(path, out[i], 4 * ac_elements(ov[i]->shape, ov[i]->rank));
                free(out[i]);
            }
            for (int i = 0; i < ni; i++) free((void *)in[i]);
        }
    } else return 2;
    return 0;
}
