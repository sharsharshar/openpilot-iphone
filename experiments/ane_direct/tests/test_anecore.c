/* Tests of anecore (portable C). Run by run_tests.sh under ASan and UBSan:
 *   test_anecore <programs dir> <model weight.bin> */
#include "anecore.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails, checks;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) exit(2); return p; }

static uint8_t *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = (uint8_t *)xmalloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) exit(2);
    p[n] = 0;
    fclose(f);
    *len = (size_t)n;
    return p;
}

static void test_half(void) {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; h++) {
        float f = ac_f16_to_f32((uint16_t)h);
        uint16_t back = ac_f32_to_f16(f);
        if (isnan(f)) bad += !isnan(ac_f16_to_f32(back));
        else bad += back != h;
    }
    CHECK(bad == 0, "half round trip: %d values", bad);
#ifdef __FLT16_MANT_DIG__
    bad = 0;
    uint32_t x = 1;
    for (int i = 0; i < 20000000; i++) {
        x = x * 1664525u + 1013904223u;
        float f;
        uint32_t bits = i & 1 ? (x & 0x807FFFFFu) | ((uint32_t)(96 + (x >> 24) % 48) << 23) : x;
        memcpy(&f, &bits, 4);
        if (isnan(f)) continue;
        _Float16 r = (_Float16)f;
        uint16_t want;
        memcpy(&want, &r, 2);
        bad += ac_f32_to_f16(f) != want;
    }
    CHECK(bad == 0, "f32 to f16 differs from the compiler's conversion for %d values", bad);
#endif
    float in[11], out[11];
    uint16_t mid[11];
    for (int i = 0; i < 11; i++) in[i] = (float)i * 1.5f - 7.0f;
    ac_f32_to_f16_n(in, mid, 11);
    ac_f16_to_f32_n(mid, out, 11);
    CHECK(memcmp(in, out, sizeof in) == 0, "bulk conversion");
}

static void test_layout(void) {
    long shape[4] = {1, 3, 5, 7};
    ac_layout l;
    CHECK(ac_layout_assume(shape, 4, 2, &l), "assume");
    CHECK(l.stride[3] == 64 && l.stride[2] == 320 && ac_layout_bytes(&l) == 2 * 320 + 4 * 64 + 14, "assumed strides %zu %zu %zu", l.stride[3], l.stride[2], ac_layout_bytes(&l));
    ac_reported r = { 1, -1, 3, 5, 7, -1, -1, 1024, 128 };
    char why[256] = "";
    CHECK(ac_layout_reported(shape, 4, 2, &r, &l, why, sizeof why), "reported: %s", why);
    CHECK(l.stride[2] == 1024 && l.stride[3] == 128, "reported strides");
    float src[105], back[105];
    for (int i = 0; i < 105; i++) src[i] = (float)(i - 50) / 4.0f;
    size_t bytes = ac_layout_bytes(&l);
    uint8_t *surf = (uint8_t *)xmalloc(bytes);        /* exact size: ASan sees any overrun */
    memset(surf, 0xAB, bytes);
    ac_pack_f32(&l, surf, src);
    ac_unpack_f32(&l, surf, back);
    CHECK(memcmp(src, back, sizeof src) == 0, "pack/unpack f32");
    uint16_t v;
    memcpy(&v, surf + 1024 + 128 + 2 * 3, 2);       /* channel 1, row 1, column 3 */
    CHECK(ac_f16_to_f32(v) == src[35 + 7 + 3], "element placement");
    CHECK(surf[14] == 0xAB, "padding untouched");
    uint16_t h[105], h2[105];
    ac_f32_to_f16_n(src, h, 105);
    ac_pack_f16(&l, surf, h);
    ac_unpack_f16(&l, surf, h2);
    CHECK(memcmp(h, h2, sizeof h) == 0, "pack/unpack f16");
    free(surf);
    ac_layout l4;
    CHECK(ac_layout_assume(shape, 4, 4, &l4), "assume fp32");
    surf = (uint8_t *)xmalloc(ac_layout_bytes(&l4));
    ac_pack_f32(&l4, surf, src);
    ac_unpack_f32(&l4, surf, back);
    CHECK(memcmp(src, back, sizeof src) == 0, "pack/unpack fp32 surface");
    free(surf);

    /* rank 3 reported as N,C,H,W with the sizes in order, or flat: accepted. Permuted or wrong count: refused. */
    long s3[3] = {132, 1, 8};
    ac_reported ok = { 1, 1, 132, 1, 8, 8448, 8448, 64, 64 }, flat = { 1, 1, 1, 1, 1056, 2112, 2112, 2112, 2112 };
    ac_reported perm = { 1, 1, 8, 1, 132, -1, -1, 320, 320 }, count = { 1, 1, 132, 1, 4, -1, -1, 64, 64 };
    ac_reported nostride = { 1, 1, 132, 1, 8, -1, -1, -1, 64 }, narrow = { 1, 1, 132, 1, 8, -1, -1, 8, 8 };
    ac_reported missing = { 1, 1, -1, -1, -1, -1, -1, -1, -1 };
    CHECK(ac_layout_reported(s3, 3, 2, &ok, &l, why, sizeof why), "rank 3: %s", why);
    CHECK(ac_layout_reported(s3, 3, 2, &flat, &l, why, sizeof why), "flat: %s", why);
    CHECK(!ac_layout_reported(s3, 3, 2, &perm, &l, why, sizeof why) && strstr(why, "permutation"), "permuted accepted");
    CHECK(!ac_layout_reported(s3, 3, 2, &count, &l, why, sizeof why), "wrong count accepted");
    CHECK(!ac_layout_reported(s3, 3, 2, &nostride, &l, why, sizeof why), "missing plane stride accepted");
    CHECK(!ac_layout_reported(s3, 3, 2, &narrow, &l, why, sizeof why), "overlapping rows accepted");
    CHECK(!ac_layout_reported(s3, 3, 2, &missing, &l, why, sizeof why), "nothing reported accepted");
    ac_layout a, b;
    ac_layout_reported(s3, 3, 2, &ok, &a, why, sizeof why);
    ac_layout_assume(s3, 3, 2, &b);
    CHECK(ac_layout_equal(&a, &b), "same placement must compare equal");
    ac_layout_reported(s3, 3, 2, &flat, &b, why, sizeof why);
    CHECK(!ac_layout_equal(&a, &b), "different placement compares equal");
}

static void test_ports(void) {
    const char *want[3] = { "zeta", "alpha", "mid" };
    const char *have[3] = { "alpha@input", "mid@input", "zeta@input" };
    int idx[3], rank[3];
    CHECK(ac_match_names(want, 3, have, 3, idx) && idx[0] == 2 && idx[1] == 0 && idx[2] == 1, "name match %d %d %d", idx[0], idx[1], idx[2]);
    const char *wrong[3] = { "a", "b", "c" };
    CHECK(!ac_match_names(want, 3, wrong, 3, idx) && idx[0] == -1, "no match");
    ac_name_order(want, 3, rank);
    CHECK(rank[0] == 2 && rank[1] == 0 && rank[2] == 1, "name order");
    ac_value in[3], out[3];
    memset(in, 0, sizeof in);
    memset(out, 0, sizeof out);
    strcpy(in[0].name, "img"); in[0].rank = 1; in[0].shape[0] = 4;
    strcpy(in[1].name, "state_a"); in[1].rank = 1; in[1].shape[0] = 4;
    strcpy(in[2].name, "state_b__r4"); in[2].rank = 1; in[2].shape[0] = 8;
    strcpy(out[0].name, "outputs"); out[0].rank = 1; out[0].shape[0] = 4;
    strcpy(out[1].name, "next_state_b__r4"); out[1].rank = 1; out[1].shape[0] = 8;
    strcpy(out[2].name, "next_state_a"); out[2].rank = 1; out[2].shape[0] = 4;
    const ac_value *ip[3] = { &in[0], &in[1], &in[2] }, *op[3] = { &out[0], &out[1], &out[2] };
    int pair[3];
    ac_state_pairs(ip, 3, op, 3, pair);
    CHECK(pair[0] == -1 && pair[1] == 2 && pair[2] == 1, "state pairs %d %d %d", pair[0], pair[1], pair[2]);
    double v[20], med, p95;
    for (int i = 0; i < 20; i++) v[i] = 20 - i;
    ac_stats(v, 20, &med, &p95);
    CHECK(med == 10.5 && p95 == 19, "stats %g %g", med, p95);
    ac_stats(v, 1, &med, &p95);
    CHECK(med == 1 && p95 == 1, "stats of one");
    float g[3] = { 1, 2, 3 }, w[3] = { 1, 2.5f, NAN };
    double mx, mean;
    ac_diff(g, w, 2, &mx, &mean);
    CHECK(mx == 0.5 && mean == 0.25, "diff");
    ac_diff(g, w, 3, &mx, &mean);
    CHECK(isinf(mx), "nan diff must be infinite");
}

static void test_mil_errors(void) {
    static const char *bad[] = {
        "", "program", "func main(", "func main<ios18>(tensor<fp16, [1]> x) {",
        "func main<ios18>(tensor<fp16, [1]> x) { tensor<fp16, [1]> y = relu(x=z); } -> (y);",
        "func main<ios18>(tensor<fp16, [1]> x) { tensor<fp16, [1]> y = relu(x=x) } -> (y);",
        "func main<ios18>(tensor<fp16, [1]> x) { tensor<fp16, [1]> y = relu(x=x); } -> (nope);",
        "func main<ios18>(tensor<fp16, [?]> x) { } -> (x);",
        "func main<ios18>(tensor<fp16, [1]> x) { tensor<fp16, [1]> x = relu(x=x); } -> (x);",
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        char err[200] = "";
        ac_mil *m = ac_mil_parse(bad[i], strlen(bad[i]), err, sizeof err);
        CHECK(!m && err[0], "bad MIL %zu parsed", i);
        ac_mil_free(m);
    }
    /* every prefix of a good program must parse or fail cleanly */
    const char *good = "program(1.3)\n{\n func main<ios18>(tensor<fp16, [1, 2]> x) {\n  tensor<int32, [2]> s = const()[name=string(\"s\"), val=tensor<int32, [2]>([2, 1])];\n"
                       "  tensor<fp16, [2, 1]> y = reshape(shape=s, x=x)[name=string(\"y\")];\n } -> (y);\n}\n";
    for (size_t n = 0; n <= strlen(good); n++) {
        char err[200] = "";
        char *cut = (char *)xmalloc(n + 1);
        memcpy(cut, good, n);
        cut[n] = 0;
        ac_mil_free(ac_mil_parse(cut, n, err, sizeof err));
        free(cut);
    }
}

/* coremlc writes its own spelling: attributes with tensor<string> names, blank lines, multi-line headers. */
static void test_mil_coremlc_style(void) {
    const char *mil =
        "program(1.0)\n[buildInfo = dict<tensor<string, []>, tensor<string, []>>({{\"coremlc-version\", \"3304.6.1\"}})]\n{\n"
        "    func main<ios18>(tensor<fp32, [1, 2]> a_b, tensor<fp32, [1, 2]> traffic_convention) {\n"
        "            tensor<string, []> t = const()[name = tensor<string, []>(\"t\"), val = tensor<string, []>(\"fp16\")];\n"
        "            tensor<fp16, [1, 2]> a_fp16 = cast(dtype = t, x = a_b)[name = tensor<string, []>(\"cast_0\")];\n"
        "            tensor<int32, []> ax = const()[name = tensor<string, []>(\"ax\"), val = tensor<int32, []>(1)];\n"
        "            tensor<bool, []> il = const()[name = tensor<string, []>(\"il\"), val = tensor<bool, []>(false)];\n"
        "            tensor<fp16, [1, 4]> outputs = concat(axis = ax, interleave = il, values = (a_fp16, a_fp16))[name = tensor<string, []>(\"c\")];\n"
        "    } -> (outputs);\n}\n";
    char err[200] = "";
    ac_mil *m = ac_mil_parse(mil, strlen(mil), err, sizeof err);
    CHECK(m, "coremlc style: %s", err);
    if (!m) return;
    CHECK(ac_mil_num_params(m) == 2 && !strcmp(ac_mil_param(m, 0)->dtype, "fp32") && ac_mil_num_ops(m) == 2, "signature");
    CHECK(!strcmp(ac_mil_output(m, 0)->name, "outputs") && ac_mil_output(m, 0)->shape[1] == 4, "output type");
    const ac_value *v[4];
    CHECK(ac_mil_op_inputs(m, 1, v, 4) == 2 && v[0] == v[1], "list argument");
    float a[2] = { 3, 4 }, o[4] = { 0 };
    const float *in[2] = { a, a };
    float *out[1] = { o };
    CHECK(ac_host_exec(m, 1, in, out, NULL, 0, err, sizeof err) && o[2] == 3 && o[3] == 4, "concat on CPU: %s", err);
    float c[2] = { 3.14159f, 1.0f }, co[2];
    const float *cin[1] = { c };
    float *cout[1] = { co };
    CHECK(ac_host_exec(m, 0, cin, cout, NULL, 0, err, sizeof err) && co[0] == ac_f16_to_f32(ac_f32_to_f16(c[0])) && co[0] != c[0], "cast on CPU: %s", err);
    ac_mil_free(m);
}

static void test_rank4(void) {
    const char *mil = "program(1.3)\n{\n    func main<ios18>(tensor<fp16, [8]> x, tensor<fp16, [2, 1, 4]> state_s) {\n"
                      "        tensor<fp16, [8]> outputs = relu(x=x)[name=string(\"outputs\")];\n"
                      "        tensor<fp16, [2, 1, 4]> next_state_s = relu(x=state_s)[name=string(\"next_state_s\")];\n"
                      "    } -> (outputs, next_state_s);\n}\n";
    char err[200] = "";
    ac_mil *m = ac_mil_parse(mil, strlen(mil), err, sizeof err);
    CHECK(m, "%s", err);
    char *t = ac_mil_rank4(m, err, sizeof err);
    CHECK(t, "rank4: %s", err);
    ac_mil *r = ac_mil_parse(t, strlen(t), err, sizeof err);
    CHECK(r, "rank4 reparse: %s\n%s", err, t);
    if (r) {
        CHECK(ac_mil_num_params(r) == 2 && ac_mil_param(r, 0)->rank == 4 && ac_mil_param(r, 0)->shape[3] == 8, "input shape");
        CHECK(ac_mil_output(r, 1)->rank == 4 && ac_mil_output(r, 1)->shape[1] == 2 && !strcmp(ac_mil_output(r, 1)->name, "next_state_s__r4"), "output");
        const ac_value *ins[2] = { ac_mil_param(r, 0), ac_mil_param(r, 1) }, *outs[2] = { ac_mil_output(r, 0), ac_mil_output(r, 1) };
        int pair[2];
        ac_state_pairs(ins, 2, outs, 2, pair);
        CHECK(pair[0] == -1 && pair[1] == 1, "rank4 state pair");
    }
    ac_mil_free(r);
    free(t);
    ac_mil_free(m);
}

/* The real programs: parse, build the weights, cut at every ladder cut and around every single operation. */
static void test_programs(const char *dir, const char *base_path) {
    static const char *names[3] = { "dropin_io16", "A_io16", "base_io16" };
    size_t base_len, extra_len;
    char path[1024];
    uint8_t *base = slurp(base_path, &base_len);
    snprintf(path, sizeof path, "%s/extra.bin", dir);
    uint8_t *extra = slurp(path, &extra_len);
    for (int p = 0; p < 3; p++) {
        size_t mlen, rlen, wlen = 0;
        char err[300] = "";
        snprintf(path, sizeof path, "%s/%s.mil", dir, names[p]);
        char *mil = (char *)slurp(path, &mlen);
        snprintf(path, sizeof path, "%s/%s.recipe", dir, names[p]);
        char *recipe = (char *)slurp(path, &rlen);
        uint8_t *w = NULL;
        CHECK(ac_weights_build(recipe, base, base_len, extra, extra_len, &w, &wlen, err, sizeof err), "%s weights: %s", names[p], err);
        ac_mil *m = ac_mil_parse(mil, mlen, err, sizeof err);
        CHECK(m, "%s: %s", names[p], err);
        if (!m) continue;
        CHECK(ac_mil_num_params(m) == 6 && ac_mil_num_outputs(m) == 3, "%s signature", names[p]);
        for (int i = 0; i < ac_mil_num_params(m); i++) CHECK(!strcmp(ac_mil_param(m, i)->dtype, "fp16"), "%s input not fp16", names[p]);
        int n = ac_mil_num_ops(m), bad = 0;
        for (int k = 0; k < n; k++) {
            bad += !strcmp(ac_mil_op_type(m, k), "gather") || !strcmp(ac_mil_op_type(m, k), "cast");
            char *t = ac_mil_cut(m, k, k + 1, err, sizeof err);
            ac_mil *c = t ? ac_mil_parse(t, strlen(t), err, sizeof err) : NULL;
            CHECK(c && ac_mil_num_ops(c) == 1, "%s op %d (%s) alone: %s", names[p], k, ac_mil_op_type(m, k), err);
            ac_mil_free(c);
            free(t);
        }
        CHECK(bad == 0, "%s: %d gather or cast operations left", names[p], bad);
        for (int k = 25; k < n; k += 25) {
            char *t = ac_mil_cut(m, 0, k, err, sizeof err);
            ac_mil *c = t ? ac_mil_parse(t, strlen(t), err, sizeof err) : NULL;
            CHECK(c && ac_mil_num_ops(c) == k, "%s prefix %d: %s", names[p], k, err);
            ac_mil_free(c);
            free(t);
        }
        char *all = ac_mil_cut(m, 0, n, err, sizeof err);
        ac_mil *c = all ? ac_mil_parse(all, strlen(all), err, sizeof err) : NULL;
        CHECK(c && ac_mil_num_params(c) == 6 && ac_mil_num_outputs(c) == 3, "%s whole cut", names[p]);
        ac_mil_free(c);
        free(all);
        char *r4 = ac_mil_rank4(m, err, sizeof err);
        c = r4 ? ac_mil_parse(r4, strlen(r4), err, sizeof err) : NULL;
        CHECK(c, "%s rank4: %s", names[p], err);
        ac_mil_free(c);
        free(r4);

        /* a damaged source file must be noticed */
        if (p == 2 && w) {
            uint8_t *copy = (uint8_t *)xmalloc(base_len);
            memcpy(copy, base, base_len);
            for (size_t i = 100000; i < base_len; i += 1000000) copy[i] ^= 1;
            uint8_t *w2 = NULL;
            size_t l2;
            CHECK(!ac_weights_build(recipe, copy, base_len, extra, extra_len, &w2, &l2, err, sizeof err) && strstr(err, "differs"), "damaged weights accepted: %s", err);
            CHECK(!ac_weights_build(recipe, copy, 1000, extra, extra_len, &w2, &l2, err, sizeof err), "short weight file accepted");
            CHECK(!ac_weights_build("anerecipe 1\ntotal 128\nblob 64 1 1000000 0\n", copy, base_len, extra, extra_len, &w2, &l2, err, sizeof err), "blob past the end accepted");
            CHECK(!ac_weights_build("anerecipe 1\ntotal 256\nblob 64 1 4 0\ncopy b 0 4611686018427387904 2 1 1\n", copy, base_len, extra, extra_len, &w2, &l2, err, sizeof err), "overflowing copy accepted");
            free(copy);
        }
        free(w);
        free(mil);
        free(recipe);
        ac_mil_free(m);
    }
    free(base);
    free(extra);
    uint16_t one[3] = { 1, 2, 3 };
    size_t len;
    uint8_t *s = ac_weights_single(one, 3, &len);
    CHECK(s && len == 192 && s[64] == 0xEF && s[65] == 0xBE && s[128] == 1, "single blob file");
    free(s);
}

int main(int argc, char **argv) {
    if (argc != 3) { printf("usage: test_anecore <programs dir> <weight.bin>\n"); return 2; }
    test_half();
    test_layout();
    test_ports();
    test_mil_errors();
    test_mil_coremlc_style();
    test_rank4();
    test_programs(argv[1], argv[2]);
    printf("test_anecore: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
