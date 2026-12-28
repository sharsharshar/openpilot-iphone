// ANEDirect and ANEChain against the fake classes of fake_ane.m. Built and run on macOS by CI (run_fake_tests.sh).
#import "ANEDirect.h"
#import "ANEChain.h"
#import "anecore.h"
#import "fake_ane.h"

#import <Foundation/Foundation.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails, checks, verbose;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void logLine(void *ctx, const char *line) {
    if (verbose) printf("  | %s\n", line);
    [(__bridge NSMutableString *)ctx appendFormat:@"%s\n", line];
}

#define CONSTS                                                                                                            \
    "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"                                          \
    "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"                     \
    "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"               \
    "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"                                                    \
    "        tensor<fp16, [2, 2, 1, 1]> W = const()[name=string(\"W\"), val=tensor<fp16, [2, 2, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n" \
    "        tensor<fp16, [2, 1, 4]> one = const()[name=string(\"one\"), val=tensor<fp16, [2, 1, 4]>([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])];\n"

// Inputs are declared out of name order on purpose.
static const char *kProgram =
    "program(1.3)\n[buildInfo = dict<string, string>({{\"a\", \"b\"}})]\n{\n"
    "    func main<ios18>(tensor<fp16, [1, 2, 3, 5]> zeta, tensor<fp16, [1, 2, 3, 5]> alpha, tensor<fp16, [2, 1, 4]> state_s, tensor<fp16, [1, 2, 3, 5]> mid) {\n" CONSTS
    "        tensor<fp16, [1, 2, 3, 5]> y = sub(x=zeta, y=alpha)[name=string(\"y\")];\n"
    "        tensor<fp16, [1, 2, 3, 5]> w = conv(dilations=st, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=mid)[name=string(\"w\")];\n"
    "        tensor<fp16, [2, 1, 4]> next_state_s = add(x=state_s, y=one)[name=string(\"next_state_s\")];\n"
    "    } -> (y, w, next_state_s);\n}\n";

// A longer one for the chain: two of its operation types get refused.
static const char *kLong =
    "program(1.3)\n{\n"
    "    func main<ios18>(tensor<fp16, [1, 2, 3, 4]> x, tensor<fp16, [2, 1, 4]> state_s) {\n"
    "        tensor<int32, [4]> perm = const()[name=string(\"perm\"), val=tensor<int32, [4]>([0, 1, 3, 2])];\n"
    "        string mode = const()[name=string(\"mode\"), val=string(\"EXACT\")];\n"
    "        tensor<fp16, [2, 1, 4]> one = const()[name=string(\"one\"), val=tensor<fp16, [2, 1, 4]>([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])];\n"
    "        tensor<fp16, [1, 2, 3, 4]> a = relu(x=x)[name=string(\"a\")];\n"
    "        tensor<fp16, [1, 2, 4, 3]> b = transpose(perm=perm, x=a)[name=string(\"b\")];\n"
    "        tensor<fp16, [1, 2, 4, 3]> c = sigmoid(x=b)[name=string(\"c\")];\n"
    "        tensor<fp16, [1, 2, 4, 3]> d = gelu(mode=mode, x=c)[name=string(\"d\")];\n"
    "        tensor<fp16, [1, 2, 4, 3]> e = silu(x=d)[name=string(\"e\")];\n"
    "        tensor<fp16, [1, 2, 4, 3]> f = add(x=e, y=b)[name=string(\"f\")];\n"
    "        tensor<fp16, [1, 2, 3, 4]> out = transpose(perm=perm, x=f)[name=string(\"out\")];\n"
    "        tensor<fp16, [2, 1, 4]> next_state_s = add(x=state_s, y=one)[name=string(\"next_state_s\")];\n"
    "    } -> (out, next_state_s);\n}\n";

// exp has no CPU code: refusing it leaves a gap.
static const char *kGap =
    "program(1.3)\n{\n    func main<ios18>(tensor<fp16, [1, 1, 1, 4]> x) {\n"
    "        tensor<fp16, [1, 1, 1, 4]> a = relu(x=x)[name=string(\"a\")];\n"
    "        tensor<fp16, [1, 1, 1, 4]> out = exp(x=a)[name=string(\"out\")];\n"
    "    } -> (out);\n}\n";

static NSString *programDir(NSString *name, const char *mil, BOOL weights) {
    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"fake_test_%d_%@", getpid(), name]];
    [fm removeItemAtPath:dir error:nil];
    [fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
    [[NSData dataWithBytes:mil length:strlen(mil)] writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    if (weights) {
        uint16_t w[4] = { ac_f32_to_f16(2), 0, 0, ac_f32_to_f16(2) };
        size_t n;
        uint8_t *blob = ac_weights_single(w, 4, &n);
        [[NSData dataWithBytes:blob length:n] writeToFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
        free(blob);
    }
    return dir;
}

static ane_options options(NSString *dir, NSMutableString *log) {
    ane_options o;
    memset(&o, 0, sizeof o);
    o.program_dir = strdup(dir.UTF8String);
    o.class_prefix = "Fake";
    o.log = logLine;
    o.log_ctx = (__bridge void *)log;
    return o;
}

// Three steps of kProgram. Returns the number of wrong values.
static int steps(ane_runner *r) {
    float zeta[30], alpha[30], mid[30], y[30], w[30], s[8];
    int wrong = 0;
    ane_reset_state(r);
    for (int step = 0; step < 3; step++) {
        for (int i = 0; i < 30; i++) {
            zeta[i] = (float)(i + step);
            alpha[i] = (float)(2 * i % 7);
            mid[i] = (float)(i % 11) / 4.0f;
        }
        const float *in[4] = { zeta, alpha, NULL, mid };
        float *out[3] = { y, w, s };
        char err[1024] = "";
        ane_timing t;
        if (!ane_step(r, in, out, &t, err, sizeof err)) { printf("step failed: %s\n", err); return 1000; }
        for (int i = 0; i < 30; i++) {
            wrong += y[i] != zeta[i] - alpha[i];
            wrong += w[i] != 2.0f * mid[i];
        }
        for (int i = 0; i < 8; i++) wrong += s[i] != (float)(step + 1);
    }
    return wrong;
}

static void testRunner(void) {
    NSString *dir = programDir(@"basic", kProgram, YES);
    NSMutableString *log = [NSMutableString string];
    char err[2048] = "";

    fake_reset();
    ane_options o = options(dir, log);
    ane_runner *r = ane_open(&o, err, sizeof err);
    CHECK(r, "open: %s", err);
    if (!r) return;
    const ane_info *info = ane_get_info(r);
    CHECK(info->zero_copy_states == 1 && info->copied_states == 0, "state carried by swapping");
    CHECK(info->assumed_layouts == 0 && info->assumed_order == 0 && info->weights_offset == 0 && info->compiled_before == 0, "info");
    ane_port p;
    CHECK(ane_input_port(r, 2, &p) && p.is_state && p.elements == 8 && !strcmp(p.name, "state_s"), "state port");
    CHECK(ane_output_port(r, 2, &p) && p.is_state, "next state port");
    CHECK(ane_find_input(r, "mid") == 3 && ane_find_output(r, "w") == 1 && ane_find_input(r, "nope") == -1, "find");
    CHECK(!ane_input_port(r, 4, &p) && !ane_set_input_f32(r, -1, (const float[1]){0}), "bad index");
    CHECK(steps(r) == 0, "values with reported layouts");
    void *s1, *s2, *s3;
    ane_eval(r, NULL, err, sizeof err);
    s1 = gFake.state_in_surface;
    ane_eval(r, NULL, err, sizeof err);
    s2 = gFake.state_in_surface;
    ane_eval(r, NULL, err, sizeof err);
    s3 = gFake.state_in_surface;
    CHECK(s1 != s2 && s1 == s3, "the two state surfaces alternate");
    // a state set by the caller is used by the next step
    float seven[8] = { 7, 7, 7, 7, 7, 7, 7, 7 }, out[8];
    CHECK(ane_set_input_f32(r, 2, seven) && ane_eval(r, NULL, err, sizeof err) && ane_get_output_f32(r, 2, out) && out[0] == 8, "preset state");
    uint16_t h[30];
    CHECK(ane_get_output_f16(r, 0, h) && ane_set_input_f16(r, 0, h), "half access");
    ane_close(r);
    CHECK(gFake.unloads == 1, "unloaded");

    // the same program again: Apple's copy is there, no compile
    int compiles = gFake.compiles;
    r = ane_open(&o, err, sizeof err);
    CHECK(r && ane_get_info(r)->compiled_before == 1 && gFake.compiles == compiles && ane_get_info(r)->compile_s == 0, "cached: %s", err);
    ane_close(r);
    o.purge_first = 1;
    r = ane_open(&o, err, sizeof err);
    CHECK(r && gFake.compiles == compiles + 1, "purge forces a compile: %s", err);
    ane_close(r);

    // other strides on the state output: copied, same values
    fake_reset();
    gFake.report = FAKE_REPORT_STATE_STRIDE;
    r = ane_open(&o, err, sizeof err);
    CHECK(r && ane_get_info(r)->copied_states == 1 && ane_get_info(r)->zero_copy_states == 0, "copy path: %s", err);
    if (r) CHECK(steps(r) == 0, "values on the copy path");
    ane_close(r);

    // nothing reported: assumed order (names) and 64-byte rows, which this fake then uses
    fake_reset();
    gFake.report = FAKE_REPORT_NONE;
    [log setString:@""];
    r = ane_open(&o, err, sizeof err);
    CHECK(r && ane_get_info(r)->assumed_layouts == 7 && ane_get_info(r)->assumed_order, "assumptions counted: %s", err);
    CHECK([log containsString:@"ASSUMPTION"], "assumptions logged");
    if (r) CHECK(steps(r) == 0, "values with assumed layouts");
    ane_close(r);

    // a wrong binding order is visible in the values
    fake_reset();
    o.order = ANE_ORDER_SIGNATURE;
    r = ane_open(&o, err, sizeof err);
    CHECK(r, "open in signature order: %s", err);
    if (r) CHECK(steps(r) != 0, "wrong order gives the right values?");
    ane_close(r);
    o.order = ANE_ORDER_NAME;
    r = ane_open(&o, err, sizeof err);
    CHECK(r && steps(r) == 0, "name order: %s", err);
    ane_close(r);
    o.order = ANE_ORDER_AUTO;

    fake_reset();
    gFake.report = FAKE_REPORT_PERMUTED;
    r = ane_open(&o, err, sizeof err);
    CHECK(!r && strstr(err, "permutation"), "permuted layout refused: %s", err);
    ane_close(r);
    int stage = -1;
    o.stage = &stage;
    CHECK(!ane_open(&o, err, sizeof err) && stage == ANE_OPEN_LAYOUT, "stage %d for a layout failure", stage);
    o.assume_layout = 1;
    r = ane_open(&o, err, sizeof err);
    CHECK(r && stage == ANE_OPEN_OK && ane_get_info(r)->assumed_layouts == 7, "assume_layout: %s", err);
    ane_close(r);
    o.assume_layout = 0;

    fake_reset();
    gFake.need_weights_offset = 64;
    r = ane_open(&o, err, sizeof err);
    CHECK(r && ane_get_info(r)->weights_offset == 64, "second weights offset: %s", err);
    ane_close(r);

    fake_reset();
    strcpy(gFake.reject_ops, "conv");
    r = ane_open(&o, err, sizeof err);
    CHECK(!r && strstr(err, "unsupported operation conv") && strstr(err, "fake.ane") && stage == ANE_OPEN_COMPILE, "Apple's text is returned: %s", err);
    ane_close(r);

    // four-dimensional ports, same values
    fake_reset();
    gFake.need_rank4 = 1;
    r = ane_open(&o, err, sizeof err);
    CHECK(!r && strstr(err, "four dimensions"), "low-rank ports refused: %s", err);
    o.rank4_ports = 1;
    r = ane_open(&o, err, sizeof err);
    CHECK(r && ane_input_port(r, 2, &p) && p.rank == 4 && p.is_state && !strcmp(p.name, "state_s__r4"), "rank-4 ports: %s", err);
    if (r) CHECK(steps(r) == 0, "values with rank-4 ports");
    ane_close(r);
    o.rank4_ports = 0;

    fake_reset();
    o.eval_timeout_s = 0.2;
    r = ane_open(&o, err, sizeof err);
    CHECK(r, "open: %s", err);
    gFake.hang_s = 1.0;
    float buf[30] = {0};
    const float *in[4] = { buf, buf, NULL, buf };
    CHECK(r && !ane_step(r, in, NULL, NULL, err, sizeof err) && strstr(err, "did not return"), "timeout: %s", err);
    CHECK(r && !ane_step(r, in, NULL, NULL, err, sizeof err) && strstr(err, "earlier"), "dead runner: %s", err);
    ane_close(r);
    usleep(1200000);    // let the late call finish
    o.eval_timeout_s = 0;

    fake_reset();
    r = ane_open(&o, err, sizeof err);
    gFake.raise = 1;
    CHECK(r && !ane_step(r, in, NULL, NULL, err, sizeof err) && strstr(err, "evaluate raised"), "exception: %s", err);
    gFake.raise = 0;
    gFake.fail_eval = 1;
    CHECK(r && !ane_step(r, in, NULL, NULL, err, sizeof err) && strstr(err, "ProgramEvaluationFailure"), "error: %s", err);
    gFake.fail_eval = 0;
    CHECK(r && ane_step(r, in, NULL, NULL, err, sizeof err), "works again after errors: %s", err);
    ane_close(r);

    o.class_prefix = "Nothing";
    r = ane_open(&o, err, sizeof err);
    CHECK(!r && strstr(err, "_ANEInMemoryModelDescriptor is not present"), "missing class: %s", err);
    o.class_prefix = "Broken";
    r = ane_open(&o, err, sizeof err);
    CHECK(!r && strstr(err, "selector modelWithMILText:weights:optionsPlist: is missing"), "missing selector: %s", err);
    o.class_prefix = "Fake";
    o.program_dir = "/nonexistent";
    CHECK(!ane_open(&o, err, sizeof err) && strstr(err, "model.mil"), "missing program: %s", err);
    ane_close(NULL);
    [NSFileManager.defaultManager removeItemAtPath:dir error:nil];
}

static int chainSteps(ane_chain *c, float *outs) {
    float x[24], s[8];
    ane_chain_reset_state(c);
    for (int step = 0; step < 3; step++) {
        for (int i = 0; i < 24; i++) x[i] = (float)((i + step) % 9 - 4) / 4.0f;
        const float *in[2] = { x, NULL };
        float *out[2] = { outs + step * 32, s };
        char err[1024] = "";
        double cpu;
        ane_timing t;
        if (!ane_chain_step(c, in, out, &t, &cpu, err, sizeof err)) { printf("chain step failed: %s\n", err); return 0; }
        memcpy(outs + step * 32 + 24, s, sizeof s);
    }
    return 1;
}

static void testChain(void) {
    NSString *dir = programDir(@"long", kLong, NO);
    NSString *work = [dir stringByAppendingString:@"_work"];
    NSMutableString *log = [NSMutableString string];
    char err[2048] = "";
    float whole[96], got[96];

    fake_reset();
    ane_options o = options(dir, log);
    ane_chain *c = ane_chain_open(&o, work.UTF8String, 60, err, sizeof err);
    CHECK(c && ane_chain_complete(c), "chain of a program that compiles: %s", err);
    int ane = 0, cpu = 0;
    if (c) CHECK(ane_chain_segments(c, &ane, &cpu) == 1 && ane == 1, "one piece: %d %d", ane, cpu);
    CHECK(c && chainSteps(c, whole) && whole[24] == 1 && whole[64 + 24] == 3, "values and state");
    ane_chain_close(c);

    fake_reset();
    strcpy(gFake.reject_ops, "transpose gelu");
    c = ane_chain_open(&o, work.UTF8String, 60, err, sizeof err);
    CHECK(c && ane_chain_complete(c), "chain around two refused operations: %s\n%s", err, ane_chain_report(c));
    if (c) {
        ane_chain_segments(c, &ane, &cpu);
        CHECK(ane >= 3 && cpu == 3, "segments: %d ANE %d CPU\n%s", ane, cpu, ane_chain_report(c));
        CHECK(strstr(ane_chain_report(c), "REFUSED alone: operation 1 (transpose)") && strstr(ane_chain_report(c), "(gelu)"), "report:\n%s", ane_chain_report(c));
        CHECK(chainSteps(c, got), "chain runs");
        int wrong = 0;
        for (int i = 0; i < 96; i++) wrong += fabsf(got[i] - whole[i]) > 0.002f;
        CHECK(wrong == 0, "chain differs from the whole program in %d values", wrong);
    }
    ane_chain_close(c);

    // the search can start below the whole program, and with wrapped ports
    fake_reset();
    gFake.need_rank4 = 1;
    strcpy(gFake.reject_ops, "gelu");
    o.skip_whole = o.rank4_ports = 1;
    c = ane_chain_open(&o, work.UTF8String, 60, err, sizeof err);
    CHECK(c && ane_chain_complete(c) && !strstr(ane_chain_report(c), "operations 0..7 do not"), "skip_whole: %s\n%s", err, ane_chain_report(c));
    if (c) {
        CHECK(chainSteps(c, got), "chain with rank-4 ports runs");
        int wrong = 0;
        for (int i = 0; i < 96; i++) wrong += fabsf(got[i] - whole[i]) > 0.002f;
        CHECK(wrong == 0, "rank-4 chain differs in %d values", wrong);
    }
    ane_chain_close(c);
    o.skip_whole = o.rank4_ports = 0;

    // a layout that cannot be used is not a refused operation: the search stops and nothing moves to the CPU
    fake_reset();
    gFake.report = FAKE_REPORT_PERMUTED;
    c = ane_chain_open(&o, work.UTF8String, 60, err, sizeof err);
    CHECK(c && !ane_chain_complete(c) && ane_chain_segments(c, &ane, &cpu) == 0 && strstr(ane_chain_report(c), "STOPPED at operation 0") &&
          !strstr(ane_chain_report(c), "REFUSED"), "layout failure: %s\n%s", err, ane_chain_report(c));
    ane_chain_close(c);

    // a refused convolution also runs on the CPU
    NSString *basic = programDir(@"conv", kProgram, YES);
    fake_reset();
    strcpy(gFake.reject_ops, "conv");
    o = options(basic, log);
    c = ane_chain_open(&o, work.UTF8String, 60, err, sizeof err);
    CHECK(c && ane_chain_complete(c), "refused convolution: %s\n%s", err, ane_chain_report(c));
    if (c) {
        float z[30], al[30], m[30], y[30], w[30], st[8];
        for (int i = 0; i < 30; i++) { z[i] = (float)i; al[i] = 1; m[i] = (float)i / 4; }
        const float *in[4] = { z, al, NULL, m };
        float *out[3] = { y, w, st };
        CHECK(ane_chain_step(c, in, out, NULL, NULL, err, sizeof err) && y[29] == 28 && w[29] == 14.5f && st[0] == 1, "values: %s", err);
    }
    ane_chain_close(c);

    // an operation with no CPU code leaves a gap, which is reported
    NSString *gap = programDir(@"gap", kGap, NO);
    fake_reset();
    strcpy(gFake.reject_ops, "exp");
    o = options(gap, log);
    c = ane_chain_open(&o, work.UTF8String, 60, err, sizeof err);
    CHECK(c && !ane_chain_complete(c) && strstr(ane_chain_report(c), "NOT COVERED: operation 1 (exp)"), "gap: %s\n%s", err, ane_chain_report(c));
    if (c) CHECK(!ane_chain_step(c, NULL, NULL, NULL, NULL, err, sizeof err), "an incomplete chain must not run");
    ane_chain_close(c);

    fake_reset();
    strcpy(gFake.reject_ops, "exp");
    c = ane_chain_open(&o, work.UTF8String, 0, err, sizeof err);
    CHECK(c && !ane_chain_complete(c) && strstr(ane_chain_report(c), "NOT TRIED"), "budget: %s", ane_chain_report(c));
    ane_chain_close(c);
    [NSFileManager.defaultManager removeItemAtPath:gap error:nil];

    NSFileManager *fm = NSFileManager.defaultManager;
    [fm removeItemAtPath:dir error:nil];
    [fm removeItemAtPath:basic error:nil];
    [fm removeItemAtPath:work error:nil];
}

int main(int argc, char **argv) {
    verbose = argc > 1 && !strcmp(argv[1], "-v");
    setvbuf(stdout, NULL, _IONBF, 0);
    @autoreleasepool {
        testRunner();
        testChain();
    }
    printf("test_anedirect: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
