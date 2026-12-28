/* See ANEChain.h. */
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "ANEChain.h"
#include "anecore.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_SEG 1024
#define MAX_PORT 64
#define MAX_VALUES_PER_OP 64
#define MAX_REFUSED_TYPES 32

typedef struct {
    int first, last;                 /* operations [first, last) */
    ane_runner *runner;              /* NULL: CPU */
    int nin, nout;
    int in[MAX_PORT], out[MAX_PORT]; /* tensor indices, in the runner's port order */
} segment;

typedef struct {
    char name[AC_NAME];
    size_t n;
    float *data;
} tensor;

struct ane_chain {
    ac_mil *mil;
    char *text;
    uint8_t *weights;
    size_t weights_len;
    char dir[1024], work[1024];
    ane_options opt;
    segment seg[MAX_SEG];
    int nseg, complete;
    int broken;                      /* a piece failed for a reason that says nothing about its operations */
    tensor *t;
    int nt, cap_t;
    int nin, nout, in[MAX_PORT], out[MAX_PORT], state_from[MAX_PORT];
    char *report;
    size_t report_len, report_cap;
    /* search */
    double deadline;
    int attempts, pieces;
    char why[2048];
    struct { char op[48]; int count; } refused[MAX_REFUSED_TYPES];
    int nrefused;
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void report(ane_chain *c, const char *fmt, ...) {
    char line[2600];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    size_t n = strlen(line);
    if (c->report_len + n + 2 > c->report_cap) {
        size_t nc = (c->report_len + n + 2) * 2;
        char *p = (char *)realloc(c->report, nc);
        if (!p) return;
        c->report = p;
        c->report_cap = nc;
    }
    memcpy(c->report + c->report_len, line, n);
    c->report_len += n;
    c->report[c->report_len++] = '\n';
    c->report[c->report_len] = 0;
    if (c->opt.log) c->opt.log(c->opt.log_ctx, line);
}

static uint8_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t *p = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        long n = ftell(f);
        if (n >= 0 && fseek(f, 0, SEEK_SET) == 0 && (p = (uint8_t *)malloc((size_t)n + 1)) != NULL) {
            if (fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); p = NULL; }
            else { p[n] = 0; *len = (size_t)n; }
        }
    }
    fclose(f);
    return p;
}

static int write_file(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = fwrite(p, 1, n, f) == n;
    return fclose(f) == 0 && ok;
}

/* Writes operations [first, last) as a program directory and compiles it. NULL with c->why on failure. */
static ane_runner *try_piece_as(ane_chain *c, int first, int last, int rank4) {
    char err[512] = "", path[1200], piece[1100];
    c->why[0] = 0;
    char *text = ac_mil_cut(c->mil, first, last, err, sizeof err);
    if (!text) { snprintf(c->why, sizeof c->why, "cannot cut: %s", err); return NULL; }
    snprintf(piece, sizeof piece, "%s/piece%d", c->work, c->pieces++);
    mkdir(piece, 0700);
    snprintf(path, sizeof path, "%s/model.mil", piece);
    int ok = write_file(path, text, strlen(text));
    free(text);
    if (ok && c->weights) {
        char from[1200];
        snprintf(path, sizeof path, "%s/weights", piece);
        mkdir(path, 0700);
        snprintf(path, sizeof path, "%s/weights/weight.bin", piece);
        snprintf(from, sizeof from, "%s/weights/weight.bin", c->dir);
        unlink(path);
        if (link(from, path) != 0) ok = write_file(path, c->weights, c->weights_len);
    }
    if (!ok) { snprintf(c->why, sizeof c->why, "cannot write the piece to %s", piece); c->broken = 1; return NULL; }
    int stage = ANE_OPEN_OK;
    ane_options o = c->opt;
    o.program_dir = piece;
    o.no_state = 1;
    o.stage = &stage;
    if (rank4) o.rank4_ports = 1;
    c->attempts++;
    ane_runner *r = ane_open(&o, c->why, sizeof c->why);
    if (!r && (stage == ANE_OPEN_CLASSES || stage == ANE_OPEN_LAYOUT || stage == ANE_OPEN_SURFACE)) c->broken = 1;
    /* the compiler has read the files; keep the disk use of a long search small */
    snprintf(path, sizeof path, "%s/weights/weight.bin", piece);
    unlink(path);
    snprintf(path, sizeof path, "%s/weights", piece);
    rmdir(path);
    snprintf(path, sizeof path, "%s/model.mil", piece);
    unlink(path);
    rmdir(piece);
    return r;
}

static ane_runner *try_piece(ane_chain *c, int first, int last) { return try_piece_as(c, first, last, 0); }

static int refused_count(ane_chain *c, const char *op, int add) {
    for (int i = 0; i < c->nrefused; i++)
        if (!strcmp(c->refused[i].op, op)) return c->refused[i].count += add;
    if (!add || c->nrefused == MAX_REFUSED_TYPES) return 0;
    snprintf(c->refused[c->nrefused].op, sizeof c->refused[0].op, "%s", op);
    return c->refused[c->nrefused++].count = add;
}

/* After two refusals of an operation type on its own, further ones of that type are not tried. */
static int known_refused(ane_chain *c, int k) { return refused_count(c, ac_mil_op_type(c->mil, k), 0) >= 2; }

static void add_segment(ane_chain *c, int first, int last, ane_runner *r) {
    if (!r && c->nseg && !c->seg[c->nseg - 1].runner && c->seg[c->nseg - 1].last == first) {
        c->seg[c->nseg - 1].last = last;
        return;
    }
    if (c->nseg == MAX_SEG) { ane_close(r); c->complete = 0; return; }
    segment *s = &c->seg[c->nseg++];
    memset(s, 0, sizeof *s);
    s->first = first;
    s->last = last;
    s->runner = r;
}

static int stopped(ane_chain *c, int s) {
    if (!c->broken) return 0;
    report(c, "STOPPED at operation %d, not the compiler's doing: %.1500s", s, c->why);
    c->complete = 0;
    return 1;
}

/* An operation the compiler does not take: CPU when there is code for it. */
static void cpu_or_gap(ane_chain *c, int k) {
    if (ac_host_can(c->mil, k)) add_segment(c, k, k + 1, NULL);
    else {
        report(c, "NOT COVERED: operation %d (%s): refused and there is no CPU code for it here", k, ac_mil_op_type(c->mil, k));
        c->complete = 0;
    }
}

static void search(ane_chain *c) {
    int n = ac_mil_num_ops(c->mil), s = 0;
    while (s < n) {
        if (now_s() > c->deadline) {
            report(c, "NOT TRIED: operations %d..%d (time budget used up)", s, n - 1);
            c->complete = 0;
            return;
        }
        if (known_refused(c, s)) { cpu_or_gap(c, s); s++; continue; }
        int limit = s + 1;
        while (limit < n && !known_refused(c, limit)) limit++;
        int skip = c->opt.skip_whole && s == 0 && limit == n && n > 1;
        ane_runner *best = skip ? NULL : try_piece(c, s, limit);
        if (best) { add_segment(c, s, limit, best); s = limit; continue; }
        if (stopped(c, s)) return;
        if (!skip) report(c, "operations %d..%d do not compile together: %.300s", s, limit - 1, c->why);
        /* largest prefix that compiles; assumes a prefix of a compilable piece compiles too */
        int lo = s, hi = limit;
        while (hi - lo > 1 && now_s() <= c->deadline) {
            int mid = lo + (hi - lo) / 2;
            ane_runner *r = try_piece(c, s, mid);
            if (r) { ane_close(best); best = r; lo = mid; }
            else hi = mid;
            if (stopped(c, s)) { ane_close(best); return; }
        }
        if (hi - lo > 1) {                     /* out of time: keep what compiled */
            if (best) { add_segment(c, s, lo, best); s = lo; }
            continue;
        }
        int bad = hi - 1;
        if (best) add_segment(c, s, lo, best);
        ane_runner *alone = bad == s && limit == s + 1 ? NULL : try_piece(c, bad, bad + 1);
        if (stopped(c, bad)) return;
        if (!alone) {
            char first_why[sizeof c->why];
            snprintf(first_why, sizeof first_why, "%s", c->why);
            if (limit == s + 1) snprintf(first_why, sizeof first_why, "(see the line above)");
            alone = try_piece_as(c, bad, bad + 1, 1);       /* is it the port ranks rather than the operation? */
            if (stopped(c, bad)) return;
            if (alone) report(c, "operation %d (%s) compiles only with rank-4 ports. Plain: %.600s", bad, ac_mil_op_type(c->mil, bad), first_why);
            else snprintf(c->why, sizeof c->why, "%s", first_why);
        }
        if (alone) {
            report(c, "operation %d (%s) compiles alone but not after operations %d..%d", bad, ac_mil_op_type(c->mil, bad), s, bad - 1);
            if (bad > s) { ane_close(alone); s = bad; }       /* start the next piece at it */
            else { add_segment(c, bad, bad + 1, alone); s = bad + 1; }
            continue;
        }
        report(c, "REFUSED alone: operation %d (%s): %.1500s", bad, ac_mil_op_type(c->mil, bad), c->why);
        refused_count(c, ac_mil_op_type(c->mil, bad), 1);
        cpu_or_gap(c, bad);
        s = bad + 1;
    }
}

static int tensor_index(ane_chain *c, const char *port, size_t n) {
    char name[AC_NAME];
    size_t len = strlen(port);
    if (len > 4 && !strcmp(port + len - 4, "__r4")) len -= 4;
    snprintf(name, sizeof name, "%.*s", (int)len, port);
    for (int i = 0; i < c->nt; i++)
        if (!strcmp(c->t[i].name, name)) return i;
    if (c->nt == c->cap_t) {
        int nc = c->cap_t ? c->cap_t * 2 : 256;
        tensor *p = (tensor *)realloc(c->t, (size_t)nc * sizeof *p);
        if (!p) return -1;
        c->t = p;
        c->cap_t = nc;
    }
    tensor *t = &c->t[c->nt];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->n = n;
    t->data = (float *)calloc(n ? n : 1, sizeof(float));
    return t->data ? c->nt++ : -1;
}

/* Buffers for every value that crosses a segment boundary or is used on the CPU. */
static int plan_tensors(ane_chain *c) {
    for (int i = 0; i < c->nin; i++) {
        const ac_value *v = ac_mil_param(c->mil, i);
        if ((c->in[i] = tensor_index(c, v->name, ac_elements(v->shape, v->rank))) < 0) return 0;
    }
    for (int i = 0; i < c->nout; i++) {
        const ac_value *v = ac_mil_output(c->mil, i);
        if ((c->out[i] = tensor_index(c, v->name, ac_elements(v->shape, v->rank))) < 0) return 0;
    }
    for (int k = 0; k < c->nseg; k++) {
        segment *s = &c->seg[k];
        if (s->runner) {
            s->nin = ane_num_inputs(s->runner);
            s->nout = ane_num_outputs(s->runner);
            if (s->nin > MAX_PORT || s->nout > MAX_PORT) return 0;
            for (int i = 0; i < s->nin + s->nout; i++) {
                ane_port p;
                if (i < s->nin) ane_input_port(s->runner, i, &p);
                else ane_output_port(s->runner, i - s->nin, &p);
                int t = tensor_index(c, p.name, (size_t)p.elements);
                if (t < 0) return 0;
                if (i < s->nin) s->in[i] = t;
                else s->out[i - s->nin] = t;
            }
        } else {
            for (int o = s->first; o < s->last; o++) {
                const ac_value *v[MAX_VALUES_PER_OP];
                int ni = ac_mil_op_inputs(c->mil, o, v, MAX_VALUES_PER_OP);
                for (int i = 0; i < ni; i++)
                    if (tensor_index(c, v[i]->name, ac_elements(v[i]->shape, v[i]->rank)) < 0) return 0;
                int no = ac_mil_op_outputs(c->mil, o, v, MAX_VALUES_PER_OP);
                for (int i = 0; i < no; i++)
                    if (tensor_index(c, v[i]->name, ac_elements(v[i]->shape, v[i]->rank)) < 0) return 0;
            }
        }
    }
    const ac_value *iv[MAX_PORT], *ov[MAX_PORT];
    for (int i = 0; i < c->nin; i++) iv[i] = ac_mil_param(c->mil, i);
    for (int i = 0; i < c->nout; i++) ov[i] = ac_mil_output(c->mil, i);
    ac_state_pairs(iv, c->nin, ov, c->nout, c->state_from);
    if (c->opt.no_state)
        for (int i = 0; i < c->nin; i++) c->state_from[i] = -1;
    return 1;
}

ane_chain *ane_chain_open(const ane_options *options, const char *work_dir, double budget_s, char *err, size_t err_len) {
    char path[1200], why[300] = "";
    size_t len = 0;
    ane_chain *c = (ane_chain *)calloc(1, sizeof *c);
    if (!c || !options || !options->program_dir || !work_dir) goto fail;
    c->opt = *options;
    snprintf(c->dir, sizeof c->dir, "%s", options->program_dir);
    snprintf(c->work, sizeof c->work, "%s", work_dir);
    c->opt.program_dir = c->dir;
    mkdir(c->work, 0700);
    snprintf(path, sizeof path, "%s/model.mil", c->dir);
    c->text = (char *)read_file(path, &len);
    if (!c->text) { if (err) snprintf(err, err_len, "cannot read %s", path); goto quiet; }
    c->mil = ac_mil_parse(c->text, len, why, sizeof why);
    if (!c->mil) { if (err) snprintf(err, err_len, "MIL: %s", why); goto quiet; }
    snprintf(path, sizeof path, "%s/weights/weight.bin", c->dir);
    c->weights = read_file(path, &c->weights_len);
    c->nin = ac_mil_num_params(c->mil);
    c->nout = ac_mil_num_outputs(c->mil);
    if (c->nin > MAX_PORT || c->nout > MAX_PORT) { if (err) snprintf(err, err_len, "too many ports"); goto quiet; }
    c->complete = 1;
    c->deadline = now_s() + budget_s;
    search(c);
    if (!plan_tensors(c)) { if (err) snprintf(err, err_len, "out of memory or a piece has too many ports"); goto quiet; }
    int ane = 0, cpu = 0;
    ane_chain_segments(c, &ane, &cpu);
    report(c, "chain: %d compiled pieces, %d CPU pieces, %s, after %d compile attempts", ane, cpu,
           c->complete ? "covers the whole program" : "DOES NOT cover the whole program", c->attempts);
    for (int k = 0; k < c->nseg; k++)
        report(c, "  %s operations %d..%d", c->seg[k].runner ? "ANE" : "CPU", c->seg[k].first, c->seg[k].last - 1);
    return c;
fail:
    if (err) snprintf(err, err_len, "bad arguments or out of memory");
quiet:
    ane_chain_close(c);
    return NULL;
}

void ane_chain_close(ane_chain *c) {
    if (!c) return;
    for (int k = 0; k < c->nseg; k++) ane_close(c->seg[k].runner);
    for (int i = 0; i < c->nt; i++) free(c->t[i].data);
    free(c->t);
    ac_mil_free(c->mil);
    free(c->text);
    free(c->weights);
    free(c->report);
    free(c);
}

int ane_chain_complete(const ane_chain *c) { return c && c->complete; }
const char *ane_chain_report(const ane_chain *c) { return c && c->report ? c->report : ""; }

int ane_chain_segments(const ane_chain *c, int *on_ane, int *on_cpu) {
    int a = 0, h = 0;
    for (int k = 0; c && k < c->nseg; k++) {
        if (c->seg[k].runner) a++;
        else h++;
    }
    if (on_ane) *on_ane = a;
    if (on_cpu) *on_cpu = h;
    return a + h;
}

int ane_chain_step(ane_chain *c, const float *const *inputs, float *const *outputs, ane_timing *t, double *cpu_ms,
                   char *err, size_t err_len) {
    ane_timing sum = {0, 0, 0};
    double cpu = 0;
    if (!c || !c->complete) { if (err) snprintf(err, err_len, "the chain does not cover the program"); return 0; }
    for (int i = 0; inputs && i < c->nin; i++)
        if (inputs[i]) memcpy(c->t[c->in[i]].data, inputs[i], c->t[c->in[i]].n * sizeof(float));
    for (int k = 0; k < c->nseg; k++) {
        segment *s = &c->seg[k];
        if (s->runner) {
            const float *in[MAX_PORT];
            float *out[MAX_PORT];
            ane_timing tm;
            for (int i = 0; i < s->nin; i++) in[i] = c->t[s->in[i]].data;
            for (int i = 0; i < s->nout; i++) out[i] = c->t[s->out[i]].data;
            if (!ane_step(s->runner, in, out, &tm, err, err_len)) return 0;
            sum.pack_ms += tm.pack_ms;
            sum.eval_ms += tm.eval_ms;
            sum.unpack_ms += tm.unpack_ms;
        } else {
            double t0 = now_s();
            for (int o = s->first; o < s->last; o++) {
                const ac_value *iv[MAX_VALUES_PER_OP], *ov[MAX_VALUES_PER_OP];
                int ni = ac_mil_op_inputs(c->mil, o, iv, MAX_VALUES_PER_OP), no = ac_mil_op_outputs(c->mil, o, ov, MAX_VALUES_PER_OP);
                const float *in[MAX_VALUES_PER_OP];
                float *out[MAX_VALUES_PER_OP];
                for (int i = 0; i < ni; i++) in[i] = c->t[tensor_index(c, iv[i]->name, 0)].data;
                for (int i = 0; i < no; i++) out[i] = c->t[tensor_index(c, ov[i]->name, 0)].data;
                if (!ac_host_exec(c->mil, o, in, out, c->weights, c->weights_len, err, err_len)) return 0;
            }
            cpu += (now_s() - t0) * 1000.0;
        }
    }
    for (int i = 0; outputs && i < c->nout; i++)
        if (outputs[i]) memcpy(outputs[i], c->t[c->out[i]].data, c->t[c->out[i]].n * sizeof(float));
    for (int i = 0; i < c->nin; i++)
        if (c->state_from[i] >= 0) {
            tensor *to = &c->t[c->in[i]], *from = &c->t[c->out[c->state_from[i]]];
            /* a state is stored as fp16 by the model: round as a runner surface would */
            for (size_t j = 0; j < to->n; j++) to->data[j] = ac_f16_to_f32(ac_f32_to_f16(from->data[j]));
        }
    if (t) *t = sum;
    if (cpu_ms) *cpu_ms = cpu;
    return 1;
}

void ane_chain_reset_state(ane_chain *c) {
    for (int i = 0; c && i < c->nin; i++)
        if (c->state_from[i] >= 0) memset(c->t[c->in[i]].data, 0, c->t[c->in[i]].n * sizeof(float));
}
