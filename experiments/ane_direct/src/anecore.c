/* See anecore.h. Plain C99, no Apple headers. */
#include "anecore.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static void set_err(char *err, size_t n, const char *fmt, ...) {
    va_list ap;
    if (!err || n == 0) return;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

/* ================================================================ half precision */

uint16_t ac_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t fe = (x >> 23) & 0xFFu;
    uint32_t m = x & 0x7FFFFFu;
    if (fe == 0xFFu) return (uint16_t)(sign | 0x7C00u | (m ? (0x200u | (m >> 13)) : 0u));
    int e = (int)fe - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        int sh = 14 - e;
        uint32_t r = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) r++;
    return (uint16_t)(sign | r);
}

float ac_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t x;
    float f;
    if (e == 0) {
        f = (float)m * (1.0f / 16777216.0f);
        return s ? -f : f;
    }
    if (e == 31) x = s | 0x7F800000u | (m << 13);
    else x = s | ((e + 112u) << 23) | (m << 13);
    memcpy(&f, &x, 4);
    return f;
}

void ac_f32_to_f16_n(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
#endif
    for (; i < n; i++) dst[i] = ac_f32_to_f16(src[i]);
}

void ac_f16_to_f32_n(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
#endif
    for (; i < n; i++) dst[i] = ac_f16_to_f32(src[i]);
}

/* ================================================================ layouts */

size_t ac_elements(const long *shape, int rank) {
    size_t n = 1;
    for (int i = 0; i < rank; i++) n *= shape[i] > 0 ? (size_t)shape[i] : 0;
    return n;
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

int ac_layout_assume(const long *shape, int rank, size_t elem, ac_layout *out) {
    if (rank < 0 || rank > AC_MAXRANK || (elem != 2 && elem != 4) || ac_elements(shape, rank) == 0) return 0;
    for (int i = 0; i < 5; i++) out->dim[i] = 1;
    for (int i = 0; i < rank; i++) out->dim[5 - rank + i] = (size_t)shape[i];
    out->elem = elem;
    out->stride[3] = align_up(out->dim[4] * elem, 64);
    out->stride[2] = out->stride[3] * out->dim[3];
    out->stride[1] = out->stride[2] * out->dim[2];
    out->stride[0] = out->stride[1] * out->dim[1];
    return 1;
}

int ac_layout_reported(const long *shape, int rank, size_t elem, const ac_reported *r, ac_layout *out, char *why, size_t why_len) {
    size_t n = ac_elements(shape, rank);
    if (rank < 0 || rank > AC_MAXRANK || (elem != 2 && elem != 4) || n == 0) {
        set_err(why, why_len, "unusable shape or element size");
        return 0;
    }
    if (r->channels < 1 || r->height < 1 || r->width < 1) {
        set_err(why, why_len, "channels/height/width not reported");
        return 0;
    }
    long d[5] = { r->batches > 0 ? r->batches : 1, r->depth > 0 ? r->depth : 1, r->channels, r->height, r->width };
    size_t prod = 1;
    for (int i = 0; i < 5; i++) prod *= (size_t)d[i];
    if (prod != n) {
        set_err(why, why_len, "reported N,D,C,H,W %ld,%ld,%ld,%ld,%ld has %zu elements, the MIL shape %zu", d[0], d[1], d[2], d[3], d[4], prod, n);
        return 0;
    }
    /* The mapping must be a reshape, not a permutation: the sizes other than 1 must appear in the same order, or the
       model reports one flat dimension. */
    long a[AC_MAXRANK], b[5];
    int na = 0, nb = 0;
    for (int i = 0; i < rank; i++) if (shape[i] != 1) a[na++] = shape[i];
    for (int i = 0; i < 5; i++) if (d[i] != 1) b[nb++] = d[i];
    int same = na == nb;
    for (int i = 0; same && i < na; i++) same = a[i] == b[i];
    if (!same && nb > 1) {
        set_err(why, why_len, "reported dimensions are not the MIL shape in the same order (possible permutation): N,D,C,H,W %ld,%ld,%ld,%ld,%ld",
                d[0], d[1], d[2], d[3], d[4]);
        return 0;
    }
    for (int i = 0; i < 5; i++) out->dim[i] = (size_t)d[i];
    out->elem = elem;
    long rep[4] = { r->batch_stride, r->depth_stride, r->plane_stride, r->row_stride };
    static const char *names[4] = { "BatchStride", "DepthStride", "PlaneStride", "RowStride" };
    size_t inner = out->dim[4] * elem;     /* smallest legal stride of the level below */
    for (int k = 3; k >= 0; k--) {
        size_t count = out->dim[k];        /* how many times this stride is stepped */
        if (rep[k] > 0 && count > 1) {
            if ((size_t)rep[k] < inner || (size_t)rep[k] % elem != 0) {
                set_err(why, why_len, "reported %s %ld is smaller than the %zu bytes it has to step over", names[k], rep[k], inner);
                return 0;
            }
            out->stride[k] = (size_t)rep[k];
        } else if (count > 1) {
            set_err(why, why_len, "%s not reported but dimension has %zu entries", names[k], count);
            return 0;
        } else {
            out->stride[k] = rep[k] > 0 && (size_t)rep[k] >= inner ? (size_t)rep[k] : inner;
        }
        inner = out->stride[k] * count;
    }
    return 1;
}

size_t ac_layout_bytes(const ac_layout *l) {
    size_t n = l->dim[4] * l->elem;
    for (int i = 0; i < 4; i++) n += (l->dim[i] - 1) * l->stride[i];
    return n;
}

int ac_layout_equal(const ac_layout *a, const ac_layout *b) {
    if (a->elem != b->elem) return 0;
    for (int i = 0; i < 5; i++) if (a->dim[i] != b->dim[i]) return 0;
    for (int i = 0; i < 4; i++) if (a->dim[i] > 1 && a->stride[i] != b->stride[i]) return 0;
    return 1;
}

#define AC_FOR_ROWS(l, body)                                                                   \
    do {                                                                                       \
        size_t w = (l)->dim[4], at = 0;                                                        \
        for (size_t n_ = 0; n_ < (l)->dim[0]; n_++)                                            \
            for (size_t d_ = 0; d_ < (l)->dim[1]; d_++)                                        \
                for (size_t c_ = 0; c_ < (l)->dim[2]; c_++)                                    \
                    for (size_t h_ = 0; h_ < (l)->dim[3]; h_++, at += w) {                     \
                        size_t off = n_ * (l)->stride[0] + d_ * (l)->stride[1] +               \
                                     c_ * (l)->stride[2] + h_ * (l)->stride[3];                \
                        body;                                                                  \
                    }                                                                          \
    } while (0)

void ac_pack_f32(const ac_layout *l, void *surface, const float *src) {
    uint8_t *s = (uint8_t *)surface;
    AC_FOR_ROWS(l, {
        if (l->elem == 2) ac_f32_to_f16_n(src + at, (uint16_t *)(s + off), w);
        else memcpy(s + off, src + at, w * 4);
    });
}

void ac_pack_f16(const ac_layout *l, void *surface, const uint16_t *src) {
    uint8_t *s = (uint8_t *)surface;
    AC_FOR_ROWS(l, {
        if (l->elem == 2) memcpy(s + off, src + at, w * 2);
        else ac_f16_to_f32_n(src + at, (float *)(s + off), w);
    });
}

void ac_unpack_f32(const ac_layout *l, const void *surface, float *dst) {
    const uint8_t *s = (const uint8_t *)surface;
    AC_FOR_ROWS(l, {
        if (l->elem == 2) ac_f16_to_f32_n((const uint16_t *)(s + off), dst + at, w);
        else memcpy(dst + at, s + off, w * 4);
    });
}

void ac_unpack_f16(const ac_layout *l, const void *surface, uint16_t *dst) {
    const uint8_t *s = (const uint8_t *)surface;
    AC_FOR_ROWS(l, {
        if (l->elem == 2) memcpy(dst + at, s + off, w * 2);
        else ac_f32_to_f16_n((const float *)(s + off), dst + at, w);
    });
}

/* ================================================================ MIL parsing */

typedef struct { char key[32]; int nval; int *val; } ac_arg;

typedef struct {
    size_t pos, len;          /* text of the statement without the ';', trimmed */
    size_t attr_pos, attr_len;/* inside [ ] after the call */
    char op[48];
    int is_const;
    int nout, *out;
    int narg;
    ac_arg *arg;
} ac_stmt;

struct ac_mil {
    char *text;
    size_t len;
    size_t header_len;        /* everything before "func" */
    size_t decl_pos, decl_len;/* "func main<ios18>" */
    ac_value *val;
    int nval, cap_val;
    int *hash;                /* value index + 1, open addressing */
    size_t hash_size;
    ac_stmt *st;
    int nst, cap_st;
    int *param, nparam;
    int *output, noutput;
    int *ops, nops;           /* statement indices of the non-const statements */
};

static int is_ident(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '@' || c == '.' || c == '$';
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *trim_end(const char *p, const char *end) {
    while (end > p && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\n' || end[-1] == '\r')) end--;
    return end;
}

static const char *skip_string(const char *p, const char *end) {   /* p at the opening quote */
    for (p++; p < end; p++) {
        if (*p == '\\') p++;
        else if (*p == '"') return p + 1;
    }
    return end;
}

/* First `stop` at nesting depth 0, outside strings; `end` when there is none. */
static const char *scan_to(const char *p, const char *end, char stop) {
    int depth = 0;
    while (p < end) {
        char c = *p;
        if (c == '"') { p = skip_string(p, end); continue; }
        if (depth == 0 && c == stop) return p;
        if (c == '(' || c == '[' || c == '{' || c == '<') depth++;
        else if (c == ')' || c == ']' || c == '}' || c == '>') depth--;
        p++;
    }
    return end;
}

static uint64_t hash_str(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ull; }
    return h;
}

static int find_value(const ac_mil *m, const char *name, size_t n) {
    if (!m->hash_size || n >= AC_NAME) return -1;
    size_t i = (size_t)hash_str(name, n) & (m->hash_size - 1);
    while (m->hash[i]) {
        int v = m->hash[i] - 1;
        if (strlen(m->val[v].name) == n && memcmp(m->val[v].name, name, n) == 0) return v;
        i = (i + 1) & (m->hash_size - 1);
    }
    return -1;
}

static void hash_put(ac_mil *m, int v) {
    size_t i = (size_t)hash_str(m->val[v].name, strlen(m->val[v].name)) & (m->hash_size - 1);
    while (m->hash[i]) i = (i + 1) & (m->hash_size - 1);
    m->hash[i] = v + 1;
}

/* Parses "tensor<fp16, [1, 2]> name" or "string name". Returns the value index or -1. */
static int add_value(ac_mil *m, const char *p, const char *end, int def_stmt, char *err, size_t err_len) {
    ac_value v;
    memset(&v, 0, sizeof v);
    v.def_stmt = def_stmt;
    p = skip_ws(p, end);
    const char *q = p;
    while (q < end && is_ident(*q)) q++;
    if (q - p == 6 && memcmp(p, "tensor", 6) == 0 && q < end && *q == '<') {
        p = skip_ws(q + 1, end);
        q = p;
        while (q < end && is_ident(*q)) q++;
        if (q == p || (size_t)(q - p) >= sizeof v.dtype) goto bad;
        memcpy(v.dtype, p, (size_t)(q - p));
        p = skip_ws(q, end);
        if (p >= end || *p != ',') goto bad;
        p = skip_ws(p + 1, end);
        if (p >= end || *p != '[') goto bad;
        p = skip_ws(p + 1, end);
        while (p < end && *p != ']') {
            char *ne;
            long d = strtol(p, &ne, 10);
            if (ne == p || d < 0 || v.rank >= AC_MAXRANK) goto bad;
            v.shape[v.rank++] = d;
            p = skip_ws(ne, end);
            if (p < end && *p == ',') p = skip_ws(p + 1, end);
        }
        if (p >= end) goto bad;
        p = skip_ws(p + 1, end);
        if (p >= end || *p != '>') goto bad;
        p++;
    } else {
        if (q == p || (size_t)(q - p) >= sizeof v.dtype) goto bad;
        memcpy(v.dtype, p, (size_t)(q - p));
        p = q;
    }
    p = skip_ws(p, end);
    q = p;
    while (q < end && is_ident(*q)) q++;
    if (q == p || (size_t)(q - p) >= AC_NAME || skip_ws(q, end) != end) goto bad;
    memcpy(v.name, p, (size_t)(q - p));
    if (find_value(m, v.name, strlen(v.name)) >= 0) {
        set_err(err, err_len, "value '%s' defined twice", v.name);
        return -1;
    }
    if (m->nval == m->cap_val) {
        int nc = m->cap_val ? m->cap_val * 2 : 256;
        ac_value *nv = (ac_value *)realloc(m->val, (size_t)nc * sizeof *nv);
        if (!nv) { set_err(err, err_len, "out of memory"); return -1; }
        m->val = nv;
        m->cap_val = nc;
    }
    if ((size_t)(m->nval + 1) * 2 > m->hash_size) {
        size_t ns = m->hash_size ? m->hash_size * 2 : 1024;
        int *nh = (int *)calloc(ns, sizeof *nh);
        if (!nh) { set_err(err, err_len, "out of memory"); return -1; }
        free(m->hash);
        m->hash = nh;
        m->hash_size = ns;
        for (int i = 0; i < m->nval; i++) hash_put(m, i);
    }
    m->val[m->nval] = v;
    hash_put(m, m->nval);
    return m->nval++;
bad:
    set_err(err, err_len, "cannot parse a typed name near '%.60s'", p < end ? p : "(end)");
    return -1;
}

static int push_int(int **a, int *n, int v) {
    if ((*n & (*n - 1)) == 0) {   /* grow at powers of two */
        int cap = *n ? *n * 2 : 1;
        int *na = (int *)realloc(*a, (size_t)cap * sizeof *na);
        if (!na) return 0;
        *a = na;
    }
    (*a)[(*n)++] = v;
    return 1;
}

static int parse_refs(ac_mil *m, const char *p, const char *end, ac_arg *a, char *err, size_t err_len) {
    while (p < end) {
        const char *c = scan_to(p, end, ',');
        const char *b = skip_ws(p, c), *e = trim_end(b, c);
        if (e > b) {
            int v = find_value(m, b, (size_t)(e - b));
            if (v < 0) { set_err(err, err_len, "argument refers to unknown value '%.*s'", (int)(e - b), b); return 0; }
            if (!push_int(&a->val, &a->nval, v)) { set_err(err, err_len, "out of memory"); return 0; }
        }
        p = c < end ? c + 1 : end;
    }
    return 1;
}

static int parse_statement(ac_mil *m, const char *p, const char *end, char *err, size_t err_len) {
    if (m->nst == m->cap_st) {
        int nc = m->cap_st ? m->cap_st * 2 : 256;
        ac_stmt *ns = (ac_stmt *)realloc(m->st, (size_t)nc * sizeof *ns);
        if (!ns) { set_err(err, err_len, "out of memory"); return 0; }
        m->st = ns;
        m->cap_st = nc;
    }
    ac_stmt *s = &m->st[m->nst];
    memset(s, 0, sizeof *s);
    m->nst++;
    s->pos = (size_t)(p - m->text);
    s->len = (size_t)(end - p);
    const char *eq = scan_to(p, end, '=');
    if (eq >= end) { set_err(err, err_len, "statement without '=': '%.60s'", p); return 0; }
    const char *l = p;
    while (l < eq) {
        const char *c = scan_to(l, eq, ',');
        int v = add_value(m, l, trim_end(l, c), m->nst - 1, err, err_len);
        if (v < 0) return 0;
        if (!push_int(&s->out, &s->nout, v)) { set_err(err, err_len, "out of memory"); return 0; }
        l = c < eq ? c + 1 : eq;
    }
    const char *r = skip_ws(eq + 1, end), *q = r;
    while (q < end && is_ident(*q)) q++;
    if (q == r || (size_t)(q - r) >= sizeof s->op) { set_err(err, err_len, "no operation name near '%.60s'", r); return 0; }
    memcpy(s->op, r, (size_t)(q - r));
    s->is_const = strcmp(s->op, "const") == 0;
    for (int i = 0; i < s->nout; i++) m->val[s->out[i]].is_const = s->is_const;
    q = skip_ws(q, end);
    if (q >= end || *q != '(') { set_err(err, err_len, "'(' expected after %s", s->op); return 0; }
    const char *close = scan_to(q + 1, end, ')');
    if (close >= end) { set_err(err, err_len, "unbalanced call of %s", s->op); return 0; }
    const char *a = q + 1;
    while (a < close) {
        const char *c = scan_to(a, close, ',');
        const char *k = skip_ws(a, c), *ke = k;
        while (ke < c && is_ident(*ke)) ke++;
        const char *v = skip_ws(ke, c);
        if (k == c) { a = c < close ? c + 1 : close; continue; }
        if (ke == k || (size_t)(ke - k) >= sizeof s->arg->key || v >= c || *v != '=') {
            set_err(err, err_len, "cannot parse an argument of %s: '%.*s'", s->op, (int)(c - a), a);
            return 0;
        }
        ac_arg *na = (ac_arg *)realloc(s->arg, (size_t)(s->narg + 1) * sizeof *na);
        if (!na) { set_err(err, err_len, "out of memory"); return 0; }
        s->arg = na;
        ac_arg *arg = &s->arg[s->narg++];
        memset(arg, 0, sizeof *arg);
        memcpy(arg->key, k, (size_t)(ke - k));
        const char *vb = skip_ws(v + 1, c), *ve = trim_end(vb, c);
        if (vb < ve && *vb == '(') { vb++; ve--; }
        if (!parse_refs(m, vb, ve, arg, err, err_len)) return 0;
        a = c < close ? c + 1 : close;
    }
    const char *at = skip_ws(close + 1, end);
    if (at < end && *at == '[') {
        const char *ac = scan_to(at + 1, end, ']');
        s->attr_pos = (size_t)(at + 1 - m->text);
        s->attr_len = (size_t)(ac - (at + 1));
    }
    return 1;
}

void ac_mil_free(ac_mil *m) {
    if (!m) return;
    for (int i = 0; i < m->nst; i++) {
        for (int j = 0; j < m->st[i].narg; j++) free(m->st[i].arg[j].val);
        free(m->st[i].arg);
        free(m->st[i].out);
    }
    free(m->st); free(m->val); free(m->hash); free(m->param); free(m->output); free(m->ops); free(m->text); free(m);
}

ac_mil *ac_mil_parse(const char *text, size_t len, char *err, size_t err_len) {
    ac_mil *m = (ac_mil *)calloc(1, sizeof *m);
    if (!m) { set_err(err, err_len, "out of memory"); return NULL; }
    m->text = (char *)malloc(len + 1);
    if (!m->text) { set_err(err, err_len, "out of memory"); goto fail; }
    memcpy(m->text, text, len);
    m->text[len] = 0;
    m->len = strlen(m->text);
    const char *t = m->text, *end = t + m->len;
    const char *fn = strstr(t, "func ");
    if (!fn) { set_err(err, err_len, "no 'func' in MIL"); goto fail; }
    m->header_len = (size_t)(fn - t);
    const char *open = scan_to(fn, end, '(');
    if (open >= end) { set_err(err, err_len, "no parameter list"); goto fail; }
    m->decl_pos = (size_t)(fn - t);
    m->decl_len = (size_t)(trim_end(fn, open) - fn);
    const char *close = scan_to(open + 1, end, ')');
    if (close >= end) { set_err(err, err_len, "unbalanced parameter list"); goto fail; }
    for (const char *p = open + 1; p < close;) {
        const char *c = scan_to(p, close, ',');
        const char *b = skip_ws(p, c);
        if (b < c) {
            int v = add_value(m, b, trim_end(b, c), -1, err, err_len);
            if (v < 0) goto fail;
            if (!push_int(&m->param, &m->nparam, v)) goto oom;
        }
        p = c < close ? c + 1 : close;
    }
    const char *body = skip_ws(close + 1, end);
    if (body >= end || *body != '{') { set_err(err, err_len, "no function body"); goto fail; }
    body++;
    const char *p = body;
    for (;;) {
        p = skip_ws(p, end);
        if (p >= end) { set_err(err, err_len, "function body not closed"); goto fail; }
        if (*p == '}') break;
        const char *semi = scan_to(p, end, ';');
        if (semi >= end) { set_err(err, err_len, "statement without ';' near '%.60s'", p); goto fail; }
        if (!parse_statement(m, p, trim_end(p, semi), err, err_len)) goto fail;
        p = semi + 1;
    }
    const char *arrow = strstr(p, "->");
    if (!arrow) { set_err(err, err_len, "no '->' output list"); goto fail; }
    const char *oo = skip_ws(arrow + 2, end);
    if (oo >= end || *oo != '(') { set_err(err, err_len, "no output list"); goto fail; }
    const char *oc = scan_to(oo + 1, end, ')');
    for (const char *q = oo + 1; q < oc;) {
        const char *c = scan_to(q, oc, ',');
        const char *b = skip_ws(q, c), *e = trim_end(b, c);
        if (e > b) {
            int v = find_value(m, b, (size_t)(e - b));
            if (v < 0) { set_err(err, err_len, "output '%.*s' is not defined", (int)(e - b), b); goto fail; }
            if (!push_int(&m->output, &m->noutput, v)) goto oom;
        }
        q = c < oc ? c + 1 : oc;
    }
    for (int i = 0; i < m->nst; i++)
        if (!m->st[i].is_const && !push_int(&m->ops, &m->nops, i)) goto oom;
    return m;
oom:
    set_err(err, err_len, "out of memory");
fail:
    ac_mil_free(m);
    return NULL;
}

int ac_mil_num_params(const ac_mil *m) { return m->nparam; }
const ac_value *ac_mil_param(const ac_mil *m, int i) { return i >= 0 && i < m->nparam ? &m->val[m->param[i]] : NULL; }
int ac_mil_num_outputs(const ac_mil *m) { return m->noutput; }
const ac_value *ac_mil_output(const ac_mil *m, int i) { return i >= 0 && i < m->noutput ? &m->val[m->output[i]] : NULL; }
const char *ac_mil_param_name(const ac_mil *m, int i) { return i >= 0 && i < m->nparam ? m->val[m->param[i]].name : ""; }
const char *ac_mil_output_name(const ac_mil *m, int i) { return i >= 0 && i < m->noutput ? m->val[m->output[i]].name : ""; }
int ac_mil_num_ops(const ac_mil *m) { return m->nops; }
const char *ac_mil_op_type(const ac_mil *m, int k) { return k >= 0 && k < m->nops ? m->st[m->ops[k]].op : ""; }

int ac_mil_op_inputs(const ac_mil *m, int k, const ac_value **vals, int max) {
    if (k < 0 || k >= m->nops) return 0;
    const ac_stmt *s = &m->st[m->ops[k]];
    int n = 0;
    for (int a = 0; a < s->narg; a++)
        for (int j = 0; j < s->arg[a].nval; j++) {
            const ac_value *v = &m->val[s->arg[a].val[j]];
            if (v->is_const) continue;
            if (n < max) vals[n] = v;
            n++;
        }
    return n;
}

int ac_mil_op_outputs(const ac_mil *m, int k, const ac_value **vals, int max) {
    if (k < 0 || k >= m->nops) return 0;
    const ac_stmt *s = &m->st[m->ops[k]];
    for (int i = 0; i < s->nout && i < max; i++) vals[i] = &m->val[s->out[i]];
    return s->nout;
}

/* ================================================================ emit, cut, rank 4 */

typedef struct { char *p; size_t n, cap; int bad; } ac_buf;

static void buf_put(ac_buf *b, const char *s, size_t n) {
    if (b->bad) return;
    if (b->n + n + 1 > b->cap) {
        size_t nc = (b->n + n + 1) * 2;
        char *np = (char *)realloc(b->p, nc);
        if (!np) { b->bad = 1; return; }
        b->p = np;
        b->cap = nc;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

static void buf_str(ac_buf *b, const char *s) { buf_put(b, s, strlen(s)); }

static void buf_fmt(ac_buf *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    buf_str(b, tmp);
}

static void buf_type(ac_buf *b, const char *dtype, const long *shape, int rank) {
    if (rank == 0) { buf_str(b, dtype); return; }
    buf_fmt(b, "tensor<%s, [", dtype);
    for (int i = 0; i < rank; i++) buf_fmt(b, "%s%ld", i ? ", " : "", shape[i]);
    buf_str(b, "]>");
}

char *ac_mil_cut(const ac_mil *m, int first, int last, char *err, size_t err_len) {
    if (first < 0 || last > m->nops || first >= last) {
        set_err(err, err_len, "cut [%d, %d) out of range (%d operations)", first, last, m->nops);
        return NULL;
    }
    uint8_t *inside = (uint8_t *)calloc((size_t)m->nst + 1, 1);
    uint8_t *use = (uint8_t *)calloc((size_t)m->nval + 1, 1);   /* 1 used inside, 2 used by an operation outside */
    ac_buf b = {0};
    if (!inside || !use) goto oom;
    for (int k = first; k < last; k++) inside[m->ops[k]] = 1;
    for (int k = 0; k < m->nops; k++) {
        int si = m->ops[k];
        const ac_stmt *s = &m->st[si];
        for (int a = 0; a < s->narg; a++)
            for (int j = 0; j < s->arg[a].nval; j++) use[s->arg[a].val[j]] |= inside[si] ? 1 : 2;
    }
    for (int i = 0; i < m->noutput; i++) use[m->output[i]] |= 2;

    buf_put(&b, m->text, m->header_len);
    buf_put(&b, m->text + m->decl_pos, m->decl_len);
    buf_str(&b, "(");
    int np = 0;
    for (int v = 0; v < m->nval; v++) {       /* parameters come first in val[], then results in definition order */
        const ac_value *x = &m->val[v];
        if (!(use[v] & 1) || x->is_const || (x->def_stmt >= 0 && inside[x->def_stmt])) continue;
        if (np++) buf_str(&b, ", ");
        buf_type(&b, x->dtype, x->shape, x->rank);
        buf_fmt(&b, " %s", x->name);
    }
    buf_str(&b, ") {\n");
    for (int si = 0; si < m->nst; si++) {
        const ac_stmt *s = &m->st[si];
        int want = inside[si];
        if (s->is_const)
            for (int i = 0; i < s->nout; i++) want |= use[s->out[i]] & 1;
        if (!want) continue;
        buf_str(&b, "        ");
        buf_put(&b, m->text + s->pos, s->len);
        buf_str(&b, ";\n");
    }
    buf_str(&b, "    } -> (");
    int no = 0;
    for (int i = 0; i < m->noutput; i++) {    /* original outputs first, in the original order */
        const ac_value *x = &m->val[m->output[i]];
        if (x->def_stmt < 0 || !inside[x->def_stmt]) continue;
        if (no++) buf_str(&b, ", ");
        buf_str(&b, x->name);
        use[m->output[i]] = 0;
    }
    for (int v = 0; v < m->nval; v++) {
        const ac_value *x = &m->val[v];
        if (!(use[v] & 2) || x->is_const || x->def_stmt < 0 || !inside[x->def_stmt]) continue;
        if (no++) buf_str(&b, ", ");
        buf_str(&b, x->name);
    }
    buf_str(&b, ");\n}\n");
    free(inside);
    free(use);
    if (b.bad) { free(b.p); set_err(err, err_len, "out of memory"); return NULL; }
    if (no == 0) { free(b.p); set_err(err, err_len, "cut [%d, %d) has no output that anything uses", first, last); return NULL; }
    return b.p;
oom:
    free(inside);
    free(use);
    set_err(err, err_len, "out of memory");
    return NULL;
}

static void rank4_shape(const ac_value *v, long *out) {
    for (int i = 0; i < 4; i++) out[i] = 1;
    for (int i = 0; i < v->rank; i++) out[4 - v->rank + i] = v->shape[i];
}

static void buf_reshape(ac_buf *b, const char *out, const char *dtype, const long *shape, int rank, const char *in) {
    buf_fmt(b, "        tensor<int32, [%d]> %s__shape = const()[name=string(\"%s__shape\"), val=tensor<int32, [%d]>([", rank, out, out, rank);
    for (int i = 0; i < rank; i++) buf_fmt(b, "%s%ld", i ? ", " : "", shape[i]);
    buf_str(b, "])];\n        ");
    buf_type(b, dtype, shape, rank);
    buf_fmt(b, " %s = reshape(shape=%s__shape, x=%s)[name=string(\"%s\")];\n", out, out, in, out);
}

char *ac_mil_rank4(const ac_mil *m, char *err, size_t err_len) {
    ac_buf b = {0};
    char name[AC_NAME + 8];
    long r4[4];
    buf_put(&b, m->text, m->header_len);
    buf_put(&b, m->text + m->decl_pos, m->decl_len);
    buf_str(&b, "(");
    for (int i = 0; i < m->nparam; i++) {
        const ac_value *x = &m->val[m->param[i]];
        if (i) buf_str(&b, ", ");
        if (x->rank > 0 && x->rank < 4) {
            rank4_shape(x, r4);
            buf_type(&b, x->dtype, r4, 4);
            buf_fmt(&b, " %s__r4", x->name);
        } else {
            buf_type(&b, x->dtype, x->shape, x->rank);
            buf_fmt(&b, " %s", x->name);
        }
    }
    buf_str(&b, ") {\n");
    for (int i = 0; i < m->nparam; i++) {
        const ac_value *x = &m->val[m->param[i]];
        if (x->rank <= 0 || x->rank >= 4) continue;
        snprintf(name, sizeof name, "%s__r4", x->name);
        buf_reshape(&b, x->name, x->dtype, x->shape, x->rank, name);
    }
    for (int si = 0; si < m->nst; si++) {
        buf_str(&b, "        ");
        buf_put(&b, m->text + m->st[si].pos, m->st[si].len);
        buf_str(&b, ";\n");
    }
    for (int i = 0; i < m->noutput; i++) {
        const ac_value *x = &m->val[m->output[i]];
        if (x->rank <= 0 || x->rank >= 4) continue;
        rank4_shape(x, r4);
        snprintf(name, sizeof name, "%s__r4", x->name);
        buf_reshape(&b, name, x->dtype, r4, 4, x->name);
    }
    buf_str(&b, "    } -> (");
    for (int i = 0; i < m->noutput; i++) {
        const ac_value *x = &m->val[m->output[i]];
        if (i) buf_str(&b, ", ");
        buf_str(&b, x->name);
        if (x->rank > 0 && x->rank < 4) buf_str(&b, "__r4");
    }
    buf_str(&b, ");\n}\n");
    if (b.bad) { free(b.p); set_err(err, err_len, "out of memory"); return NULL; }
    return b.p;
}

/* ================================================================ CPU executor */

static const ac_arg *find_arg(const ac_stmt *s, const char *key) {
    for (int i = 0; i < s->narg; i++)
        if (strcmp(s->arg[i].key, key) == 0) return &s->arg[i];
    return NULL;
}

/* Content of `val=<type>(...)` of a const statement: [*b, *e). */
static int const_body(const ac_mil *m, int v, const char **b, const char **e) {
    const ac_value *x = &m->val[v];
    if (x->def_stmt < 0) return 0;
    const ac_stmt *s = &m->st[x->def_stmt];
    const char *p = m->text + s->attr_pos, *end = p + s->attr_len;
    while (p < end) {
        const char *c = scan_to(p, end, ',');
        const char *k = skip_ws(p, c);
        if (c - k > 3 && memcmp(k, "val", 3) == 0 && *skip_ws(k + 3, c) == '=') {
            const char *q = skip_ws(skip_ws(k + 3, c) + 1, c);
            const char *open = scan_to(q, c, '(');
            if (open >= c) return 0;
            const char *close = scan_to(open + 1, c, ')');
            *b = skip_ws(open + 1, close);
            *e = trim_end(*b, close);
            return 1;
        }
        p = c < end ? c + 1 : end;
    }
    return 0;
}

static int const_string(const ac_mil *m, const ac_stmt *s, const char *key, char *out, size_t n) {
    const ac_arg *a = find_arg(s, key);
    const char *b, *e;
    if (!a || a->nval != 1 || !const_body(m, a->val[0], &b, &e) || e - b < 2 || *b != '"') return 0;
    size_t len = (size_t)(e - b) - 2;
    if (len >= n) return 0;
    memcpy(out, b + 1, len);
    out[len] = 0;
    return 1;
}

/* Numbers (true/false as 1/0) of a constant: inline, or from the weight file. malloc'ed; count in *n. */
static double *const_numbers(const ac_mil *m, int v, const uint8_t *w, size_t wlen, size_t *n) {
    const char *b, *e;
    const ac_value *x = &m->val[v];
    size_t count = ac_elements(x->shape, x->rank);
    if (!x->is_const || count == 0 || !const_body(m, v, &b, &e)) return NULL;
    double *out = (double *)calloc(count, sizeof *out);
    if (!out) return NULL;
    *n = count;
    if (e - b > 8 && memcmp(b, "BLOBFILE", 8) == 0) {
        const char *off = strstr(b, "offset");
        if (!off || off >= e || !w) goto bad;
        const char *p = scan_to(off, e, '(');              /* offset=uint64(64) or tensor<uint64, []>(64) */
        if (p >= e) goto bad;
        unsigned long long o = strtoull(p + 1, NULL, 10);
        uint32_t sent;
        uint64_t size, data;
        if (o > wlen || wlen - o < 24) goto bad;
        memcpy(&sent, w + o, 4);
        memcpy(&size, w + o + 8, 8);
        memcpy(&data, w + o + 16, 8);
        if (sent != 0xDEADBEEFu || data > wlen || size > wlen - data) goto bad;
        if (strcmp(x->dtype, "fp16") == 0 && size == count * 2) {
            for (size_t i = 0; i < count; i++) { uint16_t h; memcpy(&h, w + data + i * 2, 2); out[i] = ac_f16_to_f32(h); }
        } else if (strcmp(x->dtype, "uint16") == 0 && size == count * 2) {
            for (size_t i = 0; i < count; i++) { uint16_t h; memcpy(&h, w + data + i * 2, 2); out[i] = h; }
        } else goto bad;
        return out;
    }
    const char *p = b, *end = e;
    if (p < end && *p == '[') { p++; end--; }
    size_t i = 0;
    while (p < end && i < count) {
        p = skip_ws(p, end);
        if (end - p >= 4 && memcmp(p, "true", 4) == 0) { out[i++] = 1; p += 4; }
        else if (end - p >= 5 && memcmp(p, "false", 5) == 0) { out[i++] = 0; p += 5; }
        else {
            char *ne;
            double d = strtod(p, &ne);
            if (ne == p) goto bad;
            out[i++] = d;
            p = ne;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    if (i != count) goto bad;
    return out;
bad:
    free(out);
    return NULL;
}

/* Position, among an operation's non-const inputs, of the first one that argument `a` supplies. */
static int input_index(const ac_mil *m, const ac_stmt *s, const ac_arg *a) {
    int n = 0;
    for (const ac_arg *p = s->arg; p < a; p++)
        for (int j = 0; j < p->nval; j++) n += !m->val[p->val[j]].is_const;
    return n;
}

/* Integer argument list; returns its length, 0 when the argument is absent or longer than max, -1 on error. */
static int arg_ints(const ac_mil *m, const ac_stmt *s, const char *key, long *out, int max) {
    const ac_arg *a = find_arg(s, key);
    if (!a) return 0;
    if (a->nval != 1) return -1;
    size_t n = 0;
    double *d = const_numbers(m, a->val[0], NULL, 0, &n);
    if (!d) return -1;
    int r = n <= (size_t)max ? (int)n : -1;
    for (int i = 0; i < r; i++) out[i] = (long)d[i];
    free(d);
    return r;
}

static const char *const host_ops[] = { "reshape", "transpose", "slice_by_index", "concat", "split", "expand_dims", "squeeze",
                                        "add", "sub", "mul", "relu", "gelu", "sigmoid", "silu", "tanh", "conv", "linear",
                                        "matmul", "softmax", "layer_norm", "batch_norm", "reduce_mean", "reduce_max", "rsqrt",
                                        "gather", "cast", NULL };

int ac_host_can(const ac_mil *m, int k) {
    const char *op = ac_mil_op_type(m, k);
    for (int i = 0; host_ops[i]; i++)
        if (strcmp(op, host_ops[i]) == 0) return 1;
    return 0;
}

static void strides_of(const long *shape, int rank, size_t *st) {
    size_t a = 1;
    for (int i = rank - 1; i >= 0; i--) { st[i] = a; a *= (size_t)shape[i]; }
}

/* The values of argument `key`: the matching input, or the constant (then *tmp owns them and must be freed). */
static const float *operand(const ac_mil *m, const ac_stmt *s, const char *key, const float *const *in,
                            const uint8_t *w, size_t wlen, float **tmp, const ac_value **value) {
    const ac_arg *a = find_arg(s, key);
    *tmp = NULL;
    if (!a || a->nval != 1) return NULL;
    const ac_value *v = &m->val[a->val[0]];
    if (value) *value = v;
    if (!v->is_const) return in[input_index(m, s, a)];
    size_t n = 0;
    double *d = const_numbers(m, a->val[0], w, wlen, &n);
    float *f = d ? (float *)malloc(n * sizeof *f) : NULL;
    if (f) for (size_t i = 0; i < n; i++) f[i] = (float)d[i];
    free(d);
    *tmp = f;
    return f;
}

/* Sum of products over `n` terms read with the given strides. */
static double dot(const float *a, size_t sa, const float *b, size_t sb, size_t n) {
    double acc = 0;
    for (size_t i = 0; i < n; i++) acc += (double)a[i * sa] * (double)b[i * sb];
    return acc;
}

/* The operations that are not plain data movement or one-to-one maps. Returns 1 done, 0 not one of them, -1 failed. */
static int host_math(const ac_mil *m, const ac_stmt *s, const ac_value *x, const ac_value *y, const float *const *in,
                     float *out, const uint8_t *w, size_t wlen) {
    const char *op = s->op;
    size_t nx = ac_elements(x->shape, x->rank), ny = ac_elements(y->shape, y->rank);
    float *t[5] = { NULL, NULL, NULL, NULL, NULL };
    int ok = -1;

    if (!strcmp(op, "reduce_mean") || !strcmp(op, "reduce_max") || !strcmp(op, "layer_norm")) {
        long axes[AC_MAXRANK];
        int na = arg_ints(m, s, "axes", axes, AC_MAXRANK), over[AC_MAXRANK] = {0};
        if (na < 1) return -1;
        for (int i = 0; i < na; i++) {
            long a = axes[i] < 0 ? axes[i] + x->rank : axes[i];
            if (a < 0 || a >= x->rank) return -1;
            over[a] = 1;
        }
        /* group: position among the dimensions kept; slot: position among the ones reduced */
        size_t kept[AC_MAXRANK] = {0}, red[AC_MAXRANK] = {0}, groups = 1, len = 1;
        for (int d = x->rank - 1; d >= 0; d--) {
            if (over[d]) { red[d] = len; len *= (size_t)x->shape[d]; }
            else { kept[d] = groups; groups *= (size_t)x->shape[d]; }
        }
        int norm = op[0] == 'l', max = !strcmp(op, "reduce_max");
        double *sum = (double *)calloc(groups, 2 * sizeof *sum), *sq = sum ? sum + groups : NULL;
        const float *gamma = NULL, *beta = NULL, *eps = NULL;
        if (norm) {
            if (find_arg(s, "gamma")) gamma = operand(m, s, "gamma", in, w, wlen, &t[0], NULL);
            if (find_arg(s, "beta")) beta = operand(m, s, "beta", in, w, wlen, &t[1], NULL);
            eps = operand(m, s, "epsilon", in, w, wlen, &t[2], NULL);
        }
        if (sum && (norm ? ny == nx && eps && (!find_arg(s, "gamma") || gamma) && (!find_arg(s, "beta") || beta) : ny == groups)) {
            for (int pass = 0; pass < (norm ? 3 : 1); pass++) {
                long idx[AC_MAXRANK] = {0};
                for (size_t e = 0; e < nx; e++) {
                    size_t g = 0, k = 0;
                    for (int d = 0; d < x->rank; d++) { g += (size_t)idx[d] * kept[d]; k += (size_t)idx[d] * red[d]; }
                    double v = in[0][e];
                    if (pass == 0) {
                        if (max) { if (!k || v > sum[g]) sum[g] = v; }
                        else sum[g] += v;
                    } else if (pass == 1) {
                        double dv = v - sum[g] / (double)len;
                        sq[g] += dv * dv;
                    } else {
                        double n = (v - sum[g] / (double)len) / sqrt(sq[g] / (double)len + eps[0]);
                        if (gamma) n *= gamma[k];
                        if (beta) n += beta[k];
                        out[e] = (float)n;
                    }
                    for (int d = x->rank - 1; d >= 0; d--) { if (++idx[d] < x->shape[d]) break; idx[d] = 0; }
                }
            }
            if (!norm)
                for (size_t g = 0; g < groups; g++) out[g] = (float)(max ? sum[g] : sum[g] / (double)len);
            ok = 1;
        }
        free(sum);
    } else if (!strcmp(op, "softmax") || !strcmp(op, "gather")) {
        long axis = -1;
        if (arg_ints(m, s, "axis", &axis, 1) < 0) return -1;
        if (axis < 0) axis += x->rank;
        if (axis < 0 || axis >= x->rank) return -1;
        size_t outer = 1, inner = 1, len = (size_t)x->shape[axis];
        for (int d = 0; d < x->rank; d++) { if (d < axis) outer *= (size_t)x->shape[d]; if (d > axis) inner *= (size_t)x->shape[d]; }
        if (op[0] == 's') {
            if (ny != nx) return -1;
            for (size_t o = 0; o < outer; o++)
                for (size_t i = 0; i < inner; i++) {
                    const float *a = in[0] + (o * len * inner) + i;
                    double top = a[0], total = 0;
                    for (size_t k = 1; k < len; k++) if (a[k * inner] > top) top = a[k * inner];
                    for (size_t k = 0; k < len; k++) total += exp((double)a[k * inner] - top);
                    for (size_t k = 0; k < len; k++) out[o * len * inner + k * inner + i] = (float)(exp((double)a[k * inner] - top) / total);
                }
            ok = 1;
        } else {
            const ac_value *iv = NULL;
            const float *idx = operand(m, s, "indices", in, w, wlen, &t[0], &iv);
            if (idx && iv->rank == 1 && ny == outer * inner * (size_t)iv->shape[0]) {
                size_t count = (size_t)iv->shape[0];
                ok = 1;
                for (size_t k = 0; k < count && ok == 1; k++) {
                    long j = (long)idx[k];
                    if (j < 0) j += (long)len;
                    if (j < 0 || j >= (long)len) ok = -1;
                    else
                        for (size_t o = 0; o < outer; o++)
                            memcpy(out + (o * count + k) * inner, in[0] + (o * len + (size_t)j) * inner, inner * sizeof(float));
                }
            }
        }
    } else if (!strcmp(op, "batch_norm")) {
        const float *mean = operand(m, s, "mean", in, w, wlen, &t[0], NULL), *var = operand(m, s, "variance", in, w, wlen, &t[1], NULL);
        const float *gamma = operand(m, s, "gamma", in, w, wlen, &t[2], NULL), *beta = operand(m, s, "beta", in, w, wlen, &t[3], NULL);
        const float *eps = operand(m, s, "epsilon", in, w, wlen, &t[4], NULL);
        if (mean && var && gamma && beta && eps && x->rank >= 2 && ny == nx) {
            size_t c = (size_t)x->shape[1], inner = nx / (size_t)x->shape[0] / c;
            for (size_t e = 0; e < nx; e++) {
                size_t k = e / inner % c;
                out[e] = (float)((in[0][e] - mean[k]) / sqrt((double)var[k] + eps[0]) * gamma[k] + beta[k]);
            }
            ok = 1;
        }
    } else if (!strcmp(op, "rsqrt")) {
        const float *eps = operand(m, s, "epsilon", in, w, wlen, &t[0], NULL);
        if (eps && ny == nx) {
            for (size_t e = 0; e < nx; e++) out[e] = (float)(1.0 / sqrt((double)in[0][e] + eps[0]));
            ok = 1;
        }
    } else if (!strcmp(op, "cast")) {
        char to[8] = "";
        if (const_string(m, s, "dtype", to, sizeof to) && ny == nx && (!strcmp(to, "fp16") || !strcmp(to, "fp32"))) {
            for (size_t e = 0; e < nx; e++) out[e] = to[2] == '1' ? ac_f16_to_f32(ac_f32_to_f16(in[0][e])) : in[0][e];
            ok = 1;
        }
    } else if (!strcmp(op, "linear")) {
        const ac_value *wv = NULL;
        const float *weight = operand(m, s, "weight", in, w, wlen, &t[0], &wv), *bias = NULL;
        if (find_arg(s, "bias")) bias = operand(m, s, "bias", in, w, wlen, &t[1], NULL);
        if (weight && (!find_arg(s, "bias") || bias) && wv->rank == 2 && x->rank >= 1 && x->shape[x->rank - 1] == wv->shape[1]) {
            size_t no = (size_t)wv->shape[0], ni = (size_t)wv->shape[1], rows = nx / ni;
            if (ny == rows * no) {
                for (size_t r = 0; r < rows; r++)
                    for (size_t o = 0; o < no; o++)
                        out[r * no + o] = (float)(dot(weight + o * ni, 1, in[0] + r * ni, 1, ni) + (bias ? bias[o] : 0));
                ok = 1;
            }
        }
    } else if (!strcmp(op, "matmul")) {
        const ac_value *av = NULL, *bv = NULL;
        const float *a = operand(m, s, "x", in, w, wlen, &t[0], &av), *b = operand(m, s, "y", in, w, wlen, &t[1], &bv);
        long tx = 0, ty = 0;
        if (arg_ints(m, s, "transpose_x", &tx, 1) < 0 || arg_ints(m, s, "transpose_y", &ty, 1) < 0) ok = -1;
        else if (a && b && av->rank >= 2 && bv->rank >= 2 && y->rank >= 2) {
            size_t ar = (size_t)av->shape[av->rank - 2], ac = (size_t)av->shape[av->rank - 1];
            size_t br = (size_t)bv->shape[bv->rank - 2], bc = (size_t)bv->shape[bv->rank - 1];
            size_t rows = tx ? ac : ar, mid = tx ? ar : ac, mid2 = ty ? bc : br, cols = ty ? br : bc;
            size_t na = ac_elements(av->shape, av->rank) / (ar * ac), nb = ac_elements(bv->shape, bv->rank) / (br * bc);
            size_t batches = na > nb ? na : nb;
            if (mid == mid2 && (na == batches || na == 1) && (nb == batches || nb == 1) && ny == batches * rows * cols) {
                for (size_t n = 0; n < batches; n++) {
                    const float *pa = a + (na == 1 ? 0 : n * ar * ac), *pb = b + (nb == 1 ? 0 : n * br * bc);
                    for (size_t r = 0; r < rows; r++)
                        for (size_t c = 0; c < cols; c++)
                            out[(n * rows + r) * cols + c] = (float)dot(pa + (tx ? r : r * ac), tx ? ac : 1,
                                                                        pb + (ty ? c * bc : c), ty ? 1 : bc, mid);
                }
                ok = 1;
            }
        }
    } else return 0;
    for (int i = 0; i < 5; i++) free(t[i]);
    return ok;
}

static int host_conv(const ac_mil *m, const ac_stmt *s, const ac_value *xv, const ac_value *ov, const float *x, float *y,
                     const uint8_t *weights, size_t wlen) {
    const ac_arg *wa = find_arg(s, "weight"), *ba = find_arg(s, "bias");
    long st[2] = {1, 1}, dil[2] = {1, 1}, pad[4] = {0, 0, 0, 0}, groups = 1;
    char pt[16] = "valid";
    if (!wa || wa->nval != 1 || xv->rank != 4 || ov->rank != 4) return 0;
    if (arg_ints(m, s, "strides", st, 2) < 0 || arg_ints(m, s, "dilations", dil, 2) < 0 || arg_ints(m, s, "pad", pad, 4) < 0 ||
        arg_ints(m, s, "groups", &groups, 1) < 0) return 0;
    const_string(m, s, "pad_type", pt, sizeof pt);
    const ac_value *wv = &m->val[wa->val[0]];
    if (wv->rank != 4 || groups < 1) return 0;
    size_t nw = 0, nb = 0;
    double *wt = const_numbers(m, wa->val[0], weights, wlen, &nw), *bias = NULL;
    if (!wt) return 0;
    if (ba) bias = const_numbers(m, ba->val[0], weights, wlen, &nb);
    long N = xv->shape[0], C = xv->shape[1], H = xv->shape[2], W = xv->shape[3];
    long O = ov->shape[1], OH = ov->shape[2], OW = ov->shape[3], Ig = wv->shape[1], KH = wv->shape[2], KW = wv->shape[3];
    int ok = Ig * groups == C && wv->shape[0] == O && O % groups == 0 && (!ba || (bias && nb == (size_t)O));
    long ph = 0, pw = 0;
    if (strcmp(pt, "custom") == 0) { ph = pad[0]; pw = pad[2]; }
    else if (strcmp(pt, "same") == 0) {
        ph = ((OH - 1) * st[0] + (KH - 1) * dil[0] + 1 - H) / 2;
        pw = ((OW - 1) * st[1] + (KW - 1) * dil[1] + 1 - W) / 2;
    }
    int point = KH == 1 && KW == 1 && st[0] == 1 && st[1] == 1 && ph == 0 && pw == 0 && OH == H && OW == W;
    for (long n = 0; ok && point && n < N; n++)
        for (long o = 0; o < O; o++) {
            long g = o / (O / groups);
            float *to = y + (n * O + o) * H * W;
            float b = bias ? (float)bias[o] : 0.0f;
            for (long p = 0; p < H * W; p++) to[p] = b;
            for (long i = 0; i < Ig; i++) {
                float k = (float)wt[o * Ig + i];
                const float *from = x + (n * C + g * Ig + i) * H * W;
                for (long p = 0; p < H * W; p++) to[p] += k * from[p];
            }
        }
    for (long n = 0; ok && !point && n < N; n++)
        for (long o = 0; o < O; o++) {
            long g = o / (O / groups);
            for (long oh = 0; oh < OH; oh++)
                for (long ow = 0; ow < OW; ow++) {
                    double acc = bias ? bias[o] : 0.0;
                    for (long i = 0; i < Ig; i++)
                        for (long kh = 0; kh < KH; kh++) {
                            long h = oh * st[0] - ph + kh * dil[0];
                            if (h < 0 || h >= H) continue;
                            const float *row = x + ((n * C + g * Ig + i) * H + h) * W;
                            const double *wr = wt + ((o * Ig + i) * KH + kh) * KW;
                            for (long kw = 0; kw < KW; kw++) {
                                long c = ow * st[1] - pw + kw * dil[1];
                                if (c >= 0 && c < W) acc += wr[kw] * row[c];
                            }
                        }
                    y[((n * O + o) * OH + oh) * OW + ow] = (float)acc;
                }
        }
    free(wt);
    free(bias);
    return ok;
}

int ac_host_exec(const ac_mil *m, int k, const float *const *in, float *const *out,
                 const uint8_t *weights, size_t weights_len, char *err, size_t err_len) {
    if (k < 0 || k >= m->nops) { set_err(err, err_len, "no such operation"); return 0; }
    const ac_stmt *s = &m->st[m->ops[k]];
    const ac_value *iv[64], *ov[64];
    int ni = ac_mil_op_inputs(m, k, iv, 64), no = ac_mil_op_outputs(m, k, ov, 64);
    if (ni < 0 || ni > 64 || no < 1 || no > 64 || (ni == 0 && strcmp(s->op, "concat"))) { set_err(err, err_len, "%s: unsupported argument count", s->op); return 0; }
    const ac_value *x = ni ? iv[0] : ov[0], *y = ov[0];
    size_t nx = ac_elements(x->shape, x->rank), ny = ac_elements(y->shape, y->rank);
    const char *op = s->op;

    if (!strcmp(op, "reshape") || !strcmp(op, "expand_dims") || !strcmp(op, "squeeze")) {
        if (nx != ny) goto shape;
        memcpy(out[0], in[0], ny * sizeof(float));
        return 1;
    }
    if (!strcmp(op, "relu") || !strcmp(op, "sigmoid") || !strcmp(op, "silu") || !strcmp(op, "tanh") || !strcmp(op, "gelu")) {
        char mode[40] = "EXACT";
        const_string(m, s, "mode", mode, sizeof mode);
        if (nx != ny) goto shape;
        for (size_t i = 0; i < nx; i++) {
            double v = in[0][i], r;
            if (op[0] == 'r') r = v > 0 ? v : 0;
            else if (!strcmp(op, "sigmoid")) r = 1.0 / (1.0 + exp(-v));
            else if (!strcmp(op, "silu")) r = v / (1.0 + exp(-v));
            else if (op[0] == 't') r = tanh(v);
            else if (!strcmp(mode, "EXACT")) r = 0.5 * v * (1.0 + erf(v * 0.70710678118654752440));
            else r = 0.5 * v * (1.0 + tanh(0.79788456080286535588 * (v + 0.044715 * v * v * v)));
            out[0][i] = (float)r;
        }
        return 1;
    }
    if (!strcmp(op, "add") || !strcmp(op, "sub") || !strcmp(op, "mul")) {
        /* either side may be a constant; broadcast both to the output shape */
        const ac_arg *a = find_arg(s, "x"), *bb = find_arg(s, "y");
        if (!a || !bb || a->nval != 1 || bb->nval != 1) goto args;
        const ac_arg *args[2] = { a, bb };
        const float *src[2] = { NULL, NULL };
        float *tmp[2] = { NULL, NULL };
        const ac_value *av[2];
        int ok = 1;
        for (int i = 0; i < 2; i++) {
            av[i] = &m->val[args[i]->val[0]];
            if (av[i]->is_const) {
                size_t n = 0;
                double *d = const_numbers(m, args[i]->val[0], weights, weights_len, &n);
                tmp[i] = d ? (float *)malloc(n * sizeof(float)) : NULL;
                if (tmp[i]) for (size_t j = 0; j < n; j++) tmp[i][j] = (float)d[j];
                free(d);
                src[i] = tmp[i];
            } else src[i] = in[input_index(m, s, args[i])];
            if (!src[i] || av[i]->rank > y->rank) ok = 0;
        }
        if (ok) {
            size_t stv[2][AC_MAXRANK] = {{0}};
            for (int i = 0; i < 2; i++) {
                size_t acc = 1;
                for (int d = y->rank - 1; d >= 0; d--) {
                    int sd = d - (y->rank - av[i]->rank);
                    long sz = sd >= 0 ? av[i]->shape[sd] : 1;
                    if (sz != 1 && sz != y->shape[d]) ok = 0;
                    stv[i][d] = sz == 1 ? 0 : acc;
                    acc *= (size_t)sz;
                }
            }
            long idx[AC_MAXRANK] = {0};
            for (size_t e = 0; ok && e < ny; e++) {
                size_t o0 = 0, o1 = 0;
                for (int d = 0; d < y->rank; d++) { o0 += (size_t)idx[d] * stv[0][d]; o1 += (size_t)idx[d] * stv[1][d]; }
                float p = src[0][o0], q = src[1][o1];
                out[0][e] = op[0] == 'a' ? p + q : op[0] == 's' ? p - q : p * q;
                for (int d = y->rank - 1; d >= 0; d--) { if (++idx[d] < y->shape[d]) break; idx[d] = 0; }
            }
        }
        free(tmp[0]);
        free(tmp[1]);
        if (!ok) goto shape;
        return 1;
    }
    if (!strcmp(op, "transpose")) {
        long perm[AC_MAXRANK];
        if (arg_ints(m, s, "perm", perm, AC_MAXRANK) != x->rank || nx != ny) goto args;
        size_t sx[AC_MAXRANK] = {0};
        strides_of(x->shape, x->rank, sx);
        for (int d = 0; d < x->rank; d++) if (perm[d] < 0 || perm[d] >= x->rank || y->shape[d] != x->shape[perm[d]]) goto shape;
        long idx[AC_MAXRANK] = {0};
        for (size_t e = 0; e < ny; e++) {
            size_t o = 0;
            for (int d = 0; d < y->rank; d++) o += (size_t)idx[d] * sx[perm[d]];
            out[0][e] = in[0][o];
            for (int d = y->rank - 1; d >= 0; d--) { if (++idx[d] < y->shape[d]) break; idx[d] = 0; }
        }
        return 1;
    }
    if (!strcmp(op, "slice_by_index")) {
        long beg[AC_MAXRANK] = {0}, en[AC_MAXRANK] = {0}, stp[AC_MAXRANK], bm[AC_MAXRANK] = {0}, em[AC_MAXRANK] = {0}, sm[AC_MAXRANK] = {0};
        for (int d = 0; d < AC_MAXRANK; d++) stp[d] = 1;
        if (arg_ints(m, s, "begin", beg, AC_MAXRANK) != x->rank || arg_ints(m, s, "end", en, AC_MAXRANK) != x->rank) goto args;
        if (arg_ints(m, s, "stride", stp, AC_MAXRANK) < 0 || arg_ints(m, s, "begin_mask", bm, AC_MAXRANK) < 0 ||
            arg_ints(m, s, "end_mask", em, AC_MAXRANK) < 0 || arg_ints(m, s, "squeeze_mask", sm, AC_MAXRANK) < 0) goto args;
        long len[AC_MAXRANK];
        size_t sx[AC_MAXRANK] = {0}, total = 1;
        strides_of(x->shape, x->rank, sx);
        for (int d = 0; d < x->rank; d++) {
            long size = x->shape[d];
            if (stp[d] < 1) goto args;
            long b = bm[d] ? 0 : beg[d] < 0 ? beg[d] + size : beg[d];
            long e = em[d] ? size : en[d] < 0 ? en[d] + size : en[d];
            if (sm[d]) e = b + 1;
            if (b < 0 || e > size || e < b) goto shape;
            beg[d] = b;
            len[d] = (e - b + stp[d] - 1) / stp[d];
            total *= (size_t)len[d];
        }
        if (total != ny) goto shape;
        long idx[AC_MAXRANK] = {0};
        for (size_t e = 0; e < total; e++) {
            size_t o = 0;
            for (int d = 0; d < x->rank; d++) o += (size_t)(beg[d] + idx[d] * stp[d]) * sx[d];
            out[0][e] = in[0][o];
            for (int d = x->rank - 1; d >= 0; d--) { if (++idx[d] < len[d]) break; idx[d] = 0; }
        }
        return 1;
    }
    if (!strcmp(op, "concat") || !strcmp(op, "split")) {
        long axis = 0;
        if (arg_ints(m, s, "axis", &axis, 1) != 1) goto args;
        const ac_value *whole = op[0] == 'c' ? y : x;
        if (axis < 0) axis += whole->rank;
        if (axis < 0 || axis >= whole->rank) goto args;
        size_t outer = 1, inner = 1;
        for (int d = 0; d < whole->rank; d++) { if (d < axis) outer *= (size_t)whole->shape[d]; if (d > axis) inner *= (size_t)whole->shape[d]; }
        /* concat takes its parts from the "values" list, which may hold constants */
        const ac_arg *list = op[0] == 'c' ? find_arg(s, "values") : NULL;
        if (op[0] == 'c' && !list) goto args;
        int parts = list ? list->nval : no, next = list ? input_index(m, s, list) : 0;
        size_t at = 0;
        for (int p = 0; p < parts; p++) {
            const ac_value *pv = list ? &m->val[list->val[p]] : ov[p];
            if (axis >= pv->rank) goto shape;
            size_t chunk = (size_t)pv->shape[axis] * inner;
            if (chunk * outer != ac_elements(pv->shape, pv->rank) || at + (size_t)pv->shape[axis] > (size_t)whole->shape[axis]) goto shape;
            const float *src = list ? NULL : in[0];
            float *tmp = NULL;
            if (list && pv->is_const) {
                size_t n = 0;
                double *d = const_numbers(m, list->val[p], weights, weights_len, &n);
                tmp = d ? (float *)malloc(n * sizeof(float)) : NULL;
                if (tmp) for (size_t j = 0; j < n; j++) tmp[j] = (float)d[j];
                free(d);
                if (!tmp) goto args;
                src = tmp;
            } else if (list) src = in[next++];
            for (size_t o = 0; o < outer; o++) {
                size_t w = (o * (size_t)whole->shape[axis] + at) * inner;
                if (list) memcpy(out[0] + w, src + o * chunk, chunk * sizeof(float));
                else memcpy(out[p] + o * chunk, src + w, chunk * sizeof(float));
            }
            free(tmp);
            at += (size_t)pv->shape[axis];
        }
        if (at != (size_t)whole->shape[axis]) goto shape;
        return 1;
    }
    switch (host_math(m, s, x, y, in, out[0], weights, weights_len)) {
    case 1: return 1;
    case -1: goto args;
    default: break;
    }
    if (!strcmp(op, "conv")) {
        if (!host_conv(m, s, x, y, in[0], out[0], weights, weights_len)) goto args;
        return 1;
    }
    set_err(err, err_len, "%s: no CPU implementation", op);
    return 0;
shape:
    set_err(err, err_len, "%s: shapes do not fit", op);
    return 0;
args:
    set_err(err, err_len, "%s: cannot use its arguments", op);
    return 0;
}

/* ================================================================ weight files */

uint64_t ac_fnv1a64(const void *p, size_t n) {
    const uint8_t *s = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ull; }
    return h;
}

static void put_blob_header(uint8_t *at, uint32_t dtype, uint64_t size, uint64_t data_off) {
    uint32_t sent = 0xDEADBEEFu;
    memcpy(at, &sent, 4);
    memcpy(at + 4, &dtype, 4);
    memcpy(at + 8, &size, 8);
    memcpy(at + 16, &data_off, 8);
}

uint8_t *ac_weights_single(const uint16_t *data, size_t n, size_t *out_len) {
    size_t len = 128 + align_up(n * 2, 64);
    uint8_t *w = (uint8_t *)calloc(len, 1);
    if (!w) return NULL;
    uint32_t head[2] = { 1, 2 };
    memcpy(w, head, sizeof head);
    put_blob_header(w + 64, 1, n * 2, 128);
    memcpy(w + 128, data, n * 2);
    *out_len = len;
    return w;
}

int ac_weights_build(const char *recipe, const uint8_t *base, size_t base_len, const uint8_t *extra, size_t extra_len,
                     uint8_t **out, size_t *out_len, char *err, size_t err_len) {
    uint8_t *w = NULL;
    size_t total = 0, blob_data = 0, blob_size = 0, filled = 0;
    uint64_t blob_hash = 0;
    uint32_t count = 0;
    int in_blob = 0, line_no = 0, version = 0;
    for (const char *p = recipe; *p;) {
        const char *nl = strchr(p, '\n');
        size_t n = nl ? (size_t)(nl - p) : strlen(p);
        char line[160];
        line_no++;
        if (n >= sizeof line) goto bad;
        memcpy(line, p, n);
        line[n] = 0;
        p += n + (nl ? 1 : 0);
        if (!line[0] || line[0] == '#') continue;
        unsigned long long a, b, c, d, e;
        char src;
        if (sscanf(line, "anerecipe %d", &version) == 1) {
            if (version != 1) goto bad;
        } else if (sscanf(line, "total %llu", &a) == 1) {
            if (w || a < 64 || a > (1ull << 30)) goto bad;
            total = (size_t)a;
            w = (uint8_t *)calloc(total, 1);
            if (!w) { set_err(err, err_len, "out of memory (%zu bytes)", total); return 0; }
        } else if (sscanf(line, "blob %llu %llu %llu %llx", &a, &b, &c, &d) == 4) {
            if (!w || (in_blob && filled != blob_size)) goto bad;
            if (in_blob && ac_fnv1a64(w + blob_data, blob_size) != blob_hash) goto hash;
            if (a > total || total - a < 64 || c > total - a - 64 || a % 64) goto bad;
            blob_data = (size_t)a + 64;
            blob_size = (size_t)c;
            blob_hash = d;
            filled = 0;
            in_blob = 1;
            count++;
            put_blob_header(w + a, (uint32_t)b, c, blob_data);
        } else if (sscanf(line, "copy %c %llu %llu %llu %llu %llu", &src, &a, &b, &c, &d, &e) == 6) {
            /* copy <b|e> <source byte offset> <rows> <row length> <row step> <element step>, steps in 2-byte elements */
            const uint8_t *s = src == 'b' ? base : src == 'e' ? extra : NULL;
            size_t sl = src == 'b' ? base_len : extra_len;
            unsigned long long rows = b, len = c, rstep = d, estep = e;
            if (!in_blob || !s || rows == 0 || len == 0 || rows > total || len > total || rstep > sl || estep > sl) goto bad;
            if (rows * len * 2 > blob_size - filled) goto bad;
            unsigned long long last = (rows - 1) * rstep + (len - 1) * estep;
            if (a > sl || last > (sl - a) / 2 || a + last * 2 + 2 > sl) {
                set_err(err, err_len, "weights recipe line %d reads past the end of the %s file (%zu bytes)", line_no,
                        src == 'b' ? "base weight" : "extra", sl);
                free(w);
                return 0;
            }
            uint8_t *dst = w + blob_data + filled;
            for (unsigned long long r = 0; r < rows; r++) {
                const uint8_t *from = s + a + r * rstep * 2;
                if (estep == 1) memcpy(dst, from, (size_t)len * 2);
                else for (unsigned long long i = 0; i < len; i++) memcpy(dst + i * 2, from + i * estep * 2, 2);
                dst += len * 2;
            }
            filled += (size_t)(rows * len * 2);
        } else goto bad;
    }
    if (!w || !version || (in_blob && filled != blob_size)) goto bad;
    if (in_blob && ac_fnv1a64(w + blob_data, blob_size) != blob_hash) goto hash;
    {
        uint32_t head[2] = { count, 2 };
        memcpy(w, head, sizeof head);
    }
    *out = w;
    *out_len = total;
    return 1;
hash:
    set_err(err, err_len, "weights: a blob differs from the one the program was made for (wrong or rewritten weight.bin), near recipe line %d", line_no);
    free(w);
    return 0;
bad:
    set_err(err, err_len, "weights recipe: bad line %d", line_no);
    free(w);
    return 0;
}

/* ================================================================ ports */

static size_t base_len(const char *s) {
    const char *at = strchr(s, '@');
    return at ? (size_t)(at - s) : strlen(s);
}

int ac_match_names(const char *const *want, int n, const char *const *have, int m, int *index) {
    int all = 1;
    for (int i = 0; i < n; i++) {
        int found = 0;
        index[i] = -1;
        for (int j = 0; j < m; j++) {
            size_t a = base_len(want[i]), b = base_len(have[j]);
            if (a == b && memcmp(want[i], have[j], a) == 0) { index[i] = j; found++; }
        }
        if (found != 1) all = 0;
    }
    return all;
}

void ac_name_order(const char *const *names, int n, int *rank) {
    for (int i = 0; i < n; i++) {
        rank[i] = 0;
        for (int j = 0; j < n; j++) {
            int c = strcmp(names[j], names[i]);
            if (c < 0 || (c == 0 && j < i)) rank[i]++;
        }
    }
}

static size_t unsuffixed(const char *s) {
    size_t n = strlen(s);
    return n > 4 && strcmp(s + n - 4, "__r4") == 0 ? n - 4 : n;
}

void ac_state_pairs(const ac_value *const *ins, int n_in, const ac_value *const *outs, int n_out, int *out_for_in) {
    for (int i = 0; i < n_in; i++) {
        out_for_in[i] = -1;
        size_t a = unsuffixed(ins[i]->name);
        for (int j = 0; j < n_out; j++) {
            const char *o = outs[j]->name;
            size_t b = unsuffixed(o);
            if (b == a + 5 && memcmp(o, "next_", 5) == 0 && memcmp(o + 5, ins[i]->name, a) == 0 &&
                ac_elements(ins[i]->shape, ins[i]->rank) == ac_elements(outs[j]->shape, outs[j]->rank)) {
                out_for_in[i] = j;
                break;
            }
        }
    }
}

/* ================================================================ statistics */

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

void ac_stats(double *v, int n, double *median, double *p95) {
    *median = 0;
    *p95 = 0;
    if (n <= 0) return;
    qsort(v, (size_t)n, sizeof *v, cmp_double);
    *median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    int k = (95 * n + 99) / 100;
    *p95 = v[(k < 1 ? 1 : k) - 1];
}

void ac_diff(const float *got, const float *want, size_t n, double *max_abs, double *mean_abs) {
    double mx = 0, sum = 0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (isnan(d)) d = INFINITY;
        if (d > mx) mx = d;
        sum += d;
    }
    *max_abs = mx;
    *mean_abs = n ? sum / (double)n : 0;
}
