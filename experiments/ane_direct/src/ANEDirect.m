// See ANEDirect.h. Objective-C with ARC, iOS and macOS. Apple's classes are reached only through NSClassFromString,
// NSSelectorFromString and objc_msgSend casts, each checked first. The call sequence is the one of
// experiments/ane_probe (reported by a third party to work in an app on an iPhone 15 Pro; not yet run by us).
#import "ANEDirect.h"
#import "anecore.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *const kFramework = "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
static NSString *const kWeightsKey = @"@model_path/weights/weight.bin";
#define ANE_MAX_PORTS 64

typedef struct {
    const ac_value *v;
    size_t elem;
    ac_layout layout;
    size_t bytes;              // surface size
    IOSurfaceRef surf[2];      // [1] only for a state carried by swapping
    int symbol;                // index the request uses
    int pair;                  // state: the partner port, else -1
    int swap;                  // state carried without copying
} ane_slot;

typedef struct {               // one bounded call on the worker queue
    void *runner;
    int kind;
    int ok;
    void *request;             // unretained
    double ms;
    char err[2048];
} ane_job;

enum { JOB_COMPILE, JOB_LOAD, JOB_EVAL, JOB_UNLOAD };

@interface ANERunnerImpl : NSObject {
@public
    ac_mil *mil;
    ane_slot in[ANE_MAX_PORTS], out[ANE_MAX_PORTS];
    int nin, nout;
    ane_info info;
    ane_log_fn log;
    void *logCtx;
    unsigned qos;
    double compileTimeout, evalTimeout;
    int cur, last, nreq;
    BOOL loaded, dead, ownsTmp;
    uint16_t *scratch;
    dispatch_queue_t queue;
    dispatch_semaphore_t done;
    ane_job job;
    Class descClass, modelClass, requestClass, surfaceClass;
}
@property (nonatomic, strong) id model;
@property (nonatomic, strong) NSData *milData;
@property (nonatomic, strong) NSData *weights;
@property (nonatomic, strong) id request0;
@property (nonatomic, strong) id request1;
@property (nonatomic, strong) NSMutableArray *keep;     // surface wrapper objects
@property (nonatomic, copy) NSString *tmpDir;
@end
@implementation ANERunnerImpl
- (void)dealloc {
    for (int i = 0; i < nin; i++) {
        if (in[i].surf[0]) CFRelease(in[i].surf[0]);
        if (in[i].surf[1]) CFRelease(in[i].surf[1]);
    }
    for (int i = 0; i < nout; i++) {
        // a swapped state shares both surfaces with its input
        if (out[i].swap) continue;
        if (out[i].surf[0]) CFRelease(out[i].surf[0]);
    }
    free(scratch);
    ac_mil_free(mil);
}
@end

static ANERunnerImpl *impl(const ane_runner *r) { return (__bridge ANERunnerImpl *)(const void *)r; }

static void say(ANERunnerImpl *r, NSString *fmt, ...) NS_FORMAT_FUNCTION(2, 3);
static void say(ANERunnerImpl *r, NSString *fmt, ...) {
    if (!r->log) return;
    va_list ap;
    va_start(ap, fmt);
    NSString *s = [[NSString alloc] initWithFormat:fmt arguments:ap];
    va_end(ap);
    for (NSString *line in [s componentsSeparatedByString:@"\n"]) r->log(r->logCtx, line.UTF8String ?: "?");
}

static NSString *clip(NSString *s, NSUInteger n) {
    if (s.length <= n) return s;
    return [[s substringToIndex:n] stringByAppendingFormat:@"... (%lu more characters)", (unsigned long)(s.length - n)];
}

static NSString *errText(NSError *e) {
    if (!e) return @"(Apple returned no NSError)";
    return clip([NSString stringWithFormat:@"%@ code %ld: %@ | %@", e.domain, (long)e.code, e.localizedDescription, e.userInfo], 1500);
}

static double seconds(uint64_t ticks) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)ticks * tb.numer / tb.denom / 1e9;
}

static void fail(char *err, size_t n, NSString *fmt, ...) NS_FORMAT_FUNCTION(3, 4);
static void fail(char *err, size_t n, NSString *fmt, ...) {
    if (!err || !n) return;
    va_list ap;
    va_start(ap, fmt);
    NSString *s = [[NSString alloc] initWithFormat:fmt arguments:ap];
    va_end(ap);
    snprintf(err, n, "%s", s.UTF8String ?: "?");
}

// YES when `target` answers `name` and the method takes exactly `args` arguments.
static BOOL has(id target, NSString *name, NSUInteger args) {
    SEL s = NSSelectorFromString(name);
    if (!target || ![target respondsToSelector:s]) return NO;
    NSMethodSignature *sig = [target methodSignatureForSelector:s];
    return sig && sig.numberOfArguments == args + 2;
}

#define SEL_(x) NSSelectorFromString(@x)

#pragma mark - jobs

static void runJob(void *ctx) {
    ane_job *j = (ane_job *)ctx;
    ANERunnerImpl *r = (__bridge ANERunnerImpl *)j->runner;
    @autoreleasepool {
        @try {
            NSError *e = nil;
            id model = r.model;
            uint64_t t0 = mach_absolute_time();
            BOOL ok = NO;
            switch (j->kind) {
                case JOB_COMPILE:
                    ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(model, SEL_("compileWithQoS:options:error:"), r->qos, @{}, &e);
                    break;
                case JOB_LOAD:
                    ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(model, SEL_("loadWithQoS:options:error:"), r->qos, @{}, &e);
                    break;
                case JOB_EVAL:
                    ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(model, SEL_("evaluateWithQoS:options:request:error:"),
                                                                                           r->qos, @{}, (__bridge id)j->request, &e);
                    break;
                case JOB_UNLOAD:
                    ok = ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, SEL_("unloadWithQoS:error:"), r->qos, &e);
                    break;
            }
            j->ms = seconds(mach_absolute_time() - t0) * 1000.0;
            j->ok = ok ? 1 : 0;
            if (!ok) snprintf(j->err, sizeof j->err, "%s", errText(e).UTF8String ?: "?");
        } @catch (NSException *ex) {
            j->ok = 0;
            snprintf(j->err, sizeof j->err, "exception %s: %s", ex.name.UTF8String ?: "?", ex.reason.UTF8String ?: "?");
        }
    }
    dispatch_semaphore_signal(r->done);
}

// Runs one call on the worker queue and waits at most `timeout` seconds. After a timeout the runner is dead and is
// never freed: the call may still be using the model and the surfaces.
static BOOL bounded(ANERunnerImpl *r, int kind, id request, double timeout, char *err, size_t n) {
    if (r->dead) {
        fail(err, n, @"the runner timed out earlier and cannot be used");
        return NO;
    }
    r->job.runner = (__bridge void *)r;
    r->job.kind = kind;
    r->job.ok = 0;
    r->job.ms = 0;
    r->job.err[0] = 0;
    r->job.request = (__bridge void *)request;
    dispatch_async_f(r->queue, &r->job, runJob);
    if (dispatch_semaphore_wait(r->done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeout * 1e9))) != 0) {
        r->dead = YES;
        CFBridgingRetain(r);
        static const char *const what[] = { "compile", "load", "evaluate", "unload" };
        fail(err, n, @"%s did not return within %.0f s", what[kind], timeout);
        return NO;
    }
    if (!r->job.ok) fail(err, n, @"%s", r->job.err);
    return r->job.ok != 0;
}

#pragma mark - open

static BOOL findClasses(ANERunnerImpl *r, const char *prefix, char *err, size_t n) {
    NSString *p = prefix ? [NSString stringWithUTF8String:prefix] : @"";
    if (!prefix && !dlopen(kFramework, RTLD_LAZY)) say(r, @"dlopen(AppleNeuralEngine) failed: %s (the classes may still be there)", dlerror() ?: "?");
    NSArray<NSString *> *names = @[@"_ANEInMemoryModelDescriptor", @"_ANEInMemoryModel", @"_ANERequest", @"_ANEIOSurfaceObject"];
    Class found[4];
    for (NSUInteger i = 0; i < 4; i++) {
        found[i] = NSClassFromString([p stringByAppendingString:names[i]]);
        if (!found[i]) {
            fail(err, n, @"class %@ is not present", names[i]);
            return NO;
        }
    }
    r->descClass = found[0];
    r->modelClass = found[1];
    r->requestClass = found[2];
    r->surfaceClass = found[3];
    if (!has((id)r->descClass, @"modelWithMILText:weights:optionsPlist:", 3)) { fail(err, n, @"selector modelWithMILText:weights:optionsPlist: is missing"); return NO; }
    if (!has((id)r->modelClass, @"inMemoryModelWithDescriptor:", 1)) { fail(err, n, @"selector inMemoryModelWithDescriptor: is missing"); return NO; }
    if (!has((id)r->surfaceClass, @"objectWithIOSurface:", 1)) { fail(err, n, @"selector objectWithIOSurface: is missing"); return NO; }
    if (!has((id)r->requestClass, @"requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:", 7)) {
        fail(err, n, @"selector requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex: is missing");
        return NO;
    }
    return YES;
}

static BOOL prepareTmpDir(ANERunnerImpl *r, NSString *programDir, char *err, size_t n) {
    NSString *hex = nil;
    if (has(r.model, @"hexStringIdentifier", 0)) {
        id h = ((id (*)(id, SEL))objc_msgSend)(r.model, SEL_("hexStringIdentifier"));
        if ([h isKindOfClass:[NSString class]]) hex = h;
    }
    if (hex.length == 0) {
        hex = NSUUID.UUID.UUIDString;
        say(r, @"ASSUMPTION: hexStringIdentifier unavailable, temporary directory has a random name");
    }
    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
    r->ownsTmp = ![fm fileExistsAtPath:dir];
    r.tmpDir = dir;
    NSError *e = nil;
    NSString *wdir = [dir stringByAppendingPathComponent:@"weights"];
    if (![fm createDirectoryAtPath:wdir withIntermediateDirectories:YES attributes:nil error:&e] ||
        ![r.milData writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] options:NSDataWritingAtomic error:&e]) {
        fail(err, n, @"cannot write %@: %@", dir, errText(e));
        return NO;
    }
    if (r.weights) {
        NSString *to = [wdir stringByAppendingPathComponent:@"weight.bin"];
        NSString *from = [programDir stringByAppendingPathComponent:@"weights/weight.bin"];
        [fm removeItemAtPath:to error:nil];
        // a hard link spares writing the weights again for every program or piece
        if (link(from.fileSystemRepresentation, to.fileSystemRepresentation) != 0 && ![r.weights writeToFile:to options:NSDataWritingAtomic error:&e]) {
            fail(err, n, @"cannot write %@: %@", to, errText(e));
            return NO;
        }
    }
    return YES;
}

static void removeTmpDir(ANERunnerImpl *r) {
    if (r.tmpDir && r->ownsTmp) [NSFileManager.defaultManager removeItemAtPath:r.tmpDir error:nil];
    r.tmpDir = nil;
}

static BOOL compileModel(ANERunnerImpl *r, const ane_options *o, NSString *programDir, char *err, size_t n) {
    NSArray<NSNumber *> *offsets = r.weights ? @[@0, @64] : @[@(-1)];
    NSMutableString *all = [NSMutableString string];
    for (NSNumber *off in offsets) {
        NSDictionary *wdict = r.weights ? @{ kWeightsKey : @{ @"offset" : off, @"data" : r.weights } } : @{};
        id desc = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(r->descClass, SEL_("modelWithMILText:weights:optionsPlist:"), r.milData, wdict, nil);
        if (!desc) { [all appendFormat:@"[weights offset %@] descriptor is nil. ", off]; continue; }
        r.model = ((id (*)(Class, SEL, id))objc_msgSend)(r->modelClass, SEL_("inMemoryModelWithDescriptor:"), desc);
        if (!r.model) { [all appendFormat:@"[weights offset %@] model object is nil. ", off]; continue; }
        for (NSString *s in @[@"compileWithQoS:options:error:", @"loadWithQoS:options:error:", @"evaluateWithQoS:options:request:error:"]) {
            NSUInteger args = [s componentsSeparatedByString:@":"].count - 1;
            if (!has(r.model, s, args)) { fail(err, n, @"the model object has no %@", s); return NO; }
        }
        if (!prepareTmpDir(r, programDir, err, n)) return NO;
        if (o->purge_first) {
            if (has(r.model, @"purgeCompiledModel", 0)) ((void (*)(id, SEL))objc_msgSend)(r.model, SEL_("purgeCompiledModel"));
            else say(r, @"purgeCompiledModel is missing: the compile time may be a cached one");
        }
        r->info.compiled_before = -1;
        if (has(r.model, @"compiledModelExists", 0))
            r->info.compiled_before = ((BOOL (*)(id, SEL))objc_msgSend)(r.model, SEL_("compiledModelExists")) ? 1 : 0;
        r->info.weights_offset = off.intValue;
        char why[2048] = "";
        uint64_t t0 = mach_absolute_time();
        // Apple keeps compiled programs itself. When it says it has this one, try to load it straight away.
        if (r->info.compiled_before == 1 && bounded(r, JOB_LOAD, nil, r->compileTimeout, why, sizeof why)) {
            r->loaded = YES;
            r->info.compile_s = 0;
            r->info.load_s = r->job.ms / 1000.0;
            say(r, @"loaded the copy Apple had already compiled, in %.3f s", r->info.load_s);
            return YES;
        }
        if (r->dead) { fail(err, n, @"%s", why); return NO; }
        BOOL ok = bounded(r, JOB_COMPILE, nil, r->compileTimeout, why, sizeof why);
        r->info.compile_s = seconds(mach_absolute_time() - t0);
        if (ok) {
            say(r, @"compile: ok in %.3f s (compiled before: %d, weights offset %@)", r->info.compile_s, r->info.compiled_before, off);
            return YES;
        }
        say(r, @"compile: FAILED after %.3f s (weights offset %@): %s", r->info.compile_s, off, why);
        [all appendFormat:@"[weights offset %@] %s ", off, why];
        if (r->dead) break;
        removeTmpDir(r);
        r.model = nil;
    }
    fail(err, n, @"compile failed: %@", all);
    return NO;
}

#pragma mark - what the loaded model reports

static long number(NSDictionary *d, NSString *key) {
    id v = d[key];
    return [v isKindOfClass:[NSNumber class]] ? [v longValue] : -1;
}

static NSArray<NSDictionary *> *statusList(id attrs, NSString *key) {
    if (![attrs isKindOfClass:[NSDictionary class]]) return nil;
    id nsl = ((NSDictionary *)attrs)[@"NetworkStatusList"];
    if (![nsl isKindOfClass:[NSArray class]] || [nsl count] == 0 || ![nsl[0] isKindOfClass:[NSDictionary class]]) return nil;
    id list = ((NSDictionary *)nsl[0])[key];
    if (![list isKindOfClass:[NSArray class]]) return nil;
    for (id e in (NSArray *)list)
        if (![e isKindOfClass:[NSDictionary class]]) return nil;
    return list;
}

// inputSymbolIndicesForProcedureIndex: / output..: the answer's type is not documented, so it is checked.
static NSArray<NSNumber *> *symbolIndices(ANERunnerImpl *r, NSString *selName) {
    if (!has(r.model, selName, 1)) return nil;
    NSMethodSignature *sig = [r.model methodSignatureForSelector:NSSelectorFromString(selName)];
    const char *at = [sig getArgumentTypeAtIndex:2], *rt = sig.methodReturnType;
    if (*rt != '@' || !strchr("iIlLqQ", *at)) {
        say(r, @"%@ has an unexpected type (%s -> %s), not used", selName, at, rt);
        return nil;
    }
    id res = ((id (*)(id, SEL, NSUInteger))objc_msgSend)(r.model, NSSelectorFromString(selName), 0);
    say(r, @"-[model %@0] = %@", selName, res);
    if ([res isKindOfClass:[NSIndexSet class]]) {
        NSMutableArray *a = [NSMutableArray array];
        [(NSIndexSet *)res enumerateIndexesUsingBlock:^(NSUInteger i, BOOL *stop) { [a addObject:@(i)]; }];
        return a;
    }
    if (![res isKindOfClass:[NSArray class]]) return nil;
    for (id v in (NSArray *)res)
        if (![v isKindOfClass:[NSNumber class]]) return nil;
    return res;
}

static NSString *layoutText(const ac_layout *l) {
    return [NSString stringWithFormat:@"N,D,C,H,W %zu,%zu,%zu,%zu,%zu strides %zu,%zu,%zu,%zu", l->dim[0], l->dim[1], l->dim[2], l->dim[3],
            l->dim[4], l->stride[0], l->stride[1], l->stride[2], l->stride[3]];
}

// Symbol index and surface layout of every port of one direction.
static BOOL placePorts(ANERunnerImpl *r, const ane_options *o, ane_slot *slot, int count, NSString *dir, id attrs, char *err, size_t n) {
    NSArray<NSDictionary *> *list = statusList(attrs, [dir isEqualToString:@"input"] ? @"LiveInputList" : @"LiveOutputList");
    NSArray<NSNumber *> *indices = symbolIndices(r, [dir stringByAppendingString:@"SymbolIndicesForProcedureIndex:"]);
    const char *want[ANE_MAX_PORTS], *have[ANE_MAX_PORTS];
    int at[ANE_MAX_PORTS], rank[ANE_MAX_PORTS];
    int nhave = (int)MIN(list.count, (NSUInteger)ANE_MAX_PORTS);
    for (int i = 0; i < count; i++) want[i] = slot[i].v->name;
    for (int i = 0; i < nhave; i++) {
        id s = list[i][@"Symbol"] ?: list[i][@"Name"];
        have[i] = [s isKindOfClass:[NSString class]] ? [s UTF8String] : "";
    }
    BOOL named = nhave == count && ac_match_names(want, count, have, nhave, at);
    ac_name_order(want, count, rank);
    BOOL byName = o->order == ANE_ORDER_NAME || (o->order == ANE_ORDER_AUTO && !named);
    for (int i = 0; i < count; i++) {
        if (o->order == ANE_ORDER_SIGNATURE) slot[i].symbol = i;
        else if (byName) slot[i].symbol = rank[i];
        else slot[i].symbol = (indices.count == (NSUInteger)count) ? indices[at[i]].intValue : at[i];
    }
    if (o->order != ANE_ORDER_AUTO) {
        say(r, @"%@ order: forced by the caller (%@)", dir, o->order == ANE_ORDER_NAME ? @"names in byte order" : @"signature order");
    } else if (named) {
        say(r, @"%@ order: from the model's status list%@", dir, indices.count == (NSUInteger)count ? @" and its symbol indices" : @" (ASSUMPTION: list position is the symbol index)");
    } else {
        say(r, @"%@ order: ASSUMPTION: names in byte order (the model reports %d names, %d ports, no full match)", dir, nhave, count);
        r->info.assumed_order = count > 1;
    }
    for (int i = 0; i < count; i++) {
        ane_slot *s = &slot[i];
        NSDictionary *d = nil;
        if (named) d = list[at[i]];
        else if (nhave == count) d = list[byName ? rank[i] : i];
        BOOL usable = NO;
        if (d && !o->assume_layout) {
            ac_reported rep = { number(d, @"Batches"), number(d, @"Depth"), number(d, @"Channels"), number(d, @"Height"), number(d, @"Width"),
                                number(d, @"BatchStride"), number(d, @"DepthStride"), number(d, @"PlaneStride"), number(d, @"RowStride") };
            char why[256] = "";
            usable = ac_layout_reported(s->v->shape, s->v->rank, s->elem, &rep, &s->layout, why, sizeof why) != 0;
            if (!usable) {
                // Guessing here could silently scramble a tensor; the caller can ask for the assumed layout.
                fail(err, n, @"layout of %@ %s is not usable: %s. Reported: %@", dir, s->v->name, why, clip(d.description, 600));
                return NO;
            }
        }
        if (!usable) {
            if (!ac_layout_assume(s->v->shape, s->v->rank, s->elem, &s->layout)) { fail(err, n, @"%@ %s has an unusable shape", dir, s->v->name); return NO; }
            r->info.assumed_layouts++;
        }
        s->bytes = MAX(s->layout.dim[0] * s->layout.stride[0], (size_t)AC_MIN_SURFACE);
        say(r, @"%@ %s: symbol %d, %s, %@%@", dir, s->v->name, s->symbol, s->v->dtype, layoutText(&s->layout),
            usable ? @" (reported)" : @" (ASSUMPTION: 64-byte rows)");
    }
    for (int i = 0; i < count; i++)
        for (int j = i + 1; j < count; j++)
            if (slot[i].symbol == slot[j].symbol) { fail(err, n, @"two %@ ports got symbol index %d", dir, slot[i].symbol); return NO; }
    return YES;
}

#pragma mark - surfaces and requests

static IOSurfaceRef makeSurface(size_t bytes) {
    NSDictionary *props = @{
        (__bridge id)kIOSurfaceWidth : @(bytes),
        (__bridge id)kIOSurfaceHeight : @1,
        (__bridge id)kIOSurfaceBytesPerElement : @1,
        (__bridge id)kIOSurfaceBytesPerRow : @(bytes),
        (__bridge id)kIOSurfaceAllocSize : @(bytes),
        (__bridge id)kIOSurfacePixelFormat : @0,
    };
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (s) {
        IOSurfaceLock(s, 0, NULL);
        memset(IOSurfaceGetBaseAddress(s), 0, IOSurfaceGetAllocSize(s));
        IOSurfaceUnlock(s, 0, NULL);
    }
    return s;
}

static id buildRequest(ANERunnerImpl *r, int k, char *err, size_t n) {
    NSMutableArray *ins = [NSMutableArray array], *inIdx = [NSMutableArray array];
    NSMutableArray *outs = [NSMutableArray array], *outIdx = [NSMutableArray array];
    for (int dir = 0; dir < 2; dir++) {
        ane_slot *slot = dir ? r->out : r->in;
        int count = dir ? r->nout : r->nin;
        for (int want = 0, added = 0; added < count && want < 4096; want++)     // in symbol order
            for (int i = 0; i < count; i++) {
                if (slot[i].symbol != want) continue;
                // request k reads a swapped state from surface k and writes its successor to surface 1-k
                IOSurfaceRef s = slot[i].surf[slot[i].swap ? (dir ? 1 - k : k) : 0];
                id w = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(r->surfaceClass, SEL_("objectWithIOSurface:"), s);
                if (!w) { fail(err, n, @"objectWithIOSurface: returned nil for %s", slot[i].v->name); return nil; }
                [r.keep addObject:w];
                [(dir ? outs : ins) addObject:w];
                [(dir ? outIdx : inIdx) addObject:@(want)];
                added++;
            }
        if ((dir ? outs : ins).count != (NSUInteger)count) { fail(err, n, @"symbol indices out of range"); return nil; }
    }
    id req = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
        r->requestClass, SEL_("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
        ins, inIdx, outs, outIdx, nil, nil, @0);
    if (!req) fail(err, n, @"_ANERequest is nil");
    return req;
}

static BOOL buildSurfaces(ANERunnerImpl *r, const ane_options *o, char *err, size_t n) {
    const ac_value *iv[ANE_MAX_PORTS], *ov[ANE_MAX_PORTS];
    int pair[ANE_MAX_PORTS];
    for (int i = 0; i < r->nin; i++) { iv[i] = r->in[i].v; r->in[i].pair = -1; }
    for (int i = 0; i < r->nout; i++) { ov[i] = r->out[i].v; r->out[i].pair = -1; }
    ac_state_pairs(iv, r->nin, ov, r->nout, pair);
    size_t scratch = 0;
    r->nreq = 1;
    for (int i = 0; i < r->nin; i++) {
        if (o->no_state || pair[i] < 0) continue;
        ane_slot *a = &r->in[i], *b = &r->out[pair[i]];
        a->pair = pair[i];
        b->pair = i;
        if (ac_layout_equal(&a->layout, &b->layout)) {
            a->swap = b->swap = 1;
            r->nreq = 2;
            r->info.zero_copy_states++;
            say(r, @"state %s: carried by swapping surfaces", a->v->name);
        } else {
            r->info.copied_states++;
            scratch = MAX(scratch, ac_elements(a->v->shape, a->v->rank));
            say(r, @"state %s: copied each step (layouts differ: %@ / %@)", a->v->name, layoutText(&a->layout), layoutText(&b->layout));
        }
    }
    if (scratch && !(r->scratch = (uint16_t *)malloc(scratch * sizeof(uint16_t)))) { fail(err, n, @"out of memory"); return NO; }
    for (int i = 0; i < r->nin; i++) {
        ane_slot *s = &r->in[i];
        s->surf[0] = makeSurface(s->swap ? MAX(s->bytes, r->out[s->pair].bytes) : s->bytes);
        if (s->swap) s->surf[1] = makeSurface(MAX(s->bytes, r->out[s->pair].bytes));
        if (!s->surf[0] || (s->swap && !s->surf[1])) { fail(err, n, @"IOSurfaceCreate failed for %s (%zu bytes)", s->v->name, s->bytes); return NO; }
    }
    for (int i = 0; i < r->nout; i++) {
        ane_slot *s = &r->out[i];
        if (s->swap) {          // borrowed from the input, released there
            s->surf[0] = r->in[s->pair].surf[0];
            s->surf[1] = r->in[s->pair].surf[1];
        } else if (!(s->surf[0] = makeSurface(s->bytes))) {
            fail(err, n, @"IOSurfaceCreate failed for %s (%zu bytes)", s->v->name, s->bytes);
            return NO;
        }
    }
    r.keep = [NSMutableArray array];
    r.request0 = buildRequest(r, 0, err, n);
    if (!r.request0) return NO;
    if (r->nreq == 2 && !(r.request1 = buildRequest(r, 1, err, n))) return NO;
    return YES;
}

#pragma mark - public

static void unload(ANERunnerImpl *r) {
    if (r->loaded && !r->dead) {
        char why[512] = "";
        if (!has(r.model, @"unloadWithQoS:error:", 2)) say(r, @"unload: selector missing");
        else if (!bounded(r, JOB_UNLOAD, nil, r->compileTimeout, why, sizeof why)) say(r, @"unload failed: %s", why);
        r->loaded = NO;
    }
    if (!r->dead) removeTmpDir(r);
}

static BOOL openInto(ANERunnerImpl *r, const ane_options *o, char *err, size_t n, int *stage) {
    *stage = ANE_OPEN_PROGRAM;
    NSString *dir = [NSString stringWithUTF8String:o->program_dir ?: ""];
    r.milData = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"]];
    if (!r.milData) { fail(err, n, @"cannot read model.mil in %@", dir); return NO; }
    r.weights = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"] options:NSDataReadingMappedIfSafe error:nil];
    char why[300] = "";
    r->mil = ac_mil_parse((const char *)r.milData.bytes, r.milData.length, why, sizeof why);
    if (r->mil && o->rank4_ports) {
        char *text = ac_mil_rank4(r->mil, why, sizeof why);
        ac_mil_free(r->mil);
        r->mil = NULL;
        if (text) {
            r.milData = [NSData dataWithBytes:text length:strlen(text)];
            free(text);
            r->mil = ac_mil_parse((const char *)r.milData.bytes, r.milData.length, why, sizeof why);
        }
    }
    if (!r->mil) { fail(err, n, @"MIL: %s", why); return NO; }
    int nin = ac_mil_num_params(r->mil), nout = ac_mil_num_outputs(r->mil);
    if (nin < 1 || nin > ANE_MAX_PORTS || nout < 1 || nout > ANE_MAX_PORTS) { fail(err, n, @"%d inputs and %d outputs are not supported", nin, nout); return NO; }
    for (int i = 0; i < nin + nout; i++) {
        ane_slot *s = i < nin ? &r->in[i] : &r->out[i - nin];
        s->v = i < nin ? ac_mil_param(r->mil, i) : ac_mil_output(r->mil, i - nin);
        s->elem = !strcmp(s->v->dtype, "fp16") ? 2 : !strcmp(s->v->dtype, "fp32") ? 4 : 0;
        if (!s->elem) { fail(err, n, @"port %s has type %s; only fp16 and fp32 are supported", s->v->name, s->v->dtype); return NO; }
    }
    r->nin = nin;
    r->nout = nout;
    say(r, @"program %@: %d inputs, %d outputs, %d operations, weights %lu bytes, qos %u", dir.lastPathComponent, nin, nout,
        ac_mil_num_ops(r->mil), (unsigned long)r.weights.length, r->qos);
    *stage = ANE_OPEN_CLASSES;
    if (!findClasses(r, o->class_prefix, err, n)) return NO;
    *stage = ANE_OPEN_COMPILE;
    if (!compileModel(r, o, dir, err, n)) return NO;
    *stage = ANE_OPEN_LOAD;
    if (!r->loaded) {
        char lw[2048] = "";
        if (!bounded(r, JOB_LOAD, nil, r->compileTimeout, lw, sizeof lw)) { fail(err, n, @"load failed: %s", lw); return NO; }
        r->loaded = YES;
        r->info.load_s = r->job.ms / 1000.0;
        say(r, @"load: ok in %.3f s", r->info.load_s);
    }
    *stage = ANE_OPEN_LAYOUT;
    id attrs = nil;
    if (has(r.model, @"modelAttributes", 0)) attrs = ((id (*)(id, SEL))objc_msgSend)(r.model, SEL_("modelAttributes"));
    say(r, @"-[model modelAttributes] = %@", attrs ? clip([attrs description], 6000) : @"(not available)");
    if (!placePorts(r, o, r->in, nin, @"input", attrs, err, n)) return NO;
    if (!placePorts(r, o, r->out, nout, @"output", attrs, err, n)) return NO;
    *stage = ANE_OPEN_SURFACE;
    if (!buildSurfaces(r, o, err, n)) return NO;
    *stage = ANE_OPEN_OK;
    return YES;
}

ane_runner *ane_open(const ane_options *options, char *err, size_t err_len) {
    int stage = ANE_OPEN_PROGRAM;
    if (options && options->stage) *options->stage = stage;
    if (err && err_len) err[0] = 0;
    if (!options || !options->program_dir) { fail(err, err_len, @"no program directory"); return NULL; }
    @autoreleasepool {
        ANERunnerImpl *r = [ANERunnerImpl new];
        r->log = options->log;
        r->logCtx = options->log_ctx;
        r->qos = options->qos ? options->qos : 21;
        r->compileTimeout = options->compile_timeout_s > 0 ? options->compile_timeout_s : 180;
        r->evalTimeout = options->eval_timeout_s > 0 ? options->eval_timeout_s : 5;
        r->info.compiled_before = -1;
        r->info.weights_offset = -1;
        r->queue = dispatch_queue_create("anedirect", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        r->done = dispatch_semaphore_create(0);
        BOOL ok = NO;
        @try {
            ok = openInto(r, options, err, err_len, &stage);
        } @catch (NSException *ex) {
            fail(err, err_len, @"exception %@: %@", ex.name, ex.reason);
        }
        if (options->stage) *options->stage = stage;
        if (!ok) {
            say(r, @"open failed: %s", err ?: "?");
            unload(r);
            return NULL;
        }
        return (ane_runner *)CFBridgingRetain(r);
    }
}

void ane_close(ane_runner *handle) {
    if (!handle) return;
    @autoreleasepool {
        ANERunnerImpl *r = CFBridgingRelease(handle);
        @try {
            unload(r);
        } @catch (NSException *ex) {
            say(r, @"close: exception %@: %@", ex.name, ex.reason);
        }
    }
}

const ane_info *ane_get_info(const ane_runner *r) { return r ? &impl(r)->info : NULL; }
int ane_num_inputs(const ane_runner *r) { return r ? impl(r)->nin : 0; }
int ane_num_outputs(const ane_runner *r) { return r ? impl(r)->nout : 0; }

static int portInfo(const ane_slot *s, int isState, ane_port *p) {
    memset(p, 0, sizeof *p);
    p->name = s->v->name;
    p->dtype = s->v->dtype;
    p->rank = s->v->rank;
    for (int i = 0; i < s->v->rank && i < 5; i++) p->shape[i] = s->v->shape[i];
    p->elements = (long)ac_elements(s->v->shape, s->v->rank);
    p->is_state = isState;
    return 1;
}

int ane_input_port(const ane_runner *r, int i, ane_port *out) {
    if (!r || i < 0 || i >= impl(r)->nin) return 0;
    return portInfo(&impl(r)->in[i], impl(r)->in[i].pair >= 0, out);
}

int ane_output_port(const ane_runner *r, int i, ane_port *out) {
    if (!r || i < 0 || i >= impl(r)->nout) return 0;
    return portInfo(&impl(r)->out[i], impl(r)->out[i].pair >= 0, out);
}

int ane_find_input(const ane_runner *r, const char *name) {
    for (int i = 0; r && i < impl(r)->nin; i++)
        if (!strcmp(impl(r)->in[i].v->name, name)) return i;
    return -1;
}

int ane_find_output(const ane_runner *r, const char *name) {
    for (int i = 0; r && i < impl(r)->nout; i++)
        if (!strcmp(impl(r)->out[i].v->name, name)) return i;
    return -1;
}

static int setInput(ane_runner *h, int i, const float *f32, const uint16_t *f16) {
    if (!h) return 0;
    ANERunnerImpl *r = impl(h);
    if (r->dead || i < 0 || i >= r->nin) return 0;
    ane_slot *s = &r->in[i];
    IOSurfaceRef surf = s->surf[s->swap ? r->cur : 0];
    if (IOSurfaceLock(surf, 0, NULL) != 0) return 0;
    if (f32) ac_pack_f32(&s->layout, IOSurfaceGetBaseAddress(surf), f32);
    else ac_pack_f16(&s->layout, IOSurfaceGetBaseAddress(surf), f16);
    IOSurfaceUnlock(surf, 0, NULL);
    return 1;
}

int ane_set_input_f32(ane_runner *r, int i, const float *src) { return src ? setInput(r, i, src, NULL) : 0; }
int ane_set_input_f16(ane_runner *r, int i, const uint16_t *src) { return src ? setInput(r, i, NULL, src) : 0; }

static int getOutput(const ane_runner *h, int i, float *f32, uint16_t *f16) {
    if (!h) return 0;
    ANERunnerImpl *r = impl(h);
    if (r->dead || i < 0 || i >= r->nout) return 0;
    const ane_slot *s = &r->out[i];
    IOSurfaceRef surf = s->surf[s->swap ? 1 - r->last : 0];
    if (IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL) != 0) return 0;
    if (f32) ac_unpack_f32(&s->layout, IOSurfaceGetBaseAddress(surf), f32);
    else ac_unpack_f16(&s->layout, IOSurfaceGetBaseAddress(surf), f16);
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
    return 1;
}

int ane_get_output_f32(const ane_runner *r, int i, float *dst) { return dst ? getOutput(r, i, dst, NULL) : 0; }
int ane_get_output_f16(const ane_runner *r, int i, uint16_t *dst) { return dst ? getOutput(r, i, NULL, dst) : 0; }

int ane_eval(ane_runner *h, ane_timing *t, char *err, size_t err_len) {
    if (!h) { fail(err, err_len, @"no runner"); return 0; }
    ANERunnerImpl *r = impl(h);
    uint64_t t0 = mach_absolute_time();
    id req = (r->nreq == 2 && r->cur == 1) ? r.request1 : r.request0;
    if (!bounded(r, JOB_EVAL, req, r->evalTimeout, err, err_len)) return 0;
    uint64_t t1 = mach_absolute_time();
    r->last = r->cur;
    if (r->nreq == 2) r->cur ^= 1;
    for (int i = 0; i < r->nout && r->scratch; i++) {        // states that cannot be swapped
        ane_slot *s = &r->out[i];
        if (s->pair < 0 || s->swap) continue;
        ane_slot *to = &r->in[s->pair];
        IOSurfaceLock(s->surf[0], kIOSurfaceLockReadOnly, NULL);
        ac_unpack_f16(&s->layout, IOSurfaceGetBaseAddress(s->surf[0]), r->scratch);
        IOSurfaceUnlock(s->surf[0], kIOSurfaceLockReadOnly, NULL);
        IOSurfaceLock(to->surf[0], 0, NULL);
        ac_pack_f16(&to->layout, IOSurfaceGetBaseAddress(to->surf[0]), r->scratch);
        IOSurfaceUnlock(to->surf[0], 0, NULL);
    }
    if (t) {
        t->eval_ms = seconds(t1 - t0) * 1000.0;
        t->unpack_ms = seconds(mach_absolute_time() - t1) * 1000.0;
        t->pack_ms = 0;
    }
    return 1;
}

int ane_step(ane_runner *h, const float *const *inputs, float *const *outputs, ane_timing *t, char *err, size_t err_len) {
    if (!h) { fail(err, err_len, @"no runner"); return 0; }
    ANERunnerImpl *r = impl(h);
    if (r->dead) { fail(err, err_len, @"the runner timed out earlier and cannot be used"); return 0; }
    ane_timing tm = {0, 0, 0};
    uint64_t t0 = mach_absolute_time();
    for (int i = 0; inputs && i < r->nin; i++)
        if (inputs[i] && !setInput(h, i, inputs[i], NULL)) { fail(err, err_len, @"cannot write input %s", r->in[i].v->name); return 0; }
    double pack = seconds(mach_absolute_time() - t0) * 1000.0;
    if (!ane_eval(h, &tm, err, err_len)) return 0;
    uint64_t t1 = mach_absolute_time();
    for (int i = 0; outputs && i < r->nout; i++)
        if (outputs[i] && !getOutput(h, i, outputs[i], NULL)) { fail(err, err_len, @"cannot read output %s", r->out[i].v->name); return 0; }
    tm.pack_ms = pack;
    tm.unpack_ms += seconds(mach_absolute_time() - t1) * 1000.0;
    if (t) *t = tm;
    return 1;
}

void ane_reset_state(ane_runner *h) {
    if (!h) return;
    ANERunnerImpl *r = impl(h);
    if (r->dead) return;
    r->cur = 0;
    r->last = 0;
    for (int i = 0; i < r->nin; i++) {
        ane_slot *s = &r->in[i];
        if (s->pair < 0) continue;
        for (int k = 0; k < (s->swap ? 2 : 1); k++) {
            IOSurfaceLock(s->surf[k], 0, NULL);
            memset(IOSurfaceGetBaseAddress(s->surf[k]), 0, IOSurfaceGetAllocSize(s->surf[k]));
            IOSurfaceUnlock(s->surf[k], 0, NULL);
        }
    }
}
