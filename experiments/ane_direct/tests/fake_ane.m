// See fake_ane.h. Its surface reading and writing is written out on purpose (not ac_pack / ac_unpack).
#import "fake_ane.h"
#import "anecore.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

fake_config gFake;
static NSMutableSet *gCompiled;

void fake_reset(void) {
    memset(&gFake, 0, sizeof gFake);
    gCompiled = [NSMutableSet set];
}

static NSError *fakeError(NSString *text) {
    return [NSError errorWithDomain:@"fake.ane" code:42 userInfo:@{ NSLocalizedDescriptionKey : text }];
}

@interface Fake_ANEIOSurfaceObject : NSObject {
@public
    IOSurfaceRef surface;
}
@end
@implementation Fake_ANEIOSurfaceObject
+ (instancetype)objectWithIOSurface:(IOSurfaceRef)s {
    Fake_ANEIOSurfaceObject *o = [self new];
    o->surface = s;
    return o;
}
@end

@interface Fake_ANERequest : NSObject
@property (nonatomic, strong) NSArray *inputs, *inputIndices, *outputs, *outputIndices;
@end
@implementation Fake_ANERequest
+ (instancetype)requestWithInputs:(NSArray *)i inputIndices:(NSArray *)ii outputs:(NSArray *)o outputIndices:(NSArray *)oi
                    weightsBuffer:(id)w perfStats:(id)p procedureIndex:(NSNumber *)n {
    Fake_ANERequest *r = [self new];
    r.inputs = i;
    r.inputIndices = ii;
    r.outputs = o;
    r.outputIndices = oi;
    return r;
}
@end

@interface Fake_ANEInMemoryModelDescriptor : NSObject
@property (nonatomic, strong) NSData *mil, *weights;
@property (nonatomic) int weightsOffset;
@end
@implementation Fake_ANEInMemoryModelDescriptor
+ (instancetype)modelWithMILText:(NSData *)mil weights:(NSDictionary *)weights optionsPlist:(id)plist {
    Fake_ANEInMemoryModelDescriptor *d = [self new];
    d.mil = mil;
    NSDictionary *w = weights[@"@model_path/weights/weight.bin"];
    d.weights = w[@"data"];
    d.weightsOffset = [w[@"offset"] intValue];
    return d;
}
@end

// Where the fake puts port `v`: right aligned to N,C,H,W, rows of 128 bytes (the runner's assumption is 64).
typedef struct { size_t n, c, h, w, elem, row, plane, batch; } fake_layout;

static fake_layout layoutOf(const ac_value *v, int wideState) {
    long d[4] = { 1, 1, 1, 1 };
    for (int i = 0; i < v->rank; i++) d[4 - v->rank + i] = v->shape[i];
    fake_layout l = { (size_t)d[0], (size_t)d[1], (size_t)d[2], (size_t)d[3], strcmp(v->dtype, "fp32") ? 2 : 4, 0, 0, 0 };
    size_t a = gFake.report == FAKE_REPORT_NONE || gFake.report == FAKE_REPORT_OTHER_KEYS ? 64 : 128;
    l.row = (l.w * l.elem + a - 1) / a * a;
    if (wideState && !strncmp(v->name, "next_", 5)) l.row += a;     // the state comes out with other strides
    l.plane = l.row * l.h;
    l.batch = l.plane * l.c;
    return l;
}

static void transfer(const fake_layout *l, IOSurfaceRef s, float *values, int write) {
    IOSurfaceLock(s, 0, NULL);
    uint8_t *base = (uint8_t *)IOSurfaceGetBaseAddress(s);
    size_t i = 0;
    for (size_t n = 0; n < l->n; n++)
        for (size_t c = 0; c < l->c; c++)
            for (size_t h = 0; h < l->h; h++)
                for (size_t w = 0; w < l->w; w++, i++) {
                    uint8_t *at = base + n * l->batch + c * l->plane + h * l->row + w * l->elem;
                    if (l->elem == 2) {
                        if (write) *(uint16_t *)at = ac_f32_to_f16(values[i]);
                        else values[i] = ac_f16_to_f32(*(uint16_t *)at);
                    } else {
                        if (write) *(float *)at = values[i];
                        else values[i] = *(float *)at;
                    }
                }
    IOSurfaceUnlock(s, 0, NULL);
}

@interface Fake_ANEInMemoryModel : NSObject {
    ac_mil *mil;
    BOOL loaded;
}
@property (nonatomic, strong) Fake_ANEInMemoryModelDescriptor *desc;
@end
@implementation Fake_ANEInMemoryModel
+ (instancetype)inMemoryModelWithDescriptor:(Fake_ANEInMemoryModelDescriptor *)d {
    Fake_ANEInMemoryModel *m = [self new];
    m.desc = d;
    return m;
}
- (void)dealloc { ac_mil_free(mil); }
- (NSString *)hexStringIdentifier {
    uint64_t a = ac_fnv1a64(self.desc.mil.bytes, self.desc.mil.length);
    return [NSString stringWithFormat:@"fake%016llx_%lu", (unsigned long long)a, (unsigned long)self.desc.weights.length];
}
- (BOOL)compiledModelExists { return [gCompiled containsObject:self.hexStringIdentifier]; }
- (void)purgeCompiledModel { [gCompiled removeObject:self.hexStringIdentifier]; }
- (BOOL)parse:(NSError **)error {
    if (mil) return YES;
    char why[300] = "";
    mil = ac_mil_parse((const char *)self.desc.mil.bytes, self.desc.mil.length, why, sizeof why);
    if (!mil && error) *error = fakeError([NSString stringWithUTF8String:why]);
    return mil != NULL;
}
- (BOOL)compileWithQoS:(unsigned int)qos options:(NSDictionary *)options error:(NSError **)error {
    gFake.compiles++;
    NSString *path = [[NSTemporaryDirectory() stringByAppendingPathComponent:self.hexStringIdentifier] stringByAppendingPathComponent:@"model.mil"];
    if (![NSFileManager.defaultManager fileExistsAtPath:path]) { *error = fakeError(@"model.mil is not in the temporary directory"); return NO; }
    if (self.desc.weights && self.desc.weightsOffset != gFake.need_weights_offset) { *error = fakeError(@"bad weights offset"); return NO; }
    if (![self parse:error]) return NO;
    for (int i = 0; gFake.need_rank4 && i < ac_mil_num_params(mil) + ac_mil_num_outputs(mil); i++) {
        const ac_value *v = i < ac_mil_num_params(mil) ? ac_mil_param(mil, i) : ac_mil_output(mil, i - ac_mil_num_params(mil));
        if (v->rank != 4) { *error = fakeError(@"InvalidMILProgram: ports must have four dimensions"); return NO; }
    }
    char list[128];
    strcpy(list, gFake.reject_ops);
    for (char *op = strtok(list, " "); op; op = strtok(NULL, " "))
        for (int k = 0; k < ac_mil_num_ops(mil); k++)
            if (!strcmp(ac_mil_op_type(mil, k), op)) {
                *error = fakeError([NSString stringWithFormat:@"InvalidMILProgram: unsupported operation %s", op]);
                return NO;
            }
    [gCompiled addObject:self.hexStringIdentifier];
    return YES;
}
- (BOOL)loadWithQoS:(unsigned int)qos options:(NSDictionary *)options error:(NSError **)error {
    gFake.loads++;
    if (![gCompiled containsObject:self.hexStringIdentifier]) { *error = fakeError(@"not compiled"); return NO; }
    if (![self parse:error]) return NO;
    loaded = YES;
    return YES;
}
- (BOOL)unloadWithQoS:(unsigned int)qos error:(NSError **)error {
    gFake.unloads++;
    loaded = NO;
    return YES;
}

// Ports of one direction in the order of their names, which is this fake's symbol order.
- (NSArray<NSNumber *> *)sorted:(BOOL)outputs {
    int n = outputs ? ac_mil_num_outputs(mil) : ac_mil_num_params(mil);
    NSMutableArray *a = [NSMutableArray array];
    for (int i = 0; i < n; i++) [a addObject:@(i)];
    [a sortUsingComparator:^NSComparisonResult(NSNumber *x, NSNumber *y) {
        const ac_value *u = outputs ? ac_mil_output(self->mil, x.intValue) : ac_mil_param(self->mil, x.intValue);
        const ac_value *v = outputs ? ac_mil_output(self->mil, y.intValue) : ac_mil_param(self->mil, y.intValue);
        int c = strcmp(u->name, v->name);
        return c < 0 ? NSOrderedAscending : c > 0 ? NSOrderedDescending : NSOrderedSame;
    }];
    return a;
}

- (NSDictionary *)modelAttributes {
    if (gFake.report == FAKE_REPORT_NONE) return @{};
    NSMutableDictionary *net = [NSMutableDictionary dictionary];
    for (int dir = 0; dir < 2; dir++) {
        NSMutableArray *list = [NSMutableArray array];
        for (NSNumber *i in [self sorted:dir]) {
            const ac_value *v = dir ? ac_mil_output(mil, i.intValue) : ac_mil_param(mil, i.intValue);
            fake_layout l = layoutOf(v, gFake.report == FAKE_REPORT_STATE_STRIDE);
            size_t c = l.c, h = l.h;
            if (gFake.report == FAKE_REPORT_PERMUTED && l.c > 1 && l.w > 1) { c = l.w; h = l.h; l.w = l.c; }
            if (gFake.report == FAKE_REPORT_OTHER_KEYS) {
                [list addObject:@{ @"Symbol" : [NSString stringWithUTF8String:v->name], @"C" : @(l.c), @"H" : @(l.h), @"W" : @(l.w) }];
                continue;
            }
            [list addObject:@{ @"Symbol" : [NSString stringWithUTF8String:v->name], @"Batches" : @(l.n), @"Channels" : @(c), @"Height" : @(h),
                               @"Width" : @(l.w), @"BatchStride" : @(l.batch), @"PlaneStride" : @(l.plane), @"RowStride" : @(l.row),
                               @"Type" : @"Float16" }];
        }
        net[dir ? @"LiveOutputList" : @"LiveInputList"] = list;
    }
    return @{ @"NetworkStatusList" : @[ net ] };
}
- (NSArray *)inputSymbolIndicesForProcedureIndex:(NSUInteger)p {
    NSMutableArray *a = [NSMutableArray array];
    for (int i = 0; i < ac_mil_num_params(mil); i++) [a addObject:@(i)];
    return a;
}
- (NSArray *)outputSymbolIndicesForProcedureIndex:(NSUInteger)p {
    NSMutableArray *a = [NSMutableArray array];
    for (int i = 0; i < ac_mil_num_outputs(mil); i++) [a addObject:@(i)];
    return a;
}

- (BOOL)evaluateWithQoS:(unsigned int)qos options:(NSDictionary *)options request:(Fake_ANERequest *)req error:(NSError **)error {
    gFake.evals++;
    if (gFake.hang_s > 0) usleep((useconds_t)(gFake.hang_s * 1e6));
    if (gFake.raise) [NSException raise:@"FakeException" format:@"evaluate raised"];
    if (gFake.fail_eval) { *error = fakeError(@"ProgramEvaluationFailure"); return NO; }
    if (!loaded) { *error = fakeError(@"not loaded"); return NO; }

    int nvals = 0;
    const ac_value *vals[4096];
    float *data[4096];
    int nin = ac_mil_num_params(mil), nout = ac_mil_num_outputs(mil);
    if (req.inputs.count != (NSUInteger)nin || req.outputs.count != (NSUInteger)nout) { *error = fakeError(@"wrong number of surfaces"); return NO; }
    NSArray<NSNumber *> *inOrder = [self sorted:NO], *outOrder = [self sorted:YES];
    BOOL wide = gFake.report == FAKE_REPORT_STATE_STRIDE;
    BOOL ok = YES;
    for (int k = 0; k < nin && ok; k++) {
        const ac_value *v = ac_mil_param(mil, inOrder[[req.inputIndices[k] intValue]].intValue);
        Fake_ANEIOSurfaceObject *s = req.inputs[k];
        fake_layout l = layoutOf(v, wide);
        if (IOSurfaceGetAllocSize(s->surface) < MAX(l.batch * l.n, (size_t)16384)) { ok = NO; break; }
        if (!strcmp(v->name, "state_s")) gFake.state_in_surface = (void *)s->surface;
        data[nvals] = (float *)calloc(l.n * l.c * l.h * l.w, sizeof(float));
        transfer(&l, s->surface, data[nvals], 0);
        vals[nvals++] = v;
    }
    for (int k = 0; k < ac_mil_num_ops(mil) && ok; k++) {
        const ac_value *iv[64], *ov[64];
        int ni = ac_mil_op_inputs(mil, k, iv, 64), no = ac_mil_op_outputs(mil, k, ov, 64);
        const float *in[64];
        float *out[64];
        for (int i = 0; i < ni && ok; i++) {
            int at = -1;
            for (int j = 0; j < nvals; j++) if (vals[j] == iv[i]) at = j;
            if (at < 0) ok = NO;
            else in[i] = data[at];
        }
        for (int i = 0; i < no && ok; i++) {
            data[nvals] = (float *)calloc(ac_elements(ov[i]->shape, ov[i]->rank), sizeof(float));
            out[i] = data[nvals];
            vals[nvals++] = ov[i];
        }
        char why[300] = "";
        if (ok && !ac_host_exec(mil, k, in, out, (const uint8_t *)self.desc.weights.bytes, self.desc.weights.length, why, sizeof why)) {
            *error = fakeError([NSString stringWithUTF8String:why]);
            ok = NO;
        }
    }
    for (int k = 0; k < nout && ok; k++) {
        const ac_value *v = ac_mil_output(mil, outOrder[[req.outputIndices[k] intValue]].intValue);
        Fake_ANEIOSurfaceObject *s = req.outputs[k];
        fake_layout l = layoutOf(v, wide);
        if (IOSurfaceGetAllocSize(s->surface) < MAX(l.batch * l.n, (size_t)16384)) { ok = NO; break; }
        for (int j = 0; j < nvals; j++)
            if (vals[j] == v) transfer(&l, s->surface, data[j], 1);
    }
    for (int j = 0; j < nvals; j++) free(data[j]);
    if (!ok && error && !*error) *error = fakeError(@"evaluation could not follow the program or a surface is too small");
    return ok;
}
@end

// A class set that lacks a selector, for the "never crash on a missing selector" check.
@interface Broken_ANEInMemoryModelDescriptor : NSObject
@end
@implementation Broken_ANEInMemoryModelDescriptor
@end
@interface Broken_ANEInMemoryModel : NSObject
@end
@implementation Broken_ANEInMemoryModel
@end
@interface Broken_ANERequest : NSObject
@end
@implementation Broken_ANERequest
@end
@interface Broken_ANEIOSurfaceObject : NSObject
@end
@implementation Broken_ANEIOSurfaceObject
@end
