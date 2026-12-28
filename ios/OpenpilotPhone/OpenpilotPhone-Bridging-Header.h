#include "opcore.h"
#include "opcalib.h"
#include "anecore.h"
#include "ANEDirect.h"
#include "ANEChain.h"
// Car link (link/), used by CarLink.swift.
#include "opl_proto.h"
#include "opl_client.h"
#include <ifaddrs.h>
#include <net/if.h>

#import <Foundation/Foundation.h>

// ANE probe experiment, implemented in ../experiments/ane_probe/ane_probe.m.
NS_ASSUME_NONNULL_BEGIN
NSString *ANEProbeRun(NSString *mlmodelcPath, NSString *label, void (^ _Nullable logLine)(NSString *line));
NSString *ANEProbeEnvironment(void (^ _Nullable logLine)(NSString *line));
NS_ASSUME_NONNULL_END
