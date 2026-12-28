// Linux (or macOS) command-line run of CarLink.swift against tools/opl_fakebridge. Arguments: KEYFILE PORT.
import Foundation

var failures = 0
func check(_ ok: Bool, _ what: String) {
    print((ok ? "ok   " : "FAIL ") + what)
    if !ok { failures += 1 }
}
func wait(_ s: TimeInterval) { RunLoop.main.run(until: Date(timeIntervalSinceNow: s)) }

let args = CommandLine.arguments
let key = CarLinkKey.parse([UInt8](try! Data(contentsOf: URL(fileURLWithPath: args[1]))))!
var config = CarLinkConfig(host: "127.0.0.1")
config.port = UInt16(args[2])!
let link = CarLink()
var healths: [opl_health_t] = []
link.onHealth = { healths.append($0) }

/// A stand-in pipeline: one confirm and one command every 50 ms.
func pipeline(_ seconds: TimeInterval) {
    let end = Date(timeIntervalSinceNow: seconds)
    var frame: UInt32 = 0
    while Date() < end {
        frame += 1
        link.confirmAlive(engaged: false)
        link.sendModelCommand(frameID: frame, curvature: frame == 3 ? .nan : 0.001, accel: 0, vEgo: 15, shouldStop: false,
                              valid: true, capturedAtMicros: CarLink.nowMicros() - 40_000)
        wait(0.05)
    }
}

check(CarLink.interfaces().contains("lo"), "interface list has lo: \(CarLink.interfaces())")
link.start(config, key: key)
wait(0.5)
check(link.status.state == .connected, "connected")
check(link.status.bridgeLocked, "bridge reports locked")
check(!link.status.heartbeatActive, "no heartbeat before the pipeline confirms")
check(healths.last?.link_heartbeats == 0, "bridge counted no heartbeat")

pipeline(2)
check(link.status.heartbeatActive, "heartbeat active with a live pipeline")
let running = healths.last!
check(running.link_heartbeats >= 30, "bridge counted \(running.link_heartbeats) heartbeats in about 2 s")
check(running.link_model_cmds >= 30, "bridge counted \(running.link_model_cmds) model commands")

wait(0.5)  // the pipeline stops; the link queue keeps running
let held = healths.last!.link_heartbeats
wait(0.6)
check(!link.status.heartbeatActive, "heartbeat inactive after the pipeline hangs")
check(healths.last!.link_heartbeats == held, "no more heartbeats after the hang")
check(link.status.state == .connected, "still connected")

let s = link.status
check(s.pongs > 10 && s.rttMaxMs < 100, String(format: "rtt median %.3f p99 %.3f max %.3f ms, %u pongs",
                                               s.rttMedianMs, s.rttP99Ms, s.rttMaxMs, s.pongs))
print("waiting for the bridge to exit")
wait(3)
check(link.status.state == .connecting && link.health == nil, "link loss noticed, stale health cleared")
link.stop()
wait(0.2)
check(link.status.state == .stopped, "stopped")

var wrong = key
wrong[0] ^= 1
link.start(config, key: wrong)
wait(0.5)
check(link.status.state == .connecting, "wrong key never connects")
link.stop()
wait(0.2)

// a second stand-in that speaks protocol version 1
config.port += 1
link.start(config, key: key)
wait(2.5)
check(link.status.state == .versionMismatch, "old bridge is reported: \(link.status.state.rawValue)")
check(link.status.socketError == "bridge firmware and app do not match" && link.health == nil, "with its text and no health")
link.stop()
wait(0.2)
exit(failures == 0 ? 0 : 1)
