import SwiftUI

struct ContentView: View {
    @StateObject private var pipeline = Pipeline()

    var body: some View {
        GeometryReader { geo in
            let wide = geo.size.width > geo.size.height
            // AnyLayout keeps the views (and the car link) alive across a rotation.
            let layout = wide ? AnyLayout(HStackLayout(spacing: 0)) : AnyLayout(VStackLayout(spacing: 0))
            layout {
                PlotView(result: pipeline.display)
                    .frame(width: wide ? geo.size.width * 0.42 : nil, height: wide ? nil : 300)
                    .background(Color.black)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .padding(8)
                controls
            }
        }
        .onAppear {
            pipeline.launch()
        }
    }

    private var controls: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if pipeline.cameraLive {
                    DriveSection(pipeline: pipeline)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text(String(format: "%.1f ms per run", pipeline.msPerRun))
                    Text(String(format: "%.1f frames per second (dropped %ld)", pipeline.fps, pipeline.dropped))
                    Text(String(format: "desired curvature %.5f 1/m", pipeline.display.curvature))
                    Text(String(format: "desired accel %.2f m/s^2", pipeline.display.accel)
                         + (pipeline.display.shouldStop ? " (stop)" : ""))
                    Text(String(format: "lead probability %.2f (x %.1f m)", pipeline.display.leadProb, pipeline.display.leadX))
                    Text("source: \(pipeline.sourceName)")
                    Text("status: \(pipeline.statusText)")
                }
                .font(.system(.footnote, design: .monospaced))

                HStack {
                    Text("Compute units")
                    Picker("Compute units", selection: $pipeline.computeChoice) {
                        ForEach(ComputeChoice.allCases) { c in
                            Text(c.rawValue).tag(c)
                        }
                    }
                    .pickerStyle(.menu)
                }
                .disabled(pipeline.recording)
                .onChange(of: pipeline.computeChoice) { _, newValue in
                    pipeline.reload(choice: newValue)
                }

                HStack {
                    Text("Backend")
                    Picker("Backend", selection: $pipeline.backendChoice) {
                        ForEach(BackendChoice.allCases) { b in
                            Text(b.rawValue).tag(b)
                        }
                    }
                    .pickerStyle(.menu)
                    if pipeline.backendChoice == .ane {
                        Picker("Program", selection: $pipeline.aneProgram) {
                            ForEach(ANEPrograms.names, id: \.self) { n in
                                Text(n).tag(n)
                            }
                        }
                        .pickerStyle(.menu)
                    }
                }
                .disabled(pipeline.ladderRunning || pipeline.recording)
                .onChange(of: pipeline.backendChoice) { _, _ in pipeline.reloadBackend() }
                .onChange(of: pipeline.aneProgram) { _, _ in
                    if pipeline.backendChoice == .ane { pipeline.reloadBackend() }
                }

                Button("Run ANE ladder") {
                    pipeline.runLadder()
                }
                .buttonStyle(.borderedProminent)
                .disabled(pipeline.ladderRunning || pipeline.selfTestRunning || pipeline.aneProbeRunning || pipeline.recording)

                if !pipeline.ladderText.isEmpty {
                    if !pipeline.ladderRunning {
                        ShareLink("Share the ladder report",
                                  item: URL.documentsDirectory.appendingPathComponent("ane_ladder.txt"))
                    }
                    // The summary table is at the top; the whole report is long.
                    Text(String(pipeline.ladderText.prefix(4000)))
                        .font(.system(size: 10, design: .monospaced))
                        .textSelection(.enabled)
                }

                Button("Run self-test") {
                    pipeline.runSelfTest()
                }
                .buttonStyle(.borderedProminent)
                .disabled(pipeline.selfTestRunning || pipeline.ladderRunning || pipeline.recording)

                if !pipeline.selfTestText.isEmpty {
                    Text(pipeline.selfTestText)
                        .font(.system(size: 10, design: .monospaced))
                        .textSelection(.enabled)
                }

                Button("Run ANE probe") {
                    pipeline.runANEProbe()
                }
                .buttonStyle(.bordered)
                .disabled(pipeline.aneProbeRunning || pipeline.ladderRunning || pipeline.recording)

                if !pipeline.aneProbeText.isEmpty {
                    Text(pipeline.aneProbeText)
                        .font(.system(size: 10, design: .monospaced))
                        .textSelection(.enabled)
                }

                Divider()
                CarLinkSection()
            }
            .padding(16)
        }
    }
}

/// What matters in the mount, large: record, calibration, speed, mount, phone health.
struct DriveSection: View {
    @ObservedObject var pipeline: Pipeline

    var body: some View {
        let s = pipeline.live
        VStack(alignment: .leading, spacing: 8) {
            Button(pipeline.recording ? "Stop recording" : "Record drive") {
                if pipeline.recording { pipeline.stopRecordingByHand() } else { pipeline.startRecording() }
            }
            .buttonStyle(.borderedProminent)
            .tint(pipeline.recording ? Color.red : Color.blue)
            .controlSize(.large)

            if pipeline.recording {
                Text("RECORDING \(DriveSection.clock(s.recordSeconds))").font(.title2.bold()).foregroundStyle(.red)
            } else if !pipeline.recordNote.isEmpty {
                Text(pipeline.recordNote)
            }
            if (s.frameAge ?? 0) > 2 {
                Text("No camera frames").font(.title3.bold()).foregroundStyle(.red)
            }

            Text(pipeline.calibration.text).font(.title3.bold())
                .foregroundStyle(pipeline.calibration.status == 1 ? Color.green : Color.orange)
            if pipeline.calibration.status != 1, let why = DriveSection.paused(s.speed) {
                Text(why)
            }
            Text(DriveSection.speedText(s.speed)).font(.title3)
            if let m = s.mount { Text(DriveSection.mountText(m)).font(.title3) }
            Text("phone: \(s.thermal), \(DriveSection.disk(s.freeBytes))")
            Text("frames skipped by the model \(pipeline.dropped), lost by the recorder \(s.lostByRecorder)")
            if s.videoFailing { Text("VIDEO IS NOT BEING WRITTEN (the rest is)").foregroundStyle(.red) }
            if !pipeline.sensorNote.isEmpty { Text(pipeline.sensorNote).foregroundStyle(.red) }

            Toggle("Record by itself above \(pipeline.autoRecordKmh) km/h", isOn: $pipeline.autoRecord)
            if pipeline.autoRecord {
                Stepper("Start speed", value: $pipeline.autoRecordKmh, in: 10...80, step: 5)
            }
            Button("Reset calibration (after moving the phone)") { pipeline.resetCalibration() }
                .buttonStyle(.bordered)
            Divider()
        }
    }

    static func clock(_ seconds: Double) -> String {
        let s = Int(max(0, seconds))
        return String(format: "%ld:%02ld:%02ld", s / 3600, s / 60 % 60, s % 60)
    }

    static func paused(_ speed: SpeedSample?) -> String? {
        guard let v = LiveState.usable(speed) else { return "Paused: no GPS speed" }
        return v > 15 * 0.44704 ? nil : "Paused: drive straight, faster than 25 km/h"
    }

    static func speedText(_ speed: SpeedSample?) -> String {
        if let v = LiveState.usable(speed) { return String(format: "GPS speed %.0f km/h", v * 3.6) }
        return String(format: "No GPS speed. Model numbers assume %.0f km/h", Double(Pipeline.fallbackVEgo) * 3.6)
    }

    static func mountText(_ m: MountHint) -> String {
        switch m.way {
        case .flat: return "Mount: phone is lying flat"
        case .portrait: return "Mount: turn to landscape, USB port to the driver's right"
        case .upsideDown: return "Mount: upside down, USB port must be on the driver's right"
        case .right:
            let level = m.tiltDownDegrees >= -2 && m.tiltDownDegrees <= 1 && abs(m.rollDegrees) <= 1
            return String(format: "Mount: points %.1f° down, roll %.1f°", m.tiltDownDegrees, m.rollDegrees)
                + (level ? " (good)" : " (aim for -2 to 1 down, roll within 1)")
        }
    }

    static func disk(_ free: Int) -> String {
        if free <= 0 { return "free space unknown" }
        let seconds = Double(max(0, free - DriveRecorder.keepFreeBytes)) / Pipeline.recordingBytesPerSecond
        return String(format: "%.0f GB free: about %.1f h of driving fits", Double(free) / 1e9, seconds / 3600)
    }
}

/// State of the link to the car bridge (CarLink). Connecting only: the live pipeline sends nothing over it yet, so
/// no heartbeats go out and the bridge stays without controls.
struct CarLinkSection: View {
    @StateObject private var link = CarLink()
    @AppStorage("carLinkHost") private var host = ""
    @State private var message = ""

    var body: some View {
        let s = link.status
        VStack(alignment: .leading, spacing: 4) {
            Text("Car link: \(s.state.rawValue)")
            TextField("bridge address, e.g. 192.168.1.20", text: $host)
                .textFieldStyle(.roundedBorder)
                .keyboardType(.numbersAndPunctuation)
                .autocorrectionDisabled()
                .textInputAutocapitalization(.never)
            HStack {
                Button("Connect") {
                    if let key = CarLinkKey.load() {
                        message = ""
                        link.start(CarLinkConfig(host: host), key: key)
                    } else {
                        message = "no key: put \(CarLinkKey.fileName) in this app's Documents folder"
                    }
                }
                .disabled(host.isEmpty)
                Button("Disconnect") { link.stop() }
                    .disabled(s.state == .stopped)
            }
            .buttonStyle(.bordered)
            if !message.isEmpty { Text(message) }
            if let e = s.socketError { Text(e).foregroundStyle(.red) }
            if s.state == .connected {
                Text("bridge \(s.bridgeLocked ? "locked (no car modes)" : "NOT locked"), \(s.canBusCount) CAN bus(es)")
                Text(String(format: "round trip median %.1f ms, p99 %.1f ms, max %.1f ms", s.rttMedianMs, s.rttP99Ms, s.rttMaxMs))
                Text("heartbeat: \(s.heartbeatActive ? "sending" : "off")")
            }
            if let h = link.health {
                Text("controls \(h.controls_allowed ? "ALLOWED" : "not allowed"), safety mode \(h.mode), e-stop \(h.estop ? "pressed" : "released")")
            }
        }
        .font(.system(.footnote, design: .monospaced))
    }
}

struct PlotView: View {
    let result: DisplayResult

    private let rangeMeters: CGFloat = 100

    var body: some View {
        Canvas { ctx, size in
            let scale = size.height / rangeMeters
            // Model frame: x forward, y positive to the right. Screen: forward is up.
            func point(_ p: Pt) -> CGPoint {
                return CGPoint(x: size.width / 2 + CGFloat(p.y) * scale,
                               y: size.height - CGFloat(p.x) * scale)
            }
            func makePath(_ pts: [Pt]) -> Path {
                var acc = Path()
                var first = true
                for p in pts {
                    if p.x < 0 || p.x > Float(rangeMeters) { continue }
                    let cp = point(p)
                    if first {
                        acc.move(to: cp)
                        first = false
                    } else {
                        acc.addLine(to: cp)
                    }
                }
                return acc
            }

            // distance rings every 20 m
            for d in stride(from: 20, through: 100, by: 20) {
                let y = size.height - CGFloat(d) * scale
                var ring = Path()
                ring.move(to: CGPoint(x: 0, y: y))
                ring.addLine(to: CGPoint(x: size.width, y: y))
                ctx.stroke(ring, with: .color(Color.gray.opacity(0.25)), lineWidth: 0.5)
            }

            for edge in result.roadEdges {
                ctx.stroke(makePath(edge), with: .color(Color.red.opacity(0.8)), lineWidth: 2)
            }
            for (i, line) in result.laneLines.enumerated() {
                let prob = i < result.laneProbs.count ? Double(result.laneProbs[i]) : 0
                let o = min(max(prob, 0.05), 1.0)
                ctx.stroke(makePath(line), with: .color(Color.white.opacity(o)), lineWidth: 2)
            }
            ctx.stroke(makePath(result.plan), with: .color(Color.green), lineWidth: 3)

            // ego marker
            var ego = Path()
            ego.move(to: CGPoint(x: size.width / 2, y: size.height - 12))
            ego.addLine(to: CGPoint(x: size.width / 2 - 6, y: size.height))
            ego.addLine(to: CGPoint(x: size.width / 2 + 6, y: size.height))
            ego.closeSubpath()
            ctx.fill(ego, with: .color(Color.blue))
        }
    }
}
