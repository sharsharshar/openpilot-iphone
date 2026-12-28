import Foundation
import CoreML
import CoreVideo
import Combine
import UIKit

struct Pt {
    var x: Float   // metres forward
    var y: Float   // metres lateral (model convention: positive = right)
}

struct DisplayResult {
    var plan: [Pt] = []
    var laneLines: [[Pt]] = []
    var laneProbs: [Float] = []
    var roadEdges: [[Pt]] = []
    var curvature: Float = 0
    var accel: Float = 0
    var shouldStop: Bool = false
    var leadProb: Float = 0
    var leadX: Float = 0
}

/// Reading fixed-size C arrays (imported into Swift as tuples) as flat Float arrays.
enum CRead {
    static func floats<T>(_ v: inout T, count: Int) -> [Float] {
        return withUnsafeBytes(of: &v) { (raw: UnsafeRawBufferPointer) -> [Float] in
            let p = raw.bindMemory(to: Float.self)
            return Array(p.prefix(count))
        }
    }

    static func floats<T>(copyOf v: T, count: Int) -> [Float] {
        var copy = v
        return floats(&copy, count: count)
    }
}

/// Which runs the model. Core ML stays the default.
enum BackendChoice: String, CaseIterable, Identifiable {
    case coreML = "Core ML"
    case ane = "ANE direct"

    var id: String { rawValue }
}

/// State of the drive, refreshed twice a second while the camera is live.
struct LiveState {
    var speed: SpeedSample?          // last GPS speed, however old
    var mount: MountHint?
    var thermal = ""
    var freeBytes = 0
    var lostByRecorder = 0
    var videoFailing = false
    var recordSeconds = 0.0
    var frameAge: Double?            // s since the camera delivered a frame

    /// The speed the model and the calibrator may use: nil without a good recent fix.
    static func usable(_ s: SpeedSample?) -> Double? {
        guard let v = s, v.age < 3, v.accuracy < 2 else { return nil }
        return v.speed
    }
}

/// Camera frames -> model inputs -> model -> parsed result. Published properties are only
/// written on the main queue; all heavy work happens on `processQueue`.
final class Pipeline: ObservableObject {
    /// m/s, used for the shown numbers when there is no GPS speed (simulator, no fix). Never used to calibrate.
    static let fallbackVEgo: Float = 15.0
    /// Video, model outputs and sensor rows while recording; RAW bursts come on top.
    static let recordingBytesPerSecond = 2_250_000.0
    /// A recording that has moved ends by itself after standing still this long, s.
    static let parkedAfter = 600.0

    @Published var display = DisplayResult()
    @Published var msPerRun: Double = 0
    @Published var fps: Double = 0
    @Published var dropped: Int = 0
    @Published var statusText: String = "idle"
    @Published var sourceName: String = ""
    @Published var computeChoice: ComputeChoice = .all
    @Published var selfTestText: String = ""
    @Published var selfTestRunning: Bool = false
    @Published var aneProbeText: String = ""
    @Published var aneProbeRunning: Bool = false
    @Published var backendChoice: BackendChoice = .coreML
    @Published var aneProgram: String = ANEPrograms.defaultName
    @Published var ladderText: String = ""
    @Published var ladderRunning: Bool = false
    @Published var cameraLive = false
    @Published var recording = false
    @Published var recordNote = ""
    @Published var sensorNote = ""
    @Published var calibration = CalibrationSummary()
    @Published var live = LiveState()
    @Published var autoRecord = UserDefaults.standard.bool(forKey: "autoRecord") {
        didSet {
            UserDefaults.standard.set(autoRecord, forKey: "autoRecord")
            autoArmed = true
        }
    }
    @Published var autoRecordKmh = UserDefaults.standard.object(forKey: "autoRecordKmh") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(autoRecordKmh, forKey: "autoRecordKmh") }
    }

    private let processQueue = DispatchQueue(label: "pipeline.process", qos: .userInitiated)
    private let lock = NSLock()
    private var busy = false
    private var loading = false
    private var droppedCount = 0
    private var recorder: DriveRecorder?     // written on the main queue
    private var lastFrameAt: Double?

    // Touched only on processQueue:
    private var runner: DrivingBackend?
    private var prev = op_result_t()
    private var havePrev = false
    private var liveCount = 0
    private var lastDone: Double = 0
    private var fpsEMA: Double = 0
    private let calibrator = CalibrationStore()
    private var stepsSinceLoad = 0
    private weak var loggedRecorder: DriveRecorder?   // the recording that already has its first calib row
    private var recordedSteps = 0
    private weak var recordingSeen: DriveRecorder?

    // Touched on the main queue:
    private var requestedModel = ""
    private var source: FrameSource?
    private var cameraRef: CameraSource?
    private var launched = false
    private var liveTimer: DispatchSourceTimer?
    private var ticks = 0
    private var fastTicks = 0
    private var autoArmed = true         // off after a stop by hand or a failure
    private var recordStarted = 0.0
    private var lastMoved: Double?       // host time, nil until the recording has seen the car move

    private let sensors = PhoneSensors()     // thread safe where used off the main queue

    init() {
        // Set once, before the sensors run: they are read on sensor queues.
        sensors.onIMU = { [weak self] r in self?.currentRecorder()?.imu(r) }
        sensors.onGPS = { [weak self] r in self?.currentRecorder()?.gps(r) }
        sensors.onStatus = { [weak self] msg in DispatchQueue.main.async { self?.sensorNote = msg } }
        calibration = calibrator.summary()
    }

    // MARK: lifecycle (call on main)

    /// Entry point from the UI. With `-selftest` on the command line, runs only the self-test.
    func launch() {
        if launched { return }
        launched = true
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "-backend"), i + 1 < args.count, args[i + 1] == "ane" {
            backendChoice = .ane
        }
        if let i = args.firstIndex(of: "-program"), i + 1 < args.count {
            aneProgram = args[i + 1]
        }
        if args.contains("-aneladder") {
            // The ladder only: no camera, no live pipeline.
            runLadder(fresh: args.contains("-fresh"), quick: args.contains("-quick"),
                      exitWhenDone: args.contains("-exitwhendone"))
            return
        }
        if args.contains("-aneprobe") {
            // ANE probe only: no camera, no model pipeline.
            runANEProbe()
            return
        }
        if args.contains("-selftest") {
            // CPU only by default: deterministic, and CI VMs may have no usable GPU.
            var units = MLComputeUnits.cpuOnly
            if let i = args.firstIndex(of: "-units"), i + 1 < args.count {
                switch args[i + 1] {
                case "all": units = .all
                case "gpu": units = .cpuAndGPU
                case "ne": units = .cpuAndNeuralEngine
                default: units = .cpuOnly
                }
            }
            runSelfTest(units: units, restart: false, exitWhenDone: args.contains("-exitwhendone"))
        } else {
            start()
        }
    }

    func start() {
        if source != nil { return }
        let s: FrameSource
        #if targetEnvironment(simulator)
        s = FixtureSource()
        sourceName = "fixtures (simulator has no camera)"
        #else
        let cam = CameraSource()
        cameraRef = cam
        s = cam
        sourceName = "back camera"
        #endif
        source = s
        UIApplication.shared.isIdleTimerDisabled = true
        if cameraRef != nil { startDriveSupport() }
        loadModel(choice: computeChoice) { [weak self] ok in
            guard let self = self, ok else { return }
            if self.source !== s { return }   // stopped while the model was loading
            s.start(handler: { [weak self] frame in
                self?.handle(frame)
            }, status: { [weak self] msg in
                DispatchQueue.main.async { self?.statusText = msg }
            })
        }
    }

    func stop() {
        stopRecording(reason: "camera stopped by the app")
        liveTimer?.cancel()
        liveTimer = nil
        if cameraRef != nil { sensors.stop() }
        cameraLive = false
        source?.stop()
        source = nil
        cameraRef = nil
        UIApplication.shared.isIdleTimerDisabled = false
    }

    // MARK: drive (camera only; call on main)

    private func startDriveSupport() {
        cameraLive = true
        sensorNote = ""
        sensors.start()
        let t = DispatchSource.makeTimerSource(queue: .main)
        t.schedule(deadline: .now(), repeating: .milliseconds(500))
        t.setEventHandler { [weak self] in self?.tick() }
        liveTimer = t
        t.resume()
    }

    private func tick() {
        var s = live
        s.speed = sensors.speed()
        s.mount = sensors.mountHint()
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: s.thermal = "normal"
        case .fair: s.thermal = "warm"
        case .serious: s.thermal = "HOT"
        case .critical: s.thermal = "TOO HOT"
        @unknown default: s.thermal = "unknown"
        }
        if ticks % 10 == 0 {
            // A fresh URL each time: resource values are cached on a URL.
            let url = URL(fileURLWithPath: NSHomeDirectory())
            let v = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            s.freeBytes = Int(v?.volumeAvailableCapacityForImportantUsage ?? 0)
        }
        ticks += 1
        lock.lock()
        let last = lastFrameAt
        lock.unlock()
        s.frameAge = last.map { CameraSource.hostNow() - $0 }
        s.lostByRecorder = recorder?.drops.frames ?? s.lostByRecorder
        s.videoFailing = recorder?.videoFailing ?? false
        s.recordSeconds = recorder == nil ? 0 : CameraSource.hostNow() - recordStarted
        live = s

        if recorder != nil {
            let now = CameraSource.hostNow()
            if (LiveState.usable(s.speed) ?? 0) > 1 { lastMoved = now }
            if let m = lastMoved, now - m > Pipeline.parkedAfter { stopRecording(reason: "parked") }
        }

        let fast = (LiveState.usable(s.speed) ?? 0) * 3.6 >= Double(autoRecordKmh)
        fastTicks = fast ? fastTicks + 1 : 0
        // Only with frames arriving: nothing may start while the app is on its way to the background.
        if autoRecord && autoArmed && recorder == nil && fastTicks >= 6 && (s.frameAge ?? 9) < 1 { startRecording() }
    }

    func startRecording() {
        guard recorder == nil, let cam = cameraRef else { return }
        do {
            let rec = try DriveRecorder(backend: modelKey)
            rec.setMeta("v_ego_without_fix", Double(Pipeline.fallbackVEgo))
            rec.onStopped = { [weak self, weak rec, name = rec.folder.lastPathComponent] reason in
                DispatchQueue.main.async { self?.recordingEnded(rec, name: name, reason: reason) }
            }
            cam.onReport { [weak rec] report in rec?.cameraReport(report) }
            rec.enableBursts(camera: cam, speed: { [sensors] in sensors.speed() })
            recordStarted = CameraSource.hostNow()
            lastMoved = nil
            setRecorder(rec)
            recording = true
            recordNote = ""
        } catch {
            autoArmed = false
            recordNote = "cannot record: \(error.localizedDescription)"
        }
    }

    func stopRecordingByHand() {
        autoArmed = false
        stopRecording(reason: "stopped by hand")
    }

    private func stopRecording(reason: String) {
        guard let rec = recorder else { return }
        setRecorder(nil)
        recording = false
        recordNote = "saving..."
        rec.stop(reason: reason)
    }

    /// Also reached when the recorder stopped itself: background or low disk.
    private func recordingEnded(_ rec: DriveRecorder?, name: String, reason: String) {
        if let r = rec, r === recorder {
            setRecorder(nil)
            recording = false
            autoArmed = reason == "app went to the background"
        }
        recordNote = "saved drives/\(name): \(reason)"
    }

    private func setRecorder(_ r: DriveRecorder?) {
        lock.lock()
        recorder = r
        lock.unlock()
    }

    private func currentRecorder() -> DriveRecorder? {
        lock.lock()
        defer { lock.unlock() }
        return recorder
    }

    /// After the phone was remounted.
    func resetCalibration() {
        processQueue.async { [weak self] in
            guard let self = self else { return }
            self.calibrator.reset()
            self.loggedRecorder = nil
            let summary = self.calibrator.summary()
            DispatchQueue.main.async { self.calibration = summary }
        }
    }

    /// Reload the model with new compute units (state restarts from zeros).
    func reload(choice: ComputeChoice) {
        loadModel(choice: choice) { _ in }
    }

    /// Reload after the backend or the ANE program changed. Nothing to do when that model is the one already asked
    /// for (the launch flags set the pickers), and not while the self-test or the ladder has the Neural Engine.
    func reloadBackend() {
        if selfTestRunning || ladderRunning || requestedModel == modelKey { return }
        loadModel(choice: computeChoice) { _ in }
    }

    private var modelKey: String {
        return backendChoice == .ane ? "ane \(aneProgram)" : "coreml"
    }

    private func loadModel(choice: ComputeChoice, completion: @escaping (Bool) -> Void) {
        lock.lock()
        loading = true
        lock.unlock()
        let backend = backendChoice
        let program = aneProgram
        requestedModel = modelKey
        let label = backend == .ane ? "ANE direct, \(program)" : choice.rawValue
        statusText = "loading model (\(label))..."
        processQueue.async { [weak self] in
            guard let self = self else { return }
            var ok = false
            var msg = ""
            do {
                self.runner = nil   // free the old model first
                let r: DrivingBackend = backend == .ane
                    ? try ANEBackend(program: program)
                    : try ModelRunner(computeUnits: choice.units)
                self.runner = r
                self.prev = op_result_t()
                self.havePrev = false
                self.lastDone = 0
                self.fpsEMA = 0
                self.stepsSinceLoad = 0
                ok = true
                msg = "running"
            } catch {
                self.runner = nil
                msg = "model load failed: \(error)"
            }
            self.lock.lock()
            self.loading = false
            self.lock.unlock()
            DispatchQueue.main.async {
                self.statusText = msg
                completion(ok)
            }
        }
    }

    // MARK: self-test

    func runSelfTest(units: MLComputeUnits? = nil, restart: Bool = true, exitWhenDone: Bool = false) {
        if selfTestRunning || ladderRunning { return }
        selfTestRunning = true
        selfTestText = "running..."
        let wasRunning = (source != nil)
        stop()
        let u = units ?? computeChoice.units
        let program = aneProgram
        let ane = backendChoice == .ane
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = ane
                ? SelfTest.run(units: u, backendName: "ane_\(program)", makeBackend: { try ANEBackend(program: program) })
                : SelfTest.run(units: u)
            if exitWhenDone { exit(result.passed ? 0 : 1) }   // development runs from a script only
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.selfTestText = result.text
                self.selfTestRunning = false
                if restart && wasRunning { self.start() }
            }
        }
    }

    func runANEProbe() {
        if aneProbeRunning { return }
        aneProbeRunning = true
        aneProbeText = "running..."
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let text = ANEProbeRunner.run()
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.aneProbeText = text
                self.aneProbeRunning = false
            }
        }
    }

    // MARK: ANE ladder

    /// The unattended measurement run (ANELadder). It takes many minutes; the screen is kept on meanwhile.
    func runLadder(fresh: Bool = false, quick: Bool = false, exitWhenDone: Bool = false) {
        if ladderRunning || selfTestRunning || aneProbeRunning { return }
        ladderRunning = true
        ladderText = "running..."
        stop()
        UIApplication.shared.isIdleTimerDisabled = true
        processQueue.async { [weak self] in
            guard let self = self else { return }
            self.runner = nil
            let ladder = ANELadder(fresh: fresh, quick: quick) { [weak self] msg in
                DispatchQueue.main.async { self?.ladderText = msg }
            }
            let text = ladder.run()
            print(text)
            print("ANELADDER DONE")
            fflush(stdout)
            if exitWhenDone { exit(0) }   // development runs from a script only
            DispatchQueue.main.async {
                UIApplication.shared.isIdleTimerDisabled = false
                self.ladderText = text
                self.ladderRunning = false
                self.statusText = "ladder finished; the live view stays stopped"
            }
        }
    }

    // MARK: frame handling

    /// Called on the source's queue. Every camera frame is recorded; the model drops the frame if one is already being
    /// processed (never queues).
    private func handle(_ frame: Frame) {
        let rec = currentRecorder()
        let number: Int
        if case .camera(let cf) = frame, let r = rec { number = r.record(cf) ?? -1 } else { number = -1 }
        lock.lock()
        if case .camera(let cf) = frame { lastFrameAt = cf.t }
        if busy || loading {
            droppedCount += 1
            lock.unlock()
            return
        }
        busy = true
        lock.unlock()
        processQueue.async { [weak self] in
            guard let self = self else { return }
            self.process(frame, recorder: rec, number: number)
            self.lock.lock()
            self.busy = false
            self.lock.unlock()
        }
    }

    private func process(_ frame: Frame, recorder rec: DriveRecorder?, number: Int) {
        guard let runner = runner else { return }
        let input: [Float]
        var warpMs: Double? = nil      // only measured for camera frames
        var camera: (t: Double, rpy: [Float])?
        var speed: Double?             // GPS, camera frames only
        switch frame {
        case .modelInput(let f):
            input = f
        case .camera(let cf):
            let rpy = calibrator.rpy()
            let w0 = Mono.now()
            guard let f = warp(cf, rpy: rpy) else { return }
            warpMs = Mono.ms(since: w0)
            input = f
            camera = (cf.t, rpy)
            speed = LiveState.usable(sensors.speed())
        }
        let vEgo = speed.map { Float($0) } ?? Pipeline.fallbackVEgo

        do {
            let r = try runner.step(desireIndex: nil) { history in
                input.withUnsafeBufferPointer { history.push(floats: $0.baseAddress!) }
            }
            let tDone = CameraSource.hostNow()
            let p0 = Mono.now()
            var out = op_result_t()
            r.outputs.withUnsafeBufferPointer { bp in
                if havePrev {
                    op_parse_outputs(bp.baseAddress, vEgo,
                                     ModelRunner.latActionT, ModelRunner.longActionT,
                                     &prev, &out)
                } else {
                    op_parse_outputs(bp.baseAddress, vEgo,
                                     ModelRunner.latActionT, ModelRunner.longActionT,
                                     nil, &out)
                }
            }
            prev = out
            havePrev = true
            let parseMs = Mono.ms(since: p0)
            let disp = Pipeline.makeDisplay(&out)

            var summary: CalibrationSummary?
            if let c = camera {
                stepsSinceLoad += 1
                var used = false
                // The first steps have an empty image history.
                if stepsSinceLoad > Dims.histLen {
                    used = calibrator.update(vEgo: speed ?? -1, outputs: r.outputs, warp: c.rpy)
                }
                let s = calibrator.summary()
                summary = s
                if let rec = rec {
                    if recordingSeen !== rec {
                        recordingSeen = rec
                        recordedSteps = 0
                    }
                    let first = loggedRecorder !== rec
                    loggedRecorder = rec
                    if first || used {
                        rec.calib(t: c.t, status: s.status, validBlocks: s.validBlocks, roll: Float(s.roll),
                                  pitch: Float(s.pitch), yaw: Float(s.yaw), spreadPitch: Float(s.spreadPitch),
                                  spreadYaw: Float(s.spreadYaw), height: Float(s.height))
                    }
                    rec.model(step: recordedSteps, frame: number, tDone: tDone, ms: r.ms, roll: c.rpy[0], pitch: c.rpy[1],
                              yaw: c.rpy[2], vEgo: vEgo, curvature: out.desired_curvature, accel: out.desired_accel,
                              outputs: r.outputs)
                    recordedSteps += 1
                }
            }
            liveCount += 1
            if liveCount % 20 == 0 {
                var line = String(format: "LIVE frames %ld ms %.1f curvature %.6f accel %.4f lead_prob %.3f build_ms %.2f predict_ms %.2f carry_ms %.2f parse_ms %.2f",
                                  liveCount, r.ms, Double(out.desired_curvature), Double(out.desired_accel), Double(out.lead_prob),
                                  r.buildMs, r.ms, r.carryMs, parseMs)
                if let w = warpMs { line += String(format: " warp_ms %.2f", w) }
                NSLog("%@", line)
            }

            let now = ProcessInfo.processInfo.systemUptime
            if lastDone > 0 {
                let dt = now - lastDone
                if dt > 0 {
                    let inst = 1.0 / dt
                    fpsEMA = (fpsEMA == 0) ? inst : (0.9 * fpsEMA + 0.1 * inst)
                }
            }
            lastDone = now
            let fpsNow = fpsEMA
            let ms = r.ms
            lock.lock()
            let dropNow = droppedCount
            lock.unlock()

            DispatchQueue.main.async {
                self.display = disp
                self.msPerRun = ms
                self.fps = fpsNow
                self.dropped = dropNow
                if let s = summary { self.calibration = s }
            }
        } catch {
            let msg = "step failed: \(error)"
            DispatchQueue.main.async { self.statusText = msg }
        }
    }

    /// NV12 camera frame -> 2 x OP_IMG_LEN floats (the same frame feeds both the narrow and wide input), with the
    /// frame's own intrinsics and the calibrated roll, pitch, yaw.
    private func warp(_ cf: CameraFrame, rpy: [Float]) -> [Float]? {
        let pb = cf.pixelBuffer
        if CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange { return nil }
        if CVPixelBufferGetPlaneCount(pb) != 2 { return nil }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)

        let i = cf.intrinsics
        let k: [Float] = [i.fx, 0, i.cx,
                          0, i.fy, i.cy,
                          0, 0, 1]
        var mNarrow = [Float](repeating: 0, count: 9)
        var mWide = [Float](repeating: 0, count: 9)
        op_warp_matrix(k, rpy, 0, &mNarrow)
        op_warp_matrix(k, rpy, 1, &mWide)

        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return nil }
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        let yPtr = UnsafePointer<UInt8>(yBase.assumingMemoryBound(to: UInt8.self))
        let uvPtr = UnsafePointer<UInt8>(uvBase.assumingMemoryBound(to: UInt8.self))

        var input = [Float](repeating: 0, count: Dims.inputLen)
        input.withUnsafeMutableBufferPointer { bp in
            let base = bp.baseAddress!
            op_frame_to_model_input(yPtr, Int32(yStride), uvPtr, Int32(uvStride),
                                    Int32(w), Int32(h), mNarrow, base)
            op_frame_to_model_input(yPtr, Int32(yStride), uvPtr, Int32(uvStride),
                                    Int32(w), Int32(h), mWide, base + Dims.imgLen)
        }
        return input
    }

    // MARK: C struct -> Swift

    static func makeDisplay(_ r: inout op_result_t) -> DisplayResult {
        let n = Dims.idxN
        let xs = CRead.floats(copyOf: OP_X_IDXS, count: n)
        let pos = CRead.floats(&r.plan_pos, count: n * 3)
        let lanes = CRead.floats(&r.lane_lines, count: 4 * n * 2)
        let laneProbs = CRead.floats(&r.lane_line_probs, count: 4)
        let edges = CRead.floats(&r.road_edges, count: 2 * n * 2)

        var d = DisplayResult()
        var plan: [Pt] = []
        for i in 0..<n {
            // plan_pos is [x, y, z]; y is positive to the right like the lane lines.
            plan.append(Pt(x: pos[i * 3], y: pos[i * 3 + 1]))
        }
        d.plan = plan

        var lines: [[Pt]] = []
        for l in 0..<4 {
            var pts: [Pt] = []
            for i in 0..<n {
                pts.append(Pt(x: xs[i], y: lanes[(l * n + i) * 2]))
            }
            lines.append(pts)
        }
        d.laneLines = lines
        d.laneProbs = laneProbs

        var eds: [[Pt]] = []
        for e in 0..<2 {
            var pts: [Pt] = []
            for i in 0..<n {
                pts.append(Pt(x: xs[i], y: edges[(e * n + i) * 2]))
            }
            eds.append(pts)
        }
        d.roadEdges = eds

        d.curvature = r.desired_curvature
        d.accel = r.desired_accel
        d.shouldStop = (r.should_stop != 0)
        d.leadProb = r.lead_prob
        d.leadX = r.lead_x
        return d
    }
}
