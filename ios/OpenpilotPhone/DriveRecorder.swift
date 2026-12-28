import Foundation
import AVFoundation
import CoreMedia
import UIKit

// Writes one drive in the format of docs/DRIVE_RECORDING.md.

/// Which segment a frame goes to and its place there. Segments are cut by capture time.
struct SegmentBook {
    let length: Double
    private(set) var segment = -1
    private(set) var count = 0
    private(set) var start = 0.0
    private(set) var isOpen = false

    init(length: Double = 60) { self.length = length }

    func needsNew(_ t: Double) -> Bool { return !isOpen || t - start >= length - 0.001 }
    /// True near the end of a segment: time to prepare the next writer.
    func nearEnd(_ t: Double) -> Bool { return isOpen && t - start >= length - 5 }

    mutating func open(_ t: Double) {
        segment += 1
        count = 0
        start = t
        isOpen = true
    }
    mutating func close() { isOpen = false }
    /// Index in the segment of a frame that was written.
    mutating func appended() -> Int {
        count += 1
        return count - 1
    }
}

/// When a RAW burst starts by itself: the driver must not touch the phone.
struct BurstPlan {
    var seconds = 5.0
    var maxPerDrive = 3
    var minSpeed = 12.0            // m/s
    var firstAfter = 120.0         // s after the start of the drive
    var gap = 420.0                // s from the end of one burst to the next
    var bytesPerSecond = 650_000_000   // 24 photos of 26 MB

    var expectedBytes: Int { return Int(seconds * Double(bytesPerSecond)) }

    /// Why no burst now, or nil to start one.
    func reasonToWait(elapsed: Double, sinceLast: Double?, done: Int, speed: SpeedSample?,
                      freeBytes: Int, keepFree: Int) -> String? {
        if done >= maxPerDrive { return "all bursts of this drive taken" }
        if elapsed < firstAfter { return "too early in the drive" }
        if let s = sinceLast, s < gap { return "too soon after the last burst" }
        guard let v = speed, v.age < 3, v.accuracy < 2 else { return "no recent speed" }
        if v.speed < minSpeed { return "too slow" }
        if freeBytes - expectedBytes < keepFree { return "not enough free disk" }
        return nil
    }
}

/// `frame` of the recorded frame closest in time, -1 if none.
func nearestFrame(_ t: Double, _ frames: [(frame: Int, t: Double)]) -> Int {
    return frames.min { abs($0.t - t) < abs($1.t - t) }?.frame ?? -1
}

enum DriveFormat {
    static let framesHeader = "frame,t,segment,index_in_segment,exposure_s,iso,lens_position,fx,fy,cx,cy,dropped_before"
    static let modelHeader = "step,frame,t_done,ms,roll,pitch,yaw,v_ego,desired_curvature,desired_accel"
    static let calibHeader = "t,status,valid_blocks,roll,pitch,yaw,spread_pitch,spread_yaw,height"
    static let imuHeader = "t,gx,gy,gz,ax,ay,az"
    static let gpsHeader = "t,lat,lon,alt,speed,speed_acc,course,course_acc,h_acc,v_acc"
    static let rawHeader = "n,frame,t,exposure_s,iso,file"

    static func frame(_ n: Int, t: Double, segment: Int, index: Int, exposure: Double, iso: Float, lens: Float,
                      fx: Float, fy: Float, cx: Float, cy: Float, dropped: Int) -> String {
        return String(format: "%ld,%.6f,%ld,%ld,%.6f,%.1f,%.4f,%.2f,%.2f,%.2f,%.2f,%ld", n, t, segment, index,
                      exposure, Double(iso), Double(lens), Double(fx), Double(fy), Double(cx), Double(cy), dropped)
    }
    static func model(step: Int, frame: Int, tDone: Double, ms: Double, roll: Float, pitch: Float, yaw: Float,
                      vEgo: Float, curvature: Float, accel: Float) -> String {
        return String(format: "%ld,%ld,%.6f,%.3f,%.6f,%.6f,%.6f,%.3f,%.7f,%.4f", step, frame, tDone, ms,
                      Double(roll), Double(pitch), Double(yaw), Double(vEgo), Double(curvature), Double(accel))
    }
    static func calib(t: Double, status: Int, validBlocks: Int, roll: Float, pitch: Float, yaw: Float,
                      spreadPitch: Float, spreadYaw: Float, height: Float) -> String {
        return String(format: "%.6f,%ld,%ld,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f", t, status, validBlocks, Double(roll),
                      Double(pitch), Double(yaw), Double(spreadPitch), Double(spreadYaw), Double(height))
    }
    static func imu(_ r: ImuRow) -> String {
        return String(format: "%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f", r.t, r.gx, r.gy, r.gz, r.ax, r.ay, r.az)
    }
    static func gps(_ r: GpsRow) -> String {
        return String(format: "%.6f,%.7f,%.7f,%.2f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f", r.t, r.lat, r.lon, r.alt,
                      r.speed, r.speedAccuracy, r.course, r.courseAccuracy, r.horizontalAccuracy, r.verticalAccuracy)
    }
    static func raw(n: Int, frame: Int, t: Double, exposure: Double, iso: Float, file: String) -> String {
        return String(format: "%ld,%ld,%.6f,%.6f,%.1f,", n, frame, t, exposure, Double(iso)) + file
    }
}

/// An append-only file buffered in memory until `flush`. Not thread safe: use on one queue.
final class AppendFile {
    private var handle: FileHandle?
    private var buffer = Data()
    private(set) var failures = 0

    init(url: URL, header: String? = nil) throws {
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        handle = try FileHandle(forWritingTo: url)
        if let h = header { line(h); flush() }
    }

    func line(_ s: String) {
        buffer.append(contentsOf: s.utf8)
        buffer.append(10)
        if buffer.count > 65536 { flush() }
    }

    func bytes(_ d: Data) {
        buffer.append(d)
        if buffer.count > 65536 { flush() }
    }

    /// Hands the bytes to the kernel, which keeps them if the app is killed.
    func flush() {
        guard let h = handle, !buffer.isEmpty else { return }
        do { try h.write(contentsOf: buffer) } catch { failures += 1 }
        buffer.removeAll(keepingCapacity: true)
    }

    func close() {
        flush()
        try? handle?.close()
        handle = nil
    }
}

/// Counts the work waiting on a queue so that a producer drops instead of blocking or growing without limit.
final class Backlog {
    private let lock = NSLock()
    private let limit: Int
    private var pending = 0
    private var droppedCount = 0

    init(limit: Int) { self.limit = limit }

    var dropped: Int {
        lock.lock(); defer { lock.unlock() }
        return droppedCount
    }

    func submit(on queue: DispatchQueue, _ work: @escaping () -> Void) {
        lock.lock()
        if pending >= limit {
            droppedCount += 1
            lock.unlock()
            return
        }
        pending += 1
        lock.unlock()
        queue.async {
            work()
            self.lock.lock()
            self.pending -= 1
            self.lock.unlock()
        }
    }
}

private final class Segment {
    let writer: AVAssetWriter
    let input: AVAssetWriterInput
    let url: URL
    var started = false

    init(url: URL, width: Int, height: Int, hint: CMFormatDescription?) throws {
        self.url = url
        writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        // Without fragments a movie that was not closed cannot be opened at all.
        writer.movieFragmentInterval = CMTime(value: 2, timescale: 1)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 16_000_000,
                                              AVVideoExpectedSourceFrameRateKey: 20,
                                              AVVideoMaxKeyFrameIntervalKey: 20,
                                              AVVideoAllowFrameReorderingKey: false]
        ]
        guard writer.canApply(outputSettings: settings, forMediaType: .video) else { throw CocoaError(.featureUnsupported) }
        input = AVAssetWriterInput(mediaType: .video, outputSettings: settings, sourceFormatHint: hint)
        input.expectsMediaDataInRealTime = true
        guard writer.canAdd(input) else { throw CocoaError(.featureUnsupported) }
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
    }

    func discard() {
        writer.cancelWriting()
        try? FileManager.default.removeItem(at: url)
    }
}

/// All entry points may be called from any thread and return at once.
final class DriveRecorder {
    static let keepFreeBytes = 3_000_000_000

    let folder: URL
    /// Called once, on a background queue, when the recording is closed.
    var onStopped: ((String) -> Void)?

    private let videoQueue = DispatchQueue(label: "drive.video", qos: .userInitiated)
    private let csvQueue = DispatchQueue(label: "drive.csv", qos: .utility)
    private let rawQueue = DispatchQueue(label: "drive.raw", qos: .utility)
    private let monitorQueue = DispatchQueue(label: "drive.monitor", qos: .utility)
    private let csvBacklog = Backlog(limit: 2000)
    private let startHost: Double

    // Under lock:
    private let lock = NSLock()
    private var stopped = false
    private var nextFrame = 0
    private var framesPending = 0
    private var droppedSinceLast = 0
    private var droppedTotal = 0
    private var cameraDroppedTotal = 0
    private var cameraIntrinsicsTotal = 0   // frames whose fx.. came from the camera, not the field of view
    private var videoErrors = 0
    private var videoDown = false           // no segment can be written at the moment

    // videoQueue:
    private var book = SegmentBook()
    private var current: Segment?
    private var prepared: Segment?
    private var writerFailures = 0        // in a row
    private var retryAt = -Double.infinity
    private var prepareAt = -Double.infinity
    private var videoClosed = false
    private let finishing = DispatchGroup()   // video writers still closing
    private let closed = DispatchGroup()      // entered by the first stop()

    // csvQueue:
    private var meta: [String: Any]
    private var files: [String: AppendFile] = [:]
    private var rawFiles: [Int: AppendFile] = [:]
    private var recent: [(frame: Int, t: Double)] = []
    private var bursts: [[String: Any]] = []

    // monitorQueue:
    private var timer: DispatchSourceTimer?
    private var ticks = 0
    private var plan = BurstPlan()
    private weak var camera: CameraSource?
    private var speed: (() -> SpeedSample?)?
    private var burstRunning = false
    private var burstCount = 0
    private var burstEnded: Double?

    private var backgroundObserver: NSObjectProtocol?

    /// Creates `Documents/drives/<yyyymmdd-HHMMSS>/`. `backend` names the model backend.
    init(backend: String, root: URL? = nil) throws {
        let fm = FileManager.default
        let base = root ?? fm.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("drives")
        let now = Date()
        startHost = CameraSource.hostNow()
        let stamp = DateFormatter()
        stamp.locale = Locale(identifier: "en_US_POSIX")
        stamp.dateFormat = "yyyyMMdd-HHmmss"
        folder = base.appendingPathComponent(stamp.string(from: now))
        // A second recording within the same second must not overwrite the first.
        if fm.fileExists(atPath: folder.path) { throw CocoaError(.fileWriteFileExists) }
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        var sys = utsname()
        uname(&sys)
        let machine = withUnsafeBytes(of: &sys.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        meta = ["version": 1,
                "app_build": Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "",
                "phone_model": machine,
                "ios_version": ProcessInfo.processInfo.operatingSystemVersionString,
                "model_backend": backend,
                "wall_clock_start": now.timeIntervalSince1970,
                "host_time_start": startHost,
                "ended": false]
        for (name, header) in [("frames", DriveFormat.framesHeader), ("model", DriveFormat.modelHeader),
                               ("calib", DriveFormat.calibHeader), ("imu", DriveFormat.imuHeader),
                               ("gps", DriveFormat.gpsHeader)] {
            files[name] = try AppendFile(url: folder.appendingPathComponent("\(name).csv"), header: header)
        }
        files["outputs"] = try AppendFile(url: folder.appendingPathComponent("outputs.f32"))
        writeMeta()

        let t = DispatchSource.makeTimerSource(queue: monitorQueue)
        t.schedule(deadline: .now() + 0.5, repeating: .milliseconds(500))
        t.setEventHandler { [weak self] in self?.tick() }
        timer = t
        t.resume()
        backgroundObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.stopInBackground() }
        }
    }

    /// Frames lost by the recorder (not by the camera) and CSV rows dropped, so far.
    var drops: (frames: Int, rows: Int) {
        lock.lock(); defer { lock.unlock() }
        return (droppedTotal, csvBacklog.dropped)
    }

    var videoFailing: Bool {
        lock.lock(); defer { lock.unlock() }
        return videoDown
    }

    // MARK: video

    /// Records the frame and returns its number in frames.csv, or nil if it is not recorded.
    /// Call for every camera frame, from the camera's queue.
    func record(_ frame: CameraFrame) -> Int? {
        lock.lock()
        cameraDroppedTotal += frame.droppedBefore
        droppedSinceLast += frame.droppedBefore
        if frame.intrinsics.fromCamera { cameraIntrinsicsTotal += 1 }
        // Holding more frames would starve the camera's buffer pool.
        if stopped || framesPending >= 3 {
            if !stopped { droppedSinceLast += 1; droppedTotal += 1 }
            lock.unlock()
            return nil
        }
        framesPending += 1
        let n = nextFrame
        nextFrame += 1
        let dropped = droppedSinceLast
        droppedSinceLast = 0
        lock.unlock()
        videoQueue.async {
            self.write(frame, number: n, dropped: dropped)
            self.lock.lock()
            self.framesPending -= 1
            self.lock.unlock()
        }
        return n
    }

    private func lost(_ droppedBefore: Int) {
        lock.lock()
        droppedSinceLast += droppedBefore + 1
        droppedTotal += 1
        lock.unlock()
    }

    private func segmentURL(_ i: Int) -> URL {
        return folder.appendingPathComponent(String(format: "video_%03ld.mov", i))
    }

    private func makeSegment(_ i: Int, _ frame: CameraFrame) -> Segment? {
        do {
            return try Segment(url: segmentURL(i), width: CVPixelBufferGetWidth(frame.pixelBuffer),
                               height: CVPixelBufferGetHeight(frame.pixelBuffer),
                               hint: CMSampleBufferGetFormatDescription(frame.sampleBuffer))
        } catch {
            try? FileManager.default.removeItem(at: segmentURL(i))
            writerFailed("cannot write video: \(error)", frame.t)
            return nil
        }
    }

    /// The other files go on without video; the next segment is tried at once, then once a second.
    private func writerFailed(_ why: String, _ t: Double) {
        writerFailures += 1
        if writerFailures > 1 { retryAt = t + 1 }
        lock.lock()
        videoErrors += 1
        videoDown = true
        let n = videoErrors
        lock.unlock()
        NSLog("DRIVE %@", why)
        if n <= 20 { setMeta("video_error_\(n)", why) }
    }

    private func dropCurrent() {
        current = nil      // what the file already holds stays readable up to its last fragment
        book.close()
    }

    private func finishCurrent() {
        guard let s = current else { return }
        current = nil
        book.close()
        if !s.started { s.discard(); return }
        // Both calls raise an exception on a writer that has failed.
        guard s.writer.status == .writing else {
            lock.lock()
            videoErrors += 1
            lock.unlock()
            return
        }
        s.input.markAsFinished()
        finish(s)
    }

    private func finish(_ s: Segment) {
        finishing.enter()
        s.writer.finishWriting {
            if s.writer.status != .completed {
                self.lock.lock()
                self.videoErrors += 1
                self.lock.unlock()
            }
            self.finishing.leave()
        }
    }

    private func write(_ frame: CameraFrame, number: Int, dropped: Int) {
        if videoClosed { return }
        if let s = current, s.writer.status != .writing {
            dropCurrent()
            writerFailed(s.writer.error.map { "\($0)" } ?? "video writer stopped", frame.t)
        }
        if let p = prepared, p.writer.status != .writing {
            p.discard()
            prepared = nil
        }
        if book.needsNew(frame.t) {
            if frame.t < retryAt { lost(dropped); return }
            let next = prepared ?? makeSegment(book.segment + 1, frame)
            prepared = nil
            // The old writer closes on its own while the new one takes this frame.
            finishCurrent()
            guard let s = next else { lost(dropped); return }
            current = s
            book.open(frame.t)
        }
        guard let s = current, s.input.isReadyForMoreMediaData else { lost(dropped); return }
        if !s.started {
            s.writer.startSession(atSourceTime: CMSampleBufferGetPresentationTimeStamp(frame.sampleBuffer))
            s.started = true
        }
        guard s.input.append(frame.sampleBuffer) else {
            lost(dropped)
            dropCurrent()
            if s.writer.status == .writing { s.writer.cancelWriting() }
            writerFailed(s.writer.error.map { "\($0)" } ?? "append failed", frame.t)
            return
        }
        if writerFailures > 0 {
            writerFailures = 0
            lock.lock()
            videoDown = false
            lock.unlock()
        }
        let index = book.appended()
        let segment = book.segment
        if prepared == nil && book.nearEnd(frame.t) && frame.t >= prepareAt {
            prepareAt = frame.t + 1
            prepared = makeSegment(segment + 1, frame)
        }
        let k = frame.intrinsics
        let line = DriveFormat.frame(number, t: frame.t, segment: segment, index: index, exposure: frame.exposure,
                                     iso: frame.iso, lens: frame.lensPosition, fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy,
                                     dropped: dropped)
        let t = frame.t
        csvBacklog.submit(on: csvQueue) {
            self.files["frames"]?.line(line)
            self.recent.append((number, t))
            if self.recent.count > 600 { self.recent.removeFirst(self.recent.count - 600) }
        }
    }

    // MARK: rows

    private func row(_ file: String, _ line: @escaping () -> String) {
        csvBacklog.submit(on: csvQueue) { self.files[file]?.line(line()) }
    }

    /// One model run; the angles are those used in the warp. The row and its outputs are kept or dropped together.
    func model(step: Int, frame: Int, tDone: Double, ms: Double, roll: Float, pitch: Float, yaw: Float,
               vEgo: Float, curvature: Float, accel: Float, outputs: [Float]) {
        csvBacklog.submit(on: csvQueue) {
            self.files["model"]?.line(DriveFormat.model(step: step, frame: frame, tDone: tDone, ms: ms, roll: roll,
                                                        pitch: pitch, yaw: yaw, vEgo: vEgo, curvature: curvature,
                                                        accel: accel))
            self.files["outputs"]?.bytes(outputs.withUnsafeBufferPointer { Data(buffer: $0) })
        }
    }

    func calib(t: Double, status: Int, validBlocks: Int, roll: Float, pitch: Float, yaw: Float,
               spreadPitch: Float, spreadYaw: Float, height: Float) {
        row("calib") {
            DriveFormat.calib(t: t, status: status, validBlocks: validBlocks, roll: roll, pitch: pitch, yaw: yaw,
                              spreadPitch: spreadPitch, spreadYaw: spreadYaw, height: height)
        }
    }

    func imu(_ r: ImuRow) { row("imu") { DriveFormat.imu(r) } }
    func gps(_ r: GpsRow) { row("gps") { DriveFormat.gps(r) } }

    /// An extra key in meta.json.
    func setMeta(_ key: String, _ value: Any) {
        csvQueue.async {
            self.meta[key] = value
            self.writeMeta()
        }
    }

    /// The camera's report (CameraSource.onReport), written into meta.json.
    func cameraReport(_ report: [String: Any]) {
        csvQueue.async {
            self.meta["camera_format"] = report["format"]
            self.meta["camera_settings"] = report["settings"]
            self.meta["raw_photos"] = report["raw"]
            self.meta["camera_events"] = report["events"]
            self.writeMeta()
        }
    }

    private func writeMeta() {
        lock.lock()
        meta["frames_dropped_by_recorder"] = droppedTotal
        meta["frames_dropped_by_camera"] = cameraDroppedTotal
        meta["video_errors"] = videoErrors
        meta["frames_with_camera_intrinsics"] = cameraIntrinsicsTotal
        lock.unlock()
        meta["rows_dropped"] = csvBacklog.dropped
        meta["write_failures"] = files.values.reduce(0) { $0 + $1.failures }
        meta["bursts"] = bursts
        // An invalid number would raise an ObjC exception, not throw.
        if JSONSerialization.isValidJSONObject(meta), let d = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? d.write(to: folder.appendingPathComponent("meta.json"), options: .atomic)
        }
    }

    // MARK: monitor and bursts

    private func freeBytes() -> Int {
        // A fresh URL each time: resource values are cached on a URL.
        let url = URL(fileURLWithPath: folder.path)
        let v = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return Int(v?.volumeAvailableCapacityForImportantUsage ?? Int64.max)
    }

    /// Bursts start by themselves from now on.
    func enableBursts(camera: CameraSource, plan: BurstPlan = BurstPlan(), speed: @escaping () -> SpeedSample?) {
        monitorQueue.async {
            self.camera = camera
            self.plan = plan
            self.speed = speed
        }
    }

    private func tick() {
        csvQueue.async { self.files.values.forEach { $0.flush() }; self.rawFiles.values.forEach { $0.flush() } }
        ticks += 1
        if ticks % 4 != 0 { return }
        let free = freeBytes()
        if free < DriveRecorder.keepFreeBytes {
            stop(reason: "low disk space")
            return
        }
        guard !burstRunning, let camera = camera, !DriveRecorder.hot else { return }
        let now = CameraSource.hostNow()
        if plan.reasonToWait(elapsed: now - startHost, sinceLast: burstEnded.map { now - $0 }, done: burstCount,
                             speed: speed?(), freeBytes: free, keepFree: DriveRecorder.keepFreeBytes) != nil { return }
        startBurst(camera, burstCount)
    }

    private static var hot: Bool { return [.serious, .critical].contains(ProcessInfo.processInfo.thermalState) }

    private func startBurst(_ camera: CameraSource, _ number: Int) {
        let dir = folder.appendingPathComponent("raw/\(number)")
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            return
        }
        csvQueue.async {
            self.rawFiles[number] = try? AppendFile(url: dir.appendingPathComponent("raw.csv"),
                                                    header: DriveFormat.rawHeader)
        }
        burstRunning = true
        burstCount += 1
        let freeBefore = freeBytes()
        var checked = CameraSource.hostNow(), free = freeBefore      // on the camera's queue only; asking takes time
        camera.rawBurst(number: number, seconds: plan.seconds, canContinue: { [weak self] in
            guard let self = self else { return "recording ended" }
            self.lock.lock()
            let closed = self.stopped
            self.lock.unlock()
            if closed { return "recording ended" }
            if CameraSource.hostNow() - checked > 0.5 {
                checked = CameraSource.hostNow()
                free = self.freeBytes()
            }
            if DriveRecorder.hot { return "phone too hot" }
            return free < DriveRecorder.keepFreeBytes ? "low disk space" : nil
        }, photo: { [weak self] p, release in
            guard let self = self else { release(); return }
            self.rawQueue.async {
                let name = "\(p.n).dng"
                do {
                    try p.dng.write(to: dir.appendingPathComponent(name))
                    self.csvQueue.async {
                        self.rawFiles[p.burst]?.line(DriveFormat.raw(n: p.n, frame: nearestFrame(p.t, self.recent),
                                                                     t: p.t, exposure: p.exposure, iso: p.iso,
                                                                     file: name))
                    }
                } catch {
                    NSLog("raw write failed: %@", "\(error)")
                }
                release()
            }
        }, done: { [weak self] result in
            guard let self = self else { return }
            // Behind the photos still being written.
            self.rawQueue.async {
                self.csvQueue.async {
                    self.rawFiles.removeValue(forKey: number)?.close()
                    var j = result.json
                    j["free_disk_before"] = freeBefore
                    j["free_disk_after"] = self.freeBytes()
                    self.bursts.append(j)
                    self.writeMeta()
                }
            }
            self.monitorQueue.async {
                self.burstRunning = false
                self.burstEnded = CameraSource.hostNow()
                if result.permanent { self.burstCount = self.plan.maxPerDrive }
                else if result.delivered == 0 { self.burstCount -= 1 }   // try again after the gap
            }
        })
    }

    // MARK: stop

    /// Closes the video and the files; `completion` runs when everything is on disk.
    func stop(reason: String, completion: (() -> Void)? = nil) {
        lock.lock()
        let was = stopped
        if !was {
            stopped = true
            closed.enter()
        }
        lock.unlock()
        if let c = completion { closed.notify(queue: csvQueue, execute: c) }
        if was { return }
        monitorQueue.async {
            self.timer?.cancel()
            self.timer = nil
        }
        if let o = backgroundObserver { NotificationCenter.default.removeObserver(o) }
        videoQueue.async {
            self.videoClosed = true
            self.prepared?.discard()
            self.prepared = nil
            self.finishCurrent()
            // Behind the writers, then behind the photos and rows already queued.
            self.finishing.notify(queue: self.rawQueue) {
                self.csvQueue.async {
                    self.files.values.forEach { $0.close() }
                    self.rawFiles.values.forEach { $0.close() }
                    self.meta["ended"] = true      // video_errors says whether the video is complete
                    self.meta["stop_reason"] = reason
                    self.writeMeta()
                    self.closed.leave()
                    self.onStopped?(reason)
                }
            }
        }
    }

    @MainActor private func stopInBackground() {
        var task = UIBackgroundTaskIdentifier.invalid
        let end: @MainActor @Sendable () -> Void = {
            if task != .invalid { UIApplication.shared.endBackgroundTask(task) }
            task = .invalid
        }
        task = UIApplication.shared.beginBackgroundTask(withName: "drive.finish", expirationHandler: end)
        stop(reason: "app went to the background") { DispatchQueue.main.async { end() } }
    }
}
