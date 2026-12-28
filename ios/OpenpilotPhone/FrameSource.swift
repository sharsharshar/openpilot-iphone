import Foundation
import AVFoundation
import CoreMedia
import CoreVideo
import ImageIO
import os
import simd

/// What a source delivers: either a raw camera frame (NV12) that still needs warping,
/// or an already-prepared model input (2 x OP_IMG_LEN floats) from the fixtures.
enum Frame {
    case camera(CameraFrame)
    case modelInput([Float])
}

struct CameraFrame {
    let pixelBuffer: CVPixelBuffer
    let sampleBuffer: CMSampleBuffer
    let t: Double                  // capture time, host clock seconds
    let intrinsics: Intrinsics     // pixels of this buffer
    let exposure: Double           // seconds
    let iso: Float
    let lensPosition: Float
    let droppedBefore: Int         // frames the camera dropped since the previous one delivered
}

struct Intrinsics {
    var fx: Float, fy: Float, cx: Float, cy: Float
    var fromCamera: Bool           // false: computed from the field of view

    static func fromFOV(horizontalDegrees: Float, width: Int, height: Int) -> Intrinsics {
        let f = (Float(width) / 2) / tan(horizontalDegrees * Float.pi / 360)
        return Intrinsics(fx: f, fy: f, cx: Float(width) / 2, cy: Float(height) / 2, fromCamera: false)
    }

    /// The camera's matrix is used only if it plausibly belongs to a buffer of this size.
    static func checked(fx: Float, fy: Float, cx: Float, cy: Float, fallback: Intrinsics) -> Intrinsics {
        let ok = fx > 0.7 * fallback.fx && fx < 1.4 * fallback.fx && fy > 0.7 * fallback.fy && fy < 1.4 * fallback.fy
            && abs(cx - fallback.cx) < 0.2 * fallback.cx && abs(cy - fallback.cy) < 0.2 * fallback.cy
        return ok ? Intrinsics(fx: fx, fy: fy, cx: cx, cy: cy, fromCamera: true) : fallback
    }
}

/// A capture format as the choice below sees it.
struct FormatChoice {
    var width: Int
    var height: Int
    var fov: Float                 // horizontal, degrees
    var photoQuality: Bool

    var upDegrees: Float { atan(tan(fov * Float.pi / 360) * Float(height) / Float(width)) * 180 / Float.pi }

    /// 4:3 formats of at least 1920x1440: the widest vertical view (within 1 degree), then one that can take full
    /// photos (needed for RAW), then the smallest. The wide model input needs 18.5 degrees above the axis.
    static func best(_ all: [FormatChoice]) -> Int? {
        let usable = all.indices.filter { all[$0].width * 3 == all[$0].height * 4 && all[$0].width >= 1920 }
        guard let top = usable.map({ all[$0].upDegrees }).max() else { return nil }
        return usable.filter { all[$0].upDegrees >= top - 1 }.min { a, b in
            if all[a].photoQuality != all[b].photoQuality { return all[a].photoQuality }
            return all[a].width < all[b].width
        }
    }
}

struct RawPhoto {
    let burst: Int
    let n: Int
    let t: Double
    let exposure: Double
    let iso: Float
    let dng: Data
}

struct BurstResult {
    var burst = 0
    var requested = 0
    var delivered = 0
    var failed = 0
    var bytes = 0
    var seconds = 0.0              // first to last capture time
    var minAvailableMemory = 0
    var stopped = ""
    var permanent = false          // no later burst can work either

    var json: [String: Any] {
        return ["burst": burst, "requested": requested, "delivered": delivered, "failed": failed, "bytes": bytes,
                "seconds": seconds, "photos_per_second": seconds > 0 ? Double(max(delivered - 1, 0)) / seconds : 0,
                "min_available_memory": minAvailableMemory, "stopped": stopped]
    }
}

/// Memory limits of a RAW burst. One photo is about 25 MB, held twice while its DNG is written.
struct BurstMemory {
    static let perPhoto = 60_000_000
    static let reserve = 400_000_000
    static let maxOutstanding = 8

    static func mayRequest(outstanding: Int, available: Int) -> Bool {
        return outstanding < maxOutstanding && available > reserve + (outstanding + 1) * perPhoto
    }
    static func mustStop(available: Int) -> Bool { return available < reserve }
}

protocol FrameSource: AnyObject {
    /// `handler` is called on a background queue. `status` reports human-readable problems.
    func start(handler: @escaping (Frame) -> Void, status: @escaping (String) -> Void)
    func stop()
}

// MARK: - Fixtures (simulator)

final class FixtureSource: FrameSource {
    private let queue = DispatchQueue(label: "fixture.source", qos: .userInitiated)
    private var timer: DispatchSourceTimer?
    private var frames: [[Float]] = []
    private var index = 0

    func start(handler: @escaping (Frame) -> Void, status: @escaping (String) -> Void) {
        do {
            let fx = try Fixtures.load(.real)   // 2 s of real road video, looped
            var all: [[Float]] = []
            for i in 0..<Fixtures.steps { all.append(fx.frameFloats(i)) }
            frames = all
        } catch {
            status("fixtures: \(error)")
            return
        }
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now(), repeating: .milliseconds(50))   // 20 Hz
        t.setEventHandler { [weak self] in
            guard let self = self, !self.frames.isEmpty else { return }
            let i = self.index % self.frames.count
            self.index += 1
            handler(.modelInput(self.frames[i]))
        }
        timer = t
        t.resume()
    }

    func stop() {
        timer?.cancel()
        timer = nil
    }
}

// MARK: - Camera (device)

final class CameraSource: NSObject, FrameSource, AVCaptureVideoDataOutputSampleBufferDelegate,
                          AVCapturePhotoCaptureDelegate {
    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "camera.session")
    private let frameQueue = DispatchQueue(label: "camera.frames", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let photoOutput = AVCapturePhotoOutput()
    private var frameHandler: ((Frame) -> Void)?
    private var statusHandler: ((String) -> Void)?
    private var configured = false
    private var device: AVCaptureDevice?
    private var rawFormat: OSType?

    // Touched only on frameQueue:
    private var dropped = 0

    // Touched only on sessionQueue:
    private var reportHandler: (([String: Any]) -> Void)?
    private var settings: [String: Any] = [:]
    private var formatInfo: [String: Any] = [:]
    private var report: [String: Any]?
    private var burst: Burst?
    private var rawReason = "camera not started"
    private var wanted = false             // between start and stop
    private var events: [[String: Any]] = []

    private struct Burst {
        var result: BurstResult
        var deadline: Double
        var giveUp: Double
        var outstanding = 0
        var firstT: Double?
        var lastT = 0.0
        var n = 0
        let timer: DispatchSourceTimer
        let canContinue: () -> String?
        let photo: (RawPhoto, @escaping () -> Void) -> Void
        let done: (BurstResult) -> Void
    }

    /// Horizontal field of view of the active format in degrees (set once the session is configured).
    private(set) var horizontalFOVDegrees: Float = 63.0

    static func hostNow() -> Double { return CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock())) }

    private func hostSeconds(_ time: CMTime) -> Double {
        let host = CMClockGetHostTimeClock()
        guard let clock = session.synchronizationClock else { return CMTimeGetSeconds(time) }
        return CMTimeGetSeconds(clock.convertTime(time, to: host))
    }

    /// `handler` gets the camera format and settings ({"format": ..., "settings": ..., "raw": ...}) once they have
    /// settled, a few seconds after the start, and again if already known.
    func onReport(_ handler: @escaping ([String: Any]) -> Void) {
        sessionQueue.async {
            self.reportHandler = handler
            if let r = self.report { handler(r) }
        }
    }

    func start(handler: @escaping (Frame) -> Void, status: @escaping (String) -> Void) {
        frameHandler = handler
        statusHandler = status
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            sessionQueue.async { self.configureAndStart() }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if granted {
                    self.sessionQueue.async { self.configureAndStart() }
                } else {
                    status("camera permission denied")
                }
            }
        default:
            status("camera permission denied or restricted")
        }
    }

    func stop() {
        sessionQueue.async {
            self.wanted = false
            self.endBurst("camera stopped")
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    private func configureAndStart() {
        if !configured {
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
                statusHandler?("no back wide camera")
                return
            }
            do {
                try configure(device)
                self.device = device
                configured = true
                observeSession()
            } catch {
                statusHandler?("camera setup failed: \(error)")
                return
            }
        }
        wanted = true
        if !session.isRunning {
            session.startRunning()
            // What took effect can only be judged once frames flow.
            sessionQueue.asyncAfter(deadline: .now() + 4) { [weak self] in self?.publishReport() }
        }
    }

    /// iOS restarts the session itself after an interruption, but not after a runtime error.
    private func observeSession() {
        let center = NotificationCenter.default
        center.addObserver(self, selector: #selector(sessionFailed), name: AVCaptureSession.runtimeErrorNotification, object: session)
        center.addObserver(self, selector: #selector(sessionInterrupted), name: AVCaptureSession.wasInterruptedNotification, object: session)
        center.addObserver(self, selector: #selector(sessionResumed), name: AVCaptureSession.interruptionEndedNotification, object: session)
    }

    @objc private func sessionFailed(_ n: Notification) {
        let why = (n.userInfo?[AVCaptureSessionErrorKey]).map { "\($0)" } ?? "?"
        sessionQueue.async {
            self.logEvent("runtime error: \(why)")
            self.restart(attempt: 1)
        }
    }

    @objc private func sessionInterrupted(_ n: Notification) {
        let reason = (n.userInfo?[AVCaptureSessionInterruptionReasonKey] as? NSNumber)?.intValue ?? -1
        sessionQueue.async { self.logEvent("interrupted, reason \(reason)") }
    }

    @objc private func sessionResumed(_ n: Notification) {
        sessionQueue.async { self.logEvent("interruption ended") }
    }

    private func restart(attempt: Int) {
        sessionQueue.asyncAfter(deadline: .now() + 1) { [weak self] in
            guard let self = self, self.wanted, !self.session.isRunning else { return }
            self.session.startRunning()
            self.logEvent("restart \(attempt): \(self.session.isRunning ? "running" : "not running")")
            if !self.session.isRunning && attempt < 60 { self.restart(attempt: attempt + 1) }
        }
    }

    private func logEvent(_ what: String) {
        NSLog("CAMERA %@", what)
        if events.count < 200 { events.append(["t": CameraSource.hostNow(), "what": what]) }
        publishReport()
    }

    private struct SetupError: Error, CustomStringConvertible { let description: String }

    private func configure(_ device: AVCaptureDevice) throws {
        let input = try AVCaptureDeviceInput(device: device)
        session.beginConfiguration()
        var committed = false
        defer { if !committed { session.commitConfiguration() } }
        session.automaticallyConfiguresCaptureDeviceForWideColor = false
        session.sessionPreset = .hd1280x720   // what is kept if there is no suitable 4:3 format
        guard session.canAddInput(input) else { throw SetupError(description: "cannot add camera input") }
        session.addInput(input)

        let fullRange = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        let formats = device.formats.filter { f in
            CMFormatDescriptionGetMediaSubType(f.formatDescription) == fullRange
                && f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 20.0 && 20.0 <= $0.maxFrameRate }
        }
        let choices = formats.map { f -> FormatChoice in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return FormatChoice(width: Int(d.width), height: Int(d.height), fov: f.videoFieldOfView,
                                photoQuality: f.isHighestPhotoQualitySupported)
        }
        var chosen: FormatChoice?
        if let i = FormatChoice.best(choices) {
            try device.lockForConfiguration()
            device.activeFormat = formats[i]
            device.unlockForConfiguration()
            chosen = choices[i]
        }

        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Int(fullRange)]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: frameQueue)
        guard session.canAddOutput(videoOutput) else { throw SetupError(description: "cannot add video output") }
        session.addOutput(videoOutput)
        // A photo format is larger than what the model and the recording need: scale the video frames (iOS 16+;
        // the aspect ratio must equal the format's, which 4:3 to 4:3 does).
        if let c = chosen, c.width > 1920 {
            videoOutput.automaticallyConfiguresOutputBufferDimensions = false
            videoOutput.deliversPreviewSizedOutputBuffers = false
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Int(fullRange),
                                         kCVPixelBufferWidthKey as String: 1920,
                                         kCVPixelBufferHeightKey as String: 1440]
        }
        if let connection = videoOutput.connection(with: .video) {
            if connection.isVideoStabilizationSupported { connection.preferredVideoStabilizationMode = .off }
            // Only possible before the session runs.
            if connection.isCameraIntrinsicMatrixDeliverySupported {
                connection.isCameraIntrinsicMatrixDeliveryEnabled = true
            }
        }
        if session.canAddOutput(photoOutput) {
            session.addOutput(photoOutput)
            photoOutput.maxPhotoQualityPrioritization = .speed
            if photoOutput.isResponsiveCaptureSupported { photoOutput.isResponsiveCaptureEnabled = true }
        }
        session.commitConfiguration()
        committed = true

        try applyDeviceSettings(device)
        horizontalFOVDegrees = device.activeFormat.videoFieldOfView

        rawFormat = photoOutput.availableRawPhotoPixelFormatTypes.first { AVCapturePhotoOutput.isBayerRAWPixelFormat($0) }
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        if rawFormat != nil {
            rawReason = ""
        } else {
            rawReason = "no Bayer RAW offered with video format \(dims.width)x\(dims.height)"
            if session.outputs.contains(photoOutput) { session.removeOutput(photoOutput) }
        }
        let out = chosen.map { $0.width > 1920 ? (1920, 1440) : ($0.width, $0.height) } ?? (Int(dims.width), Int(dims.height))
        let up = FormatChoice(width: out.0, height: out.1, fov: horizontalFOVDegrees, photoQuality: false).upDegrees
        formatInfo = ["width": out.0, "height": out.1, "fps": 20, "fov_deg": Double(horizontalFOVDegrees),
                      "capture_width": Int(dims.width), "capture_height": Int(dims.height),
                      "degrees_above_axis": Double(up), "preferred_4_3": chosen != nil]
    }

    private func setting(_ name: String, asked: Any, took: Any) {
        settings[name] = ["asked": asked, "took_effect": took]
    }

    /// Every write is behind its support check: an unsupported value raises an ObjC exception.
    private func applyDeviceSettings(_ device: AVCaptureDevice) throws {
        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }
        let format = device.activeFormat

        if format.videoSupportedFrameRateRanges.contains(where: { $0.minFrameRate <= 20.0 && 20.0 <= $0.maxFrameRate }) {
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 20)
            device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 20)
        }
        if format.supportedColorSpaces.contains(.sRGB) { device.activeColorSpace = .sRGB }
        if format.isVideoHDRSupported {
            device.automaticallyAdjustsVideoHDREnabled = false
            device.isVideoHDREnabled = false
        }
        if format.isGlobalToneMappingSupported { device.isGlobalToneMappingEnabled = true }
        // Faces (a pedestrian, a driver ahead) must not steer the exposure.
        device.automaticallyAdjustsFaceDrivenAutoExposureEnabled = false
        device.isFaceDrivenAutoExposureEnabled = false
        // Metering on the road, as openpilot's camerad does: with sky in the upper half, a whole frame average
        // leaves the road dark. (0,0) is the top left of the unrotated landscape picture.
        if device.isExposurePointOfInterestSupported { device.exposurePointOfInterest = CGPoint(x: 0.5, y: 0.6) }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        // Autofocus kept on distant things. No fixed lens position: Apple says 1.0 is not infinity and differs by phone.
        if device.isAutoFocusRangeRestrictionSupported { device.autoFocusRangeRestriction = .far }
        if device.isFocusPointOfInterestSupported { device.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5) }
        if device.isSmoothAutoFocusSupported { device.isSmoothAutoFocusEnabled = true }
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
    }

    private func publishReport() {
        guard let device = device else { return }
        let connection = videoOutput.connection(with: .video)
        setting("stabilisation_off", asked: true,
                took: connection.map { $0.activeVideoStabilizationMode == .off } ?? false)
        setting("global_tone_mapping", asked: true, took: device.isGlobalToneMappingEnabled)
        setting("video_hdr_off", asked: true, took: !device.isVideoHDREnabled)
        setting("autofocus_far", asked: true,
                took: device.focusMode == .continuousAutoFocus && device.autoFocusRangeRestriction == .far)
        setting("exposure_auto_road_point", asked: true,
                took: device.exposureMode == .continuousAutoExposure && device.isExposurePointOfInterestSupported)
        let period = CMTimeGetSeconds(device.activeVideoMinFrameDuration)
        setting("fps", asked: 20, took: period > 0 ? 1 / period : 0)
        setting("intrinsics_delivery", asked: true, took: connection?.isCameraIntrinsicMatrixDeliveryEnabled ?? false)
        let r: [String: Any] = ["format": formatInfo, "settings": settings,
                                "raw": rawReason.isEmpty ? "available" : rawReason, "events": events]
        report = r
        reportHandler?(r)
    }

    // MARK: video frames

    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        var k = Intrinsics.fromFOV(horizontalDegrees: horizontalFOVDegrees,
                                   width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer))
        if let data = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
                                      attachmentModeOut: nil) as? Data, data.count >= MemoryLayout<matrix_float3x3>.size {
            var m = matrix_float3x3()
            _ = withUnsafeMutableBytes(of: &m) { data.copyBytes(to: $0) }
            // Column major: the principal point is in the third column.
            k = Intrinsics.checked(fx: m.columns.0.x, fy: m.columns.1.y, cx: m.columns.2.x, cy: m.columns.2.y, fallback: k)
        }
        let exif = CMGetAttachment(sampleBuffer, key: kCGImagePropertyExifDictionary, attachmentModeOut: nil)
            as? [String: Any]
        let exposure = CameraSource.exifExposure(exif) ?? device.map { CMTimeGetSeconds($0.exposureDuration) } ?? 0
        let iso = CameraSource.exifISO(exif) ?? device?.iso ?? 0
        let frame = CameraFrame(pixelBuffer: pixelBuffer, sampleBuffer: sampleBuffer,
                                t: hostSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer)), intrinsics: k,
                                exposure: exposure, iso: iso, lensPosition: device?.lensPosition ?? -1,
                                droppedBefore: dropped)
        dropped = 0
        frameHandler?(.camera(frame))
    }

    func captureOutput(_ output: AVCaptureOutput,
                       didDrop sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        dropped += 1
    }

    private static func exifExposure(_ exif: [String: Any]?) -> Double? {
        return (exif?[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue
    }

    private static func exifISO(_ exif: [String: Any]?) -> Float? {
        return (exif?[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber])?.first?.floatValue
    }

    // MARK: RAW bursts

    /// Bayer photos as fast as the output takes them for `seconds`. `photo` must call its second argument once it
    /// no longer holds the data. `canContinue` returns why to stop, or nil. `done` is called once, also when the
    /// burst is skipped (its `stopped` says why).
    func rawBurst(number: Int, seconds: Double, canContinue: @escaping () -> String?,
                  photo: @escaping (RawPhoto, @escaping () -> Void) -> Void,
                  done: @escaping (BurstResult) -> Void) {
        sessionQueue.async {
            var result = BurstResult()
            result.burst = number
            var why = self.rawReason
            result.permanent = !why.isEmpty && self.configured
            if why.isEmpty && self.burst != nil { why = "a burst is already running" }
            if why.isEmpty && !self.session.isRunning { why = "camera not running" }
            if why.isEmpty && self.device?.videoZoomFactor != 1 { why = "zoom is not 1" }
            if why.isEmpty && !self.photoOutput.isShutterSoundSuppressionSupported {
                why = "the shutter sound cannot be silenced here"
                result.permanent = true
            }
            if !why.isEmpty {
                result.stopped = "skipped: \(why)"
                done(result)
                return
            }
            result.minAvailableMemory = Int(os_proc_available_memory())
            let timer = DispatchSource.makeTimerSource(queue: self.sessionQueue)
            let now = CameraSource.hostNow()
            self.burst = Burst(result: result, deadline: now + seconds, giveUp: now + seconds + 15, timer: timer,
                               canContinue: canContinue, photo: photo, done: done)
            timer.schedule(deadline: .now(), repeating: .milliseconds(10))
            timer.setEventHandler { [weak self] in self?.pump() }
            timer.resume()
        }
    }

    private func pump() {
        guard var b = burst else { return }
        let now = CameraSource.hostNow()
        let available = Int(os_proc_available_memory())
        b.result.minAvailableMemory = min(b.result.minAvailableMemory, available)
        if b.result.stopped.isEmpty {
            if now >= b.deadline { b.result.stopped = "time" }
            else if BurstMemory.mustStop(available: available) { b.result.stopped = "low memory" }
            else if let why = b.canContinue() { b.result.stopped = why }
        }
        burst = b
        if !b.result.stopped.isEmpty {
            if b.outstanding == 0 || now >= b.giveUp { endBurst(b.result.stopped) }
            return
        }
        if now >= b.giveUp { endBurst("photos stopped arriving"); return }
        guard BurstMemory.mayRequest(outstanding: b.outstanding, available: available),
              session.isRunning, photoOutput.captureReadiness == .ready,
              let connection = photoOutput.connection(with: .video), connection.isActive, connection.isEnabled,
              let raw = rawFormat, photoOutput.availableRawPhotoPixelFormatTypes.contains(raw) else { return }
        let s = AVCapturePhotoSettings(rawPixelFormatType: raw)
        s.photoQualityPrioritization = .speed
        s.isShutterSoundSuppressionEnabled = true
        burst?.outstanding += 1
        burst?.result.requested += 1
        photoOutput.capturePhoto(with: s, delegate: self)
    }

    private func release(burst number: Int) {
        sessionQueue.async {
            if self.burst?.result.burst == number { self.burst?.outstanding -= 1 }
        }
    }

    private func endBurst(_ why: String) {
        guard var b = burst else { return }
        b.timer.cancel()
        if b.result.stopped.isEmpty { b.result.stopped = why }
        if let first = b.firstT { b.result.seconds = b.lastT - first }
        burst = nil
        b.done(b.result)
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let data = error == nil ? photo.fileDataRepresentation() : nil
        let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
        let time = photo.timestamp
        sessionQueue.async {
            guard var b = self.burst else { return }
            guard let dng = data else {
                b.outstanding -= 1
                b.result.failed += 1
                if b.result.failed >= 3 && b.result.delivered == 0 {
                    b.result.stopped = "captures fail: \(error.map { "\($0)" } ?? "no data")"
                }
                self.burst = b
                return
            }
            let t = self.hostSeconds(time)
            if b.firstT == nil { b.firstT = t }
            b.lastT = max(b.lastT, t)
            b.result.delivered += 1
            b.result.bytes += dng.count
            let p = RawPhoto(burst: b.result.burst, n: b.n, t: t, exposure: CameraSource.exifExposure(exif) ?? 0,
                             iso: CameraSource.exifISO(exif) ?? 0, dng: dng)
            b.n += 1
            self.burst = b
            let number = b.result.burst
            b.photo(p) { self.release(burst: number) }
        }
    }
}
