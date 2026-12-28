import Foundation

/// What the screen and calib.csv show of the calibrator.
struct CalibrationSummary: Equatable {
    var status = 0                       // OPCALIB_*: 0 uncalibrated, 1 calibrated, 2 invalid, 3 recalibrating
    var percent = 0
    var validBlocks = 0
    var roll = 0.0, pitch = 0.0, yaw = 0.0   // radians, smoothed: what the warp uses
    var spreadPitch = 0.0, spreadYaw = 0.0
    var height = 0.0

    var text: String {
        let angles = String(format: "pitch %.1f° (down +), yaw %.1f°", pitch * 180 / Double.pi, yaw * 180 / Double.pi)
        switch status {
        case 1: return "Calibrated: \(angles)"
        case 2: return "Camera aimed too far off. Re-aim the phone, then reset calibration. \(angles)"
        case 3: return "Mount seems to have moved, calibrating again: \(percent)%"
        default: return "Calibrating: \(percent)%. \(angles)"
        }
    }
}

/// openpilot's calibrator (core/opcalib.c), kept between drives in a file. Not thread safe: use on one queue.
final class CalibrationStore {
    private var c = opcalib_t()
    private let url: URL
    private var savedBlocks = -1
    private var savedStatus: Int32 = -1

    init(url: URL? = nil) {
        self.url = url ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("calibration.txt")
        opcalib_reset(&c)
        if let text = try? String(contentsOf: self.url, encoding: .utf8) { _ = opcalib_load(&c, text) }
        savedBlocks = Int(c.valid_blocks)
        savedStatus = c.status
    }

    /// Roll, pitch, yaw for the warp of the next step.
    func rpy() -> [Float] {
        var r = [Double](repeating: 0, count: 3)
        opcalib_get_rpy(&c, &r)
        return r.map { Float($0) }
    }

    /// One model step. `vEgo` < 0: speed unknown. `warp` is what `rpy()` gave for this step.
    /// Returns true if the step was used.
    func update(vEgo: Double, outputs: [Float], warp: [Float]) -> Bool {
        let w = warp.map { Double($0) }
        let used = outputs.withUnsafeBufferPointer { opcalib_update(&c, vEgo, $0.baseAddress!, w) != 0 }
        if Int(c.valid_blocks) != savedBlocks || c.status != savedStatus { save() }
        return used
    }

    /// After the phone was remounted.
    func reset() {
        opcalib_reset(&c)
        savedBlocks = 0
        savedStatus = c.status
        try? FileManager.default.removeItem(at: url)
    }

    func save() {
        var buf = [CChar](repeating: 0, count: Int(OPCALIB_STATE_MAX))
        let n = opcalib_save(&c, &buf, buf.count)
        if n == 0 { return }
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(buf.prefix(Int(n)).map { UInt8(bitPattern: $0) }).write(to: url, options: .atomic)
            savedBlocks = Int(c.valid_blocks)
            savedStatus = c.status
        } catch {
            NSLog("calibration not saved: %@", "\(error)")
        }
    }

    func summary() -> CalibrationSummary {
        var r = [Double](repeating: 0, count: 3)
        opcalib_get_rpy(&c, &r)
        return CalibrationSummary(status: Int(c.status), percent: Int(opcalib_percent(&c)),
                                  validBlocks: Int(c.valid_blocks), roll: r[0], pitch: r[1], yaw: r[2],
                                  spreadPitch: c.calib_spread.1, spreadYaw: c.calib_spread.2, height: c.height)
    }
}
