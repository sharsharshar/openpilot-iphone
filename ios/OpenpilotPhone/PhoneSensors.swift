import Foundation
import CoreMedia
import CoreMotion
import CoreLocation

/// One line of imu.csv: Core Motion device axes, rad/s and m/s^2, with Core Motion's sign (lying face up and at
/// rest az is about -9.81).
struct ImuRow {
    var t: Double
    var gx: Double, gy: Double, gz: Double
    var ax: Double, ay: Double, az: Double
}

/// One line of gps.csv.
struct GpsRow {
    var t: Double
    var lat: Double, lon: Double, alt: Double
    var speed: Double, speedAccuracy: Double
    var course: Double, courseAccuracy: Double
    var horizontalAccuracy: Double, verticalAccuracy: Double
}

struct SpeedSample {
    var speed: Double      // m/s
    var accuracy: Double   // m/s
    var age: Double        // s since the fix
}

/// How the camera sits against the horizon, from gravity. Includes the slope of the road; yaw is not observable.
struct MountHint {
    var tiltDownDegrees: Double   // optical axis below the horizon (openpilot pitch sign)
    var rollDegrees: Double       // positive: the right side of the picture is lower than the left

    enum Way { case right, upsideDown, portrait, flat }

    var way: Way {
        if abs(tiltDownDegrees) > 45 { return .flat }
        if abs(rollDegrees) < 45 { return .right }
        return abs(rollDegrees) > 135 ? .upsideDown : .portrait
    }

    /// `g` is gravity (pointing down) in Core Motion device axes, any length. In the mount (screen to the driver,
    /// USB port to the right) openpilot x = -z, y = -y, z = -x of Core Motion.
    init?(gravityX gx: Double, y gy: Double, z gz: Double) {
        let n = (gx * gx + gy * gy + gz * gz).squareRoot()
        if !(n > 0.1) { return nil }
        let forward = -gz / n, right = -gy / n, down = -gx / n
        tiltDownDegrees = asin(max(-1, min(1, forward))) * 180 / Double.pi
        rollDegrees = atan2(right, down) * 180 / Double.pi
    }
}

/// Offset that turns times of another clock into host clock seconds. Each sample reads host, other, host; the one
/// with the shortest bracket bounds the error best.
func clockOffset(_ samples: [(before: Double, other: Double, after: Double)]) -> Double {
    guard let s = samples.min(by: { $0.after - $0.before < $1.after - $1.before }) else { return 0 }
    return (s.before + s.after) / 2 - s.other
}

/// Puts the accelerometer (interpolated) onto the gyro's sample times.
struct ImuMerger {
    private var gyro: [(t: Double, x: Double, y: Double, z: Double)] = []
    private var last: (t: Double, x: Double, y: Double, z: Double)?

    mutating func addGyro(t: Double, x: Double, y: Double, z: Double) {
        gyro.append((t, x, y, z))
        if gyro.count > 100 { gyro.removeFirst() }   // no accelerometer: keep memory bounded
    }

    mutating func addAccel(t: Double, x: Double, y: Double, z: Double) -> [ImuRow] {
        var rows: [ImuRow] = []
        while let g = gyro.first, g.t <= t {
            var a = (x, y, z)
            if let p = last, t > p.t, g.t < t {
                let w = max(0, (g.t - p.t) / (t - p.t))
                a = (p.x + w * (x - p.x), p.y + w * (y - p.y), p.z + w * (z - p.z))
            }
            rows.append(ImuRow(t: g.t, gx: g.x, gy: g.y, gz: g.z, ax: a.0, ay: a.1, az: a.2))
            gyro.removeFirst()
        }
        last = (t, x, y, z)
        return rows
    }
}

/// Gyro, accelerometer and GPS with times on the host clock.
///
/// Core Motion stamps samples in seconds since boot; `ProcessInfo.systemUptime` is read against the host clock at
/// start and the difference added. Core Location stamps fixes with the wall clock (a Date), which can jump, so its
/// difference to the host clock is measured again at every delivery.
final class PhoneSensors: NSObject, CLLocationManagerDelegate {
    /// Both are called on background or main queues; hand them straight to the recorder, which does not block.
    var onIMU: ((ImuRow) -> Void)?
    var onGPS: ((GpsRow) -> Void)?
    var onStatus: ((String) -> Void)?

    private let motion = CMMotionManager()
    private var location: CLLocationManager?
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        return q
    }()
    private let lock = NSLock()
    private var merger = ImuMerger()            // queue only
    private var uptimeOffset = 0.0
    private var lastFix: GpsRow?                // lock
    private var locationFailed = false          // location callbacks only, all on the main thread
    private var gravity: (Double, Double, Double)?   // lock

    private static func hostNow() -> Double { return CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock())) }

    private static func offset(of clock: () -> Double) -> Double {
        return clockOffset((0..<5).map { _ in
            let a = hostNow(), b = clock(), c = hostNow()
            return (before: a, other: b, after: c)
        })
    }

    /// Call on the main thread (Core Location needs its run loop).
    func start() {
        uptimeOffset = PhoneSensors.offset(of: { ProcessInfo.processInfo.systemUptime })
        if motion.isGyroAvailable && motion.isAccelerometerAvailable {
            motion.gyroUpdateInterval = 0.01
            motion.accelerometerUpdateInterval = 0.01
            motion.startGyroUpdates(to: queue) { [weak self] data, _ in
                guard let self = self, let d = data else { return }
                self.merger.addGyro(t: d.timestamp + self.uptimeOffset,
                                    x: d.rotationRate.x, y: d.rotationRate.y, z: d.rotationRate.z)
            }
            motion.startAccelerometerUpdates(to: queue) { [weak self] data, _ in
                guard let self = self, let d = data else { return }
                let g = 9.80665
                for row in self.merger.addAccel(t: d.timestamp + self.uptimeOffset, x: d.acceleration.x * g,
                                                y: d.acceleration.y * g, z: d.acceleration.z * g) {
                    self.onIMU?(row)
                }
            }
        } else {
            onStatus?("no gyro or accelerometer")
        }
        // Fused gravity, for the mount hints only: braking does not tilt it the way it tilts the accelerometer.
        if motion.isDeviceMotionAvailable {
            motion.deviceMotionUpdateInterval = 0.1
            motion.startDeviceMotionUpdates(to: queue) { [weak self] data, _ in
                guard let self = self, let d = data else { return }
                self.lock.lock()
                self.gravity = (d.gravity.x, d.gravity.y, d.gravity.z)
                self.lock.unlock()
            }
        }
        let m = CLLocationManager()
        m.delegate = self
        m.desiredAccuracy = kCLLocationAccuracyBestForNavigation
        m.distanceFilter = kCLDistanceFilterNone
        m.activityType = .automotiveNavigation
        m.pausesLocationUpdatesAutomatically = false
        location = m
        if m.authorizationStatus == .notDetermined { m.requestWhenInUseAuthorization() }
        m.startUpdatingLocation()
    }

    func stop() {
        motion.stopGyroUpdates()
        motion.stopAccelerometerUpdates()
        motion.stopDeviceMotionUpdates()
        location?.stopUpdatingLocation()
        location = nil
        lock.lock()
        lastFix = nil
        gravity = nil
        lock.unlock()
    }

    /// The last valid speed, however old: check `age`.
    func speed() -> SpeedSample? {
        lock.lock()
        let fix = lastFix
        lock.unlock()
        guard let f = fix, f.speed >= 0, f.speedAccuracy >= 0 else { return nil }
        return SpeedSample(speed: f.speed, accuracy: f.speedAccuracy, age: PhoneSensors.hostNow() - f.t)
    }

    func mountHint() -> MountHint? {
        lock.lock()
        let g = gravity
        lock.unlock()
        return g.flatMap { MountHint(gravityX: $0.0, y: $0.1, z: $0.2) }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        if locationFailed {
            locationFailed = false
            onStatus?("")
        }
        let offset = PhoneSensors.offset(of: { Date().timeIntervalSince1970 })
        for l in locations {
            let row = GpsRow(t: l.timestamp.timeIntervalSince1970 + offset,
                             lat: l.coordinate.latitude, lon: l.coordinate.longitude, alt: l.altitude,
                             speed: l.speed, speedAccuracy: l.speedAccuracy,
                             course: l.course, courseAccuracy: l.courseAccuracy,
                             horizontalAccuracy: l.horizontalAccuracy, verticalAccuracy: l.verticalAccuracy)
            lock.lock()
            lastFix = row
            lock.unlock()
            onGPS?(row)
        }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        // "Location unknown" is temporary: Core Location keeps trying.
        if (error as? CLError)?.code == .locationUnknown { return }
        locationFailed = true
        onStatus?("location: \(error.localizedDescription)")
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        switch manager.authorizationStatus {
        case .denied, .restricted: onStatus?("location permission denied: no speed")
        case .authorizedWhenInUse, .authorizedAlways:
            onStatus?(manager.accuracyAuthorization == .reducedAccuracy ? "precise location is off: no usable speed" : "")
        default: break
        }
    }
}
